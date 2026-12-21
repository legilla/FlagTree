"""Cross-layout rescale coverage for convert_layout canonicalization.

Two SQMMA dots with different instruction shapes force two accumulator layouts
in one kernel.  A broadcast rescale between them (``acc * exp(sum(qk))[:, None]``)
then has one operand chain in each layout, which used to materialize a pair of
full-tile ``convert_layout`` ops around the multiply -- 65,536 B of shared
memory scratch each for a 64x256 f32 tile.  ``CanonicalizeConvertThroughElementwise``
cancels the inverse pair and ``CanonicalizeConvertThroughBroadcast`` sinks the
remaining conversion onto the small broadcast source instead.

The tests are operator level: they assert on the IR and on the compiled shared
memory of a minimal two-config kernel, and validate the numerics end to end.
They are regression guards -- upstream layout propagation may already pick the
cheap form for a plain kernel -- while the motivating case where the full-tile
pair actually forms is flash_mla's warp-specialized tail region.
"""

import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from test_tle_utils import compile_musa, require_mthreads_libtriton

require_mthreads_libtriton()

# qk dot: 64x64 @ 64x16 -> instrShape [64, 16, 64]
# acc dot: 64x16 @ 16x256 -> instrShape [64, 128, 16]
_BLOCK_M = 64
_BLOCK_K = 64
_QK_N = 16
_BLOCK_N = 256


@triton.jit
def _tle_sqmma_rescale_kernel(
    a1_desc,
    b1_desc,
    a2_desc,
    b2_desc,
    out,
    flag,
    iters: tl.constexpr,
    LOAD_TMA: tl.constexpr = False,
):
    block_m: tl.constexpr = 64
    block_k: tl.constexpr = 64
    qk_n: tl.constexpr = 16
    block_n: tl.constexpr = 256
    a1 = tle.gpu.alloc((block_m, block_k), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b1 = tle.gpu.alloc((block_k, qk_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a2 = tle.gpu.alloc((block_m, qk_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b2 = tle.gpu.alloc((qk_n, block_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    if LOAD_TMA:
        a1_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
        b1_full = tle.gpu.alloc_barrier(expect_bytes=block_k * qk_n * 2)
        a2_full = tle.gpu.alloc_barrier(expect_bytes=block_m * qk_n * 2)
        b2_full = tle.gpu.alloc_barrier(expect_bytes=qk_n * block_n * 2)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    scale = tl.zeros((block_m, ), dtype=tl.float32)
    for i in range(0, iters):
        if LOAD_TMA:
            tle.gpu.copy(a1_desc, a1, (block_m, block_k), (i * block_m, 0), barrier=a1_full)
            tle.gpu.copy(b1_desc, b1, (block_k, qk_n), (0, i * qk_n), barrier=b1_full)
            tle.gpu.copy(a2_desc, a2, (block_m, qk_n), (i * block_m, 0), barrier=a2_full)
            tle.gpu.copy(b2_desc, b2, (qk_n, block_n), (0, i * block_n), barrier=b2_full)
            tle.gpu.barrier_wait(a1_full, phaseIdx=i)
            tle.gpu.barrier_wait(b1_full, phaseIdx=i)
            tle.gpu.barrier_wait(a2_full, phaseIdx=i)
            tle.gpu.barrier_wait(b2_full, phaseIdx=i)
        qk = tle.gpu.wgmma(a1, b1, tl.zeros((block_m, qk_n), dtype=tl.float32))
        qk = tle.gpu.wgmma_wait(0, qk)
        scale = scale + tl.sum(qk, axis=1) * 0.01
        acc = tle.gpu.wgmma(a2, b2, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    # Tail branch: the rescale result feeds the next wgmma's accumulator, so
    # the multiply must bridge the two sqmma layouts on a full tile -- the
    # shape that used to leave a pair of full-tile convert_layout ops behind.
    if flag != 0:
        acc = acc * tl.exp(scale)[:, None]
        acc = tle.gpu.wgmma(a2, b2, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


def _sqmma_aliases(ttgir):
    """Encodings printed as `#alias = #ttg.musa_sqmma<...>` in the module."""
    return set(re.findall(r"^\s*(#\w+) = #ttg\.musa_sqmma", ttgir, re.M))


def _full_tile_sqmma_converts(ttgir, shape="64x256xf32"):
    """convert_layout ops between two sqmma layouts on a full accumulator tile."""
    aliases = _sqmma_aliases(ttgir)
    pattern = re.compile(r":\s*tensor<" + re.escape(shape) + r",\s*(#ttg\.musa_sqmma<.*?>|#[\w.]+)>\s*->\s*tensor<" +
                         re.escape(shape) + r",\s*(#ttg\.musa_sqmma<.*?>|#[\w.]+)>")
    bad = []

    def is_sqmma(encoding):
        return encoding.startswith("#ttg.musa_sqmma") or encoding in aliases

    for line in ttgir.splitlines():
        if "ttg.convert_layout" not in line:
            continue
        match = pattern.search(line)
        if match and is_sqmma(match.group(1)) and is_sqmma(match.group(2)):
            bad.append(line.strip())
    return bad


def _compile_rescale_kernel():
    return compile_musa(
        _tle_sqmma_rescale_kernel,
        {
            "a1_desc": "*fp16",
            "b1_desc": "*fp16",
            "a2_desc": "*fp16",
            "b2_desc": "*fp16",
            "out": "*fp32",
            "flag": "i32",
            "iters": "constexpr",
            "LOAD_TMA": "constexpr",
        },
        {"iters": 2, "LOAD_TMA": False},
        options={"canonicalize_convert_elemwise": True},
    )


def test_mthreads_tle_cross_layout_rescale_ir():
    compiled = _compile_rescale_kernel()
    ttgir = compiled.asm["ttgir"]

    # Structural precondition: the two dots must really select different
    # instruction shapes, otherwise the kernel never crosses layouts.
    instr_shapes = set(re.findall(r"instrShape = \[([\d, ]+)\]", ttgir))
    assert len(instr_shapes) >= 2, instr_shapes
    assert "ttg.musa_sqmma" in ttgir or _sqmma_aliases(ttgir), ttgir

    # The defect: a full-tile conversion between the two accumulator layouts.
    bad = _full_tile_sqmma_converts(ttgir)
    assert not bad, "full-tile sqmma convert_layout survived canonicalization:\n" + "\n".join(bad)


def test_mthreads_tle_cross_layout_rescale_shared_memory():
    compiled = _compile_rescale_kernel()
    # Operand buffers total ~20 KB.  A full-tile 64x256 f32 sqmma convert
    # needs 65,536 B of scratch on top of them; the canonicalized form
    # converts only the 64-element broadcast source (256 B).
    assert compiled.metadata.shared < 65536, compiled.metadata.shared


def test_mthreads_tle_cross_layout_rescale_runtime_precision():
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")
    from triton.tools.tensor_descriptor import TensorDescriptor

    torch.manual_seed(20260930)
    iters = 2
    a1_cpu = torch.randn((_BLOCK_M * iters, _BLOCK_K), dtype=torch.float16)
    b1_cpu = torch.randn((_BLOCK_K, _QK_N * iters), dtype=torch.float16)
    a2_cpu = torch.randn((_BLOCK_M * iters, _QK_N), dtype=torch.float16)
    b2_cpu = torch.randn((_QK_N, _BLOCK_N * iters), dtype=torch.float16)

    a1 = a1_cpu.to("musa")
    b1 = b1_cpu.to("musa")
    a2 = a2_cpu.to("musa")
    b2 = b2_cpu.to("musa")
    out = torch.empty((_BLOCK_M, _BLOCK_N), device="musa", dtype=torch.float32)
    a1_desc = TensorDescriptor.from_tensor(a1, block_shape=[_BLOCK_M, _BLOCK_K])
    b1_desc = TensorDescriptor.from_tensor(b1, block_shape=[_BLOCK_K, _QK_N])
    a2_desc = TensorDescriptor.from_tensor(a2, block_shape=[_BLOCK_M, _QK_N])
    b2_desc = TensorDescriptor.from_tensor(b2, block_shape=[_QK_N, _BLOCK_N])

    kernel = _tle_sqmma_rescale_kernel[(1, )](
        a1_desc,
        b1_desc,
        a2_desc,
        b2_desc,
        out,
        1,
        iters,
        True,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    scale = torch.zeros((_BLOCK_M, ), dtype=torch.float32)
    acc = torch.zeros((_BLOCK_M, _BLOCK_N), dtype=torch.float32)
    for i in range(iters):
        qk = torch.matmul(
            a1_cpu[i * _BLOCK_M:(i + 1) * _BLOCK_M].float(),
            b1_cpu[:, i * _QK_N:(i + 1) * _QK_N].float(),
        )
        scale = scale + qk.sum(dim=1) * 0.01
        a2w = a2_cpu[i * _BLOCK_M:(i + 1) * _BLOCK_M].float()
        b2w = b2_cpu[:, i * _BLOCK_N:(i + 1) * _BLOCK_N].float()
        acc = acc + torch.matmul(a2w, b2w)
    acc = acc * torch.exp(scale)[:, None]
    a2w = a2_cpu[(iters - 1) * _BLOCK_M:iters * _BLOCK_M].float()
    b2w = b2_cpu[:, (iters - 1) * _BLOCK_N:iters * _BLOCK_N].float()
    expected = acc + torch.matmul(a2w, b2w)

    torch.testing.assert_close(out.cpu(), expected, atol=1.5e-1, rtol=5e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]
