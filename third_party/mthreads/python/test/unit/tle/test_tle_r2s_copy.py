"""Automatic register -> shared copy via ``buf.store`` under ``MUSAOptions.auto_r2s_copy``.

The op currently lowers exactly like ``tl.store(tle.gpu.local_ptr(buf), v)``.
These tests pin two things:

* it accepts a full-buffer copy and a slot-view copy of a rank-3 buffer,
* it expands on TTIR and folds into ``ttg.local_store`` downstream,
* a shape mismatch is rejected with a clear message instead of a device fault.
"""

import re
import pytest
import torch

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.compiler.errors import CompilationError

from test_tle_utils import compile_musa, require_mthreads_libtriton

require_mthreads_libtriton()


@triton.jit
def _r2s_copy_full_kernel(out_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    buf = tle.gpu.alloc((BLOCK_M, BLOCK_N), dtype=tl.float32, nv_mma_shared_layout=False)
    values = (tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]).to(tl.float32)
    buf.store(values)
    loaded = tl.load(tle.gpu.local_ptr(buf))
    tl.store(out_ptr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :], loaded)


@triton.jit
def _r2s_copy_slot_kernel(out_ptr, STAGE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    buf = tle.gpu.alloc((2, BLOCK_M, BLOCK_N), dtype=tl.float32, nv_mma_shared_layout=False)
    v0 = tl.full((BLOCK_M, BLOCK_N), 3.5, tl.float32)
    buf.slot(0).store(v0)
    loaded = tl.load(tle.gpu.local_ptr(buf.slot(0)))
    tl.store(out_ptr + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :], loaded)


@triton.jit
def _r2s_copy_shape_mismatch_kernel(out_ptr):
    buf = tle.gpu.alloc((16, 32), dtype=tl.float32, nv_mma_shared_layout=False)
    v = tl.full((16, 16), 1.0, tl.float32)
    buf.store(v)
    tl.store(out_ptr, 0.0)


@triton.jit
def _r2s_copy_permute_n_sqmma_kernel(out_ptr):
    a = tle.gpu.alloc((64, 16), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((16, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    v = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    out_buf = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    # Kernel-declared paired alias with a distinct physical layout (the
    # flash_mla permuted V contract), consumed as SQMMA operand B.
    v_alias = tle.gpu.alloc(
        (64, 64), dtype=tl.bfloat16,
        layout=tl.constexpr(tle.gpu.swizzled_shared_layout(16, 2, 8, [1, 0], [1, 1], [1, 1], [1, 1],
                                                           [1, 0])), alias=v, alias_offset_bytes=0)
    acc = tle.gpu.wgmma(a, b, tl.zeros((64, 64), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    out_buf.store(acc.to(tl.bfloat16))
    # Consume out_buf via multiple A-operand SQMMAs sharing the same paired
    # distinct-layout alias root (the flash_mla PV pattern), so LowerSqmma can
    # prove the auto permute_n contract.
    out0 = tle.gpu.wgmma(out_buf, v_alias, tl.zeros((64, 64), dtype=tl.float32))
    out0 = tle.gpu.wgmma_wait(0, out0)
    out1 = tle.gpu.wgmma(out_buf, v_alias, tl.zeros((64, 64), dtype=tl.float32))
    out1 = tle.gpu.wgmma_wait(0, out1)
    out = out0 + out1
    offsets = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out_ptr + offsets, out.to(tl.bfloat16))


@triton.jit
def _r2s_copy_aliased_b_sqmma_kernel(p_ptr, b_ptr, out_ptr):
    layout: tl.constexpr = tle.gpu.swizzled_shared_layout(16, 2, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    p = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    # B is a differently shaped alias view into a larger shared root. Its
    # distinct type must never be used to infer an N-permuting P store.
    b_root = tle.gpu.alloc((128, 64), dtype=tl.bfloat16, layout=layout)
    b = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, layout=layout, alias=b_root, alias_offset_bytes=0)
    rows = tl.arange(0, 64)[:, None]
    cols = tl.arange(0, 64)[None, :]
    pv = tl.load(p_ptr + rows * 64 + cols)
    bv = tl.load(b_ptr + rows * 64 + cols)
    p.store(pv)
    tl.store(tle.gpu.local_ptr(b), bv)
    out = tle.gpu.wgmma(p, b, tl.zeros((64, 64), dtype=tl.float32))
    out = tle.gpu.wgmma_wait(0, out)
    tl.store(out_ptr + rows * 64 + cols, out)


@triton.jit
def _r2s_copy_sqmma_without_paired_alias_kernel(out_ptr):
    a = tle.gpu.alloc((64, 16), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((16, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    v = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    out_buf = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    acc = tle.gpu.wgmma(a, b, tl.zeros((64, 64), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    out_buf.store(acc.to(tl.bfloat16))
    out = tle.gpu.wgmma(out_buf, v, tl.zeros((64, 64), dtype=tl.float32))
    out = tle.gpu.wgmma_wait(0, out)
    offsets = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out_ptr + offsets, out.to(tl.bfloat16))


@triton.jit
def _r2s_copy_blocked_kernel(out_ptr):
    buf = tle.gpu.alloc((32, 64), dtype=tl.float32, nv_mma_shared_layout=False)
    v = tl.full((32, 64), 1.0, tl.float32)
    buf.store(v)
    loaded = tl.load(tle.gpu.local_ptr(buf))
    offsets = tl.arange(0, 32)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out_ptr + offsets, loaded)


def _offsets(block_m, block_n, device):
    return (torch.arange(block_m, dtype=torch.float32, device=device)[:, None] * block_n +
            torch.arange(block_n, dtype=torch.float32, device=device)[None, :]).reshape(-1)


def test_r2s_copy_full_buffer_roundtrip():
    block_m, block_n = 32, 64
    device = torch.device("musa")
    out = torch.full((block_m * block_n, ), -1.0, dtype=torch.float32, device=device)
    _r2s_copy_full_kernel[(1, )](out, block_m, block_n, num_warps=4, auto_r2s_copy=True)
    torch.musa.synchronize()
    torch.testing.assert_close(out, _offsets(block_m, block_n, device))


def test_r2s_copy_slot_view_roundtrip():
    block_m, block_n = 32, 64
    device = torch.device("musa")
    out = torch.full((block_m * block_n, ), -1.0, dtype=torch.float32, device=device)
    _r2s_copy_slot_kernel[(1, )](out, 0, block_m, block_n, num_warps=4, auto_r2s_copy=True)
    torch.musa.synchronize()
    torch.testing.assert_close(out, torch.full((block_m * block_n, ), 3.5, dtype=torch.float32, device=device))


def test_r2s_copy_expands_before_tritongpu():
    compiled = compile_musa(_r2s_copy_full_kernel, signature={"out_ptr": "*fp32"},
                            constexprs={"BLOCK_M": 32, "BLOCK_N": 64}, options={"num_warps": 4, "auto_r2s_copy": True})
    ttir = compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]

    # The recorded ttir artifact is the frontend output, i.e. before the
    # expansion pass, so musa_tle.r2s_copy legitimately still appears there.
    # What matters is that it is gone before TritonGPU and that the expansion
    # folds into a single full-view local store.
    #
    # The op and the tag the expansion leaves behind share the literal
    # "musa_tle.r2s_copy", so match the *op* (an operand follows) rather than
    # the bare string: the tag must survive on the local_store, otherwise the
    # LLVM lowering never sees it and silently downgrades every r2s_copy to
    # the scalar path.
    assert "ttg.local_store" in ttgir, ttgir
    assert not re.search(r"musa_tle\.r2s_copy\s*[\(%]", ttgir), ttgir
    assert not re.search(r"musa_tle\.r2s_copy\s*[\(%]", llir), llir
    assert "musa_tle.local_pointers" not in llir, llir


def test_r2s_copy_shape_mismatch_is_rejected():
    with pytest.raises((CompilationError, ValueError)) as excinfo:
        compile_musa(_r2s_copy_shape_mismatch_kernel, signature={"out_ptr": "*fp32"},
                     options={"num_warps": 4, "auto_r2s_copy": True})
    message = str(excinfo.value)
    assert "must equal the destination tile shape" in message or "shapes must match" in message, message


def test_r2s_copy_does_not_infer_permute_n_from_paired_alias():
    compiled = compile_musa(_r2s_copy_permute_n_sqmma_kernel, signature={"out_ptr": "*bf16"},
                            options={"num_warps": 4, "auto_r2s_copy": True})
    ttir = compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    # N-permutation is an explicit semantic contract, never inferred from a
    # memdesc_alias type/layout mismatch.
    assert "musa_tle.r2s_permute_n" not in ttgir, ttgir
    assert "musa_tle.r2s_permute_n" not in llir, llir
    assert "musa_tle.r2s_copy" in ttir, ttir
    assert "musa_tle.r2s_copy" in ttgir, ttgir


def test_r2s_copy_aliased_b_sqmma_matches_reference_numerically():
    torch.manual_seed(7)
    device = torch.device("musa")
    p = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    b = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    out = torch.empty((64, 64), dtype=torch.float32, device=device)
    compiled = _r2s_copy_aliased_b_sqmma_kernel[(1, )](p, b, out, num_warps=4, auto_r2s_copy=True)
    torch.musa.synchronize()
    ttgir = compiled.asm["ttgir"]
    assert "musa_tle.r2s_permute_n" not in ttgir, ttgir
    expected = p.cpu().float() @ b.cpu().float()
    torch.testing.assert_close(out.cpu(), expected, rtol=5e-2, atol=1e-1)


def test_r2s_copy_keeps_lane_swap_without_sqmma_consumer():
    compiled = compile_musa(_r2s_copy_blocked_kernel, signature={"out_ptr": "*fp32"},
                            options={"num_warps": 4, "auto_r2s_copy": True})
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "musa_tle.r2s_copy" in ttgir, ttgir
    assert "musa_tle.r2s_permute_n" not in ttgir, ttgir
    assert "musa_tle.r2s_copy" not in llir, llir
    assert "musa_tle.r2s_permute_n" not in llir, llir


def test_r2s_copy_keeps_lane_swap_for_sqmma_without_paired_alias():
    compiled = compile_musa(_r2s_copy_sqmma_without_paired_alias_kernel, signature={"out_ptr": "*bf16"},
                            options={"num_warps": 4, "auto_r2s_copy": True})
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "musa_tle.r2s_copy" in ttgir, ttgir
    assert "musa_tle.r2s_permute_n" not in ttgir, ttgir
    assert "musa_tle.r2s_permute_n" not in llir, llir


@triton.jit
def _r2s_copy_permute_n_numeric_kernel(q_ptr, k_ptr, b_ptr, out_ptr):
    q = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    k = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    v = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    p_buf = tle.gpu.alloc((64, 64), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    v_alias = tle.gpu.alloc(
        (64, 64), dtype=tl.bfloat16,
        layout=tl.constexpr(tle.gpu.swizzled_shared_layout(16, 2, 8, [1, 0], [1, 1], [1, 1], [1, 1],
                                                           [1, 0])), alias=v, alias_offset_bytes=0)
    rows = tl.arange(0, 64)[:, None]
    cols = tl.arange(0, 64)[None, :]
    tl.store(tle.gpu.local_ptr(q), tl.load(q_ptr + rows * 64 + cols))
    tl.store(tle.gpu.local_ptr(k), tl.load(k_ptr + rows * 64 + cols))
    tl.store(tle.gpu.local_ptr(v_alias), tl.load(b_ptr + rows * 64 + cols))
    # Produce P from wgmma so its register layout is the SQMMA reg-lane swap layout.
    p = tle.gpu.wgmma(q, k, tl.zeros((64, 64), dtype=tl.float32))
    p = tle.gpu.wgmma_wait(0, p)
    p_buf.store(p.to(tl.bfloat16))
    out = tle.gpu.wgmma(p_buf, v_alias, tl.zeros((64, 64), dtype=tl.float32))
    out = tle.gpu.wgmma_wait(0, out)
    tl.store(out_ptr + rows * 64 + cols, out)


def test_r2s_copy_permute_n_opt_in_emits_attr_and_lowers():
    compiled = compile_musa(_r2s_copy_permute_n_sqmma_kernel, signature={"out_ptr": "*bf16"},
                            options={"num_warps": 4, "auto_r2s_copy": True, "r2s_permute_n": True})
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "musa_tle.r2s_permute_n" in ttgir, ttgir
    assert "musa_tle.r2s_permute_n" not in llir, llir


def test_r2s_copy_permute_n_requires_auto_r2s_copy():
    with pytest.raises(ValueError, match="r2s_permute_n=True requires auto_r2s_copy=True"):
        compile_musa(_r2s_copy_permute_n_sqmma_kernel, signature={"out_ptr": "*bf16"},
                     options={"num_warps": 4, "r2s_permute_n": True})


def test_r2s_copy_permute_n_rejects_aliased_b_shape_mismatch():
    torch.manual_seed(7)
    device = torch.device("musa")
    p = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    b = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    out = torch.empty((64, 64), dtype=torch.float32, device=device)
    compiled = _r2s_copy_aliased_b_sqmma_kernel[(1, )](p, b, out, num_warps=4, auto_r2s_copy=True, r2s_permute_n=True)
    torch.musa.synchronize()
    assert "musa_tle.r2s_permute_n" not in compiled.asm["ttgir"]
    expected = p.cpu().float() @ b.cpu().float()
    torch.testing.assert_close(out.cpu(), expected, rtol=5e-2, atol=1e-1)


def test_r2s_copy_permute_n_ignored_without_paired_alias():
    compiled = compile_musa(_r2s_copy_sqmma_without_paired_alias_kernel, signature={"out_ptr": "*bf16"},
                            options={"num_warps": 4, "auto_r2s_copy": True, "r2s_permute_n": True})
    assert "musa_tle.r2s_permute_n" not in compiled.asm["ttgir"]
    assert "musa_tle.r2s_permute_n" not in compiled.asm["llir"]


def test_r2s_copy_permute_n_sqmma_matches_permuted_reference():
    torch.manual_seed(11)
    device = torch.device("musa")
    q = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    k = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    b = (torch.randn((64, 64), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
    # Pre-permute B's K-rows exactly as flash_mla's vd_perm does: (8, 8, 64).transpose(0, 1).
    b_perm = b.view(8, 8, 64).transpose(0, 1).contiguous().view(64, 64)
    out = torch.empty((64, 64), dtype=torch.float32, device=device)
    compiled = _r2s_copy_permute_n_numeric_kernel[(1, )](q, k, b_perm, out, num_warps=4, auto_r2s_copy=True,
                                                         r2s_permute_n=True)
    torch.musa.synchronize()
    assert "musa_tle.r2s_permute_n" in compiled.asm["ttgir"]
    p = (q.cpu().float() @ k.cpu().float()).to(torch.bfloat16).float()
    expected = p @ b.cpu().float()
    torch.testing.assert_close(out.cpu(), expected, rtol=5e-2, atol=1e-1)
