"""Transposed SQMMA operands fed by a TLE pipe slot.

Coverage gap this isolates:
  * test_tle_pipe.py  -- pipe-fed tle.gpu.wgmma, but zero trans_a/trans_b uses
  * test_tle_sqmma.py -- trans_a/trans_b, but zero tle.pipe sites
  * flash_mla QK      -- wgmma(..., trans_b=True) over
                         memdesc_trans(memdesc_index(pipe_buffer))
Neither upstream suite exercises that combination. The two tests below share
one kernel and differ only in the B orientation, so a failing transposed case
against a passing control localises the defect to the transposed-view-over-pipe
path rather than to shapes, dtype or configuration.
"""

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _mm_consumer(
    a_reader,
    b_reader,
    out,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_iter in tl.range(0, K_TILES, num_stages=1):
        a_wait = a_reader.wait(k_iter)
        b_wait = b_reader.wait(k_iter)
        acc = tle.gpu.wgmma(a_wait.slot.a, b_wait.slot.b, acc, trans_b=TRANS_B)
        acc = tle.gpu.wgmma_wait(0, acc)
        a_reader.release(k_iter)
        b_reader.release(k_iter)

    offsets = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out + offsets, acc.to(tl.bfloat16))


@triton.jit
def _mm_producer(
    a_writer,
    b_writer,
    a_desc,
    b_desc,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    for k_iter in tl.range(0, K_TILES, num_stages=1):
        a_slot = a_writer.acquire(k_iter)
        b_slot = b_writer.acquire(k_iter)
        k_offset = k_iter * BLOCK_K
        tle.gpu.copy(a_desc, a_slot.a, (BLOCK_M, BLOCK_K), (0, k_offset))
        if TRANS_B:
            # flash_mla KV-tile orientation: rows are the sequence, not the head dim.
            tle.gpu.copy(b_desc, b_slot.b, (BLOCK_N, BLOCK_K), (0, k_offset))
        else:
            tle.gpu.copy(b_desc, b_slot.b, (BLOCK_K, BLOCK_N), (k_offset, 0))
        a_writer.commit(k_iter)
        b_writer.commit(k_iter)


@triton.jit
def _trans_pipe_mm_kernel(
    a_desc,
    b_desc,
    out,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    a_smem = tle.gpu.alloc(
        (STAGES, BLOCK_M, BLOCK_K),
        dtype=tl.bfloat16,
        nv_mma_shared_layout=True,
    )
    if TRANS_B:
        b_smem = tle.gpu.alloc(
            (STAGES, BLOCK_N, BLOCK_K),
            dtype=tl.bfloat16,
            nv_mma_shared_layout=True,
        )
    else:
        b_smem = tle.gpu.alloc(
            (STAGES, BLOCK_K, BLOCK_N),
            dtype=tl.bfloat16,
            nv_mma_shared_layout=True,
        )
    a_pipe = tle.pipe(capacity=STAGES, name="trans_pipe_a", a=a_smem)
    b_pipe = tle.pipe(capacity=STAGES, name="trans_pipe_b", b=b_smem)
    tle.gpu.warp_specialize(
        [
            (
                _mm_consumer,
                (a_pipe.reader(), b_pipe.reader(), out, K_TILES, BLOCK_M, BLOCK_N, TRANS_B),
            ),
            (
                _mm_producer,
                (
                    a_pipe.writer(),
                    b_pipe.writer(),
                    a_desc,
                    b_desc,
                    K_TILES,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    TRANS_B,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def _run(trans_b: bool) -> float:
    torch.manual_seed(42)
    block_m, block_n, block_k = 64, 16, 256
    stages = 2
    k_tiles = 4
    k = k_tiles * block_k

    a = torch.randn((block_m, k), dtype=torch.bfloat16, device="musa")
    a_desc = TensorDescriptor.from_tensor(a, [block_m, block_k])
    if trans_b:
        # B is the [sequence, head] KV tile, read transposed inside the dot.
        b = torch.randn((block_n, k), dtype=torch.bfloat16, device="musa")
        b_desc = TensorDescriptor.from_tensor(b, [block_n, block_k])
        reference = torch.matmul(a.to(torch.float32), b.to(torch.float32).t())
    else:
        b = torch.randn((k, block_n), dtype=torch.bfloat16, device="musa")
        b_desc = TensorDescriptor.from_tensor(b, [block_k, block_n])
        reference = torch.matmul(a.to(torch.float32), b.to(torch.float32))

    out = torch.empty((block_m, block_n), dtype=torch.bfloat16, device="musa")

    _trans_pipe_mm_kernel.warmup(
        a_desc,
        b_desc,
        out,
        K_TILES=k_tiles,
        STAGES=stages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        TRANS_B=trans_b,
        grid=(1, ),
        num_warps=4,
        num_stages=1,
    )

    out.fill_(float("nan"))
    _trans_pipe_mm_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        K_TILES=k_tiles,
        STAGES=stages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        TRANS_B=trans_b,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    got = out.to(torch.float32)
    cos = 1 - 2 * (got * reference).sum().item() / max(
        ((got * got).sum() + (reference * reference).sum()).item(), 1e-12)
    return cos


def test_plain_pipe_wgmma_runtime():
    """Control: identical kernel and shapes, B read without transposition."""
    cos = _run(trans_b=False)
    assert cos < 1e-3, f"control (non-transposed pipe) mismatch: {cos=}"


def test_transposed_pipe_wgmma_runtime():
    """flash_mla's QK pattern: transposed B served by a pipe slot."""
    cos = _run(trans_b=True)
    assert cos < 1e-3, f"transposed pipe wgmma mismatch: {cos=}"


@triton.jit
def _contested_consumer(
    a1_reader,
    a2_reader,
    b_reader,
    out1,
    out2,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for k_iter in tl.range(0, K_TILES, num_stages=1):
        a1_wait = a1_reader.wait(k_iter)
        a2_wait = a2_reader.wait(k_iter)
        b_wait = b_reader.wait(k_iter)
        # Transposed role: this dot claims the shared B root.
        acc1 = tle.gpu.wgmma(a1_wait.slot.a1, b_wait.slot.b, acc1, trans_b=True)
        acc1 = tle.gpu.wgmma_wait(0, acc1)
        # Plain role on the SAME B tile: conflicts with the claim above and is
        # therefore staged. Two sites of one contract -- exactly what the
        # shared staging buffer has to collapse into a single allocation.
        acc2 = tle.gpu.wgmma(a2_wait.slot.a2, b_wait.slot.b, acc2)
        acc2 = tle.gpu.wgmma_wait(0, acc2)
        acc2 = tle.gpu.wgmma(a2_wait.slot.a2, b_wait.slot.b, acc2)
        acc2 = tle.gpu.wgmma_wait(0, acc2)
        a1_reader.release(k_iter)
        a2_reader.release(k_iter)
        b_reader.release(k_iter)

    off1 = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(out1 + off1, acc1.to(tl.bfloat16))
    off2 = tl.arange(0, BLOCK_M)[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    tl.store(out2 + off2, acc2.to(tl.bfloat16))


@triton.jit
def _contested_producer(
    a1_writer,
    a2_writer,
    b_writer,
    a1_desc,
    a2_desc,
    b_desc,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    for k_iter in tl.range(0, K_TILES, num_stages=1):
        a1_slot = a1_writer.acquire(k_iter)
        a2_slot = a2_writer.acquire(k_iter)
        b_slot = b_writer.acquire(k_iter)
        tle.gpu.copy(a1_desc, a1_slot.a1, (BLOCK_M, BLOCK_K), (0, 0))
        tle.gpu.copy(a2_desc, a2_slot.a2, (BLOCK_M, BLOCK_N), (0, 0))
        tle.gpu.copy(b_desc, b_slot.b, (BLOCK_N, BLOCK_K), (0, 0))
        a1_writer.commit(k_iter)
        a2_writer.commit(k_iter)
        b_writer.commit(k_iter)


@triton.jit
def _contested_pipe_mm_kernel(
    a1_desc,
    a2_desc,
    b_desc,
    out1,
    out2,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    a1_smem = tle.gpu.alloc((STAGES, BLOCK_M, BLOCK_K), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    a2_smem = tle.gpu.alloc((STAGES, BLOCK_M, BLOCK_N), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    b_smem = tle.gpu.alloc((STAGES, BLOCK_N, BLOCK_K), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    pa1 = tle.pipe(capacity=STAGES, name="contested_a1", a1=a1_smem)
    pa2 = tle.pipe(capacity=STAGES, name="contested_a2", a2=a2_smem)
    pb = tle.pipe(capacity=STAGES, name="contested_b", b=b_smem)
    tle.gpu.warp_specialize(
        [
            (
                _contested_consumer,
                (
                    pa1.reader(),
                    pa2.reader(),
                    pb.reader(),
                    out1,
                    out2,
                    K_TILES,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                ),
            ),
            (
                _contested_producer,
                (
                    pa1.writer(),
                    pa2.writer(),
                    pb.writer(),
                    a1_desc,
                    a2_desc,
                    b_desc,
                    K_TILES,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                ),
            ),
        ],
        worker_num_warps=[4],
        worker_num_regs=[24],
    )


def test_contested_pipe_wgmma_runtime():
    """Two contracts on one pipe slot: the transposed role claims the root,
    the plain role is staged, and both plain sites must share one buffer."""
    torch.manual_seed(42)
    block_m, block_n, block_k = 64, 16, 256
    stages, k_tiles = 1, 1

    a1 = torch.randn((block_m, block_k), dtype=torch.bfloat16, device="musa")
    a2 = torch.randn((block_m, block_n), dtype=torch.bfloat16, device="musa")
    b = torch.randn((block_n, block_k), dtype=torch.bfloat16, device="musa")
    out1 = torch.empty((block_m, block_n), dtype=torch.bfloat16, device="musa")
    out2 = torch.empty((block_m, block_k), dtype=torch.bfloat16, device="musa")

    a1_desc = TensorDescriptor.from_tensor(a1, [block_m, block_k])
    a2_desc = TensorDescriptor.from_tensor(a2, [block_m, block_n])
    b_desc = TensorDescriptor.from_tensor(b, [block_n, block_k])
    ref1 = torch.matmul(a1.to(torch.float32), b.to(torch.float32).t())
    # The plain dot runs twice per iteration by construction (two staged sites).
    ref2 = 2.0 * torch.matmul(a2.to(torch.float32), b.to(torch.float32))

    compiled = _contested_pipe_mm_kernel.warmup(
        a1_desc,
        a2_desc,
        b_desc,
        out1,
        out2,
        K_TILES=k_tiles,
        STAGES=stages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        grid=(1, ),
        num_warps=4,
        num_stages=1,
        wgmma_stage_operand=True,
    )
    assert compiled.metadata.shared <= 196608, compiled.metadata.shared

    _contested_pipe_mm_kernel[(1, )](
        a1_desc,
        a2_desc,
        b_desc,
        out1,
        out2,
        K_TILES=k_tiles,
        STAGES=stages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=1,
        wgmma_stage_operand=True,
    )
    torch.musa.synchronize()

    for got, ref, name in (
        (out1, ref1, "transposed-claim"),
        (out2, ref2, "plain-staged"),
    ):
        x, y = got.to(torch.float32), ref
        cos = 1 - 2 * (x * y).sum().item() / max(((x * x).sum() + (y * y).sum()).item(), 1e-12)
        assert cos < 1e-3, f"{name}: {cos=}"
