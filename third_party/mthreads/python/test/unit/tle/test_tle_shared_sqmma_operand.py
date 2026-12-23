"""Shared-operand coverage for the LowerSqmma SQMMA contract merge.

Regression for the shared-`memdesc_trans` defect reviewed in
reports/lower_sqmma_contract_check_review.md (P1/P3):

  * one transposed descriptor view consumed by TWO sqmma dots -- as operand
    A (op_idx 0) of the first and operand B (op_idx 1) of the second. The
    two consumers derive the same physical landing from the same root and
    differ only in the operand slot, so their desired types diverge while
    the claim pass may leave both unstaged. Before the fix this either
    hard-errored ("conflicting TLE SQMMA consumer contract") or -- once
    staging existed without a single-use guard -- silently re-pointed the
    *shared* view at the staged consumer's private copy, corrupting the
    first dot. With the fix the divergent consumer is staged onto its own
    view and both dots stay numerically correct. (If the two identical
    trans ops are merged by CSE the shared-view corruption path is hit
    directly; if not, the test still validates the two-consumer flow.)
  * companion: the same plain (view-free) buffer consumed as A of one dot
    and B of another -- the claim-staged copy path, which must remain
    correct.

Both tests are runtime-precision tests: silent layout/buffer corruption
shows up as wrong numbers, and a contract-diagnostic regression shows up
as a compile failure.
"""

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from test_tle_utils import require_mthreads_libtriton

require_mthreads_libtriton()

_BLOCK = 64


@triton.jit
def _shared_trans_view_kernel(x_desc, b1_desc, a2_desc, out1, out2):
    block: tl.constexpr = 64
    x = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b1 = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a2 = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    x_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    b1_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    a2_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    tle.gpu.copy(x_desc, x, (block, block), (0, 0), barrier=x_full)
    tle.gpu.copy(b1_desc, b1, (block, block), (0, 0), barrier=b1_full)
    tle.gpu.copy(a2_desc, a2, (block, block), (0, 0), barrier=a2_full)
    tle.gpu.barrier_wait(x_full, phaseIdx=0)
    tle.gpu.barrier_wait(b1_full, phaseIdx=0)
    tle.gpu.barrier_wait(a2_full, phaseIdx=0)

    # One transposed view of x serves both dots: A (slot 0) of the first,
    # B (slot 1) of the second.
    acc1 = tle.gpu.wgmma(x, b1, tl.zeros((block, block), dtype=tl.float32), trans_a=True)
    acc1 = tle.gpu.wgmma_wait(0, acc1)
    acc2 = tle.gpu.wgmma(a2, x, tl.zeros((block, block), dtype=tl.float32), trans_b=True)
    acc2 = tle.gpu.wgmma_wait(0, acc2)

    offsets = tl.arange(0, block)[:, None] * block + tl.arange(0, block)[None, :]
    tl.store(out1 + offsets, acc1)
    tl.store(out2 + offsets, acc2)


@triton.jit
def _shared_plain_operand_kernel(x_desc, b1_desc, a2_desc, out1, out2):
    block: tl.constexpr = 64
    x = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b1 = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a2 = tle.gpu.alloc((block, block), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    x_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    b1_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    a2_full = tle.gpu.alloc_barrier(expect_bytes=block * block * 2)
    tle.gpu.copy(x_desc, x, (block, block), (0, 0), barrier=x_full)
    tle.gpu.copy(b1_desc, b1, (block, block), (0, 0), barrier=b1_full)
    tle.gpu.copy(a2_desc, a2, (block, block), (0, 0), barrier=a2_full)
    tle.gpu.barrier_wait(x_full, phaseIdx=0)
    tle.gpu.barrier_wait(b1_full, phaseIdx=0)
    tle.gpu.barrier_wait(a2_full, phaseIdx=0)

    # The same plain buffer as A (slot 0) of one dot and B (slot 1) of
    # another: the claim pass stages the second consumer into a copy.
    acc1 = tle.gpu.wgmma(x, b1, tl.zeros((block, block), dtype=tl.float32))
    acc1 = tle.gpu.wgmma_wait(0, acc1)
    acc2 = tle.gpu.wgmma(a2, x, tl.zeros((block, block), dtype=tl.float32))
    acc2 = tle.gpu.wgmma_wait(0, acc2)

    offsets = tl.arange(0, block)[:, None] * block + tl.arange(0, block)[None, :]
    tl.store(out1 + offsets, acc1)
    tl.store(out2 + offsets, acc2)


def _run_shared_case(kernel):
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(20261008)
    scale = 0.5
    x_cpu = (torch.randn((_BLOCK, _BLOCK)) * scale).to(torch.float16)
    b1_cpu = (torch.randn((_BLOCK, _BLOCK)) * scale).to(torch.float16)
    a2_cpu = (torch.randn((_BLOCK, _BLOCK)) * scale).to(torch.float16)
    x = x_cpu.to("musa")
    b1 = b1_cpu.to("musa")
    a2 = a2_cpu.to("musa")
    out1 = torch.empty((_BLOCK, _BLOCK), device="musa", dtype=torch.float32)
    out2 = torch.empty((_BLOCK, _BLOCK), device="musa", dtype=torch.float32)
    x_desc = TensorDescriptor.from_tensor(x, block_shape=[_BLOCK, _BLOCK])
    b1_desc = TensorDescriptor.from_tensor(b1, block_shape=[_BLOCK, _BLOCK])
    a2_desc = TensorDescriptor.from_tensor(a2, block_shape=[_BLOCK, _BLOCK])

    kernel = kernel[(1, )](x_desc, b1_desc, a2_desc, out1, out2, num_warps=4, num_stages=1,
                           wgmma_stage_operand=True)
    torch.musa.synchronize()
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]
    return (out1.cpu(), out2.cpu()), (x_cpu, b1_cpu, a2_cpu)


def test_shared_trans_view_two_sqmma_consumers():
    (out1, out2), (x_cpu, b1_cpu, a2_cpu) = _run_shared_case(_shared_trans_view_kernel)
    x = x_cpu.float()
    b1 = b1_cpu.float()
    a2 = a2_cpu.float()
    # trans_a=True / trans_b=True read the stored buffer transposed.
    torch.testing.assert_close(out1, torch.matmul(x.T, b1), atol=1.0e-1, rtol=5.0e-2)
    torch.testing.assert_close(out2, torch.matmul(a2, x.T), atol=1.0e-1, rtol=5.0e-2)


def test_shared_plain_buffer_two_sqmma_consumers():
    (out1, out2), (x_cpu, b1_cpu, a2_cpu) = _run_shared_case(_shared_plain_operand_kernel)
    x = x_cpu.float()
    b1 = b1_cpu.float()
    a2 = a2_cpu.float()
    torch.testing.assert_close(out1, torch.matmul(x, b1), atol=1.0e-1, rtol=5.0e-2)
    torch.testing.assert_close(out2, torch.matmul(a2, x), atol=1.0e-1, rtol=5.0e-2)
