# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""TMA descriptors over a *column-sliced* base must read the same data as the
equivalent full-tensor descriptor addressed with a column offset.

Found while porting an MLA decode kernel (see the FlagGems-vllm side study): a
descriptor built from ``t[kv_rows, :]`` (shape ``[rows, 64]``, strides
``[576, 1]``) silently returned wrong data -- cos 0.97 against the reference
instead of 1.0 -- while ``from_tensor(t, [rows, 64])`` plus a column offset of
``512`` was exact. Silent data corruption is the worst failure mode here, so
this test pins the equivalence down.

Both variants produce identical results on a correct backend, so the test is
expected to fail (not error) on a backend that drops the base view's strides or
storage offset.
"""

import pytest
import torch

import triton
import triton.language as tl

import triton.experimental.tle.language as tle  # noqa: F401

ROW_STRIDE = 576
ROPE_OFF = 512
ROPE_WIDTH = 64
BLOCK_N = 32
DV = 512


@triton.jit
def _copy_block_out(desc, out, row, col_off, BLOCK_N: tl.constexpr, W: tl.constexpr, DW: tl.constexpr):
    """Copy desc[row:row+BLOCK_N, col_off:col_off+W] into ``out`` via shared."""
    buf = tle.gpu.alloc((BLOCK_N, W), dtype=tl.bfloat16, nv_mma_shared_layout=True)
    bar = tle.gpu.alloc_barrier(expect_bytes=BLOCK_N * W * 2)
    tle.gpu.copy(desc, buf, [BLOCK_N, W], [row, col_off], barrier=bar)
    tle.gpu.barrier_wait(bar, phaseIdx=0)
    v = tl.load(tle.gpu.local_ptr(buf))
    tl.store(out + tl.arange(0, BLOCK_N)[:, None] * W + tl.arange(0, W)[None, :], v)


@pytest.mark.parametrize("rows", [64, 128])
def test_strided_descriptor_matches_column_offset(rows):
    from triton.tools.tensor_descriptor import TensorDescriptor

    torch.manual_seed(0)
    device = "musa" if hasattr(torch, "musa") and torch.musa.is_available() else "cuda"
    base = torch.randn([rows, ROW_STRIDE], dtype=torch.bfloat16, device=device)

    # variant A: descriptor whose *base is a column slice* (non-contiguous view)
    desc_slice = TensorDescriptor.from_tensor(base[:, ROPE_OFF:], [BLOCK_N, ROPE_WIDTH])
    # variant B: descriptor over the full tensor, block addressed by a column offset
    desc_full = TensorDescriptor.from_tensor(base, [BLOCK_N, ROPE_WIDTH])

    out_a = torch.zeros([BLOCK_N, ROPE_WIDTH], dtype=torch.bfloat16, device=device)
    out_b = torch.zeros([BLOCK_N, ROPE_WIDTH], dtype=torch.bfloat16, device=device)
    _copy_block_out[(1, )](desc_slice, out_a, 0, 0, BLOCK_N=BLOCK_N, W=ROPE_WIDTH, DW=DV)
    _copy_block_out[(1, )](desc_full, out_b, 0, ROPE_OFF, BLOCK_N=BLOCK_N, W=ROPE_WIDTH, DW=DV)

    expected = base[:BLOCK_N, ROPE_OFF:ROPE_OFF + ROPE_WIDTH]
    torch.testing.assert_close(out_b.float(), expected.float(), rtol=0, atol=0)
    # This is the assertion that catches the defect: the slice-based descriptor
    # must agree with the column-offset one.
    torch.testing.assert_close(out_a.float(), out_b.float(), rtol=0, atol=0)
