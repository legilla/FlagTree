"""MThreads comment hint handler and BST reduction memory-effects tests."""
import re
from types import SimpleNamespace

import pytest
import triton
import triton.language as tl
from test_tle_utils import compile_musa, require_mthreads_libtriton
from triton.backends.mthreads.mthreads_hint_handler import MthreadsHintHandler

require_mthreads_libtriton()


@triton.jit
def _hint_fast_exp2_and_reduce_kernel(x, out_s, out_e, BLOCK: tl.constexpr):  # @hint: fast_exp2, reduce_bst
    i = tl.arange(0, BLOCK)
    v = tl.load(x + i)
    tl.store(out_s, tl.sum(v, axis=0))
    tl.store(out_e + i, tl.math.exp2(v))


@triton.jit
def _hint_exp2_vec4_kernel(x, out, BLOCK: tl.constexpr):
    # @hint: exp2_vector_width=4
    i = tl.arange(0, BLOCK)
    tl.store(out + i, tl.math.exp2(tl.load(x + i)))


@triton.jit
def _hint_foreign_kernel(x, out, BLOCK: tl.constexpr):  # @hint: cache_global
    i = tl.arange(0, BLOCK)
    tl.store(out + i, tl.load(x + i))


@triton.jit
def _hint_gated_licm_kernel(x, out, BLOCK: tl.constexpr):  # @hint: disable_mtgpu_licm
    i = tl.arange(0, BLOCK)
    tl.store(out + i, tl.load(x + i))


@triton.jit
def _reduce_bst_max_kernel(x, out, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(out, tl.max(tl.load(x + i), axis=0))


def _assert_decl_pure(llir, symbol_prefix):
    declaration = next(line for line in llir.splitlines() if line.startswith("declare") and symbol_prefix in line)
    group = re.search(r"#(\d+)\s*$", declaration)
    assert group, declaration
    attributes = next(line for line in llir.splitlines() if line.startswith(f"attributes #{group[1]} ="))
    assert "memory(none)" in attributes or "readnone" in attributes
    assert "nounwind" in attributes


def test_mthreads_hint_source_cache_returns_independent_dicts():
    jit_fn = SimpleNamespace(src="def k(x):\n    return x  # @hint: fast_exp2, reduce_bst\n")
    first = MthreadsHintHandler.maps_line_numbers_to_comment_hints(jit_fn)
    first[2] = "mutated"
    second = MthreadsHintHandler.maps_line_numbers_to_comment_hints(jit_fn)
    assert second == {2: "fast_exp2,reduce_bst"}


def test_mthreads_hint_enables_fast_exp2_and_reduce_bst():
    compiled = compile_musa(
        _hint_fast_exp2_and_reduce_kernel,
        {"x": "*fp32", "out_s": "*fp32", "out_e": "*fp32", "BLOCK": "constexpr"},
        {"BLOCK": 1024},
        options={"num_warps": 1},
    )
    llir = compiled.asm["llir"]
    assert "@llvm.musa.exp2.f.bst4(" in llir
    assert "@llvm.musa.add.f.bst4.src01(" in llir
    _assert_decl_pure(llir, "@llvm.musa.add.f.bst4.src01(")
    _assert_decl_pure(llir, "@llvm.musa.exp2.f.bst4(")


def test_mthreads_hint_exp2_vector_width():
    compiled = compile_musa(
        _hint_exp2_vec4_kernel,
        {"x": "*fp32", "out": "*fp32", "BLOCK": "constexpr"},
        {"BLOCK": 1024},
        options={"num_warps": 4},
    )
    llir = compiled.asm["llir"]
    assert "@llvm.musa.exp2.f.bst4(" in llir
    assert "icmp ugt" in llir


def test_reduce_bst_max_declaration_is_pure():
    compiled = compile_musa(
        _reduce_bst_max_kernel,
        {"x": "*fp32", "out": "*fp32", "BLOCK": "constexpr"},
        {"BLOCK": 1024},
        options={"num_warps": 1, "reduce_bst": True},
    )
    llir = compiled.asm["llir"]
    assert "@llvm.musa.max.f.bst4.src02(" in llir
    _assert_decl_pure(llir, "@llvm.musa.max.f.bst4.src02(")


def test_mthreads_hint_ignores_foreign_token():
    compiled = compile_musa(
        _hint_foreign_kernel,
        {"x": "*fp32", "out": "*fp32", "BLOCK": "constexpr"},
        {"BLOCK": 128},
        options={"num_warps": 4},
    )
    assert "llvm.musa.exp2.f.bst" not in compiled.asm["llir"]


def test_mthreads_hint_rejects_disable_mtgpu_licm():
    with pytest.raises(ValueError, match="disable_mtgpu_licm"):
        compile_musa(
            _hint_gated_licm_kernel,
            {"x": "*fp32", "out": "*fp32", "BLOCK": "constexpr"},
            {"BLOCK": 128},
            options={"num_warps": 4},
        )
