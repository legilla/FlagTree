"""Compile-time coverage for the shared-empty-ring pipe contract.

Two pipes may share one externally allocated EMPTY barrier ring, which is how a
kernel lets its K and V pipelines ping-pong over the same stages (the reference
MLA kernel's pipeline_qk_latent / pipeline_pv pair over union{smem_kc, smem_vc}).
Only the empty ring is shareable: the full ring encodes each pipeline's own TMA
completion.

These tests are compile-only on purpose, verifying the lowering contract:

  * an attached ring replaces the internally allocated empty ring (so sharing
    actually saves the ring instead of adding one),
  * the binding op is consumed and does not survive lowering,
  * the Python API rejects a ring that cannot carry the pipe's capacity, and a
    pipe without a name (the binding is keyed by name).
"""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._C.libtriton import ir
from triton.backends.compiler import Language
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError

from test_tle_utils import mthreads_backend, require_mthreads_libtriton

require_mthreads_libtriton()

_BLOCK = tl.constexpr(64)


@triton.jit
def _unshared_rings_kernel(out, STAGES: tl.constexpr, ITERATIONS: tl.constexpr):
    kbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    vbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    kpipe = tle.pipe(capacity=STAGES, scope="cta", name="k", data=kbuf)
    vpipe = tle.pipe(capacity=STAGES, scope="cta", name="v", data=vbuf)
    kw = kpipe.writer()
    vw = vpipe.writer()
    kr = kpipe.reader()
    vr = vpipe.reader()
    offsets = tl.arange(0, _BLOCK)
    for iteration in tl.static_range(0, ITERATIONS):
        slot = kw.acquire(iteration)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        kw.commit(iteration)
        slot = vw.acquire(iteration)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        vw.commit(iteration)

        wait = kr.wait(iteration)
        left = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        kr.release(iteration)
        wait = vr.wait(iteration)
        right = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        vr.release(iteration)
        tl.store(out + iteration * _BLOCK + offsets, left + right)


@triton.jit
def _shared_empty_ring_kernel(out, STAGES: tl.constexpr, ITERATIONS: tl.constexpr):
    kbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    vbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    # One externally allocated empty ring, attached to both pipes.
    empty_ring = tle.gpu.alloc_barriers(STAGES, 2, tle.gpu.READY)
    kpipe = tle.pipe(capacity=STAGES, scope="cta", name="k", data=kbuf, barriers=empty_ring)
    vpipe = tle.pipe(capacity=STAGES, scope="cta", name="v", data=vbuf, barriers=empty_ring)
    kw = kpipe.writer()
    vw = vpipe.writer()
    kr = kpipe.reader()
    vr = vpipe.reader()
    offsets = tl.arange(0, _BLOCK)
    for iteration in tl.static_range(0, ITERATIONS):
        slot = kw.acquire(iteration)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        kw.commit(iteration)
        slot = vw.acquire(iteration)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        vw.commit(iteration)

        wait = kr.wait(iteration)
        left = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        kr.release(iteration)
        wait = vr.wait(iteration)
        right = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        vr.release(iteration)
        tl.store(out + iteration * _BLOCK + offsets, left + right)


def _compile_to_ttgir(fn, stages=2, iterations=3):
    target, backend = mthreads_backend()
    options = backend.parse_options({"num_warps": 4, "num_stages": 1})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(
        fn=fn,
        signature={"out": "*i32", "STAGES": "constexpr", "ITERATIONS": "constexpr"},
        constexprs={"STAGES": stages, "ITERATIONS": iterations},
    )
    module = source.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )
    compiler_stages = {}
    backend.add_stages(compiler_stages, options, Language.TRITON)
    metadata = {}
    module = compiler_stages["ttir"](module, metadata)
    # The stage callable returns an MLIR module, not a CompiledKernel: keep the
    # textual TTGIR so the assertions can inspect the lowered structure.
    return str(compiler_stages["ttgir"](module, metadata))


def _count_barrier_inits(ttgir):
    """Barrier slots initialised in the lowered TTGIR.

    Barriers reach the final TTGIR as ``ttmg.init_arrival`` per slot (the
    ``musa_tle.barrier.alloc`` op is already gone), so the ring structure is
    only visible through these initialisations: a pipe that allocates both a
    full and an empty ring emits 2 * capacity of them, one that receives an
    external empty ring emits only capacity.
    """
    return ttgir.count("ttmg.init_arrival")


def test_shared_empty_ring_replaces_internal_rings():
    unshared = _compile_to_ttgir(_unshared_rings_kernel)
    shared = _compile_to_ttgir(_shared_empty_ring_kernel)
    for ttgir in (unshared, shared):
        # Every pipe lifecycle op must be lowered away.
        assert "musa_tle.pipe." not in ttgir
        # The binding op is consumed by the analysis and must not survive.
        # Match the op mnemonic, not the bare words: this test file's own path
        # appears in every location attribute.
        mnemonic = "musa_tle.pipe.shared_empty_barriers"
        if mnemonic in ttgir:
            at = ttgir.index(mnemonic)
            raise AssertionError("binding op survived lowering: ..." + ttgir[max(0, at - 120):at + 120] + "...")
    # Each pipe allocates a full ring plus (without sharing) an empty ring, and
    # every ring initialises `capacity` slots.  Sharing replaces both internal
    # empty rings with the single attached one, so exactly one ring per pipe
    # disappears from the initialisation count.
    unshared_inits = _count_barrier_inits(unshared)
    shared_inits = _count_barrier_inits(shared)
    assert unshared_inits == 8, f"unshared barrier inits: {unshared_inits}"
    assert shared_inits == 6, f"shared barrier inits: {shared_inits}"


def test_shared_empty_ring_requires_capacity():

    @triton.jit
    def _too_small_ring(out, STAGES: tl.constexpr, ITERATIONS: tl.constexpr):
        kbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem,
                             nv_mma_shared_layout=False)
        small = tle.gpu.alloc_barriers(STAGES - 1, 2, tle.gpu.READY)
        kpipe = tle.pipe(capacity=STAGES, scope="cta", name="k", data=kbuf, barriers=small)
        kw = kpipe.writer()
        kr = kpipe.reader()
        offsets = tl.arange(0, _BLOCK)
        slot = kw.acquire(0)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        kw.commit(0)
        wait = kr.wait(0)
        loaded = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        kr.release(0)
        tl.store(out + offsets, loaded)

    with pytest.raises(CompilationError) as excinfo:
        _compile_to_ttgir(_too_small_ring, stages=4, iterations=1)
    details = " | ".join(
        str(part) for part in (
            excinfo.value,
            excinfo.value.__cause__,
            getattr(excinfo.value, "message", None),
            excinfo.value.args,
        ))
    assert "capacity" in details, details


def test_shared_empty_ring_requires_pipe_name():

    @triton.jit
    def _unnamed_pipe(out, STAGES: tl.constexpr, ITERATIONS: tl.constexpr):
        kbuf = tle.gpu.alloc((STAGES, _BLOCK), dtype=tl.int32, layout=None, scope=tle.gpu.smem,
                             nv_mma_shared_layout=False)
        ring = tle.gpu.alloc_barriers(STAGES, 2, tle.gpu.READY)
        kpipe = tle.pipe(capacity=STAGES, scope="cta", data=kbuf, barriers=ring)
        kw = kpipe.writer()
        kr = kpipe.reader()
        offsets = tl.arange(0, _BLOCK)
        slot = kw.acquire(0)
        tl.store(tle.gpu.local_ptr(slot.data, (offsets, )), offsets.to(tl.int32))
        kw.commit(0)
        wait = kr.wait(0)
        loaded = tl.load(tle.gpu.local_ptr(wait.slot.data, (offsets, )))
        kr.release(0)
        tl.store(out + offsets, loaded)

    with pytest.raises(CompilationError) as excinfo:
        _compile_to_ttgir(_unnamed_pipe, stages=2, iterations=1)
    details = " | ".join(
        str(part) for part in (
            excinfo.value,
            excinfo.value.__cause__,
            getattr(excinfo.value, "message", None),
            excinfo.value.args,
        ))
    assert "pipe name" in details, details
