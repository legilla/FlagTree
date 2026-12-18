#ifdef __TLE__

#include "Dialect/MUSATLE/IR/Dialect.h"
#include "TritonMUSAGPUTransforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/SmallVector.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONMUSAGPUTLELOWERR2SCOPY
#include "TritonMUSAGPUTransforms/Passes.h.inc"

namespace {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace musa_tle = mlir::triton::musa_tle;

/// Attribute tagging the `tt.store` that a `musa_tle.r2s_copy` expanded into.
///
/// The tag lets a later TritonGPU pass pick the vectorized, lane-permuting
/// store sequence for these copies specifically, without affecting ordinary
/// `tl.store(tle.gpu.local_ptr(...), v)` calls that share the same IR shape
/// (docs/musa_compiler_backlog.md 3.5b25).
static constexpr const char *kR2SCopyTag = "musa_tle.r2s_copy";

/// Expand `musa_tle.r2s_copy src, dst` into a full-view
/// `musa_tle.local_pointers` plus a tagged `tt.store`.
///
/// This runs on TTIR, i.e. before convert-triton-to-tritongpu.  The op cannot
/// survive that conversion: it carries a distributed register tensor operand
/// but produces no result, so the encoding-propagation walk has nowhere to take
/// the operand's encoding from, and the conversion target marks it illegal
/// ("failed to legalize operation 'musa_tle.r2s_copy' that was explicitly
/// marked illegal").  Expanding early keeps the rest of the pipeline untouched
/// and leaves the tag as the hook for the real, wider lowering.
class LowerR2SCopyPass
    : public impl::TritonMUSAGPUTLELowerR2SCopyBase<LowerR2SCopyPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();

    SmallVector<musa_tle::R2SCopyOp> copies;
    module.walk([&](musa_tle::R2SCopyOp op) { copies.push_back(op); });

    for (musa_tle::R2SCopyOp op : copies) {
      Value memDesc = op.getDst();
      auto memDescTy = dyn_cast<ttg::MemDescType>(memDesc.getType());
      Value src = op.getSrc();
      auto srcTy = dyn_cast<RankedTensorType>(src.getType());
      if (!memDescTy || !srcTy) {
        op.emitError(
            "expects a ranked tensor source and a memdesc destination");
        signalPassFailure();
        return;
      }

      OpBuilder builder(op);
      Location loc = op.getLoc();

      // Full view: no indices, so a later pass recognises this as a full-tile
      // store and folds it into a single ttg.local_store.
      //
      // The memory space of a TTIR memdesc is a TritonGPU attribute (#smem),
      // not an IntegerAttr, so it cannot be read back with cast<IntegerAttr>.
      // Local pointers are always in shared memory (address space 3), which is
      // also what the tle.gpu.local_ptr frontend produces.
      constexpr int kSharedMemoryAddressSpace = 3;
      auto ptrTy = RankedTensorType::get(
          memDescTy.getShape(),
          tt::PointerType::get(memDescTy.getElementType(),
                               kSharedMemoryAddressSpace));
      Value ptrs = musa_tle::LocalPointersOp::create(builder, loc, ptrTy,
                                                     memDesc, ValueRange{})
                       .getResult();

      auto store = tt::StoreOp::create(
          builder, loc, ptrs, src, /*mask=*/Value(), tt::CacheModifier::NONE,
          tt::EvictionPolicy::NORMAL);
      store->setAttr(kR2SCopyTag, UnitAttr::get(ctx));
      if (op.getPermuteN())
        store->setAttr("musa_tle.r2s_permute_n", UnitAttr::get(ctx));
      op.erase();
    }
  }
};

} // namespace
} // namespace mlir

#endif // __TLE__
