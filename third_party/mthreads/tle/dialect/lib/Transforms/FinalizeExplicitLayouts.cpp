#ifdef __TLE__

#include "TritonMUSACommon/MemDescUtils.h"
#include "TritonMUSAGPUTransforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONMUSAGPUTLEFINALIZEEXPLICITLAYOUTS
#include "TritonMUSAGPUTransforms/Passes.h.inc"

namespace {

static LogicalResult verifyExplicitResultEncoding(Operation *op,
                                                  NamedAttribute namedAttr,
                                                  StringRef prefix) {
  StringRef name = namedAttr.getName().getValue();
  StringRef suffix = name.drop_front(prefix.size());
  unsigned resultNumber = 0;
  if (suffix.empty() || suffix.getAsInteger(10, resultNumber))
    return op->emitOpError("has malformed explicit MUSA TLE result encoding '")
           << name << "'";
  if (resultNumber >= op->getNumResults())
    return op->emitOpError("has explicit MUSA TLE encoding for missing result ")
           << resultNumber;

  auto resultType =
      dyn_cast<RankedTensorType>(op->getResult(resultNumber).getType());
  if (!resultType || !resultType.getEncoding())
    return op->emitOpError("has explicit MUSA TLE encoding on result ")
           << resultNumber << " without a distributed ranked tensor type";
  if (resultType.getEncoding() != namedAttr.getValue())
    return op->emitOpError("has explicit MUSA TLE result encoding that does "
                           "not match the final tensor type encoding:\n  ")
           << namedAttr.getValue() << "\nand\n  " << resultType.getEncoding();
  return success();
}

static LogicalResult verifyExplicitMemoryEncoding(Operation *op,
                                                  Attribute encoding) {
  Value pointer = getMemAccessPtr(op);
  if (!pointer)
    return op->emitOpError(
        "has explicit MUSA TLE memory encoding on a non-memory operation");

  auto pointerType = dyn_cast<RankedTensorType>(pointer.getType());
  if (!pointerType || !pointerType.getEncoding())
    return op->emitOpError(
        "has explicit MUSA TLE memory encoding without an encoded tensor "
        "pointer");
  if (pointerType.getEncoding() != encoding)
    return op->emitOpError("has explicit MUSA TLE memory encoding that does "
                           "not match the final pointer encoding:\n  ")
           << encoding << "\nand\n  " << pointerType.getEncoding();

  Attribute inferredEncoding;
  if (failed(inferTleExplicitMemoryEncoding(op, inferredEncoding)))
    return failure();
  if (inferredEncoding != encoding)
    return op->emitOpError(
        "has an inconsistent inferred explicit MUSA TLE memory encoding");
  return success();
}

static LogicalResult verifySharedMemDescViewLayouts(ModuleOp module) {
  LogicalResult result = success();
  module.walk([&](triton::gpu::LocalAllocOp alloc) {
    if (failed(result))
      return;
    auto rootTy =
        dyn_cast<triton::gpu::MemDescType>(alloc.getResult().getType());
    if (!rootTy || !rootTy.getEncoding())
      return;

    SmallVector<Value> worklist{alloc.getResult()};
    if (auto func = alloc->getParentOfType<triton::FuncOp>()) {
      func.walk([&](triton::gpu::WarpSpecializePartitionsOp partitions) {
        for (auto [index, capture] :
             llvm::enumerate(partitions.getExplicitCaptures())) {
          if (capture != alloc.getResult())
            continue;
          for (Region &partition : partitions.getPartitionRegions())
            worklist.push_back(partition.getArgument(index));
        }
      });
    }

    SmallVector<Value> aliasCheckWorklist(worklist.begin(), worklist.end());
    bool isOptIn = alloc->hasAttr("musa_tle.reuse_exclusive");
    if (!isOptIn) {
      llvm::SmallPtrSet<void *, 16> aliasVisited;
      while (!aliasCheckWorklist.empty() && !isOptIn) {
        Value current = aliasCheckWorklist.pop_back_val();
        if (!aliasVisited.insert(current.getAsOpaquePointer()).second)
          continue;
        for (Operation *user : current.getUsers()) {
          if (user->getName().getStringRef() == "tle.memdesc_alias") {
            isOptIn = true;
            break;
          }
          if (triton::musa::isCanonicalLandingMemDescViewOp(user))
            aliasCheckWorklist.push_back(user->getResult(0));
        }
      }
    }
    if (!isOptIn)
      return;

    SmallVector<triton::gpu::MemDescType> views;
    llvm::SmallPtrSet<void *, 16> visited;
    while (!worklist.empty()) {
      Value current = worklist.pop_back_val();
      if (!visited.insert(current.getAsOpaquePointer()).second)
        continue;
      for (Operation *user : current.getUsers()) {
        if (!triton::musa::isCanonicalLandingMemDescViewOp(user) ||
            isa<triton::gpu::MemDescTransOp>(user))
          continue;
        auto viewTy =
            dyn_cast<triton::gpu::MemDescType>(user->getResult(0).getType());
        if (!viewTy || !viewTy.getEncoding())
          continue;
        views.push_back(viewTy);
        worklist.push_back(user->getResult(0));
      }
    }

    for (size_t i = 0; i < views.size(); ++i) {
      for (size_t j = i + 1; j < views.size(); ++j) {
        triton::gpu::MemDescType lhs = views[i];
        triton::gpu::MemDescType rhs = views[j];
        if (lhs.getRank() != rhs.getRank() ||
            lhs.getShape() != rhs.getShape() ||
            lhs.getElementType() != rhs.getElementType() ||
            lhs.getAllocShape() != rhs.getAllocShape())
          continue;
        if (triton::musa::areMemDescTypesLayoutEquivalent(lhs, rhs))
          continue;
        result = alloc.emitOpError("shared allocation has views with "
                                   "inconsistent physical layouts: ")
                 << lhs << " vs " << rhs;
        return;
      }
    }
  });
  return result;
}

class FinalizeExplicitLayoutsPass
    : public impl::TritonMUSAGPUTLEFinalizeExplicitLayoutsBase<
          FinalizeExplicitLayoutsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    StringRef resultPrefix = getTleExplicitEncodingAttrPrefix();
    StringRef memoryName = getTleExplicitMemoryEncodingAttrName();

    WalkResult verification = module.walk([&](Operation *op) -> WalkResult {
      for (NamedAttribute attr : op->getAttrs()) {
        StringRef name = attr.getName().getValue();
        if (name.starts_with(resultPrefix) &&
            failed(verifyExplicitResultEncoding(op, attr, resultPrefix)))
          return WalkResult::interrupt();
      }
      if (Attribute memoryEncoding = op->getAttr(memoryName)) {
        if (failed(verifyExplicitMemoryEncoding(op, memoryEncoding)))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (verification.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    if (failed(verifySharedMemDescViewLayouts(module))) {
      signalPassFailure();
      return;
    }

    SmallVector<triton::gpu::ConvertLayoutOp> identityConversions;
    module.walk([&](Operation *op) {
      SmallVector<StringAttr> attrsToRemove;
      for (NamedAttribute attr : op->getAttrs()) {
        StringRef name = attr.getName().getValue();
        if (name.starts_with(resultPrefix) || name == memoryName)
          attrsToRemove.push_back(attr.getName());
      }
      for (StringAttr name : attrsToRemove)
        op->removeAttr(name);

      if (auto convert = dyn_cast<triton::gpu::ConvertLayoutOp>(op)) {
        if (convert.getSrc().getType() == convert.getType())
          identityConversions.push_back(convert);
      }
    });

    for (triton::gpu::ConvertLayoutOp convert : identityConversions) {
      convert.getResult().replaceAllUsesWith(convert.getSrc());
      convert.erase();
    }
  }
};

} // namespace
} // namespace mlir

#endif // __TLE__
