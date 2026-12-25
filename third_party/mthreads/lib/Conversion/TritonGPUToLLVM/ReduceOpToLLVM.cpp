#include "ReduceScanCommon.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <string>

using namespace mlir;
using namespace mlir::triton;

using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::DistributedEncodingTrait;
using ::mlir::triton::gpu::getOrder;
using ::mlir::triton::gpu::getThreadOrder;
using ::mlir::triton::gpu::getTotalElemsPerThread;

namespace {
enum class BstCombine { None, Add, Max };

inline int getMusaComputeCapability(ModuleOp module) {
  auto targetAttr =
      module->getAttrOfType<StringAttr>(triton::gpu::AttrTargetName);
  if (!targetAttr)
    return -1;
  StringRef ref = targetAttr.strref();
  if (!ref.starts_with("musa:"))
    return -1;
  StringRef arch = ref.drop_front(5);
  if (arch.starts_with("ph1"))
    return 31;
  int computeCapability = -1;
  if (arch.getAsInteger(10, computeCapability))
    return -1;
  return computeCapability;
}

inline bool reduceBstEnabled(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  if (!module || getMusaComputeCapability(module) < 31)
    return false;
  auto attr = module->getAttrOfType<IntegerAttr>("musa.reduce_bst");
  return attr && attr.getInt() != 0;
}

inline BstCombine classifyBstCombine(triton::ReduceOp op) {
  if (op.getNumOperands() != 1)
    return BstCombine::None;
  Block &block = op.getCombineOp().front();
  if (block.getNumArguments() != 2 || block.getOperations().size() != 2)
    return BstCombine::None;
  Operation &bin = block.front();
  if (bin.getNumOperands() != 2 || bin.getNumResults() != 1)
    return BstCombine::None;
  if (bin.getOperand(0) != block.getArgument(0) ||
      bin.getOperand(1) != block.getArgument(1))
    return BstCombine::None;
  if (!bin.getResult(0).getType().isF32())
    return BstCombine::None;
  if (isa<arith::AddFOp>(bin))
    return BstCombine::Add;
  if (isa<arith::MaxNumFOp>(bin))
    return BstCombine::Max;
  return BstCombine::None;
}

inline Value packF32(TritonLLVMOpBuilder &b, Type f32Ty, unsigned width,
                     ValueRange vals) {
  Type vecTy = VectorType::get(width, f32Ty);
  Value vec = b.undef(vecTy);
  for (unsigned i = 0; i < width; ++i)
    vec = b.insert_element(vecTy, vec, vals[i], b.i32_val(i));
  return vec;
}

inline SmallVector<Value> unpackF32(TritonLLVMOpBuilder &b, Type f32Ty,
                                    unsigned width, Value vec) {
  SmallVector<Value> out;
  out.reserve(width);
  for (unsigned i = 0; i < width; ++i)
    out.push_back(b.extract_element(f32Ty, vec, b.i32_val(i)));
  return out;
}

inline Value bstCall(Location loc, ConversionPatternRewriter &rewriter,
                     Operation *anchor, BstCombine kind, unsigned width,
                     Value lhs, Value rhs) {
  Type vecTy = VectorType::get(width, rewriter.getF32Type());
  std::string name =
      (kind == BstCombine::Add)
          ? "llvm.musa.add.f.bst" + std::to_string(width) + ".src01"
          : "llvm.musa.max.f.bst" + std::to_string(width) + ".src02";
  Type fnTy = LLVM::LLVMFunctionType::get(vecTy, {vecTy, vecTy});
  LLVM::LLVMFuncOp fn = ::mlir::triton::gpu::appendOrGetExternFuncOp(
      rewriter, anchor, name, fnTy);
  // Register-only hardware reduction instructions have no memory effects.
  // Make the contract explicit so the target-independent LLVM middle end does
  // not treat them as opaque memory barriers.
  fn.setMemoryEffectsAttr(LLVM::MemoryEffectsAttr::get(
      rewriter.getContext(),
      SmallVector<LLVM::ModRefInfo>(6, LLVM::ModRefInfo::NoModRef)));
  fn.setNoUnwind(true);
  return LLVM::createLLVMCallOp(rewriter, loc, fn, ValueRange{lhs, rhs})
      .getResult();
}
} // namespace

namespace {
struct ReduceOpConversion
    : public ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp> {
public:
  ReduceOpConversion(LLVMTypeConverter &typeConverter,
                     const TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp>(typeConverter,
                                                                  benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ReduceOpHelper helper(op);
    assert(helper.isReduceWithinCTA() &&
           "Unexpected srcLayout in ReduceOpConversion");
    Location loc = op->getLoc();

    std::map<SmallVector<unsigned>, SmallVector<Value>> accs;
    std::map<SmallVector<unsigned>, SmallVector<Value>> indices;
#ifdef __TLE__
    auto module = op->getParentOfType<ModuleOp>();
    auto maxWidth =
        module
            ? module->getAttrOfType<IntegerAttr>("musa.local_max_vector_width")
            : IntegerAttr();
    if (maxWidth && maxWidth.getInt() == 4 &&
        op->hasAttr("musa.reduce_full_axis_constant") &&
        helper.isWarpSynchronous() && op.getNumOperands() == 1) {
      // All logical values along this axis are equal by the preserved
      // constancy contract. Any locally owned representative gives the same
      // idempotent maxnum result; no lane exchange is required.
      auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
      auto type = op.getInputTypes()[0];
      auto offsets = emitOffsetForLayout(helper.getSrcLayout(), type);
      for (unsigned i = 0; i < offsets.size(); ++i) {
        auto key = offsets[i];
        key[op.getAxis()] = 0;
        if (!accs.count(key))
          accs[key] = srcValues[i];
      }
      packResults(helper, accs, rewriter);
      return success();
    }
#endif
    auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
    // First reduce all the values along axis within each thread.
    reduceWithinThreads(helper, srcValues, accs, indices, rewriter);

    // Then reduce across threads within a warp.
    reduceWithinWarps(helper, accs, rewriter);

    if (helper.isWarpSynchronous()) {
      // If all the values to be reduced are within the same warp there is
      // nothing left to do.
      packResults(helper, accs, rewriter);
      return success();
    }

    // Compute a shared memory base per operand.
    auto smemShape = helper.getScratchRepShape();

    SmallVector<Value> smemBases =
        getSmemBases(op, product<unsigned>(smemShape), rewriter, targetInfo);

    storeWarpReduceToSharedMemory(helper, accs, indices, smemBases, rewriter);

    sync(rewriter, loc, op);

    // The second round of shuffle reduction
    //   now the problem size: sizeInterWarps, s1, s2, .. , sn
    //   where sizeInterWarps is 2^m
    //
    // Each thread needs to process:
    //   elemsPerThread = sizeInterWarps * s1 * s2 .. Sn / numThreads
    accumulatePartialReductions(helper, smemBases, rewriter);

    // We could avoid this barrier in some of the layouts, however this is not
    // the general case.
    // TODO: optimize the barrier in case the layouts are accepted.
    sync(rewriter, loc, op);

    // set output values
    loadReductionAndPackResult(helper, smemShape, smemBases, rewriter);

    return success();
  }

private:
  const TargetInfoBase &targetInfo;

  void accumulate(Location loc, ConversionPatternRewriter &rewriter,
                  Region &combineOp, SmallVector<Value> &acc, ValueRange cur,
                  Value pred = {}) const {
    auto results = applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
    if (acc.size() < results.size()) {
      acc.resize(results.size());
    }
    for (unsigned i = 0; i < acc.size(); ++i) {
      acc[i] = results[i];
    }
  }

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
               ConversionPatternRewriter &rewriter) const {
    auto types = op.getInputTypes();
    auto operands = adaptor.getOperands();
    unsigned srcElems = getTotalElemsPerThread(types[0]);
    SmallVector<SmallVector<Value>> srcValues(srcElems);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto values = unpackLLElements(loc, operands[i], rewriter);

      assert(values.size() == srcValues.size());
      for (unsigned j = 0; j < srcValues.size(); ++j) {
        srcValues[j].push_back(values[j]);
      }
    }
    return srcValues;
  }

  void sync(ConversionPatternRewriter &rewriter, Location loc,
            triton::ReduceOp op) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    b.barrier(triton::gpu::AddrSpace::Local);
  }

  // Reduce along op axis for elements that are in the same thread. The
  // accumulated value is stored in accs.
  void reduceWithinThreads(
      ReduceOpHelper &helper, SmallVector<SmallVector<Value>> &srcValues,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    RankedTensorType operandType = op.getInputTypes()[0];
    // Assumes offsets don't actually depend on type
    SmallVector<SmallVector<unsigned>> offsets =
        emitOffsetForLayout(helper.getSrcLayout(), operandType);

    // Thread X might hold the same input value in two registers.  Get the
    // indices in `offsets` that hold unique values, and only accumulate over
    // those.
    llvm::MapVector<ArrayRef<unsigned>, int> uniqueOffsets;
    for (int i = 0; i < offsets.size(); ++i) {
      uniqueOffsets.insert({offsets[i], i});
    }

    auto *combineOp = &op.getCombineOp();
    auto srcIndices = emitIndices(op.getLoc(), rewriter, targetInfo,
                                  helper.getSrcLayout(), operandType, true);
    BstCombine bstKind =
        reduceBstEnabled(op) ? classifyBstCombine(op) : BstCombine::None;
    if (bstKind != BstCombine::None) {
      TritonLLVMOpBuilder b(op.getLoc(), rewriter);
      Type f32Ty = rewriter.getF32Type();
      llvm::MapVector<SmallVector<unsigned>, SmallVector<Value>> grouped;
      for (const auto &[_, i] : uniqueOffsets) {
        SmallVector<unsigned> key = offsets[i];
        key[op.getAxis()] = 0;
        if (grouped.find(key) == grouped.end()) {
          grouped[key] = SmallVector<Value>();
          indices[key] = srcIndices[i];
        }
        grouped[key].push_back(srcValues[i][0]);
      }
      for (auto &[key, vals] : grouped) {
        SmallVector<Value> cur(vals.begin(), vals.end());
        while (cur.size() >= 8) {
          Value lo = packF32(b, f32Ty, 4, ArrayRef<Value>(cur.data(), 4));
          Value hi = packF32(b, f32Ty, 4, ArrayRef<Value>(cur.data() + 4, 4));
          Value packed = bstCall(op.getLoc(), rewriter, op.getOperation(),
                                 bstKind, 4, lo, hi);
          SmallVector<Value> next = unpackF32(b, f32Ty, 4, packed);
          next.append(cur.begin() + 8, cur.end());
          cur = std::move(next);
        }
        if (cur.size() == 4) {
          Value lo = packF32(b, f32Ty, 2, ArrayRef<Value>(cur.data(), 2));
          Value hi = packF32(b, f32Ty, 2, ArrayRef<Value>(cur.data() + 2, 2));
          Value packed = bstCall(op.getLoc(), rewriter, op.getOperation(),
                                 bstKind, 2, lo, hi);
          cur = unpackF32(b, f32Ty, 2, packed);
        }
        SmallVector<Value> acc;
        for (Value v : cur) {
          SmallVector<Value> one{v};
          accumulate(op.getLoc(), rewriter, *combineOp, acc, one);
        }
        accs[key] = acc;
      }
      return;
    }
#ifdef __TLE__
    // Vectorize independent row sums only; preserve each row's exact scalar
    // reduction order and retain the existing cross-lane reduction below.
    auto &combineBlock = combineOp->front();
    auto add = dyn_cast<arith::AddFOp>(combineBlock.front());
    auto sumModule = op->getParentOfType<ModuleOp>();
    auto sumWidth =
        sumModule
            ? sumModule->getAttrOfType<IntegerAttr>("musa.fp32_vector_width")
            : IntegerAttr();
    bool vectorSumLayout =
        sumWidth && sumWidth.getInt() == 4 &&
        (isa<triton::gpu::MUSASqmmaEncodingAttr>(helper.getSrcLayout()) ||
         isa<triton::gpu::LinearEncodingAttr>(helper.getSrcLayout()));
    if (op.getNumOperands() == 1 && operandType.getElementType().isF32() &&
        vectorSumLayout && add &&
        std::distance(combineBlock.begin(), combineBlock.end()) == 2 &&
        add.getLhs() == combineBlock.getArgument(0) &&
        add.getRhs() == combineBlock.getArgument(1) &&
        add.getFastmath() == arith::FastMathFlags::none &&
        combineBlock.getTerminator()->getOperand(0) == add.getResult()) {
      std::map<SmallVector<unsigned>, SmallVector<unsigned>> groups;
      for (const auto &entry : uniqueOffsets) {
        unsigned i = entry.second;
        auto key = offsets[i];
        key[op.getAxis()] = 0;
        groups[key].push_back(i);
      }
      unsigned rows = groups.size();
      bool rectangular = rows >= 2 && rows <= 8 && (rows & (rows - 1)) == 0;
      unsigned count = groups.begin()->second.size();
      for (const auto &entry : groups)
        rectangular &= entry.second.size() == count;
      if (rectangular && count > 1) {
        SmallVector<SmallVector<unsigned>> keys, positions;
        for (const auto &entry : groups) {
          keys.push_back(entry.first);
          positions.push_back(entry.second);
          indices[entry.first] = srcIndices[entry.second.front()];
        }
        unsigned width = std::min(rows, 4u);
        auto loc = op.getLoc();
        auto b = TritonLLVMOpBuilder(loc, rewriter);
        for (unsigned first = 0; first < rows; first += width) {
          auto valuesAt = [&](unsigned step) {
            SmallVector<Value> values;
            for (unsigned j = 0; j < width; ++j)
              values.push_back(srcValues[positions[first + j][step]][0]);
            return packLLVector(loc, values, rewriter);
          };
          Value sum = valuesAt(0);
          for (unsigned step = 1; step < count; ++step)
            sum = b.fadd(sum, valuesAt(step));
          auto results = unpackLLVector(loc, sum, rewriter);
          for (unsigned j = 0; j < width; ++j)
            accs[keys[first + j]] = {results[j]};
        }
        return;
      }
    }
    // Opt-in, register-local maxnum tree. Unlike sums this has no FP32
    // rounding chain to preserve. Keep the cross-lane reduction unchanged.
    auto module = op->getParentOfType<ModuleOp>();
    auto maxWidth =
        module
            ? module->getAttrOfType<IntegerAttr>("musa.local_max_vector_width")
            : IntegerAttr();
    auto maxOp = dyn_cast<arith::MaxNumFOp>(combineBlock.front());
    if (maxWidth && maxWidth.getInt() == 4 && op.getNumOperands() == 1 &&
        operandType.getElementType().isF32() && maxOp &&
        std::distance(combineBlock.begin(), combineBlock.end()) == 2 &&
        maxOp.getLhs() == combineBlock.getArgument(0) &&
        maxOp.getRhs() == combineBlock.getArgument(1) &&
        maxOp.getFastmath() == arith::FastMathFlags::none &&
        combineBlock.getTerminator()->getOperand(0) == maxOp.getResult()) {
      std::map<SmallVector<unsigned>, SmallVector<unsigned>> groups;
      for (const auto &entry : uniqueOffsets) {
        auto key = offsets[entry.second];
        key[op.getAxis()] = 0;
        groups[key].push_back(entry.second);
      }
      bool supported = !groups.empty();
      for (const auto &entry : groups)
        supported &= entry.second.size() >= 4 && entry.second.size() % 4 == 0;
      if (supported) {
        auto loc = op.getLoc();
        auto b = TritonLLVMOpBuilder(loc, rewriter);
        auto vectorTy = vec_ty(f32_ty, 4);
        for (const auto &entry : groups) {
          const auto &positions = entry.second;
          auto valuesAt = [&](unsigned first) {
            SmallVector<Value> values;
            for (unsigned j = 0; j < 4; ++j)
              values.push_back(srcValues[positions[first + j]][0]);
            return packLLVector(loc, values, rewriter);
          };
          SmallVector<Value> level;
          for (unsigned first = 0; first < positions.size(); first += 4)
            level.push_back(valuesAt(first));
          // Independent pairs expose parallel work and shorten the critical
          // path from O(n) to O(log n). This path is opt-in for maxnum only;
          // neither sum ordering nor the cross-lane tree is changed.
          while (level.size() > 1) {
            SmallVector<Value> next;
            for (unsigned i = 0; i < level.size(); i += 2)
              next.push_back(i + 1 < level.size()
                                 ? b.fmax(vectorTy, level[i], level[i + 1])
                                 : level[i]);
            level = std::move(next);
          }
          auto lanes = unpackLLVector(loc, level.front(), rewriter);
          Value lo = b.fmax(f32_ty, lanes[0], lanes[1]);
          Value hi = b.fmax(f32_ty, lanes[2], lanes[3]);
          Value result = b.fmax(f32_ty, lo, hi);
          accs[entry.first] = {result};
          indices[entry.first] = srcIndices[positions.front()];
        }
        return;
      }
    }
#endif
    // reduce within threads
    for (const auto &[_, i] : uniqueOffsets) {
      SmallVector<unsigned> key = offsets[i];
      key[op.getAxis()] = 0;
      bool isFirst = accs.find(key) == accs.end();
      accumulate(op.getLoc(), rewriter, *combineOp, accs[key], srcValues[i]);
      if (isFirst)
        indices[key] = srcIndices[i];
    }
  }

  // Apply warp reduction across the given number of contiguous lanes using op
  // region and the accumulator values as source.
  void warpReduce(ConversionPatternRewriter &rewriter, Location loc,
                  SmallVector<Value> &acc, triton::ReduceOp op,
                  unsigned numLaneToReduce, unsigned interleave,
                  Value pred = {}) const {
    auto success = targetInfo.warpReduce(rewriter, loc, acc, op,
                                         numLaneToReduce, interleave);
    if (success)
      return;

    for (unsigned N = numLaneToReduce / 2; N > 0; N >>= 1) {
      SmallVector<Value> shfl(acc.size());
      for (unsigned i = 0; i < acc.size(); ++i) {
        shfl[i] = targetInfo.shuffleXor(rewriter, loc, acc[i], N * interleave);
      }
      accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl, pred);
    }
  }

  // Reduce across threads within each warp.
  void
  reduceWithinWarps(ReduceOpHelper &helper,
                    std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                    ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    unsigned sizeIntraWarps = helper.getIntraWarpSizeWithUniqueData();
    unsigned threadOffsetOnReductionAxis =
        helper.getThreadOffsetOnReductionAxis();
    auto laneMasks = helper.getReductionLaneMasks();
    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = accs[key];
      if (!laneMasks.empty()) {
        // Reduction-axis bits may be interleaved with non-axis bits.  A
        // sequence of XOR shuffles over the actual masks is equivalent to a
        // tree reduction over that logical axis.
        for (auto maskIt = laneMasks.rbegin(); maskIt != laneMasks.rend();
             ++maskIt) {
          SmallVector<Value> shfl(acc.size());
          for (unsigned i = 0; i < acc.size(); ++i)
            shfl[i] =
                targetInfo.shuffleXor(rewriter, op.getLoc(), acc[i], *maskIt);
          accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl);
        }
      } else {
        warpReduce(rewriter, op.getLoc(), acc, op, sizeIntraWarps,
                   threadOffsetOnReductionAxis);
      }
    }
  }

  // Pack the accumulator values and replace the reduce op with the result.
  void packResults(ReduceOpHelper &helper,
                   std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    unsigned axis = op.getAxis();
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        auto resultLayout = cast<SliceEncodingAttr>(resultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(resultTy);
        SmallVector<SmallVector<unsigned>> resultOffset =
            emitOffsetForLayout(resultLayout, resultTy);
        SmallVector<Value> resultVals;
        for (int j = 0; j < resultElems; j++) {
          auto key = resultOffset[j];
          key.insert(key.begin() + axis, 0);
          resultVals.push_back(accs[key][i]);
        }
        results[i] = packLLElements(loc, getTypeConverter(), resultVals,
                                    rewriter, resultTy);
      } else
        results[i] = accs.begin()->second[i];
    }
    rewriter.replaceOp(op, results);
  }

  void storeWarpReduceToSharedMemory(
      ReduceOpHelper &helper,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      SmallVector<Value> &smemBases,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout =
        mlir::cast<DistributedEncodingTrait>(helper.getSrcLayout());
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    unsigned axis = op.getAxis();
    auto smemShape = helper.getScratchRepShape();

    // Lezcano: We should move all the shared memory logic to use LLs natively
    auto srcShape = helper.getSrcShape();
    auto kLane = rewriter.getStringAttr("lane");
    auto [multiDimLaneId, isRepresentativeLane] =
        delinearize(rewriter, loc, srcLayout, srcShape, kLane, laneId);
    auto kWarp = rewriter.getStringAttr("warp");
    auto [multiDimWarpId, isRepresentativeWarp] =
        delinearize(rewriter, loc, srcLayout, srcShape, kWarp, warpId);

    Value laneIdAxis = multiDimLaneId[axis];
    Value laneZero = b.icmp_eq(laneIdAxis, b.i32_val(0));
    Value write =
        b.and_(b.and_(isRepresentativeLane, isRepresentativeWarp), laneZero);

    Value warpIdAxis = multiDimWarpId[axis];

    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = it.second;

      SmallVector<Value> writeIdx = indices[key];
      writeIdx[axis] = warpIdAxis;
      Value writeOffset =
          linearize(rewriter, loc, writeIdx, smemShape, smemOrder);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value writePtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
        targetInfo.storeShared(rewriter, loc, writePtr, acc[i], write);
      }
    }
  }

  // Load the reduction of each warp and accumulate them to a final value and
  // store back to shared memory.
  void accumulatePartialReductions(ReduceOpHelper &helper,
                                   SmallVector<Value> &smemBases,
                                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    auto smemShape = helper.getScratchRepShape();
    unsigned elems = product<unsigned>(smemShape);
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto mod = op->getParentOfType<ModuleOp>();
    int numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = triton::gpu::lookupNumWarps(op);
    int numThreads = numLanes * numWarps;

    Value threadId = getThreadId(rewriter, loc);
    Value warpSize = b.i32_val(numLanes);
    Value laneId = b.urem(threadId, warpSize);
    Value zero = b.i32_val(0);

    unsigned elemsPerThread = std::max<unsigned>(elems / numThreads, 1);
    Value threadIsNeeded = b.icmp_slt(threadId, b.i32_val(elems));
    Value readOffset = threadId;
    for (unsigned round = 0; round < elemsPerThread; ++round) {
      SmallVector<Value> acc(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value readPtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
        acc[i] = targetInfo.loadShared(rewriter, loc, readPtr, elemTy,
                                       threadIsNeeded);
      }
      warpReduce(rewriter, loc, acc, op, sizeInterWarps, 1 /* interleave */,
                 threadIsNeeded);
      // only the first thread in each sizeInterWarps is writing
      Value writeOffset = readOffset;
      SmallVector<Value> writePtrs(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        writePtrs[i] =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
      }

      Value laneIdModSizeInterWarps = b.urem(laneId, b.i32_val(sizeInterWarps));
      Value laneIdModSizeInterWarpsIsZero =
          b.icmp_eq(laneIdModSizeInterWarps, zero);
      Value pred = b.and_(threadIsNeeded, laneIdModSizeInterWarpsIsZero);

      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        targetInfo.storeShared(rewriter, loc, writePtrs[i], acc[i], pred);
      }

      if (round != elemsPerThread - 1) {
        readOffset = b.add(readOffset, b.i32_val(numThreads));
      }
    }
  }

  // Load the final reduction from shared memory and replace the reduce result
  // with it.
  void loadReductionAndPackResult(ReduceOpHelper &helper,
                                  SmallVector<unsigned> smemShape,
                                  SmallVector<Value> &smemBases,
                                  ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout = helper.getSrcLayout();
    auto axis = op.getAxis();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto elemTy = getElementType(op, i);
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        // nd-tensor where n >= 1
        auto resultLayout = cast<SliceEncodingAttr>(resultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(resultTy);
        auto resultIndices = emitIndices(loc, rewriter, targetInfo,
                                         resultLayout, resultTy, true);
        auto resultShape = resultTy.getShape();
        assert(resultIndices.size() == resultElems);

        SmallVector<Value> resultVals(resultElems);
        for (size_t j = 0; j < resultElems; ++j) {
          SmallVector<Value> readIdx = resultIndices[j];
          readIdx.insert(readIdx.begin() + op.getAxis(), b.i32_val(0));
          for (size_t resultIdx = 0, resultDim = resultShape.size();
               resultIdx < resultDim; ++resultIdx) {
            auto smemIdx = resultIdx < op.getAxis() ? resultIdx : resultIdx + 1;
            if (resultShape[resultIdx] > smemShape[smemIdx]) {
              // When srcShape smaller than src sizePerThread, only srcShape
              // elements is accumulated in smem. Modulo smemShape effectively
              // replicates srcShape elements to src sizePerThread.
              readIdx[smemIdx] =
                  b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
            }
          }
          Value readOffset =
              linearize(rewriter, loc, readIdx, smemShape, smemOrder);
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
          resultVals[j] = b.load(elemTy, readPtr);
        }

        results[i] = packLLElements(loc, getTypeConverter(), resultVals,
                                    rewriter, resultTy);
      } else {
        // 0d-tensor -> scalar
        results[i] = b.load(elemTy, smemBases[i]);
      }
    }
    rewriter.replaceOp(op, results);
  }
};
} // namespace

void mlir::triton::populateReduceOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  patterns.add<ReduceOpConversion>(typeConverter, targetInfo, benefit);
}
