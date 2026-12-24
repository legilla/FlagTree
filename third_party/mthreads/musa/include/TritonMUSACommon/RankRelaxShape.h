#ifndef TRITONMUSA_COMMON_RANK_RELAX_SHAPE_H
#define TRITONMUSA_COMMON_RANK_RELAX_SHAPE_H

#include "llvm/ADT/ArrayRef.h"

#include <cstdint>
#include <limits>
#include <optional>

namespace mlir::triton::musa {

namespace detail {
template <typename LhsT, typename RhsT>
inline bool hasCompatibleTMERankRelaxShapeImpl(llvm::ArrayRef<LhsT> lhs,
                                               llvm::ArrayRef<RhsT> rhs) {
  if (lhs.empty() || rhs.empty() || lhs.size() <= rhs.size() ||
      static_cast<int64_t>(lhs.back()) != static_cast<int64_t>(rhs.back()))
    return false;
  auto product = [](auto shape) -> std::optional<int64_t> {
    int64_t total = 1;
    for (auto raw : shape) {
      int64_t value = static_cast<int64_t>(raw);
      if (value <= 0 || total > std::numeric_limits<int64_t>::max() / value)
        return std::nullopt;
      total *= value;
    }
    return total;
  };
  auto lhsElems = product(lhs);
  auto rhsElems = product(rhs);
  return lhsElems && rhsElems && *lhsElems == *rhsElems;
}
} // namespace detail

// A TME descriptor block may flatten onto a lower-rank shared tile only when
// the descriptor block has strictly higher rank, both views describe the same
// positive element count, and they share the trailing dim.
inline bool hasCompatibleTMERankRelaxShape(llvm::ArrayRef<int64_t> lhs,
                                           llvm::ArrayRef<int64_t> rhs) {
  return detail::hasCompatibleTMERankRelaxShapeImpl(lhs, rhs);
}

inline bool hasCompatibleTMERankRelaxShape(llvm::ArrayRef<int32_t> lhs,
                                           llvm::ArrayRef<int32_t> rhs) {
  return detail::hasCompatibleTMERankRelaxShapeImpl(lhs, rhs);
}

inline bool hasCompatibleTMERankRelaxShape(llvm::ArrayRef<int32_t> lhs,
                                           llvm::ArrayRef<int64_t> rhs) {
  return detail::hasCompatibleTMERankRelaxShapeImpl(lhs, rhs);
}

inline bool hasCompatibleTMERankRelaxShape(llvm::ArrayRef<int64_t> lhs,
                                           llvm::ArrayRef<int32_t> rhs) {
  return detail::hasCompatibleTMERankRelaxShapeImpl(lhs, rhs);
}

} // namespace mlir::triton::musa

#endif // TRITONMUSA_COMMON_RANK_RELAX_SHAPE_H
