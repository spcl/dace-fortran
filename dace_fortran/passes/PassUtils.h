// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// PassUtils.h  --  shared tiny helpers deduplicated from the HLFIR passes.
// ============================================================================
// Four inline helpers, each taken from the most capable existing per-pass
// copy and shared here so the passes agree on one implementation:
//
//   * ``peelFirConverts``     --  peel ``fir.convert`` chains (the union of
//       ``LowerAllocateSource::peelConverts``,
//       ``EliminateDoubleBufferToggle::peelConvert`` and
//       ``MarkBoundsRemapViews::peelConverts``: null-safe like the latter,
//       unbounded like the former two).
//   * ``foldConstIntMinimal``  --  minimal constant folder
//       (``arith.constant`` via ``m_ConstantInt`` so ``index`` constants
//       fold too, through ``fir.convert`` / ``arith.addi`` / ``subi`` /
//       ``muli``), taken from ``EliminateDoubleBufferToggle::foldConstInt``.
//       The wider folders (``RewriteSequenceAssociation::traceConstIndex``
//       with ``divsi`` / ``select`` / ``cmp`` / globals / single-store
//       allocas, ``FoldCopyInOut::traceConstIndex``, ``traceConstInt`` in
//       ``bridge/trace_utils.h``) are intentionally richer and stay where
//       they are.
//   * ``unwrapFIRWrappers``   --  peel ``fir.box`` / ``fir.class`` (via the
//       common ``fir::BaseBoxType`` base) / ``fir.ref`` / ``fir.heap`` /
//       ``fir.pointer`` down to the innermost element type.  Unifies
//       ``PruneNeverAllocatedMemberDeref::unwrapAllWrappers``,
//       ``FlattenStructs::unwrapOne`` + ``unwrapAll`` and
//       ``FlattenStructs::peelMemberWrappers`` (whose ``ClassType`` +
//       ``BoxType`` split is exactly ``BaseBoxType``).
//       ``FoldAssumedRankQueries::peelToArray`` (stops at the array, never
//       descends into it) and the ``isSimpleScalar`` / member predicates
//       are intentionally different and stay where they are.
//   * ``toIndexValue``        --  convert an integer SSA value to ``index``
//       with ``fir.convert``, passing through values already of ``index``
//       type so no redundant convert is emitted.  Unifies the guarded
//       per-pass ``toIndex`` lambdas in ``FlattenStructs`` (x4),
//       ``RewriteSequenceAssociation`` (x2) and ``RewritePointerAssigns``
//       (x1); ``RaggedAos``' unguarded convert is upgraded to the guarded
//       form (a redundant ``index`` -> ``index`` convert is a no-op, so
//       the upgrade only removes ops).
// ============================================================================
#pragma once

#include <cstdint>
#include <optional>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Value.h"

namespace hlfir_bridge {

/// Walk ``v`` through any number of ``fir.convert`` ops and return the
/// underlying value.  Null-safe: a null input maps to null.
inline mlir::Value peelFirConverts(mlir::Value v) {
  while (v) {
    auto* def = v.getDefiningOp();
    if (!def) return v;
    auto cv = mlir::dyn_cast<fir::ConvertOp>(def);
    if (!cv) return v;
    v = cv.getValue();
  }
  return v;
}

/// Fold a value to a constant integer through ``arith.constant`` /
/// ``arith.addi`` / ``arith.subi`` / ``arith.muli`` / ``fir.convert`` over
/// constant operands.  Returns nullopt if it does not reduce to a constant.
inline std::optional<int64_t> foldConstIntMinimal(mlir::Value v) {
  if (!v) return std::nullopt;
  llvm::APInt ap;
  if (mlir::matchPattern(v, mlir::m_ConstantInt(&ap))) return ap.getSExtValue();
  auto* def = v.getDefiningOp();
  if (!def) return std::nullopt;
  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) return foldConstIntMinimal(cv.getValue());
  if (auto add = mlir::dyn_cast<mlir::arith::AddIOp>(def)) {
    auto a = foldConstIntMinimal(add.getLhs());
    auto b = foldConstIntMinimal(add.getRhs());
    if (a && b) return *a + *b;
  }
  if (auto sub = mlir::dyn_cast<mlir::arith::SubIOp>(def)) {
    auto a = foldConstIntMinimal(sub.getLhs());
    auto b = foldConstIntMinimal(sub.getRhs());
    if (a && b) return *a - *b;
  }
  if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(def)) {
    auto a = foldConstIntMinimal(mul.getLhs());
    auto b = foldConstIntMinimal(mul.getRhs());
    if (a && b) return *a * *b;
  }
  return std::nullopt;
}

/// Peel ``fir.box`` / ``fir.class`` (via their common ``fir::BaseBoxType``
/// base) / ``fir.ref`` / ``fir.heap`` / ``fir.pointer`` down to the
/// innermost element type.
inline mlir::Type unwrapFIRWrappers(mlir::Type t) {
  for (;;) {
    mlir::Type inner = t;
    if (auto x = mlir::dyn_cast<fir::BaseBoxType>(t))
      inner = x.getEleTy();
    else if (auto x = mlir::dyn_cast<fir::ReferenceType>(t))
      inner = x.getEleTy();
    else if (auto x = mlir::dyn_cast<fir::HeapType>(t))
      inner = x.getEleTy();
    else if (auto x = mlir::dyn_cast<fir::PointerType>(t))
      inner = x.getEleTy();
    if (inner == t) return t;
    t = inner;
  }
}

/// Convert ``v`` to ``index`` with ``fir.convert`` at ``b`` / ``loc``,
/// passing through values that already have ``index`` type.
inline mlir::Value toIndexValue(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v) {
  auto idxTy = b.getIndexType();
  if (v.getType() == idxTy) return v;
  return b.create<fir::ConvertOp>(loc, idxTy, v).getResult();
}

/// Every member is a scalar or a static array of scalars, so FlattenStructs can split an array of these records into
/// one array per member.
bool isStaticFlatRecord(fir::RecordType rec);

/// The lower-bound operands of a ``fir.shift`` / ``fir.shape_shift``, nullopt for any other shape.
inline std::optional<llvm::SmallVector<mlir::Value, 4>> shiftLowerBounds(mlir::Value shape) {
  mlir::Operation* const def = shape ? shape.getDefiningOp() : nullptr;
  llvm::SmallVector<mlir::Value, 4> lbs;
  if (auto s = mlir::dyn_cast_or_null<fir::ShiftOp>(def)) {
    lbs.append(s.getOrigins().begin(), s.getOrigins().end());
    return lbs;
  }
  if (auto s = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(def)) {
    auto pairs = s.getPairs();
    for (size_t i = 0; i < pairs.size(); i += 2) lbs.push_back(pairs[i]);
    return lbs;
  }
  return std::nullopt;
}

}  // namespace hlfir_bridge
