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
#include <string>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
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

/// True when ``call`` goes to a registered external that only reads operand ``index``: ``Intent.IN``, or passed by
/// value.  The flags of ``hlfir.external_read_only`` count the signature's arguments, and
/// ``hlfir-marshal-external-structs`` has since replaced each record by its members (``hlfir.aos_marshal_groups``).
/// Any other callee may write every reference it gets.
inline bool externalOnlyReads(fir::CallOp call, unsigned index) {
  auto const callee = call.getCallee();
  auto module = call->getParentOfType<mlir::ModuleOp>();
  auto const registry = module->getAttrOfType<mlir::DictionaryAttr>("hlfir.external_read_only");
  if (!callee || !registry) return false;
  llvm::StringRef const symbol = callee->getRootReference().getValue();
  mlir::DenseBoolArrayAttr flags;
  for (auto const& entry : registry) {
    llvm::StringRef const name = entry.getName().getValue();
    if (symbol == name || symbol.ends_with(("P" + name).str()))
      flags = mlir::dyn_cast<mlir::DenseBoolArrayAttr>(entry.getValue());
  }
  if (!flags) return false;
  llvm::ArrayRef<int64_t> groups;  // flat [start, count, ...]
  if (auto fn = module.lookupSymbol<mlir::func::FuncOp>(symbol))
    if (auto attr = fn->getAttrOfType<mlir::DenseI64ArrayAttr>("hlfir.aos_marshal_groups")) groups = attr.asArrayRef();
  int64_t at = 0;
  for (bool const readOnly : flags.asArrayRef()) {
    int64_t width = 1;
    if (!groups.empty() && groups.front() == at) {
      width = groups[1];
      groups = groups.drop_front(2);
    }
    at += width;
    if (static_cast<int64_t>(index) < at) return readOnly;
  }
  return false;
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

/// The first user of ``v`` that is an ``OpT``, null when there is none.
template <typename OpT>
OpT firstUser(mlir::Value v) {
  for (auto* u : v.getUsers())
    if (auto op = mlir::dyn_cast<OpT>(u)) return op;
  return {};
}

/// The declare a designate, load or convert chain starts at, null when it starts elsewhere.
inline hlfir::DeclareOp traceToRootDeclare(mlir::Value v) {
  for (int i = 0; i < 128 && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) return {};
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d))
      v = cv.getValue();
    else if (auto ld = mlir::dyn_cast<fir::LoadOp>(d))
      v = ld.getMemref();
    else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d))
      v = dg.getMemref();
    else
      return mlir::dyn_cast<hlfir::DeclareOp>(d);
  }
  return {};
}

/// The function part of a ``_QF<encl>E<name>`` uniq_name for a temp local to the function around ``op``:
/// ``_QPfn`` -> ``fn``, ``_QMmodPfn`` -> ``mod_fn``.
inline std::string enclosingScopeName(mlir::Operation* op) {
  auto fn = op->getParentOfType<mlir::func::FuncOp>();
  if (!fn) return "anon";
  std::string const sym = fn.getSymName().str();
  if (sym.rfind("_QP", 0) == 0) return sym.substr(3);
  if (sym.rfind("_QM", 0) != 0) return sym;
  auto const p = sym.find('P', 3);
  if (p == std::string::npos) return sym.substr(3);
  return sym.substr(3, p - 3) + "_" + sym.substr(p + 1);
}

}  // namespace hlfir_bridge
