// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// PassUtils.h -- shared helpers deduplicated from the HLFIR passes.
// Each is the most capable existing copy: peelFirConverts (null-safe, unbounded),
// foldConstIntMinimal (index constants, addi/subi/muli), unwrapFIRWrappers
// (box/class/ref/heap/pointer) and toIndexValue (guarded).  Pass-specific variants
// that intentionally differ stay in their passes.

#pragma once

#include <cstdint>
#include <optional>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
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

}  // namespace hlfir_bridge
