// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Turns a 1-based position in an array into the subscripts ``hlfir.designate`` takes.

#pragma once

#include "llvm/ADT/SmallVector.h"
#include "passes/PassUtils.h"

namespace hlfir_bridge {

/// The subscripts of the element at ``positions`` (1-based, one per dimension) of ``array``, which count from the
/// lower bounds of ``array``.  An expression's elements (``hlfir.apply``) and a section's positions count from 1.
inline llvm::SmallVector<mlir::Value, 4> subscriptsAt(mlir::OpBuilder& b, mlir::Location loc, mlir::Value array,
                                                      mlir::ValueRange positions) {
  llvm::SmallVector<mlir::Value, 4> subs(positions.begin(), positions.end());
  auto* const def = peelFirConverts(array).getDefiningOp();
  std::optional<llvm::SmallVector<mlir::Value, 4>> lbs;
  bool fromBox = false;
  if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(def)) {
    lbs = shiftLowerBounds(decl.getShape());
  } else if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(def)) {
    lbs = shiftLowerBounds(dg.getShape());
  } else if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(def)) {
    // An ALLOCATABLE or POINTER carries its bounds in the descriptor.
    if (auto box = mlir::dyn_cast<fir::BaseBoxType>(ld.getType()))
      fromBox = mlir::isa<fir::PointerType, fir::HeapType>(box.getEleTy());
  }
  auto idxTy = b.getIndexType();
  mlir::Value const one = b.create<mlir::arith::ConstantIndexOp>(loc, 1);
  for (unsigned d = 0; d < subs.size(); ++d) {
    mlir::Value lb;
    if (fromBox) {
      mlir::Value const dim = b.create<mlir::arith::ConstantIndexOp>(loc, d);
      lb = b.create<fir::BoxDimsOp>(loc, idxTy, idxTy, idxTy, def->getResult(0), dim).getResult(0);
    } else if (lbs && d < lbs->size() && foldConstIntMinimal((*lbs)[d]) != 1) {
      lb = toIndexValue(b, loc, (*lbs)[d]);
    } else {
      continue;
    }
    mlir::Value const offset = b.create<mlir::arith::SubIOp>(loc, lb, one);
    subs[d] = b.create<mlir::arith::AddIOp>(loc, toIndexValue(b, loc, subs[d]), offset);
  }
  return subs;
}

}  // namespace hlfir_bridge
