// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Tags bounds-remapping pointer assignments (p(1:n*k) => a(:, lo:hi)) so they become SDFG Views.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "mark-bounds-remap-views"

namespace hlfir_bridge {

namespace {

/// Marks the declare of a bounds-remapped pointer: no index rewriting, emit an SDFG ``View``.
constexpr llvm::StringLiteral kBoundsRemapViewAttr = "hlfir_bridge.bounds_remap_view";

/// The array rank inside a ``box<...>`` / ``box<ptr<...>>``, -1 for anything else.
int boxedArrayRank(mlir::Type ty) {
  auto box = mlir::dyn_cast<fir::BoxType>(ty);
  if (!box) return -1;
  mlir::Type elt = box.getEleTy();
  if (auto p = mlir::dyn_cast<fir::PointerType>(elt)) elt = p.getElementType();
  if (auto h = mlir::dyn_cast<fir::HeapType>(elt)) elt = h.getElementType();
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(elt)) return static_cast<int>(seq.getDimension());
  return -1;
}

bool isPointerBox(mlir::Type ty) {
  auto box = mlir::dyn_cast<fir::BoxType>(ty);
  if (!box) return false;
  return mlir::isa<fir::PointerType>(box.getEleTy());
}

/// The ``hlfir.declare`` behind ``v``, through converts, boxes, designates and loads.
hlfir::DeclareOp findDeclareThroughChain(mlir::Value v) {
  for (int hops = 0; v && hops < 16; ++hops) {
    auto* def = v.getDefiningOp();
    if (!def) return {};
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
      v = rb.getBox();
      continue;
    }
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
      v = eb.getMemref();
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      v = dg.getMemref();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {  // ALLOCATABLE / POINTER parent
      v = ld.getMemref();
      continue;
    }
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) return dc;
    return {};
  }
  return {};
}

/// The memref of the ``fir.store`` that takes ``rebox``, through converts, null when there is none.
mlir::Value findStoreTargetForRebox(fir::ReboxOp rebox) {
  llvm::SmallVector<mlir::Value, 4> work{rebox.getResult()};
  for (int hops = 0; !work.empty() && hops < 16; ++hops) {
    mlir::Value const v = work.pop_back_val();
    for (auto* user : v.getUsers()) {
      if (auto st = mlir::dyn_cast<fir::StoreOp>(user)) return st.getMemref();
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(user)) work.push_back(cv.getResult());
    }
  }
  return {};
}

struct MarkBoundsRemapViewsPass
    : public mlir::PassWrapper<MarkBoundsRemapViewsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkBoundsRemapViewsPass)

  llvm::StringRef getArgument() const final { return "hlfir-mark-bounds-remap-views"; }
  llvm::StringRef getDescription() const final {
    return "Tag the LHS pointer declare of every Fortran 2003 bounds-"
           "remapping pointer assignment (``ptr(1:N*K) => target(...)``) "
           "with ``hlfir_bridge.bounds_remap_view``.  Pure detect-and-"
           "mark -- the IR isn't transformed.  Downstream consumers "
           "(hlfir-rewrite-pointer-assigns; descriptors.py) read the "
           "tag to skip the index-rewriting model and emit an SDFG "
           "View node instead.";
  }

  /// Tag the pointer declare behind a rebind's store target.  False when there is none.
  bool tagPointerDecl(mlir::Value storeTarget) {
    auto ptrDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(storeTarget.getDefiningOp());
    if (!ptrDecl) ptrDecl = findDeclareThroughChain(storeTarget);
    if (!ptrDecl) return false;
    ptrDecl->setAttr(kBoundsRemapViewAttr, mlir::UnitAttr::get(&getContext()));
    return true;
  }

  void runOnOperation() override {
    unsigned tagged = 0;
    auto module = getOperation();

    // ``fir.embox`` form (``p(1:M, 1:K) => arr1d``): a plain ref-array parent is emboxed behind a rank-laundering
    // ``fir.convert``.
    module.walk([&](fir::EmboxOp embox) {
      if (!isPointerBox(embox.getType())) return;
      int const outRank = boxedArrayRank(embox.getType());
      if (outRank <= 0) return;

      mlir::Type const sourceTy = unwrapFIRWrappers(peelFirConverts(embox.getMemref()).getType());
      auto seq = mlir::dyn_cast<fir::SequenceType>(sourceTy);
      int const inRank = seq ? static_cast<int>(seq.getDimension()) : -1;
      if (inRank <= 0 || inRank == outRank) return;

      // Explicit lower bounds only.  A non-1 lb becomes ``offset_<ptr>_d<i>``.
      mlir::Value const shape = embox.getShape();
      if (!shape) return;
      if (!mlir::isa_and_nonnull<fir::ShapeShiftOp>(shape.getDefiningOp())) return;

      mlir::Value storeTarget;
      for (auto* u : embox.getResult().getUsers()) {
        if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) {
          storeTarget = st.getMemref();
          break;
        }
      }
      if (storeTarget && tagPointerDecl(storeTarget)) ++tagged;
    });

    module.walk([&](fir::ReboxOp rebox) {
      if (!isPointerBox(rebox.getType())) return;
      int const outRank = boxedArrayRank(rebox.getType());
      if (outRank <= 0) return;

      // Rank-1 onto rank-1 is a plain section alias.  Any other pair is a remap: with equal ranks
      // ``p(1:n * m, 1:1) => a(n, m)`` still reads the target in the pointer's own shape (contiguous by the standard).
      // The shape_shift test below tells it from ``p => a``, whose rebox has no shape.
      int const inRank = boxedArrayRank(rebox.getBox().getType());
      if (inRank <= 0 || (inRank == 1 && outRank == 1)) return;

      mlir::Value const shape = rebox.getShape();
      if (!shape) return;
      if (!mlir::isa_and_nonnull<fir::ShapeShiftOp>(shape.getDefiningOp())) return;

      // extract_vars re-traces the rebox chain itself for the parent and offsets.
      mlir::Value const storeTarget = findStoreTargetForRebox(rebox);
      if (storeTarget && tagPointerDecl(storeTarget)) ++tagged;
    });

    LLVM_DEBUG(llvm::dbgs() << "MarkBoundsRemapViews: tagged " << tagged << " bounds-remap-view pointer declare(s)\n");
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createMarkBoundsRemapViewsPass() { return std::make_unique<MarkBoundsRemapViewsPass>(); }

}  // namespace hlfir_bridge
