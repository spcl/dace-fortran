// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Folds fir.box_rank and fir.is_assumed_size where the rank and shape of the source are known.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// Walk bound.
constexpr unsigned kMaxTraceDepth = 16;

/// Strip box / ref / heap / ptr layers off a type.
mlir::Type peelToArray(mlir::Type t) {
  for (int i = 0; i < 8; ++i) {
    if (auto bx = mlir::dyn_cast<fir::BoxType>(t)) {
      t = bx.getEleTy();
      continue;
    }
    if (auto rf = mlir::dyn_cast<fir::ReferenceType>(t)) {
      t = rf.getEleTy();
      continue;
    }
    if (auto hp = mlir::dyn_cast<fir::HeapType>(t)) {
      t = hp.getEleTy();
      continue;
    }
    if (auto pt = mlir::dyn_cast<fir::PointerType>(t)) {
      t = pt.getEleTy();
      continue;
    }
    break;
  }
  return t;
}

/// The rank of the first known-rank array type along converts, reboxes and declares, -1 for assumed rank or an
/// untraceable value.
int traceStaticRank(mlir::Value v) {
  for (unsigned i = 0; i < kMaxTraceDepth && v; ++i) {
    auto t = peelToArray(v.getType());
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
      if (!seq.hasUnknownShape()) return seq.getDimension();
    }
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
      v = rb.getBox();
      continue;
    }
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      v = decl.getMemref();
      continue;
    }
    break;
  }
  return -1;
}

struct FoldAssumedRankQueriesPass
    : public mlir::PassWrapper<FoldAssumedRankQueriesPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldAssumedRankQueriesPass)

  llvm::StringRef getArgument() const final { return "hlfir-fold-assumed-rank-queries"; }
  llvm::StringRef getDescription() const final {
    return "Fold fir.box_rank / fir.is_assumed_size on concrete-rank "
           "actuals so SELECT RANK dispatches reduce to a single branch.";
  }

  void runOnOperation() override {
    auto module = getOperation();
    mlir::OpBuilder b(&getContext());

    llvm::SmallVector<fir::BoxRankOp, 8> rankQueries;
    module.walk([&](fir::BoxRankOp op) { rankQueries.push_back(op); });
    for (auto op : rankQueries) {
      int const rank = traceStaticRank(op.getBox());
      if (rank < 0) continue;
      b.setInsertionPoint(op);
      auto resTy = op.getResult().getType();
      auto cst =
          b.create<mlir::arith::ConstantOp>(op.getLoc(), resTy, b.getIntegerAttr(resTy, static_cast<int64_t>(rank)));
      op.getResult().replaceAllUsesWith(cst.getResult());
      op.erase();
    }

    // Folding box_dims keeps loop bounds such as ``size(a, k)`` from leaving free shape symbols on the SDFG.
    // An explicit-shape dummy redeclares its actual with its own ``fir.shape`` (sequence association):
    // that shape, not the actual's type, defines the extents below it.  ``nullopt`` for a declare/embox
    // that only shifts (no extents); otherwise the shape's extent, itself ``nullopt`` when not constant.
    auto declaredExtent = [](mlir::Value shape, int64_t dim) -> std::optional<std::optional<int64_t>> {
      if (!shape) return std::nullopt;
      if (auto sh = shape.getDefiningOp<fir::ShapeOp>()) {
        auto exts = sh.getExtents();
        if (dim < 0 || dim >= static_cast<int64_t>(exts.size())) return std::optional<int64_t>();
        return traceConstInt(exts[dim]);
      }
      if (mlir::isa_and_nonnull<fir::ShiftOp>(shape.getDefiningOp())) return std::nullopt;
      return std::optional<int64_t>();
    };
    // One value, or two loads of one variable with no memory write in between (``a(:, i:i)``).
    auto sameValue = [](mlir::Value a, mlir::Value b) {
      a = peelFirConverts(a), b = peelFirConverts(b);
      if (a == b) return true;
      auto la = a.getDefiningOp<fir::LoadOp>(), lb = b.getDefiningOp<fir::LoadOp>();
      if (!la || !lb || la.getMemref() != lb.getMemref() || la->getBlock() != lb->getBlock()) return false;
      if (lb->isBeforeInBlock(la)) std::swap(la, lb);
      for (auto* op = la->getNextNode(); op && op != lb.getOperation(); op = op->getNextNode())
        if (!mlir::isa<fir::LoadOp>(op) && !mlir::isMemoryEffectFree(op)) return false;
      return true;
    };
    auto extentAt = [&](mlir::Value v, int64_t dim) -> std::optional<int64_t> {
      // A ``<?x?>`` or ``<*>`` ancestor does not end the walk: SELECT RANK redeclares erase extents that the original
      // embox still has.
      for (unsigned i = 0; i < kMaxTraceDepth && v; ++i) {
        auto t = peelToArray(v.getType());
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
          if (!seq.hasUnknownShape()) {
            auto shape = seq.getShape();
            if (dim >= 0 && dim < static_cast<int64_t>(shape.size())) {
              int64_t e = shape[dim];
              if (e != fir::SequenceType::getUnknownExtent()) return e;
            }
          }
        }
        auto* def = v.getDefiningOp();
        if (!def) break;
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
          v = cv.getValue();
          continue;
        }
        if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
          v = rb.getBox();
          continue;
        }
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
          if (auto declared = declaredExtent(decl.getShape(), dim)) return *declared;
          v = decl.getMemref();
          continue;
        }
        if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
          if (auto declared = declaredExtent(eb.getShape(), dim)) return *declared;
          v = eb.getMemref();
          continue;
        }
        // A section's ``dim``-th surviving triplet ``lo:hi:1``: constant bounds, or one value twice (``a(:, i:i)``).
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
          auto ops = dg.getIndices();
          int64_t kept = 0;
          for (unsigned d = 0, k = 0; d < dg.getIsTriplet().size(); ++d) {
            if (!dg.getIsTriplet()[d]) {
              ++k;
              continue;
            }
            if (kept++ == dim) {
              auto step = traceConstInt(ops[k + 2]);
              if (!step || *step != 1) return std::nullopt;
              if (sameValue(ops[k], ops[k + 1])) return 1;
              auto lo = traceConstInt(ops[k]), hi = traceConstInt(ops[k + 1]);
              if (lo && hi) return std::max<int64_t>(*hi - *lo + 1, 0);
              return std::nullopt;
            }
            k += 3;
          }
          return std::nullopt;
        }
        break;
      }
      return std::nullopt;
    };
    llvm::SmallVector<fir::BoxDimsOp, 8> dimQueries;
    module.walk([&](fir::BoxDimsOp op) { dimQueries.push_back(op); });
    for (auto op : dimQueries) {
      auto dim = fir::getIntIfConstant(op.getDim());
      if (!dim) continue;
      auto ext = extentAt(op.getVal(), *dim);
      if (!ext) continue;
      b.setInsertionPoint(op);
      auto idxTy = b.getIndexType();
      // A raw query: user-visible bounds come from the re-stamping ``hlfir.declare``.
      auto lb = b.create<mlir::arith::ConstantOp>(op.getLoc(), idxTy, b.getIndexAttr(1));
      auto exC = b.create<mlir::arith::ConstantOp>(op.getLoc(), idxTy, b.getIndexAttr(*ext));
      op.getLowerBound().replaceAllUsesWith(lb.getResult());
      op.getExtent().replaceAllUsesWith(exC.getResult());
      // The bridge does not lower the byte stride, left to die with the op.
      if (op.getByteStride().use_empty()) op.erase();
    }

    // ``false`` for a known rank: the only real assumed-size case is an entry dummy, which the bridge rejects.
    llvm::SmallVector<fir::IsAssumedSizeOp, 8> sizeQueries;
    module.walk([&](fir::IsAssumedSizeOp op) { sizeQueries.push_back(op); });
    for (auto op : sizeQueries) {
      int const rank = traceStaticRank(op.getVal());
      if (rank < 0) continue;
      b.setInsertionPoint(op);
      auto resTy = op.getResult().getType();
      auto cst = b.create<mlir::arith::ConstantOp>(op.getLoc(), resTy, b.getIntegerAttr(resTy, 0));
      op.getResult().replaceAllUsesWith(cst.getResult());
      op.erase();
    }
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createFoldAssumedRankQueriesPass() {
  return std::make_unique<FoldAssumedRankQueriesPass>();
}

}  // namespace hlfir_bridge
