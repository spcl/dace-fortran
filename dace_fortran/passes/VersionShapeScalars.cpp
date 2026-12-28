// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Keeps each array's bounds at their value from the ALLOCATE or the declaration, when the scalar they come from is
// written afterwards.

#include <algorithm>
#include <limits>

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"
#include "passes/subscript_snapshot.h"

namespace hlfir_bridge {

namespace {

/// True iff ``v`` feeds the extent of a ``fir.allocmem``, through converts, arithmetic and flang's ``max(ext, 0)``.
/// Only ``allocmem``: ``fir.shape`` is also minted for loop bounds and sections, which would falsely flag loop
/// iterators (and refuse ICON kernels).  Automatic arrays freeze their bound at entry.
bool feedsAllocateExtent(mlir::Value v) {
  llvm::SmallVector<mlir::Value, 8> work{v};
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  int budget = 256;
  while (!work.empty() && budget-- > 0) {
    mlir::Value const cur = work.pop_back_val();
    for (auto* u : cur.getUsers()) {
      if (mlir::isa<fir::AllocMemOp>(u)) return true;
      if (mlir::isa<fir::ConvertOp, mlir::arith::MulIOp, mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::DivSIOp,
                    mlir::arith::SelectOp>(u)) {
        if (seen.insert(u).second)
          for (auto r : u->getResults()) work.push_back(r);
      }
    }
  }
  return false;
}

/// The target operand of a ``fir.store`` or ``hlfir.assign`` (what ``m = ...`` lowers to), null for any other op.
mlir::OpOperand* writeTargetOperand(mlir::Operation* op) {
  if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) return &st.getMemrefMutable();
  if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) return &as.getLhsMutable();
  return nullptr;
}

struct VersionShapeScalarsPass
    : public mlir::PassWrapper<VersionShapeScalarsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VersionShapeScalarsPass)

  llvm::StringRef getArgument() const final { return "hlfir-version-shape-scalars"; }
  llvm::StringRef getDescription() const final {
    return "SSA-version a scalar reassigned (in a straight line) AFTER an "
           "array "
           "was allocated from it, so each array binds the extent live at its "
           "own allocation; when that post-allocation reassignment is in a loop "
           "/ branch, snapshot (freeze) the extent at each ALLOCATE instead.  "
           "Accumulate-then-allocate-once scalars and data-access (loop bound / "
           "subscript) scalars are left untouched.";
  }

  void runOnOperation() override {
    getOperation().walk([&](mlir::func::FuncOp func) {
      if (func.isExternal()) return;
      // Pre-order index = program order.
      llvm::DenseMap<mlir::Operation*, unsigned> order;
      unsigned idx = 0;
      func.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) { order[op] = idx++; });
      // Collect first: versioning inserts declares.
      llvm::SmallVector<hlfir::DeclareOp, 16> declares;
      func.walk([&](hlfir::DeclareOp d) { declares.push_back(d); });
      for (auto decl : declares)
        if (failed(versionOne(decl, order))) {
          signalPassFailure();
          return;
        }
    });
  }

  /// Give each array the value a scalar had at its ALLOCATE, when the scalar is reassigned afterwards: SSA versions
  /// for straight-line stores, a snapshot per ALLOCATE for stores in loops / branches.
  static mlir::LogicalResult versionOne(hlfir::DeclareOp decl,
                                        const llvm::DenseMap<mlir::Operation*, unsigned>& order) {
    // Scalar integers only.
    auto refTy = mlir::dyn_cast<fir::ReferenceType>(decl.getResult(0).getType());
    if (!refTy || !mlir::isa<mlir::IntegerType>(refTy.getEleTy())) return mlir::success();

    // A scalar uses both declare results interchangeably.
    llvm::SmallVector<mlir::Operation*, 4> stores;
    llvm::SmallVector<fir::LoadOp, 8> loads;
    for (auto res : {decl.getResult(0), decl.getResult(1)})
      for (auto* u : res.getUsers()) {
        if (auto* target = writeTargetOperand(u); target && target->get() == res) {
          stores.push_back(u);
        } else if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) {
          if (ld.getMemref() == res) loads.push_back(ld);
        }
      }
    if (stores.size() < 2) return mlir::success();

    // Position of the first load feeding an ALLOCATE extent.
    unsigned earliestAlloc = std::numeric_limits<unsigned>::max();
    for (auto ld : loads)
      if (feedsAllocateExtent(ld.getResult())) earliestAlloc = std::min(earliestAlloc, order.lookup(ld.getOperation()));
    if (earliestAlloc == std::numeric_limits<unsigned>::max()) return mlir::success();

    // Only a reassignment after an ALLOCATE is a hazard.  Accumulating a size and allocating once is not.
    llvm::SmallVector<mlir::Operation*, 4> hazardStores;
    for (auto* st : stores)
      if (order.lookup(st) > earliestAlloc) hazardStores.push_back(st);
    if (hazardStores.empty()) return mlir::success();

    // Loop / branch stores cannot be named as static versions, so freeze the extent at each ALLOCATE instead.
    auto& body = decl->getParentOfType<mlir::func::FuncOp>().getBody();
    mlir::Block* const blk = &body.front();
    if (!body.hasOneBlock() || llvm::any_of(stores, [&](mlir::Operation* st) { return st->getBlock() != blk; }))
      return freezeExtents(decl, loads);

    llvm::sort(stores, [&](mlir::Operation* a, mlir::Operation* b) { return a->isBeforeInBlock(b); });

    // The first store keeps ``decl``, each later one starts a version.  Its RHS load precedes it and still reads the
    // previous version (``m_2 := m + 3``).  Uses nested in a loop or branch read the version live at that op.
    mlir::OpBuilder builder(decl.getContext());
    hlfir::DeclareOp current = decl;
    unsigned version = 1;
    for (mlir::Operation& op : llvm::make_early_inc_range(*blk)) {
      if (llvm::is_contained(stores, &op) && &op != stores.front()) {
        current = makeVersion(builder, decl, ++version);
        redirectMemref(*writeTargetOperand(&op), decl, current);
        continue;
      }
      op.walk([&](mlir::Operation* inner) {
        for (mlir::OpOperand& operand : inner->getOpOperands()) redirectMemref(operand, decl, current);
      });
    }
    return mlir::success();
  }

  /// Snapshot the scalar into an immutable ``<name>_ext<k>`` at each ALLOCATE and size the allocation from it (exact by
  /// Fortran's freeze-at-ALLOCATE rule).  Other uses stay on the mutable scalar.
  static mlir::LogicalResult freezeExtents(hlfir::DeclareOp decl, llvm::ArrayRef<fir::LoadOp> loads) {
    mlir::OpBuilder builder(decl.getContext());
    unsigned k = 0;
    for (auto ld : loads) {
      if (!feedsAllocateExtent(ld.getResult())) continue;
      hlfir::DeclareOp frozen = makeVersion(builder, decl, ++k, "_ext");
      builder.setInsertionPoint(ld);
      mlir::Location const loc = ld.getLoc();
      auto cur = builder.create<fir::LoadOp>(loc, decl.getResult(1));
      builder.create<hlfir::AssignOp>(loc, cur.getResult(), frozen.getResult(0));
      redirectMemref(ld.getMemrefMutable(), decl, frozen);
    }
    return mlir::success();
  }

  /// Move a memref operand from ``from``'s result to the same result of ``to``.
  static void redirectMemref(mlir::OpOperand& operand, hlfir::DeclareOp from, hlfir::DeclareOp to) {
    if (from == to) return;
    mlir::Value const v = operand.get();
    if (v == from.getResult(0))
      operand.set(to.getResult(0));
    else if (v == from.getResult(1))
      operand.set(to.getResult(1));
  }

  /// A fresh alloca + declare named ``<uniq><sep><version>`` (``traceToDecl`` then names it ``m_<n>``), after ``orig``
  /// so that it dominates every later use.
  static hlfir::DeclareOp makeVersion(mlir::OpBuilder& builder, hlfir::DeclareOp orig, unsigned version,
                                      llvm::StringRef sep = "_") {
    builder.setInsertionPointAfter(orig);
    mlir::Location const loc = orig.getLoc();
    std::string const newUniq = orig.getUniqName().str() + sep.str() + std::to_string(version);

    auto memTy = mlir::cast<fir::ReferenceType>(orig.getResult(1).getType());
    auto alloca = builder.create<fir::AllocaOp>(loc, memTy.getEleTy());
    return builder.create<hlfir::DeclareOp>(loc, alloca.getResult(), newUniq, /*shape=*/mlir::Value{});
  }
};

struct SnapshotDeclaredBoundsPass
    : public mlir::PassWrapper<SnapshotDeclaredBoundsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SnapshotDeclaredBoundsPass)

  llvm::StringRef getArgument() const final { return "hlfir-snapshot-declared-bounds"; }
  llvm::StringRef getDescription() const final {
    return "Copy a scalar that bounds a declared array (automatic, explicit-shape) and is written before a use of "
           "the bound.";
  }

  void runOnOperation() override {
    unsigned count = 0;
    getOperation().walk([&](mlir::func::FuncOp func) {
      if (func.isExternal()) return;
      llvm::SmallVector<mlir::Value, 16> extents;
      llvm::SmallVector<hlfir::DeclareOp, 16> declares;
      func.walk([&](mlir::Operation* op) {
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(op); decl && decl.getShape()) declares.push_back(decl);
        if (auto alloca = mlir::dyn_cast<fir::AllocaOp>(op))
          extents.append(alloca.getShape().begin(), alloca.getShape().end());
      });
      if (declares.empty() && extents.empty()) return;
      // The caller's arrays keep the extents it passed: the copies are for the reads inside the body only.
      SubscriptSnapshots(func, "_bound_", count).keepBounds(extents, declares, [](hlfir::DeclareOp decl) {
        if (callerStorage(decl)) keepPassedExtents(decl);
      });
    });
  }

  /// A dummy or a module variable.
  static bool callerStorage(hlfir::DeclareOp decl) {
    mlir::Value v = decl.getMemref();
    while (auto convert = v.getDefiningOp<fir::ConvertOp>()) v = convert.getValue();
    auto* const def = v.getDefiningOp();
    return !def || mlir::isa<fir::AddrOfOp>(def);
  }

  /// Describe the array by ``<name>_d<i>``, the extents it has at entry.
  static void keepPassedExtents(hlfir::DeclareOp decl) {
    auto seq = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(decl.getResult(0).getType()));
    if (!seq) return;
    mlir::Builder b(decl.getContext());
    llvm::SmallVector<mlir::Attribute, 4> const extents(seq.getDimension(), b.getStringAttr("?"));
    decl->setAttr(kShapeHintAttr, b.getArrayAttr(extents));
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createVersionShapeScalarsPass() { return std::make_unique<VersionShapeScalarsPass>(); }

std::unique_ptr<mlir::Pass> createSnapshotDeclaredBoundsPass() {
  return std::make_unique<SnapshotDeclaredBoundsPass>();
}

}  // namespace hlfir_bridge
