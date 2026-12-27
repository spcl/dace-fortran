// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// VersionShapeScalars.cpp  --  SSA-version a straight-line reassigned scalar
// that is used as an array shape.
// ============================================================================
// Problem:
//     A local integer scalar used as an array extent (``ALLOCATE(x(m))``) may
//     be REASSIGNED before another array is sized from it:
//
//         m = base * 2
//         ALLOCATE(x(m))        ! x's extent is m's FIRST value
//         m = m + 3
//         ALLOCATE(y(m))        ! y's extent is m's SECOND value
//         x = x * 2.0           ! whole-array op over x's shape
//
//     The bridge resolves BOTH ``x`` and ``y`` extents to the bare name ``m``
//     (``traceExtentExpr`` -> ``traceToDecl`` drops the version), so both get
//     ``shape = (m,)``.  ``m`` is then a MUTABLE SDFG symbol: after ``m = m+3``
//     a whole-array op over ``x``'s shape maps ``m = base*2+3`` iterations over
//     an array allocated to ``base*2`` -> heap corruption / OOB.
//
// The precise hazard:
//     The corruption needs a reassignment ORDERED AFTER an array was allocated
//     from the scalar (so the array's mutable extent symbol diverges from its
//     real extent while the array is live).  Two cases are therefore NOT
//     hazards and are left untouched:
//       * accumulate-then-allocate-once -- ``nij = 0; do .. nij = nij + ..;
//         ALLOCATE(qgm(.., nij))`` -- every reassignment precedes the single
//         allocation, so the extent is frozen for the array's lifetime; and
//       * data-access scalars -- a loop bound (``do jb = .., i_endblk``) or a
//         subscript (``z(1:jb)``) mints a trip-count / section ``fir.shape``
//         but never an ``fir.allocmem`` extent, so it is not a shape at all.
//
// What this pass does (straight line only):
//     For a scalar whose value feeds an ``fir.allocmem`` (ALLOCATE) extent and
//     that is reassigned AFTER that allocation in a single straight-line block,
//     it splits the scalar into one immutable version per store (``m``,
//     ``m_2``, ...).  Each store writes its own version; each load binds to the
//     version live at that point.  Downstream, ``x`` sizes from ``m`` and ``y``
//     from ``m_2`` -- both immutable -- and the hazard is gone.
//
// What it FREEZES (the loop / branch case):
//     If the post-allocation reassignment is NOT in a straight line -- a store
//     inside a loop or a conditional branch -- the value live at a downstream
//     array cannot be statically named as one version.  Instead of refusing,
//     SNAPSHOT the extent at each ALLOCATE: bind the array to a fresh immutable
//     ``m_ext<k>`` capturing ``m``'s value AT that allocation.  Fortran freezes
//     an allocatable's extent at ALLOCATE, so the snapshot is exact; ``m`` stays
//     mutable for its data-access (subscript / counter) uses.  Each allocation
//     captures its own live value -- no static across-iteration naming needed.
// ============================================================================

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

/// True iff ``v`` (a scalar load result) feeds the EXTENT operand of a
/// ``fir.allocmem`` -- i.e. the scalar is the size in an ``ALLOCATE``
/// statement, threaded through kind conversions, extent arithmetic
/// (``m * 2``), and Flang's ``max(ext, 0)`` clamp (``arith.select``).
///
/// We key on ``fir.allocmem`` ALONE -- the size of an *extent/size* use -- and
/// deliberately NOT on ``fir.shape`` / ``fir.shape_shift``.  Those latter ops
/// are also minted for *data-access* uses that have nothing to do with a
/// declared array's extent: a loop bound (``do jb = i_startblk, i_endblk``)
/// produces a trip-count ``fir.shape`` for an internal temporary, and a
/// section subscript (``z(1:jb)``) produces a length ``fir.shape``.  Keying on
/// those falsely flags loop iterators and loop bounds as shape scalars (and
/// then refuses ICON kernels).  ``fir.allocmem`` is the only path by which a
/// *reassigned* scalar becomes a *mutable* array extent (an automatic /
/// explicit-shape array freezes its bound at entry, so it is never a
/// reassignment hazard), so it is both the precise and the sufficient anchor.
/// Bounded forward walk -- an extent expression is shallow.
bool feedsAllocateExtent(mlir::Value v) {
  llvm::SmallVector<mlir::Value, 8> work{v};
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  int budget = 256;
  while (!work.empty() && budget-- > 0) {
    mlir::Value const cur = work.pop_back_val();
    for (auto* u : cur.getUsers()) {
      if (mlir::isa<fir::AllocMemOp>(u)) return true;
      // Arithmetic / convert / clamp that an extent expression threads through
      // (``m * 2``, kind conversions, Flang's ``max(ext, 0)`` =
      // ``arith.select(cmpi, ext, 0)`` guard).  Follow the result.
      if (mlir::isa<fir::ConvertOp, mlir::arith::MulIOp, mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::DivSIOp,
                    mlir::arith::SelectOp>(u)) {
        if (seen.insert(u).second)
          for (auto r : u->getResults()) work.push_back(r);
      }
    }
  }
  return false;
}

/// The memref/target value a write op stores to: ``fir.store``'s memref or a
/// scalar ``hlfir.assign``'s LHS (Fortran ``m = ...`` lowers to assign, not
/// store).  Null if ``op`` is not a write.
mlir::Value writeTargetOf(mlir::Operation* op) {
  if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) return st.getMemref();
  if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) return as.getLhs();
  return {};
}

/// The mutable target operand of a write op (for redirection).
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
      // Pre-order index = program order, used to ask "is this store ordered
      // after that allocation?".  Built once per function.
      llvm::DenseMap<mlir::Operation*, unsigned> order;
      unsigned idx = 0;
      func.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) { order[op] = idx++; });
      // Snapshot declares first: we mutate the IR (insert new declares) while
      // iterating, so collect candidates before rewriting.
      llvm::SmallVector<hlfir::DeclareOp, 16> declares;
      func.walk([&](hlfir::DeclareOp d) { declares.push_back(d); });
      for (auto decl : declares)
        if (failed(versionOne(decl, order))) {
          signalPassFailure();
          return;
        }
    });
  }

  /// Version ``decl`` if it is a shape scalar reassigned AFTER an array was
  /// allocated from it in a straight line; refuse (``failure``) if that
  /// post-allocation reassignment is in a loop / branch; otherwise leave it
  /// untouched (``success``).
  static mlir::LogicalResult versionOne(hlfir::DeclareOp decl,
                                        const llvm::DenseMap<mlir::Operation*, unsigned>& order) {
    // Scalar integer local only.  ``hlfir.declare`` result #0 is the entity;
    // a scalar integer is ``!fir.ref<iN>`` (no box / sequence).
    auto refTy = mlir::dyn_cast<fir::ReferenceType>(decl.getResult(0).getType());
    if (!refTy || !mlir::isa<mlir::IntegerType>(refTy.getEleTy())) return mlir::success();

    // Collect writes / loads against EITHER declare result (#0 entity, #1 raw
    // memref -- a scalar uses them interchangeably).  A Fortran scalar
    // assignment ``m = ...`` lowers to ``hlfir.assign %v to %m`` (NOT
    // ``fir.store``), so both forms count as writes.
    llvm::SmallVector<mlir::Operation*, 4> stores;
    llvm::SmallVector<fir::LoadOp, 8> loads;
    for (auto res : {decl.getResult(0), decl.getResult(1)})
      for (auto* u : res.getUsers()) {
        if (writeTargetOf(u) == res) {
          stores.push_back(u);
        } else if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) {
          if (ld.getMemref() == res) loads.push_back(ld);
        }
      }
    if (stores.size() < 2) return mlir::success();  // single version, fine

    // Shape scalar?  Only act when a load actually feeds an ALLOCATE extent (an
    // *extent/size* use).  A reassigned loop counter / accumulator / loop bound
    // / subscript (a *data-access* use) does not feed an ``fir.allocmem`` and
    // is irrelevant -- this keeps loop iterators and loop bounds (which mint
    // trip-count / section ``fir.shape`` ops) from being misread as shapes.
    // ``earliestAlloc`` = program position of the first array allocated from
    // this scalar.
    unsigned earliestAlloc = std::numeric_limits<unsigned>::max();
    for (auto ld : loads)
      if (feedsAllocateExtent(ld.getResult())) earliestAlloc = std::min(earliestAlloc, order.lookup(ld.getOperation()));
    if (earliestAlloc == std::numeric_limits<unsigned>::max()) return mlir::success();  // not used as an array extent

    // Hazard = a reassignment ordered AFTER an array was allocated from the
    // scalar.  Only then does the array's (mutable) extent symbol diverge from
    // its real extent.  The dominant idiom -- accumulate a size in a loop, then
    // ALLOCATE once with the final value (``nij = 0; do .. nij = nij + ..;
    // ALLOCATE(qgm(.., nij))``) -- reassigns ONLY before the single allocation,
    // so the extent is immutable for the array's lifetime and is left alone.
    llvm::SmallVector<mlir::Operation*, 4> hazardStores;
    for (auto* st : stores)
      if (order.lookup(st) > earliestAlloc) hazardStores.push_back(st);
    if (hazardStores.empty()) return mlir::success();  // size frozen at alloc

    // A post-allocation reassignment exists.  If every store is straight-line
    // (in the function's one block) we SSA-version so each array binds the
    // extent live at its own allocation.  If any store sits in a loop / branch
    // it cannot be named as one static version -- snapshot the extent at each
    // ALLOCATE instead (freezeExtents): exact by Fortran's freeze-at-ALLOCATE
    // rule, and the scalar stays mutable for its data-access uses.
    auto& body = decl->getParentOfType<mlir::func::FuncOp>().getBody();
    mlir::Block* const blk = &body.front();
    if (!body.hasOneBlock() || llvm::any_of(stores, [&](mlir::Operation* st) { return st->getBlock() != blk; }))
      return freezeExtents(decl, loads);

    // Order stores by position in the block (program order).
    llvm::sort(stores, [&](mlir::Operation* a, mlir::Operation* b) { return a->isBeforeInBlock(b); });

    // Forward pass: the first store keeps ``decl``; each subsequent store
    // starts a fresh version.  Every other use reads the version of the most
    // recent prior store, also one nested in a loop or branch.  The store's own
    // RHS load (positioned before the store) still reads the previous version
    // -- so ``m_2 := m + 3`` is exact.
    mlir::OpBuilder builder(decl.getContext());
    hlfir::DeclareOp current = decl;
    unsigned version = 1;
    // Walk the block once; switch ``current`` at each non-first store and
    // redirect loads/stores of the original declare to ``current``.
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

  /// Loop / branch case: snapshot the extent at each ALLOCATE into a fresh
  /// immutable ``<name>_ext<k>`` capturing the scalar's live value there, and
  /// rebind that allocation's extent load to it.  Exact by Fortran's
  /// freeze-extent-at-ALLOCATE rule; the scalar stays mutable for subscript /
  /// counter uses.  Each allocation captures its own value, so no static
  /// across-iteration naming is needed (which the straight-line versioner lacks).
  static mlir::LogicalResult freezeExtents(hlfir::DeclareOp decl, llvm::ArrayRef<fir::LoadOp> loads) {
    mlir::OpBuilder builder(decl.getContext());
    unsigned k = 0;
    for (auto ld : loads) {
      if (!feedsAllocateExtent(ld.getResult())) continue;  // only extent uses; subscripts stay on the mutable scalar
      hlfir::DeclareOp frozen = makeVersion(builder, decl, ++k, "_ext");
      builder.setInsertionPoint(ld);
      mlir::Location const loc = ld.getLoc();
      auto cur = builder.create<fir::LoadOp>(loc, decl.getResult(1));              // scalar's value at this allocation
      builder.create<hlfir::AssignOp>(loc, cur.getResult(), frozen.getResult(0));  // frozen = <live value>, once
      redirectMemref(ld.getMemrefMutable(), decl, frozen);                         // allocation reads the frozen copy
    }
    return mlir::success();
  }

  /// Point a load/store memref operand that currently references ``from``'s
  /// result at the matching result of ``to`` (entity #0 / raw #1 preserved).
  static void redirectMemref(mlir::OpOperand& operand, hlfir::DeclareOp from, hlfir::DeclareOp to) {
    if (from == to) return;
    mlir::Value const v = operand.get();
    if (v == from.getResult(0))
      operand.set(to.getResult(0));
    else if (v == from.getResult(1))
      operand.set(to.getResult(1));
  }

  /// Clone ``orig``'s ``fir.alloca`` + ``hlfir.declare`` with a ``_<version>``
  /// suffix on the ``uniq_name`` (so ``traceToDecl`` names it ``m_<version>``),
  /// inserted right after the original declare so it dominates every later use.
  static hlfir::DeclareOp makeVersion(mlir::OpBuilder& builder, hlfir::DeclareOp orig, unsigned version,
                                      llvm::StringRef sep = "_") {
    builder.setInsertionPointAfter(orig);
    mlir::Location const loc = orig.getLoc();
    std::string const newUniq = orig.getUniqName().str() + sep.str() + std::to_string(version);

    // Fresh storage of the same scalar type, declared under the versioned name
    // (``traceToDecl`` reads the entity after the final ``E`` -> ``m_<n>``).
    auto memTy = mlir::cast<fir::ReferenceType>(orig.getResult(1).getType());
    auto alloca = builder.create<fir::AllocaOp>(loc, memTy.getEleTy());
    auto decl = builder.create<hlfir::DeclareOp>(loc, alloca.getResult(), newUniq, /*shape=*/mlir::Value{});
    return decl;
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
