// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Unrolls a constant-trip loop that reassigns a double-buffer time-level index and substitutes the index away.

#include <algorithm>
#include <map>
#include <optional>

#include "PassUtils.h"
#include "Passes.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

namespace hlfir_bridge {
namespace {

/// Evaluate an ``arith.cmpi`` whose operands fold to constants.
std::optional<bool> evalCmpi(mlir::Value cond) {
  auto cmp = cond.getDefiningOp<mlir::arith::CmpIOp>();
  if (!cmp) {
    // A bare i1 constant condition.
    llvm::APInt ap;
    if (mlir::matchPattern(cond, mlir::m_ConstantInt(&ap))) return ap != 0;
    return std::nullopt;
  }
  auto l = foldConstIntMinimal(cmp.getLhs());
  auto r = foldConstIntMinimal(cmp.getRhs());
  if (!l || !r) return std::nullopt;
  return mlir::arith::applyCmpPredicate(cmp.getPredicate(), llvm::APInt(64, *l, true), llvm::APInt(64, *r, true));
}

bool isStoreTo(mlir::Operation* op, mlir::Value slot) {
  if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) return st.getMemref() == slot;
  if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) return as.getLhs() == slot;
  return false;
}

/// The value a ``fir.store`` or ``hlfir.assign`` writes to, null for any other op.
mlir::Value writtenAddress(mlir::Operation* op) {
  if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) return st.getMemref();
  if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) return as.getLhs();
  return {};
}

/// The slot of ``slots`` that ``v`` names, through the declares of inlined dummies, null when there is none.
mlir::Value slotBehind(mlir::Value v, const llvm::DenseSet<mlir::Value>& slots) {
  while (v) {
    if (slots.contains(v)) return v;
    auto* def = v.getDefiningOp();
    if (auto d = mlir::dyn_cast_or_null<hlfir::DeclareOp>(def)) {
      for (mlir::Value const r : d->getResults())
        if (slots.contains(r)) return r;
      v = d.getMemref();
    } else if (auto c = mlir::dyn_cast_or_null<fir::ConvertOp>(def)) {
      v = c.getValue();
    } else {
      break;
    }
  }
  return {};
}

/// Unrolls one constant-trip ``fir.do_loop``: forwards the tracked scalar slots (induction mirror and toggle) to their
/// loads and folds constant ``fir.if``.  ``mem`` holds the current value of each tracked slot.
struct UnrollCloner {
  mlir::OpBuilder& b;
  mlir::IRMapping& vmap;
  llvm::DenseMap<mlir::Value, mlir::Value>& mem;
  const llvm::DenseSet<mlir::Value>& tracked;
  const llvm::DenseSet<mlir::Value>& toggles;
  bool failed = false;

  void processBlock(mlir::Block& body) {
    for (mlir::Operation& op : llvm::make_early_inc_range(body)) {
      if (op.hasTrait<mlir::OpTrait::IsTerminator>()) continue;
      processOp(&op);
    }
  }

  void processOp(mlir::Operation* op) {
    // Tracked stores are dropped, their value recorded in ``mem``.
    if (mlir::Value const slot = slotBehind(writtenAddress(op), tracked)) {
      auto st = mlir::dyn_cast<fir::StoreOp>(op);
      mem[slot] = vmap.lookupOrDefault(st ? st.getValue() : mlir::cast<hlfir::AssignOp>(op).getRhs());
      return;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(op)) {
      auto it = mem.find(slotBehind(ld.getMemref(), tracked));
      if (it != mem.end()) {
        vmap.map(ld.getResult(), it->second);
        return;
      }
    }
    if (auto iff = mlir::dyn_cast<fir::IfOp>(op)) {
      auto cond = vmap.lookupOrDefault(iff.getCondition());
      if (auto taken = evalCmpi(cond)) {
        mlir::Region& reg = *taken ? iff.getThenRegion() : iff.getElseRegion();
        if (!reg.empty()) {
          processBlock(reg.front());
          if (iff.getNumResults() > 0) {
            auto* term = reg.front().getTerminator();
            for (auto [res, y] : llvm::zip(iff.getResults(), term->getOperands()))
              vmap.map(res, vmap.lookupOrDefault(y));
          }
        }
        return;
      }
    }
    // A toggle written under a runtime condition or an inner loop has no value to substitute.
    if (op->getNumRegions() > 0 && writesToggle(op)) {
      failed = true;
      return;
    }
    if (mlir::isa<fir::IfOp>(op)) {
      // A bulk clone copies nested loads of tracked slots verbatim, but their stores were dropped, so they would read
      // never-written slots (a free symbol, e.g. ``istep`` in ICON ``solve_nh``).  Write the values back first.
      spillTrackedSlots(op->getLoc());
    }
    // Rebuilt, so tracked loads inside resolve.
    if (auto loop = mlir::dyn_cast<fir::DoLoopOp>(op)) {
      cloneNestedLoop(loop);
      return;
    }
    b.clone(*op, vmap);
  }

  /// Report the first write to a toggle inside ``op``.
  bool writesToggle(mlir::Operation* op) const {
    return op
        ->walk([&](mlir::Operation* inner) {
          mlir::Value const slot = slotBehind(writtenAddress(inner), toggles);
          if (!slot) return mlir::WalkResult::advance();
          auto decl = slot.getDefiningOp<hlfir::DeclareOp>();
          std::string const uniq = decl ? decl.getUniqName().str() : std::string();
          inner->emitError("hlfir-eliminate-double-buffer-toggle: the time-level index ``")
              << uniq.substr(uniq.rfind('E') + 1)
              << "`` is reassigned under a runtime condition or in an inner loop, which is not supported";
          return mlir::WalkResult::interrupt();
        })
        .wasInterrupted();
  }

  void cloneNestedLoop(fir::DoLoopOp loop) {
    auto lb = vmap.lookupOrDefault(loop.getLowerBound());
    auto ub = vmap.lookupOrDefault(loop.getUpperBound());
    auto st = vmap.lookupOrDefault(loop.getStep());
    llvm::SmallVector<mlir::Value> init;
    for (auto v : loop.getInitArgs()) init.push_back(vmap.lookupOrDefault(v));
    bool const unordered = loop.getUnordered().value_or(false);
    bool const finalVal = loop.getFinalValue().has_value();
    auto nl = b.create<fir::DoLoopOp>(loop.getLoc(), lb, ub, st, unordered, finalVal, init);
    auto& ob = loop.getRegion().front();
    auto& nb = nl.getRegion().front();
    for (auto [o, n] : llvm::zip(ob.getArguments(), nb.getArguments())) vmap.map(o, n);
    mlir::OpBuilder::InsertionGuard const g(b);
    // The builder adds a terminator only without iter args.
    mlir::Operation* nterm = nb.empty() ? nullptr : nb.getTerminator();
    if (nterm)
      b.setInsertionPoint(nterm);
    else
      b.setInsertionPointToEnd(&nb);
    processBlock(ob);
    llvm::SmallVector<mlir::Value> res;
    for (auto v : ob.getTerminator()->getOperands()) res.push_back(vmap.lookupOrDefault(v));
    if (nterm)
      nterm->setOperands(res);
    else
      b.create<fir::ResultOp>(loop.getLoc(), res);
    for (auto [o, n] : llvm::zip(loop.getResults(), nl.getResults())) vmap.map(o, n);
  }

  void spillTrackedSlots(mlir::Location loc) {
    for (auto& kv : mem)
      if (kv.second) b.create<fir::StoreOp>(loc, kv.second, kv.first);
  }
};

struct EliminateDoubleBufferTogglePass
    : public mlir::PassWrapper<EliminateDoubleBufferTogglePass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EliminateDoubleBufferTogglePass)

  llvm::StringRef getArgument() const final { return "hlfir-eliminate-double-buffer-toggle"; }
  llvm::StringRef getDescription() const final {
    return "Unroll the constant-trip loop that reassigns a double-buffer "
           "time-level toggle (ICON solve_nh's `nvar = nnow`/`nvar = nnew`) and "
           "substitute the toggle away, leaving only the stable time-level "
           "symbols for the static double-buffer split.";
  }

  /// Stored to directly or through designates.
  static bool addressIsStored(mlir::Value slot) {
    for (auto* u : slot.getUsers()) {
      if (isStoreTo(u, slot)) return true;
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
        if (dg.getMemref() == slot && addressIsStored(dg.getResult())) return true;
      }
    }
    return false;
  }

  /// The scalar slot an element index is loaded from.
  static mlir::Value indexSlot(mlir::Value idx) {
    idx = peelFirConverts(idx);
    if (auto ld = idx.getDefiningOp<fir::LoadOp>()) {
      mlir::Value m = ld.getMemref();
      while (auto dg = m.getDefiningOp<hlfir::DesignateOp>()) m = dg.getMemref();
      return m;
    }
    return {};
  }

  void runOnOperation() override {
    getOperation().walk([&](mlir::func::FuncOp func) {
      if (func.isExternal()) return;
      runOnFunc(func);
    });
  }

  /// Root and member path of an array-of-records element access (``p%prog(idx)`` -> ``p``, ["prog"]), null root for
  /// any other chain.
  static std::pair<mlir::Value, llvm::SmallVector<std::string>> traceRootPath(hlfir::DesignateOp elemDg) {
    auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(elemDg.getMemref().getDefiningOp());
    if (!ld) return {{}, {}};
    llvm::SmallVector<std::string> path;
    mlir::Value v = ld.getMemref();
    while (auto md = v.getDefiningOp<hlfir::DesignateOp>()) {
      auto comp = md.getComponentAttr();
      if (!comp) break;
      path.push_back(comp.getValue().str());
      v = md.getMemref();
    }
    std::reverse(path.begin(), path.end());
    return {v, path};
  }

  void runOnFunc(mlir::func::FuncOp func) {
    // Group the element accesses of arrays of records by (root, member path).  Only >= 2 distinct index slots make a
    // double buffer (the split's gate).
    std::map<std::pair<void*, llvm::SmallVector<std::string>>, llvm::DenseSet<mlir::Value>> slotsPerGroup;
    func.walk([&](hlfir::DesignateOp dg) {
      if (dg.getComponentAttr()) return;
      if (dg.getIndices().size() != 1) return;
      auto refTy = mlir::dyn_cast<fir::ReferenceType>(dg.getResult().getType());
      if (!refTy || !mlir::isa<fir::RecordType>(refTy.getEleTy())) return;
      mlir::Value const slot = indexSlot(dg.getIndices()[0]);
      if (!slot) return;
      auto [root, path] = traceRootPath(dg);
      if (!root) return;
      slotsPerGroup[{root.getAsOpaquePointer(), path}].insert(slot);
    });

    // A toggle is such a slot reassigned in the kernel.
    llvm::DenseSet<mlir::Value> toggleSlots;
    for (auto& [key, slots] : slotsPerGroup) {
      if (slots.size() < 2) continue;
      for (mlir::Value const slot : slots)
        if (addressIsStored(slot)) toggleSlots.insert(slot);
    }
    if (toggleSlots.empty()) return;

    // Unroll the loop around each store to a toggle, once.
    llvm::DenseSet<mlir::Operation*> doneLoops;
    for (mlir::Value const slot : toggleSlots) {
      for (auto* u : llvm::to_vector(slot.getUsers())) {
        if (!isStoreTo(u, slot)) continue;
        auto loop = u->getParentOfType<fir::DoLoopOp>();
        if (!loop || doneLoops.contains(loop)) continue;
        doneLoops.insert(loop);
        unrollLoop(loop, toggleSlots);
      }
    }
  }

  void unrollLoop(fir::DoLoopOp loop, const llvm::DenseSet<mlir::Value>& toggleSlots) {
    auto lo = foldConstIntMinimal(loop.getLowerBound());
    auto hi = foldConstIntMinimal(loop.getUpperBound());
    auto step = foldConstIntMinimal(loop.getStep());
    if (!lo || !hi || !step || *step == 0) {
      loop.emitError(
          "double-buffer toggle is reassigned inside a loop whose "
          "trip count is not a compile-time constant; cannot unroll "
          "to substitute the toggle.  Keep the time-level rotation "
          "in the driver, outside the extracted kernel.");
      signalPassFailure();
      return;
    }
    int64_t const trips = (*step > 0) ? (((*hi - *lo) / *step) + 1) : (((*lo - *hi) / (-*step)) + 1);
    if (trips < 1 || trips > 64) return;  // degenerate / runaway guard

    // Also track the induction mirrors (slots stored from a block arg).
    llvm::DenseSet<mlir::Value> tracked = toggleSlots;
    auto& body = loop.getRegion().front();
    for (mlir::Operation& op : body) {
      if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
        mlir::Value const v = peelFirConverts(st.getValue());
        if (llvm::is_contained(body.getArguments(), v)) tracked.insert(st.getMemref());
      }
    }

    // Block args are [induction, iterArgs...].  Only the iter args, the last terminator operands, are threaded.
    unsigned const numIters = loop.getInitArgs().size();
    mlir::OpBuilder b(loop);
    llvm::SmallVector<mlir::Value> iterVals(loop.getInitArgs().begin(), loop.getInitArgs().end());
    llvm::SmallVector<mlir::Value> finalResults;
    for (int64_t t = 0; t < trips; ++t) {
      int64_t const ivVal = *lo + (t * *step);
      mlir::IRMapping vmap;
      auto ivConst = b.create<mlir::arith::ConstantIndexOp>(loop.getLoc(), ivVal);
      vmap.map(body.getArgument(0), ivConst);
      for (unsigned k = 0; k < numIters; ++k) vmap.map(body.getArgument(k + 1), iterVals[k]);

      llvm::DenseMap<mlir::Value, mlir::Value> mem;
      UnrollCloner cloner{b, vmap, mem, tracked, toggleSlots};
      cloner.processBlock(body);
      if (cloner.failed) {
        signalPassFailure();
        return;
      }
      auto* term = body.getTerminator();
      llvm::SmallVector<mlir::Value> yields;
      for (auto v : term->getOperands()) yields.push_back(vmap.lookupOrDefault(v));
      iterVals.assign(yields.end() - numIters, yields.end());
      finalResults = yields;
    }
    for (auto [res, val] : llvm::zip(loop.getResults(), finalResults)) res.replaceAllUsesWith(val);
    loop.erase();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createEliminateDoubleBufferTogglePass() {
  return std::make_unique<EliminateDoubleBufferTogglePass>();
}

}  // namespace hlfir_bridge
