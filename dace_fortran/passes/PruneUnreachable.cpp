// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Erases dispatch-table bindings no entry-reachable fir.dispatch invokes, so symbol-dce drops their procedures.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

struct PruneUnreachablePass : public mlir::PassWrapper<PruneUnreachablePass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PruneUnreachablePass)

  llvm::StringRef getArgument() const final { return "hlfir-prune-unreachable"; }
  llvm::StringRef getDescription() const final {
    return "Erase dispatch-table (fir.dt_entry) bindings the entry never "
           "dynamically invokes, so symbol-dce can drop the unreachable "
           "(often polymorphic) procedure clusters a merged USE-closure "
           "drags in.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    // Index functions by symbol name; gather the public functions as roots
    // (``set_entry_symbol`` leaves only the entry public, but seeding from
    // every public function is correct regardless of whether it ran).
    llvm::StringMap<mlir::func::FuncOp> bySym;
    llvm::SmallVector<mlir::func::FuncOp, 8> roots;
    module.walk([&](mlir::func::FuncOp f) {
      bySym[f.getSymName()] = f;
      if (!f.isDeclaration() && mlir::SymbolTable::getSymbolVisibility(f) == mlir::SymbolTable::Visibility::Public)
        roots.push_back(f);
    });
    if (roots.empty()) return;  // no entry point to anchor reachability

    auto funcForRef = [&](mlir::SymbolRefAttr r) -> mlir::func::FuncOp {
      auto it = bySym.find(r.getLeafReference().getValue());
      return it == bySym.end() ? mlir::func::FuncOp() : it->second;
    };

    // BFS the reachable functions and record the dispatch methods reachable
    // code can invoke.  We do NOT follow a dispatch into its bindings: that
    // would pull in whole OOP clusters (the receiver type's bound procedures
    // and everything they transitively reference) that the entry's direct call
    // graph never executes.  Recording the method only keeps that dispatch's
    // own table entries below, so ``fir-polymorphic-op`` can still devirtualise
    // a monomorphic dispatch (and ``hlfir-reject-polymorphism`` reject a truly
    // runtime one with a clear error).
    llvm::SmallPtrSet<mlir::Operation*, 32> reachable;
    llvm::StringSet<> reachedMethods;
    llvm::SmallVector<mlir::func::FuncOp, 64> work(roots.begin(), roots.end());
    auto enqueue = [&](mlir::func::FuncOp f) {
      if (f && !reachable.contains(f.getOperation())) work.push_back(f);
    };
    while (!work.empty()) {
      mlir::func::FuncOp f = work.pop_back_val();
      if (!reachable.insert(f.getOperation()).second) continue;
      f.walk([&](mlir::Operation* op) {
        // Walk direct-call edges only.  This set exists solely to collect the
        // methods reachable ``fir.dispatch`` ops invoke, so it must stay tight:
        // following ``fir.address_of`` would drag in whole OOP infrastructure
        // clusters whose own ``fir.dispatch`` ops re-mark their methods
        // reached, keeping the dispatch tables alive and defeating the prune.
        // The trade-off is that a procedure reached only as a proc-pointer
        // value
        // (``fir.address_of`` + indirect call) is not scanned for the methods
        // it dispatches; should it dispatch one whose binding is then pruned,
        // ``fir-polymorphic-op`` / ``hlfir-reject-polymorphism`` surface it as
        // a clear error rather than a miscompile.  No reachable dispatch
        // observed so far depends on such a binding.
        if (auto c = mlir::dyn_cast<fir::CallOp>(op)) {
          if (auto callee = c.getCallee()) enqueue(funcForRef(*callee));
        } else if (auto fc = mlir::dyn_cast<mlir::func::CallOp>(op)) {
          auto it = bySym.find(fc.getCallee());
          if (it != bySym.end()) enqueue(it->second);
        } else if (auto d = mlir::dyn_cast<fir::DispatchOp>(op)) {
          reachedMethods.insert(d.getMethod());
        }
      });
    }

    // Erase dispatch-table bindings whose method no reachable dispatch invokes:
    // that removes the hold on the unreachable bound procedures so the
    // following symbol-dce can drop the dead clusters.  Keeping the data layout
    // of every ``fir.type_info`` intact -- only its dispatch entries shrink.
    llvm::SmallVector<fir::DTEntryOp, 16> dead;
    module.walk([&](fir::DTEntryOp e) {
      if (!reachedMethods.contains(e.getMethod())) dead.push_back(e);
    });
    for (auto e : dead) e.erase();

    // Privatise the compiler-generated ``linkonce_odr`` RTTI globals (per-type
    // binding-table vtables ``E.v.<type>``, descriptors ``E.dt.``, components
    // ``E.c.``, ...).  Their ``fir.address_of`` elements are the *other* hold
    // on the unreachable bound procedures, and being non-private they are
    // symbol-dce roots.  ``linkonce_odr`` is flang's "discard if unused"
    // linkage, so privatising lets the following ``symbol-dce`` drop the ones
    // no reachable code references (and only those -- a descriptor the entry's
    // live data uses stays referenced and survives).
    module.walk([&](fir::GlobalOp g) {
      std::optional<llvm::StringRef> link = g.getLinkName();
      if (link && *link == "linkonce_odr")
        mlir::SymbolTable::setSymbolVisibility(g, mlir::SymbolTable::Visibility::Private);
    });
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createPruneUnreachablePass() { return std::make_unique<PruneUnreachablePass>(); }

}  // namespace hlfir_bridge
