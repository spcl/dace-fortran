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

    // Every public function is a root (``set_entry_symbol`` leaves only the entry public).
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

    // Collect the methods reachable code dispatches.  A dispatch is not followed into its bindings, which would pull
    // in whole OOP clusters the entry never runs.  Keeping the method's table entries lets ``fir-polymorphic-op``
    // devirtualise it, or ``hlfir-reject-polymorphism`` reject it.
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
        // Direct calls only: following ``fir.address_of`` would reach OOP infrastructure whose own dispatches keep
        // the tables alive.  A binding a proc-pointer-only procedure needs then fails loudly downstream.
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

    // Unused bindings are what hold the unreachable procedures for symbol-dce.
    llvm::SmallVector<fir::DTEntryOp, 16> dead;
    module.walk([&](fir::DTEntryOp e) {
      if (!reachedMethods.contains(e.getMethod())) dead.push_back(e);
    });
    for (auto e : dead) e.erase();

    // The other hold: ``fir.address_of`` in the non-private ``linkonce_odr`` RTTI globals.  Private, symbol-dce drops
    // the unreferenced ones.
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
