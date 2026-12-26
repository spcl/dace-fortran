// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Classifies module globals as input or mutable and clears the initializer of inputs,
// so sccp cannot fold the loads of a value the caller sets.

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "preserve-mutable-globals"

namespace hlfir_bridge {

namespace {

constexpr unsigned kTraceDepth = 16;

/// The global ``v`` addresses, empty when none.  A write through a designate, a component descriptor load or a box
/// passed to an inlined callee writes the global, matching ``globalIsWritten`` in the bridge.
llvm::StringRef traceToGlobalSym(mlir::Value v) {
  for (unsigned d = 0; d < kTraceDepth && v; ++d) {
    mlir::Operation* def = v.getDefiningOp();
    if (!def) return {};
    if (auto addrOf = mlir::dyn_cast<fir::AddrOfOp>(def)) {
      return addrOf.getSymbol().getRootReference().getValue();
    }
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      v = decl.getMemref();
      continue;
    }
    if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = conv.getValue();
      continue;
    }
    if (auto desig = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      v = desig.getMemref();
      continue;
    }
    if (auto boxAddr = mlir::dyn_cast<fir::BoxAddrOp>(def)) {
      v = boxAddr.getVal();
      continue;
    }
    if (auto load = mlir::dyn_cast<fir::LoadOp>(def)) {
      v = load.getMemref();
      continue;
    }
    if (auto embox = mlir::dyn_cast<fir::EmboxOp>(def)) {
      v = embox.getMemref();
      continue;
    }
    if (auto rebox = mlir::dyn_cast<fir::ReboxOp>(def)) {
      v = rebox.getBox();
      continue;
    }
    return {};
  }
  return {};
}

struct PreserveMutableGlobalsPass
    : public mlir::PassWrapper<PreserveMutableGlobalsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreserveMutableGlobalsPass)

  llvm::StringRef getArgument() const final { return "hlfir-preserve-mutable-globals"; }
  llvm::StringRef getDescription() const final {
    return "Classify fir.global ops as INPUT vs MUTABLE based on whether "
           "the IR writes them; clear init bodies of INPUTs so sccp "
           "cannot fold their loads to the BSS initializer.";
  }

  void runOnOperation() override {
    auto module = getOperation();

    // The inliner emits both fir.store and hlfir.assign.
    llvm::StringSet<> writtenSyms;
    module.walk([&](mlir::Operation* op) {
      mlir::Value target;
      if (auto store = mlir::dyn_cast<fir::StoreOp>(op)) {
        target = store.getMemref();
      } else if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(op)) {
        target = assign.getLhs();
      } else {
        return;
      }
      llvm::StringRef const sym = traceToGlobalSym(target);
      if (!sym.empty()) writtenSyms.insert(sym);
    });

    unsigned clearedInputs = 0;
    unsigned mutableKept = 0;
    unsigned constantKept = 0;
    module.walk([&](fir::GlobalOp g) {
      if (g.getConstant()) {
        ++constantKept;
        return;
      }
      llvm::StringRef const sym = g.getSymName();
      // Routine-local SAVE variables (``_QM<mod>F<func>E<var>``) are no caller input, so their initialiser must bake.
      // flang lowercases identifiers, so any uppercase ``F`` after ``_Q`` marks a function scope.
      if (sym.drop_front(2).contains('F')) {
        ++constantKept;
        return;
      }
      if (writtenSyms.contains(sym)) {
        ++mutableKept;
        return;
      }
      // Input: drop the initializer so sccp has nothing to propagate.  ``common`` linkage keeps it a definition.
      mlir::Region& body = g.getRegion();
      if (!body.empty()) body.getBlocks().clear();
      g.setLinkName(llvm::StringRef("common"));
      ++clearedInputs;
    });

    LLVM_DEBUG(llvm::dbgs() << "PreserveMutableGlobals: cleared " << clearedInputs << " INPUT body(ies); kept "
                            << mutableKept << " MUTABLE + " << constantKept << " constant\n");
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createPreserveMutableGlobalsPass() {
  return std::make_unique<PreserveMutableGlobalsPass>();
}

}  // namespace hlfir_bridge
