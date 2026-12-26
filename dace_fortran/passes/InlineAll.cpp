// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Inlines every call into the public entry functions, round by round, and erases absorbed private helpers.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/InliningUtils.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "inline-all"

namespace hlfir_bridge {

namespace {

/// Allows every callable into every call site.  The transformation hooks stay with the dialect interfaces Flang
/// registers: overriding them can corrupt the IR.
struct AggressiveInlinerInterface : public mlir::InlinerInterface {
  using mlir::InlinerInterface::InlinerInterface;

  bool isLegalToInline(mlir::Operation* /*call*/, mlir::Operation* /*callable*/, bool /*wouldBeCloned*/) const final {
    return true;
  }
  bool isLegalToInline(mlir::Region* /*dest*/, mlir::Region* /*src*/, bool /*wouldBeCloned*/,
                       mlir::IRMapping& /*valueMapping*/) const final {
    return true;
  }
  bool isLegalToInline(mlir::Operation* /*op*/, mlir::Region* /*dest*/, bool /*wouldBeCloned*/,
                       mlir::IRMapping& /*valueMapping*/) const final {
    return true;
  }

  /// The base method dereferences the dialect interface of the inlined block's parent, which is null for ``scf``
  /// bodies (after ``lift-cf-to-scf``).  Those must stay single-block anyway.
  bool allowSingleBlockOptimization(llvm::iterator_range<mlir::Region::iterator> /*inlinedBlocks*/) const final {
    return true;
  }
};

struct InlineAllPass : public mlir::PassWrapper<InlineAllPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineAllPass)

  llvm::StringRef getArgument() const final { return "hlfir-inline-all"; }
  llvm::StringRef getDescription() const final {
    return "Aggressively inline all non-external callees to produce "
           "a flat, single-function representation.";
  }

  /// One sweep over the module, returning the number of calls inlined.  With ``rootsOnly`` only calls in public
  /// functions are inlined; helpers are handled once absorbed into a root.
  static unsigned sweep(mlir::ModuleOp module, mlir::SymbolTable& symTab, bool rootsOnly) {
    unsigned inlined = 0;
    AggressiveInlinerInterface interface(module.getContext());

    llvm::SmallVector<fir::CallOp, 64> calls;
    module.walk([&](fir::CallOp call) {
      if (rootsOnly) {
        auto parent = call->getParentOfType<mlir::func::FuncOp>();
        if (!parent || parent.isPrivate()) return;
      }
      calls.push_back(call);
    });

    for (auto call : calls) {
      // Skip if the op was erased by a previous inlining in this sweep.
      if (!call->getParentOp()) continue;

      auto sym = call.getCallee();
      if (!sym) continue;  // indirect call

      auto callee = symTab.lookup<mlir::func::FuncOp>(sym->getLeafReference());
      if (!callee || callee.isDeclaration()) continue;  // external

      // Splicing a multi-block callee (``errore``, ``finish``: unstructurizable noreturn tail) into an ``scf`` region
      // crashes ``mlir::inlineCall``.  It stays a plain call.
      if (callee.getBody().getBlocks().size() > 1) continue;

      LLVM_DEBUG(llvm::dbgs() << "InlineAll: inlining " << callee.getSymName() << " into "
                              << call->getParentOfType<mlir::func::FuncOp>().getSymName() << "\n");

      // Cloned blocks go BEFORE ``postBlock``.  Inserting at ``inlineBlock`` would demote the caller's entry block and
      // drop its arguments.
      auto cloneCallback = [](mlir::OpBuilder& /*builder*/, mlir::Region* src, mlir::Block* inlineBlock,
                              mlir::Block* postBlock, mlir::IRMapping& mapper, bool shouldClone) {
        if (shouldClone) {
          src->cloneInto(inlineBlock->getParent(), postBlock->getIterator(), mapper);
        } else {
          src->getBlocks().splice(postBlock->getIterator(), src->getBlocks());
        }
      };

      auto result = mlir::inlineCall(interface, cloneCallback, call, callee, &callee.getBody(),
                                     /*shouldCloneInlinedRegion=*/true);

      if (mlir::succeeded(result)) {
        call->erase();
        ++inlined;
      } else {
        LLVM_DEBUG(llvm::dbgs() << "InlineAll: FAILED to inline " << callee.getSymName() << "\n");
      }
    }

    return inlined;
  }

  /// ``symbol-dce`` for functions between rounds, freeing a helper once its last caller has absorbed it.
  static unsigned pruneDeadPrivateFuncs(mlir::ModuleOp module, mlir::SymbolTable& symTab) {
    mlir::SymbolTableCollection collection;
    mlir::SymbolUserMap const users(collection, module);
    llvm::SmallVector<mlir::func::FuncOp, 64> dead;
    for (auto f : module.getOps<mlir::func::FuncOp>())
      if (f.isPrivate() && users.useEmpty(f)) dead.push_back(f);
    for (auto f : dead) symTab.erase(f);
    return dead.size();
  }

  void runOnOperation() override {
    auto module = getOperation();
    mlir::SymbolTable symTab(module);

    // Without a public entry every function is inlined into.
    bool const rootsOnly =
        llvm::any_of(module.getOps<mlir::func::FuncOp>(), [](mlir::func::FuncOp f) { return !f.isPrivate(); });

    // Fixed point, one call level per round.  The cap bounds the call-tree depth.
    unsigned totalInlined = 0;
    for (int round = 0; round < 128; ++round) {
      unsigned const n = sweep(module, symTab, rootsOnly);
      if (n == 0) break;
      totalInlined += n;
      // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores): read only in the LLVM_DEBUG log below.
      unsigned const freed = rootsOnly ? pruneDeadPrivateFuncs(module, symTab) : 0;

      LLVM_DEBUG(llvm::dbgs() << "InlineAll: round " << round << " inlined " << n << " call sites, freed " << freed
                              << " helpers\n");
    }

    LLVM_DEBUG(llvm::dbgs() << "InlineAll: total " << totalInlined << " call sites inlined\n");
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createInlineAllPass() { return std::make_unique<InlineAllPass>(); }

}  // namespace hlfir_bridge
