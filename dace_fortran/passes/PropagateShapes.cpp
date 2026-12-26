// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Stamps extent names known at the call sites on assumed-shape dummy declares.
// Dimensions on which call sites disagree stay synthetic.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The extents of the shape that described an actual argument at the call site, empty when none is found.
llvm::SmallVector<mlir::Value, 4> traceShapeAtCallSite(mlir::Value actual) {
  mlir::Value v = actual;
  for (int i = 0; i < limits::kShapeWalkDepth && v; ++i) {
    auto* def = v.getDefiningOp();
    if (!def) break;

    if (auto rebox = mlir::dyn_cast<fir::ReboxOp>(def)) {
      if (rebox.getShape()) return extractExtents(rebox.getShape());
      v = rebox.getBox();
      continue;
    }
    if (auto embox = mlir::dyn_cast<fir::EmboxOp>(def)) {
      if (embox.getShape()) return extractExtents(embox.getShape());
      v = embox.getMemref();
      continue;
    }
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      if (decl.getShape()) return extractExtents(decl.getShape());
      // A shape hint alone gives no SSA extents.  A later fixed-point round can.
      return {};
    }
    if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = conv.getValue();
      continue;
    }
    break;
  }
  return {};
}

/// Merge ``fresh`` into an existing hint per dimension: an empty entry takes the other, a disagreement becomes "".
mlir::ArrayAttr mergeHint(mlir::MLIRContext* ctx, mlir::ArrayAttr existing, llvm::ArrayRef<std::string> fresh) {
  llvm::SmallVector<mlir::Attribute, 4> out;
  out.reserve(fresh.size());

  for (size_t i = 0; i < fresh.size(); ++i) {
    llvm::StringRef old;
    if (existing && i < existing.size()) old = mlir::cast<mlir::StringAttr>(existing[i]).getValue();

    llvm::StringRef const neu(fresh[i]);
    llvm::StringRef chosen;
    if (old.empty())
      chosen = neu;
    else if (neu.empty() || old == neu)
      chosen = old;
    else
      chosen = "";

    out.push_back(mlir::StringAttr::get(ctx, chosen));
  }
  return mlir::ArrayAttr::get(ctx, out);
}

struct PropagateShapesPass : public mlir::PassWrapper<PropagateShapesPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PropagateShapesPass)

  llvm::StringRef getArgument() const final { return "hlfir-propagate-shapes"; }
  llvm::StringRef getDescription() const final {
    return "Propagate caller-side extents into assumed-shape "
           "dummy arguments as hlfir_bridge.shape_hint attributes.";
  }

  /// One sweep.  Returns true if it changed any attributes.
  static bool sweep(mlir::ModuleOp module, mlir::SymbolTable& symTab) {
    bool changed = false;
    auto* ctx = module.getContext();

    module.walk([&](fir::CallOp call) {
      auto sym = call.getCallee();
      if (!sym) return;
      auto callee = symTab.lookup<mlir::func::FuncOp>(sym->getLeafReference());
      if (!callee || callee.isExternal()) return;

      auto args = call.getArgs();
      for (unsigned i = 0, e = args.size(); i < e; ++i) {
        if (i >= callee.getNumArguments()) break;
        auto formal = callee.getArgument(i);
        auto decl = firstUser<hlfir::DeclareOp>(formal);  // the dummy's declare
        if (!decl || decl.getShape()) continue;

        auto extents = traceShapeAtCallSite(args[i]);
        if (extents.empty()) continue;

        // Fortran names of the extents, "" where unresolvable.
        llvm::SmallVector<std::string, 4> names;
        names.reserve(extents.size());
        for (auto v : extents) names.push_back(traceToDecl(v));
        if (llvm::all_of(names, [](const std::string& n) { return n.empty(); })) continue;

        auto existing = decl->getAttrOfType<mlir::ArrayAttr>(kShapeHintAttr);
        auto merged = mergeHint(ctx, existing, names);
        if (!existing || existing != merged) {
          decl->setAttr(kShapeHintAttr, merged);
          changed = true;
        }
      }
    });

    return changed;
  }

  void runOnOperation() override {
    auto module = getOperation();
    mlir::SymbolTable symTab(module);

    // Fixed point for transitive propagation, bounded against pathological IR.
    for (int round = 0; round < 16; ++round) {
      if (!sweep(module, symTab)) break;
    }
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createPropagateShapesPass() { return std::make_unique<PropagateShapesPass>(); }

}  // namespace hlfir_bridge
