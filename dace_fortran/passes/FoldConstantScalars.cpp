// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces the loads of a scalar alloca that has one dominating constant store by the constant.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The value of an integer expression of constants: ``SIZE`` of a fixed-extent section reaches the stored value through
/// index converts, ``max(ext, 0)`` and ``+ 1 - 1``.
std::optional<int64_t> evalInt(mlir::Value v, int depth = 0) {
  if (!v || depth > 16 || !v.getType().isIntOrIndex()) return std::nullopt;
  auto* d = v.getDefiningOp();
  if (!d) return std::nullopt;
  if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return ia.getInt();
    return std::nullopt;
  }
  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) return evalInt(cv.getValue(), depth + 1);
  if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(d)) {
    auto cmp = sel.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
    if (!cmp) return std::nullopt;
    auto a = evalInt(cmp.getLhs(), depth + 1), b = evalInt(cmp.getRhs(), depth + 1);
    if (!a || !b) return std::nullopt;
    auto const taken = evalSignedCmp(cmp.getPredicate(), *a, *b);
    if (!taken) return std::nullopt;
    return evalInt(*taken ? sel.getTrueValue() : sel.getFalseValue(), depth + 1);
  }
  if (!mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::DivSIOp>(d))
    return std::nullopt;
  auto a = evalInt(d->getOperand(0), depth + 1), b = evalInt(d->getOperand(1), depth + 1);
  if (!a || !b) return std::nullopt;
  if (mlir::isa<mlir::arith::AddIOp>(d)) return *a + *b;
  if (mlir::isa<mlir::arith::SubIOp>(d)) return *a - *b;
  if (mlir::isa<mlir::arith::MulIOp>(d)) return *a * *b;
  if (*b == 0) return std::nullopt;
  return *a / *b;
}

/// Collect the loads and writes of a scalar alloca through declare / convert wrappers.  False on any other user.
bool collectMemoryUsers(mlir::Value v, llvm::SmallVectorImpl<fir::LoadOp>& loads,
                        llvm::SmallVectorImpl<fir::StoreOp>& stores, llvm::SmallVectorImpl<hlfir::AssignOp>& assigns) {
  for (auto* u : v.getUsers()) {
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
      for (mlir::Value const r : decl.getResults()) {
        if (!collectMemoryUsers(r, loads, stores, assigns)) return false;
      }
      continue;
    }
    if (auto conv = mlir::dyn_cast<fir::ConvertOp>(u)) {
      if (!collectMemoryUsers(conv.getResult(), loads, stores, assigns)) return false;
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) {
      loads.push_back(ld);
      continue;
    }
    if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) {
      stores.push_back(st);
      continue;
    }
    if (auto as = mlir::dyn_cast<hlfir::AssignOp>(u)) {
      mlir::Type const rhsTy = as.getRhs().getType();
      if (mlir::isa<mlir::IntegerType, mlir::FloatType, fir::LogicalType>(rhsTy)) {
        assigns.push_back(as);
        continue;
      }
      return false;
    }
    // Any other user (fir.call by reference, address_of, ...) is unsafe.
    return false;
  }
  return true;
}

struct FoldConstantScalarsPass
    : public mlir::PassWrapper<FoldConstantScalarsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldConstantScalarsPass)

  llvm::StringRef getArgument() const final { return "hlfir-fold-constant-scalars"; }
  llvm::StringRef getDescription() const final {
    return "Promote scalar stack variables with a single constant store to "
           "SSA constants so downstream SCCP can fold their uses.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    bool changed = false;

    module.walk([&](mlir::func::FuncOp func) {
      if (func.isExternal()) return;

      llvm::SmallVector<fir::AllocaOp> allocas;
      func.walk([&](fir::AllocaOp a) {
        mlir::Type const t = a.getAllocatedType();
        if (mlir::isa<mlir::IntegerType, mlir::FloatType, fir::LogicalType>(t)) {
          allocas.push_back(a);
        }
      });

      mlir::DominanceInfo const dom(func);

      for (auto alloca : allocas) {
        mlir::Value const base = alloca.getResult();
        llvm::SmallVector<fir::LoadOp, 4> loads;
        llvm::SmallVector<fir::StoreOp, 1> stores;
        llvm::SmallVector<hlfir::AssignOp, 1> assigns;
        if (!collectMemoryUsers(base, loads, stores, assigns)) continue;
        if (stores.size() + assigns.size() != 1) continue;
        if (loads.empty()) continue;

        mlir::Operation* const writeOp =
            stores.empty() ? assigns.front().getOperation() : stores.front().getOperation();
        mlir::Value stored = stores.empty() ? assigns.front().getRhs() : stores.front().getValue();
        if (!peelFirConverts(stored).getDefiningOp<mlir::arith::ConstantOp>()) {
          auto value = evalInt(stored);
          if (!value || !mlir::isa<mlir::IntegerType>(stored.getType())) continue;
          mlir::OpBuilder b(writeOp);
          stored = b.create<mlir::arith::ConstantOp>(writeOp->getLoc(), stored.getType(),
                                                     b.getIntegerAttr(stored.getType(), *value));
        }

        if (!llvm::all_of(loads, [&](fir::LoadOp ld) { return dom.dominates(writeOp, ld); })) continue;

        for (auto ld : loads) {
          ld.replaceAllUsesWith(stored);
          ld->erase();
          changed = true;
        }
        writeOp->erase();

        // Drop the now-dead alloca / declare wrappers.
        for (auto* u : llvm::make_early_inc_range(base.getUsers()))
          if (u->use_empty()) u->erase();
        if (alloca->use_empty()) alloca->erase();
      }
    });

    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createFoldConstantScalarsPass() { return std::make_unique<FoldConstantScalarsPass>(); }

}  // namespace hlfir_bridge
