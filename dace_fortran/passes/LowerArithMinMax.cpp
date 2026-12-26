// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Turns arith.max/min{si,ui} back into arith.cmpi + arith.select, the shape the bridge's extent and bound tracing
// match.  Flang/MLIR 23 emit or fold extent clamps into maxsi.  A no-op before LLVM 23, where arith.maxsi is
// Fortran's own MAX/MIN.  Runs at the start of the pipeline and again after the last canonicalize.

#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

struct LowerArithMinMaxPass : public mlir::PassWrapper<LowerArithMinMaxPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerArithMinMaxPass)

  llvm::StringRef getArgument() const final { return "lower-arith-minmax"; }
  llvm::StringRef getDescription() const final {
    return "Rewrite arith.max/min{si,ui} into arith.cmpi + arith.select, the shape LLVM 22 keeps (LLVM 23 only).";
  }

  void runOnOperation() override {
#if LLVM_VERSION_MAJOR >= 23
    using mlir::arith::CmpIPredicate;
    llvm::SmallVector<mlir::Operation*, 16> ops;
    getOperation().walk([&](mlir::Operation* op) {
      if (mlir::isa<mlir::arith::MaxSIOp, mlir::arith::MinSIOp, mlir::arith::MaxUIOp, mlir::arith::MinUIOp>(op))
        ops.push_back(op);
    });
    for (auto* op : ops) {
      mlir::OpBuilder b(op);
      CmpIPredicate pred = mlir::isa<mlir::arith::MaxSIOp>(op)   ? CmpIPredicate::sgt
                           : mlir::isa<mlir::arith::MinSIOp>(op) ? CmpIPredicate::slt
                           : mlir::isa<mlir::arith::MaxUIOp>(op) ? CmpIPredicate::ugt
                                                                 : CmpIPredicate::ult;
      auto lhs = op->getOperand(0);
      auto rhs = op->getOperand(1);
      auto cmp = b.create<mlir::arith::CmpIOp>(op->getLoc(), pred, lhs, rhs);
      op->getResult(0).replaceAllUsesWith(b.create<mlir::arith::SelectOp>(op->getLoc(), cmp, lhs, rhs));
      op->erase();
    }
#endif
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createLowerArithMinMaxPass() { return std::make_unique<LowerArithMinMaxPass>(); }

}  // namespace hlfir_bridge
