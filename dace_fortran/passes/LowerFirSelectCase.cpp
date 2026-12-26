// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Lowers fir.select_case to arith.cmpi and cf.cond_br: mlir::inlineCall crashes on the original op.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The condition of one non-``unit`` case, null for an unknown tag shape.
mlir::Value buildCaseCondition(mlir::OpBuilder& b, mlir::Location loc, mlir::Value selector, mlir::Attribute tag,
                               mlir::ValueRange cmpOps) {
  bool isFloat = mlir::isa<mlir::FloatType>(selector.getType());

  auto cmp = [&](mlir::arith::CmpIPredicate intPred, mlir::arith::CmpFPredicate floatPred, mlir::Value v) {
    return isFloat ? b.create<mlir::arith::CmpFOp>(loc, floatPred, selector, v).getResult()
                   : b.create<mlir::arith::CmpIOp>(loc, intPred, selector, v).getResult();
  };
  using I = mlir::arith::CmpIPredicate;
  using F = mlir::arith::CmpFPredicate;
  auto cmpEq = [&](mlir::Value v) { return cmp(I::eq, F::OEQ, v); };
  auto cmpGe = [&](mlir::Value v) { return cmp(I::sge, F::OGE, v); };
  auto cmpLe = [&](mlir::Value v) { return cmp(I::sle, F::OLE, v); };

  if (mlir::isa<fir::PointIntervalAttr>(tag) && cmpOps.size() == 1) return cmpEq(cmpOps[0]);
  if (mlir::isa<fir::ClosedIntervalAttr>(tag) && cmpOps.size() == 2) {
    mlir::Value const ge = cmpGe(cmpOps[0]);
    mlir::Value const le = cmpLe(cmpOps[1]);
    return b.create<mlir::arith::AndIOp>(loc, ge, le);
  }
  if (mlir::isa<fir::LowerBoundAttr>(tag) && cmpOps.size() == 1) return cmpGe(cmpOps[0]);
  if (mlir::isa<fir::UpperBoundAttr>(tag) && cmpOps.size() == 1) return cmpLe(cmpOps[0]);
  return mlir::Value();
}

/// Rewrite one ``fir.select_case`` into a chain of compare + cond_br blocks.  ``failure()`` on a shape it does not
/// recognise.
mlir::LogicalResult rewriteSelectCase(fir::SelectCaseOp sel) {
  mlir::Location const loc = sel.getLoc();
  auto operands = sel.getOperands();
  mlir::Value const selector = sel.getSelector(operands);
  auto cases = sel.getCases();

  mlir::Block* defaultDest = nullptr;
  llvm::SmallVector<unsigned, 4> nonDefault;
  for (unsigned i = 0; i < cases.size(); ++i) {
    if (mlir::isa<mlir::UnitAttr>(cases[i]))
      defaultDest = sel.getSuccessor(i);
    else
      nonDefault.push_back(i);
  }
  // flang always emits a default.
  if (!defaultDest) return mlir::failure();

  mlir::Block* parentBlock = sel->getBlock();
  mlir::Region* region = parentBlock->getParent();

  // The first check precedes ``sel`` in its block, the later ones get fresh blocks.
  mlir::OpBuilder b(sel);
  mlir::Block* currentCheck = parentBlock;

  for (unsigned k = 0; k < nonDefault.size(); ++k) {
    unsigned const i = nonDefault[k];
    auto tag = cases[i];
    mlir::Block* succ = sel.getSuccessor(i);  // NOLINT(misc-const-correctness): fed to CondBranchOp (mutable Block*)
    auto cmpOps = sel.getCompareOperands(operands, i);
    if (!cmpOps) return mlir::failure();

    b.setInsertionPoint(currentCheck, currentCheck == parentBlock ? sel->getIterator() : currentCheck->end());

    mlir::Value const cond = buildCaseCondition(b, loc, selector, tag, *cmpOps);
    if (!cond) return mlir::failure();

    mlir::Block* failDest = defaultDest;
    // createBlock moves the insertion point, which is reset below.
    if (k != nonDefault.size() - 1) failDest = b.createBlock(region, std::next(currentCheck->getIterator()));

    b.setInsertionPoint(currentCheck, currentCheck == parentBlock ? sel->getIterator() : currentCheck->end());
    b.create<mlir::cf::CondBranchOp>(loc, cond, succ, failDest);

    currentCheck = failDest;
  }

  if (nonDefault.empty()) {
    mlir::OpBuilder bb(sel);
    bb.create<mlir::cf::BranchOp>(loc, defaultDest);
  }

  sel->erase();
  return mlir::success();
}

struct LowerFirSelectCasePass : public mlir::PassWrapper<LowerFirSelectCasePass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerFirSelectCasePass)

  llvm::StringRef getArgument() const final { return "lower-fir-select-case"; }
  llvm::StringRef getDescription() const final {
    return "Lower fir.select_case to arith.cmp + cf.cond_br chains so "
           "downstream inlining (which mishandles fir.select_case's "
           "block-operand remap and segfaults) works on Fortran "
           "programs that use SELECT CASE inside a callee.";
  }

  void runOnOperation() override {
    // Collect first; rewriting mutates the parent block list.
    llvm::SmallVector<fir::SelectCaseOp, 8> ops;
    getOperation().walk([&](fir::SelectCaseOp op) { ops.push_back(op); });
    // A select_case left in place is handled later.
    for (auto sel : ops) (void)rewriteSelectCase(sel);
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createLowerFirSelectCasePass() { return std::make_unique<LowerFirSelectCasePass>(); }

}  // namespace hlfir_bridge
