// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces hlfir.associate of an elemental (vector-subscript gather) by an explicit gather temporary.

#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

struct ExpandVectorSubscriptGatherPass
    : public mlir::PassWrapper<ExpandVectorSubscriptGatherPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandVectorSubscriptGatherPass)

  llvm::StringRef getArgument() const final { return "hlfir-expand-vector-subscript-gather"; }
  llvm::StringRef getDescription() const final {
    return "Replace hlfir.associate of an hlfir.elemental with an "
           "explicit alloca + gather DO loop so the bridge can name "
           "the materialised temp.";
  }

  void runOnOperation() override {
    unsigned counter = 0;
    llvm::SmallVector<hlfir::AssociateOp, 8> elemTargets;
    llvm::SmallVector<hlfir::AssociateOp, 8> scalarTargets;
    getOperation().walk([&](hlfir::AssociateOp op) {
      auto src = op.getSource();
      if (mlir::isa_and_nonnull<hlfir::ElementalOp>(src.getDefiningOp())) {
        elemTargets.push_back(op);
        return;
      }
      // Scalar value-by-reference associate (``call f(s, 0.5d0)``).
      if (mlir::isa<fir::ReferenceType>(op.getResult(0).getType()) && !mlir::isa<hlfir::ExprType>(src.getType())) {
        scalarTargets.push_back(op);
      }
    });

    for (auto assoc : elemTargets)
      if (mlir::failed(rewrite(assoc, counter++))) {
        signalPassFailure();
        return;
      }
    for (auto assoc : scalarTargets) rewriteScalar(assoc, counter++);
  }

  /// Store a by-value scalar into a named local, so the inlined dummy that aliases ``%a#0`` resolves to it.
  static void rewriteScalar(hlfir::AssociateOp assoc, unsigned id) {
    auto loc = assoc.getLoc();
    auto src = assoc.getSource();
    auto refTy = mlir::cast<fir::ReferenceType>(assoc.getResult(0).getType());
    auto eleTy = refTy.getEleTy();

    std::string const uniqName = "_QF" + enclosingScopeName(assoc) + "E__assoc_scalar_" + std::to_string(id);

    mlir::OpBuilder b(assoc);
    auto alloca = b.create<fir::AllocaOp>(loc, eleTy);
    auto declOp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName,
                                             /*shape=*/mlir::Value{});
    b.create<fir::StoreOp>(loc, src, declOp.getResult(0));

    replaceAssociate(assoc, declOp.getResult(0), declOp.getResult(0));
  }

  /// Point an associate's results at ``var`` and ``memref`` (its must-finalise flag at false) and erase it.
  static void replaceAssociate(hlfir::AssociateOp assoc, mlir::Value var, mlir::Value memref) {
    mlir::OpBuilder b(assoc);
    b.setInsertionPointAfter(assoc);
    auto falseI1 = b.create<mlir::arith::ConstantOp>(assoc.getLoc(), b.getBoolAttr(false));
    assoc.getResult(0).replaceAllUsesWith(var);
    assoc.getResult(1).replaceAllUsesWith(memref);
    assoc.getResult(2).replaceAllUsesWith(falseI1.getResult());
    assoc.erase();
  }

 private:
  mlir::LogicalResult rewrite(hlfir::AssociateOp assoc, unsigned id) {
    auto loc = assoc.getLoc();
    auto src = assoc.getSource();
    auto elem = mlir::cast<hlfir::ElementalOp>(src.getDefiningOp());

    auto exprTy = mlir::cast<hlfir::ExprType>(src.getType());
    auto eleTy = exprTy.getElementType();
    auto shapeOper = elem.getShape();
    if (!shapeOper) {
      return assoc.emitError(
          "hlfir-expand-vector-subscript-gather: elemental has no shape "
          "operand  --  cannot determine gather extent");
    }
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeOper.getDefiningOp());
    if (!shapeOp) {
      return assoc.emitError(
          "hlfir-expand-vector-subscript-gather: shape operand is not a "
          "fir.shape op  --  unsupported elemental form");
    }

    // Static extents where constant, else dynamic.
    llvm::SmallVector<mlir::Value, 4> extents(shapeOp.getExtents().begin(), shapeOp.getExtents().end());
    auto const rank = static_cast<unsigned>(extents.size());
    llvm::SmallVector<int64_t, 4> staticExts(rank, fir::SequenceType::getUnknownExtent());
    bool allStatic = true;
    for (unsigned i = 0; i < rank; ++i) {
      auto cstExt = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(extents[i].getDefiningOp());
      if (cstExt)
        if (auto a = mlir::dyn_cast<mlir::IntegerAttr>(cstExt.getValue())) staticExts[i] = a.getInt();
      if (staticExts[i] == fir::SequenceType::getUnknownExtent()) allStatic = false;
    }

    mlir::OpBuilder b(assoc);

    // The temp.  Static shapes are preferred (``extract_vars``' extent fallback).
    auto seqTy = fir::SequenceType::get(staticExts, eleTy);
    fir::AllocaOp alloca;
    if (allStatic) {
      alloca = b.create<fir::AllocaOp>(loc, seqTy);
    } else {
      alloca = b.create<fir::AllocaOp>(loc, seqTy, /*uniqName=*/llvm::StringRef{},
                                       /*bindcName=*/llvm::StringRef{},
                                       /*typeparams=*/mlir::ValueRange{},
                                       /*shape=*/mlir::ValueRange{extents});
    }
    // Named like a flang local after the gathered array (``d_gather_0``), found through the yielded element.
    std::string srcName = "expr";
    for (auto y : elem.getRegion().front().getOps<hlfir::YieldElementOp>()) {
      if (auto dc = traceToRootDeclare(y.getElementValue())) {
        auto const un = dc.getUniqName().str();
        srcName = un.substr(un.rfind('E') + 1);  // npos + 1 == 0
      }
      break;
    }
    std::string const uniqName = "_QF" + enclosingScopeName(assoc) + "E" + srcName + "_gather_" + std::to_string(id);
    // As flang declares assumed shapes: all-static gives ref results, any dynamic extent a box and the raw ref.
    hlfir::DeclareOp declOp;
    auto refTy = fir::ReferenceType::get(seqTy);
    if (allStatic) {
      declOp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, shapeOper);
    } else {
      auto boxTy = fir::BoxType::get(seqTy);
      declOp = hlfir_bridge::createDeclare(b, loc,
                                           /*resultType0=*/boxTy,
                                           /*resultType1=*/refTy,
                                           /*memref=*/alloca.getResult(),
                                           /*shape=*/shapeOper,
                                           /*typeparams=*/mlir::ValueRange{},
                                           /*uniqName=*/b.getStringAttr(uniqName));
    }

    // One nested ``fir.do_loop`` per dim, the body storing the applied element.
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1));
    llvm::SmallVector<mlir::Value, 4> ivs;
    for (unsigned i = 0; i < rank; ++i) {
      auto loop = b.create<fir::DoLoopOp>(loc, c1, extents[i], c1,
                                          /*unordered=*/false,
                                          /*finalCountValue=*/false);
      ivs.push_back(loop.getInductionVar());
      b.setInsertionPointToStart(loop.getBody());
    }
    auto applied = b.create<hlfir::ApplyOp>(loc, eleTy, src, mlir::ValueRange{ivs},
                                            /*typeparams=*/mlir::ValueRange{});
    auto dest =
        b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(eleTy), declOp.getResult(0), mlir::ValueRange{ivs});
    b.create<hlfir::AssignOp>(loc, applied.getResult(), dest.getResult());

    replaceAssociate(assoc, declOp.getResult(0), allStatic ? declOp.getResult(0) : declOp.getResult(1));

    // The temp's lifetime is the SDFG transient's, so end_associate goes.  DCE drops the ``hlfir.destroy``.
    // Clean up cleanup ops that became no-ops.
    getOperation().walk([&](mlir::Operation* op) {
      if (auto endA = mlir::dyn_cast<hlfir::EndAssociateOp>(op)) {
        if (endA.getVar().getDefiningOp() == declOp.getOperation()) endA.erase();
      }
    });
    return mlir::success();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createExpandVectorSubscriptGatherPass() {
  return std::make_unique<ExpandVectorSubscriptGatherPass>();
}

}  // namespace hlfir_bridge
