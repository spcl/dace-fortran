// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces hlfir.region_assign to a vector-subscripted destination (d(cols) = src) by a DO loop.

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
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The ``hlfir.elemental_addr`` of a vector-subscripted destination, null for a plain assignment.
hlfir::ElementalAddrOp findElementalAddr(hlfir::RegionAssignOp op) {
  auto addrs = op.getLhsRegion().getOps<hlfir::ElementalAddrOp>();
  return addrs.empty() ? hlfir::ElementalAddrOp{} : *addrs.begin();
}

struct ExpandVectorSubscriptScatterPass
    : public mlir::PassWrapper<ExpandVectorSubscriptScatterPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandVectorSubscriptScatterPass)

  llvm::StringRef getArgument() const final { return "hlfir-expand-vector-subscript-scatter"; }
  llvm::StringRef getDescription() const final {
    return "Replace hlfir.region_assign whose destination region uses "
           "hlfir.elemental_addr (Fortran scatter ``d(cols) = source``) "
           "with an explicit DO loop of per-element scalar assigns.";
  }

  void runOnOperation() override {
    llvm::SmallVector<hlfir::RegionAssignOp, 8> targets;
    getOperation().walk([&](hlfir::RegionAssignOp op) {
      if (findElementalAddr(op)) targets.push_back(op);
    });

    for (auto op : targets)
      if (mlir::failed(rewrite(op))) {
        signalPassFailure();
        return;
      }
  }

 private:
  mlir::LogicalResult rewrite(hlfir::RegionAssignOp op) {
    auto loc = op.getLoc();

    hlfir::ElementalAddrOp eaddr = findElementalAddr(op);

    auto shapeOper = eaddr.getShape();
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeOper.getDefiningOp());
    if (!shapeOp || shapeOp.getExtents().size() != 1) {
      return op.emitError("hlfir-expand-vector-subscript-scatter: rank-")
             << (shapeOp ? shapeOp.getExtents().size() : 0) << " scatter not yet supported (rank-1 only)";
    }
    mlir::Value const extent = shapeOp.getExtents()[0];

    mlir::Value srcVal;
    for (auto& block : op.getRhsRegion())
      for (auto& inner : block)
        if (auto y = mlir::dyn_cast<hlfir::YieldOp>(inner)) srcVal = y.getEntity();
    if (!srcVal) {
      return op.emitError("hlfir-expand-vector-subscript-scatter: source region has no yield");
    }
    // The source is an array behind ref / box wrappers, an ``hlfir.expr`` (a gather consumed by the scatter) or a
    // scalar broadcast to every element.
    bool srcIsExpr = false;
    bool srcIsScalar = false;
    mlir::Type eleTy;
    auto peelToSeq = [](mlir::Type t) -> fir::SequenceType {
      for (int i = 0; i < 8; ++i) {
        if (auto s = mlir::dyn_cast<fir::SequenceType>(t)) return s;
        if (auto r = mlir::dyn_cast<fir::ReferenceType>(t)) {
          t = r.getEleTy();
          continue;
        }
        if (auto bx = mlir::dyn_cast<fir::BoxType>(t)) {
          t = bx.getEleTy();
          continue;
        }
        if (auto hp = mlir::dyn_cast<fir::HeapType>(t)) {
          t = hp.getEleTy();
          continue;
        }
        if (auto pt = mlir::dyn_cast<fir::PointerType>(t)) {
          t = pt.getEleTy();
          continue;
        }
        break;
      }
      return {};
    };
    if (auto seqTy = peelToSeq(srcVal.getType())) {
      eleTy = seqTy.getEleTy();
    } else if (auto exprTy = mlir::dyn_cast<hlfir::ExprType>(srcVal.getType())) {
      srcIsExpr = true;
      eleTy = exprTy.getElementType();
    } else if (!mlir::isa<fir::ReferenceType, fir::BoxType, fir::HeapType, fir::PointerType>(srcVal.getType())) {
      // Fortran evaluates a scalar RHS once.
      srcIsScalar = true;
      eleTy = srcVal.getType();
    } else {
      return op.emitError("hlfir-expand-vector-subscript-scatter: unsupported source type ")
             << srcVal.getType() << " (expected fir.ref/fir.box/fir.heap/fir.ptr of fir.array, hlfir.expr, or scalar)";
    }

    mlir::OpBuilder b(op);
    mlir::IRMapping map;

    // Clone both regions' ops ahead of the loops, ``map`` resolving cloned uses inside them.
    for (auto& inner : op.getRhsRegion().front()) {
      if (mlir::isa<hlfir::YieldOp>(inner)) break;
      b.clone(inner, map);
    }
    auto& lhsBlock = op.getLhsRegion().front();
    for (auto& inner : lhsBlock) {
      if (mlir::isa<hlfir::ElementalAddrOp>(inner)) break;
      b.clone(inner, map);
    }

    mlir::Value const mappedExtent = map.lookupOrDefault(extent);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1));

    // Fortran evaluates the RHS before writing the LHS, so a gather that reads the destination itself
    // (``a(wr) = a(rd)``) goes through a temporary ``<dst>_scatter_<id>``.  Distinct names are assumed not to alias.
    mlir::Value srcRefBase;
    hlfir::DeclareOp lhsRoot;
    for (auto& inner : eaddr.getBody().front())
      if (auto y = mlir::dyn_cast<hlfir::YieldOp>(inner)) {
        lhsRoot = traceToRootDeclare(y.getEntity());
        break;
      }
    // The source root is traced from the element VALUE, which keeps the index array off the chain whatever flang
    // hoists.  Without an element terminator, take the first data designate.
    hlfir::DeclareOp rhsRoot;
    if (auto* def = srcVal.getDefiningOp()) {
      if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(def)) {
        auto& region = elem.getRegion();
        if (!region.empty())
          for (auto& inner : region.front())
            if (auto y = mlir::dyn_cast<hlfir::YieldElementOp>(inner)) {
              rhsRoot = traceToRootDeclare(y.getElementValue());
              break;
            }
        if (!rhsRoot)
          elem.walk([&](hlfir::DesignateOp dg) {
            if (rhsRoot) return;
            if (auto r = traceToRootDeclare(dg.getMemref())) rhsRoot = r;
          });
      } else {
        rhsRoot = traceToRootDeclare(srcVal);
      }
    }
    bool const aliases = lhsRoot && rhsRoot && lhsRoot == rhsRoot;
    if (srcIsExpr && aliases) {
      std::string dstName = "expr";
      if (lhsRoot) {
        auto const un = lhsRoot.getUniqName().str();
        dstName = un.substr(un.rfind('E') + 1);  // npos + 1 == 0
      }
      // Shape from the cloned extent: ``shapeOper`` lives in the region about to be erased.
      std::optional<int64_t> staticExt;
      if (auto cstExt = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(extent.getDefiningOp()))
        if (auto a = mlir::dyn_cast<mlir::IntegerAttr>(cstExt.getValue())) staticExt = a.getInt();
      int64_t const typeExt = staticExt.value_or(fir::SequenceType::getUnknownExtent());
      auto seqTy = fir::SequenceType::get({typeExt}, eleTy);
      fir::AllocaOp alloca;
      if (staticExt.has_value()) {
        alloca = b.create<fir::AllocaOp>(loc, seqTy);
      } else {
        alloca = b.create<fir::AllocaOp>(loc, seqTy, /*uniqName=*/llvm::StringRef{},
                                         /*bindcName=*/llvm::StringRef{},
                                         /*typeparams=*/mlir::ValueRange{},
                                         /*shape=*/mlir::ValueRange{mappedExtent});
      }
      std::string const uniqName =
          "_QF" + enclosingScopeName(op) + "E" + dstName + "_scatter_" + std::to_string(scatterCounter++);
      auto newShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{mappedExtent});
      hlfir::DeclareOp declOp;
      if (staticExt.has_value()) {
        declOp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, newShape.getResult());
      } else {
        auto refTy = fir::ReferenceType::get(seqTy);
        auto boxTy = fir::BoxType::get(seqTy);
        declOp = hlfir_bridge::createDeclare(b, loc, /*resultType0=*/boxTy, /*resultType1=*/refTy,
                                             /*memref=*/alloca.getResult(),
                                             /*shape=*/newShape.getResult(),
                                             /*typeparams=*/mlir::ValueRange{},
                                             /*uniqName=*/b.getStringAttr(uniqName));
      }
      srcRefBase = declOp.getResult(0);

      auto gloop = b.create<fir::DoLoopOp>(loc, c1, mappedExtent, c1,
                                           /*unordered=*/false,
                                           /*finalCountValue=*/false);
      {
        mlir::OpBuilder::InsertionGuard const gg(b);
        b.setInsertionPointToStart(gloop.getBody());
        mlir::Value const giv = gloop.getInductionVar();
        mlir::Value const mappedSrc = map.lookupOrDefault(srcVal);
        auto applied = b.create<hlfir::ApplyOp>(loc, eleTy, mappedSrc, mlir::ValueRange{giv},
                                                /*typeparams=*/mlir::ValueRange{});
        auto dst = b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(eleTy), srcRefBase, mlir::ValueRange{giv});
        b.create<hlfir::AssignOp>(loc, applied.getResult(), dst.getResult());
      }
    } else {
      // No temp: a source section computed inside the cloned rhs region resolves through ``map``.
      srcRefBase = map.lookupOrDefault(srcVal);
    }

    auto sloop = b.create<fir::DoLoopOp>(loc, c1, mappedExtent, c1,
                                         /*unordered=*/false,
                                         /*finalCountValue=*/false);
    b.setInsertionPointToStart(sloop.getBody());
    mlir::Value const iv = sloop.getInductionVar();

    bool const readByApply = srcIsExpr && !aliases;
    mlir::Value srcLoadVal;
    if (srcIsScalar) {
      srcLoadVal = map.lookupOrDefault(srcVal);
    } else if (readByApply) {
      mlir::Value const mappedSrc = map.lookupOrDefault(srcVal);
      auto applied = b.create<hlfir::ApplyOp>(loc, eleTy, mappedSrc, mlir::ValueRange{iv},
                                              /*typeparams=*/mlir::ValueRange{});
      srcLoadVal = applied.getResult();
    } else {
      auto srcAddr =
          b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(eleTy), srcRefBase, mlir::ValueRange{iv});
      srcLoadVal = b.create<fir::LoadOp>(loc, srcAddr.getResult()).getResult();
    }

    auto& eblock = eaddr.getBody().front();
    map.map(eblock.getArgument(0), iv);
    mlir::Value destAddr;
    for (auto& inner : eblock) {
      if (auto y = mlir::dyn_cast<hlfir::YieldOp>(inner)) {
        destAddr = map.lookupOrDefault(y.getEntity());
        break;
      }
      b.clone(inner, map);
    }
    if (!destAddr) {
      return op.emitError(
          "hlfir-expand-vector-subscript-scatter: could not capture "
          "destination "
          "address from elemental_addr body");
    }
    b.create<hlfir::AssignOp>(loc, srcLoadVal, destAddr);

    op.erase();
    return mlir::success();
  }

  unsigned scatterCounter = 0;
};

}  // namespace

std::unique_ptr<mlir::Pass> createExpandVectorSubscriptScatterPass() {
  return std::make_unique<ExpandVectorSubscriptScatterPass>();
}

}  // namespace hlfir_bridge
