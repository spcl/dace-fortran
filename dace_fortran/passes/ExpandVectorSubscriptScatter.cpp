// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces hlfir.region_assign to a vector-subscripted destination (d(cols) = src) by a DO loop.

#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseSet.h"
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
#include "passes/lower_bounds.h"

namespace hlfir_bridge {

namespace {

/// The ``hlfir.elemental_addr`` of a vector-subscripted destination, null for a plain assignment.
hlfir::ElementalAddrOp findElementalAddr(hlfir::RegionAssignOp op) {
  auto addrs = op.getLhsRegion().getOps<hlfir::ElementalAddrOp>();
  return addrs.empty() ? hlfir::ElementalAddrOp{} : *addrs.begin();
}

/// The storage a value reads or writes.  Objects are dummies, locals and module variables.  Two of them share memory
/// only when both are reached through a POINTER or TARGET.
struct Storage {
  llvm::DenseSet<const void*> objects;
  bool aliasable = false;
  bool unknown = false;
  /// The component of a record object that an assignment writes (``a`` of ``s%a(i)%b``), null for a whole object.
  mlir::StringAttr component;

  bool mayOverlap(const Storage& other) const {
    return unknown || other.unknown || (aliasable && other.aliasable) ||
           llvm::any_of(objects, [&](const void* o) { return other.objects.contains(o); });
  }

  /// Record ``value`` if it is an object itself, and the POINTER / TARGET marks of its defining op.
  void note(mlir::Value value) {
    auto* const def = value.getDefiningOp();
    if (!def) {
      auto arg = mlir::cast<mlir::BlockArgument>(value);
      if (mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp())) objects.insert(value.getAsOpaquePointer());
      return;
    }
    if (mlir::isa<fir::AllocaOp, fir::AllocMemOp>(def)) objects.insert(value.getAsOpaquePointer());
    if (auto addr = mlir::dyn_cast<fir::AddrOfOp>(def))
      objects.insert(addr.getSymbol().getRootReference().getAsOpaquePointer());
    std::optional<fir::FortranVariableFlagsEnum> flags;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) flags = decl.getFortranAttrs();
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) flags = dg.getFortranAttrs();
    auto const pointerOrTarget = fir::FortranVariableFlagsEnum::pointer | fir::FortranVariableFlagsEnum::target;
    if (flags && bitEnumContainsAny(*flags, pointerOrTarget)) aliasable = true;
    if (auto box = mlir::dyn_cast<fir::BaseBoxType>(value.getType()))
      if (mlir::isa<fir::PointerType>(box.getEleTy())) aliasable = true;
  }
};

/// Whether ``dg`` reads a component of a record in ``written`` other than the one written: distinct storage.
bool readsOtherComponent(hlfir::DesignateOp dg, const Storage& written) {
  if (!dg.getComponentAttr() || !written.component || dg.getComponentAttr() == written.component) return false;
  Storage base;
  for (mlir::Value v = dg.getMemref(); v; v = v.getDefiningOp()->getOperand(0)) {
    base.note(v);
    if (!base.objects.empty()) break;
    auto* const def = v.getDefiningOp();
    // An element of an array of records is still the record itself, a component is not.
    if (auto inner = mlir::dyn_cast_or_null<hlfir::DesignateOp>(def); inner && inner.getComponentAttr()) return false;
    if (!mlir::isa_and_present<hlfir::DesignateOp, hlfir::DeclareOp, fir::LoadOp, fir::ConvertOp, fir::EmboxOp,
                               fir::ReboxOp, fir::BoxAddrOp>(def))
      return false;
  }
  return llvm::any_of(base.objects, [&](const void* o) { return written.objects.contains(o); });
}

/// The reads of an array expression ``source`` that touch, at each position, only the element the scatter writes at
/// that position (``a(idx)`` on the right of ``a(idx) = a(idx) + b``).  Fortran forbids two equal targets in one
/// assignment (F2018 10.2.1.2), so no other position writes that element and the read needs no temporary.
struct ReadsOfWrittenElement {
  llvm::DenseSet<mlir::Value> positions;
  mlir::Value written;
  mlir::Value writtenPosition;

  ReadsOfWrittenElement(mlir::Value source, mlir::Value writtenEntity, mlir::Value position)
      : written(writtenEntity), writtenPosition(position) {
    llvm::SmallVector<hlfir::ElementalOp, 4> work;
    if (auto elemental = source.getDefiningOp<hlfir::ElementalOp>()) work.push_back(elemental);
    while (!work.empty()) {
      auto elemental = work.pop_back_val();
      if (elemental.getIndices().size() != 1 || !positions.insert(elemental.getIndices()[0]).second) continue;
      elemental.walk([&](hlfir::ApplyOp apply) {
        auto inner = apply.getExpr().getDefiningOp<hlfir::ElementalOp>();
        if (inner && llvm::all_of(inner->getUsers(), [&](mlir::Operation* user) { return appliedInPlace(user); }))
          work.push_back(inner);
      });
    }
  }

  bool appliedInPlace(mlir::Operation* user) const {
    if (mlir::isa<hlfir::DestroyOp>(user)) return true;
    auto apply = mlir::dyn_cast<hlfir::ApplyOp>(user);
    return apply && apply.getIndices().size() == 1 && positions.contains(apply.getIndices()[0]);
  }

  bool contains(hlfir::DesignateOp read) const {
    Pairs pairs;
    for (mlir::Value position : positions) pairs.emplace_back(position, writtenPosition);
    return same(read.getResult(), written, pairs);
  }

 private:
  using Pairs = llvm::SmallVector<std::pair<mlir::Value, mlir::Value>, 4>;

  /// Whether ``a`` and ``b`` are one value when the loop positions in ``pairs`` are equal.
  static bool same(mlir::Value a, mlir::Value b, Pairs& pairs) {
    if (a == b || llvm::is_contained(pairs, std::make_pair(a, b))) return true;
    auto* const x = a.getDefiningOp();
    auto* const y = b.getDefiningOp();
    if (!x || !y) return false;
    auto applyX = mlir::dyn_cast<hlfir::ApplyOp>(x);
    auto applyY = mlir::dyn_cast<hlfir::ApplyOp>(y);
    if (applyX && applyY) return sameElement(applyX, applyY, pairs);
    if (x->getNumRegions() != 0 || !(mlir::isa<fir::LoadOp>(x) || mlir::isMemoryEffectFree(x))) return false;
    return mlir::cast<mlir::OpResult>(a).getResultNumber() == mlir::cast<mlir::OpResult>(b).getResultNumber() &&
           mlir::OperationEquivalence::isEquivalentTo(
               x, y, [&](mlir::Value l, mlir::Value r) { return mlir::success(same(l, r, pairs)); },
               /*markEquivalent=*/nullptr, mlir::OperationEquivalence::IgnoreLocations);
  }

  /// Whether two array expressions have one value at the elements ``x`` and ``y`` ask for.
  static bool sameElement(hlfir::ApplyOp x, hlfir::ApplyOp y, Pairs& pairs) {
    auto exprX = x.getExpr().getDefiningOp<hlfir::ElementalOp>();
    auto exprY = y.getExpr().getDefiningOp<hlfir::ElementalOp>();
    if (!exprX || !exprY || x.getIndices().size() != 1 || y.getIndices().size() != 1) return false;
    if (!same(x.getIndices()[0], y.getIndices()[0], pairs)) return false;
    auto yieldX = mlir::dyn_cast<hlfir::YieldElementOp>(exprX.getRegion().front().back());
    auto yieldY = mlir::dyn_cast<hlfir::YieldElementOp>(exprY.getRegion().front().back());
    if (!yieldX || !yieldY) return false;
    pairs.emplace_back(exprX.getIndices()[0], exprY.getIndices()[0]);
    bool const equal = same(yieldX.getElementValue(), yieldY.getElementValue(), pairs);
    pairs.pop_back();
    return equal;
  }
};

/// Everything ``value`` is computed from, index arrays included.  A call may read any variable.  With ``written``, the
/// other components of the record it writes are left out, with ``inPlace`` the reads of the written element itself.
Storage readBy(mlir::Value value, const Storage* written = nullptr, const ReadsOfWrittenElement* inPlace = nullptr) {
  Storage out;
  llvm::SmallVector<mlir::Value, 16> work{value};
  llvm::DenseSet<mlir::Value> seen;
  while (!work.empty()) {
    mlir::Value const v = work.pop_back_val();
    if (!seen.insert(v).second) continue;
    out.note(v);
    auto* const def = v.getDefiningOp();
    // An extent or bound query reads the descriptor, not the data.
    if (!def || mlir::isa<fir::BoxDimsOp>(def)) continue;
    def->walk([&](mlir::Operation* op) {
      if (mlir::isa<fir::CallOp>(op)) out.unknown = true;
      auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op);
      bool const elsewhere =
          dg && ((written && readsOtherComponent(dg, *written)) || (inPlace && inPlace->contains(dg)));
      for (mlir::Value operand : op->getOperands())
        if (!elsewhere || operand != dg.getMemref()) work.push_back(operand);
    });
  }
  return out;
}

/// The object an assignment to ``entity`` writes, following its base only.  Fills ``subscripts`` on the way.
Storage writtenThrough(mlir::Value entity, llvm::SmallVectorImpl<mlir::Value>& subscripts) {
  Storage out;
  for (mlir::Value v = entity; v;) {
    out.note(v);
    auto* const def = v.getDefiningOp();
    if (def && mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp>(def)) return out;
    if (!def && !out.objects.empty()) return out;
    if (!def) break;
    if (!mlir::isa<hlfir::DesignateOp, hlfir::DeclareOp, hlfir::CopyInOp, fir::LoadOp, fir::ConvertOp, fir::EmboxOp,
                   fir::ReboxOp, fir::BoxAddrOp>(def))
      break;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      subscripts.append(dg.getIndices().begin(), dg.getIndices().end());
      // The walk ends at the object, so the last component seen is the outermost one.
      if (dg.getComponentAttr()) out.component = dg.getComponentAttr();
    }
    v = def->getOperand(0);
  }
  out.unknown = true;
  return out;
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
    if (auto seqTy = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(srcVal.getType()))) {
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

    // The element loop copies values, which a record element does not have.
    if (mlir::isa<fir::RecordType>(eleTy)) {
      return op.emitError(
          "hlfir-expand-vector-subscript-scatter: a derived-type array source (TYPE or CLASS) is not supported");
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

    // Fortran evaluates the RHS before writing the LHS, so a source that may share the destination's storage goes
    // through a temporary ``<dst>_scatter_<id>``.
    mlir::Value lhsEntity;
    for (auto& inner : eaddr.getBody().front())
      if (auto y = mlir::dyn_cast<hlfir::YieldOp>(inner)) lhsEntity = y.getEntity();
    if (!lhsEntity) return op.emitError("hlfir-expand-vector-subscript-scatter: destination region has no yield");

    llvm::SmallVector<mlir::Value, 4> subscripts;
    Storage const dst = writtenThrough(lhsEntity, subscripts);
    hlfir::DeclareOp lhsRoot = traceToRootDeclare(lhsEntity);
    std::string dstName = "expr";
    if (lhsRoot) {
      auto const un = lhsRoot.getUniqName().str();
      dstName = un.substr(un.rfind('E') + 1);  // npos + 1 == 0
    }
    for (mlir::Value subscript : subscripts) {
      Storage const read = readBy(subscript, &dst);
      if (llvm::any_of(read.objects, [&](const void* o) { return dst.objects.contains(o); }))
        return op.emitError("hlfir-expand-vector-subscript-scatter: the vector subscript of ``")
               << dstName << "`` reads ``" << dstName << "`` itself, which is not supported";
    }

    /// Element ``position`` of the source ``value``.
    auto element = [&](mlir::Value value, mlir::Value position) -> mlir::Value {
      if (srcIsExpr)
        return b.create<hlfir::ApplyOp>(loc, eleTy, value, mlir::ValueRange{position}, mlir::ValueRange{}).getResult();
      auto const subs = subscriptsAt(b, loc, value, mlir::ValueRange{position});
      auto addr = b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(eleTy), value, mlir::ValueRange{subs});
      return b.create<fir::LoadOp>(loc, addr.getResult()).getResult();
    };

    // A source section computed inside the cloned rhs region resolves through ``map``.
    mlir::Value source = map.lookupOrDefault(srcVal);
    ReadsOfWrittenElement const inPlace(srcVal, lhsEntity, eaddr.getBody().front().getArgument(0));
    bool const needsTemp = dst.mayOverlap(readBy(srcVal, nullptr, &inPlace));
    if (needsTemp && srcIsScalar) {
      // The bridge evaluates a load where its value is used, inside the loop: store the scalar once before it.
      std::string const uniqName =
          "_QF" + enclosingScopeName(op) + "E" + dstName + "_scatter_" + std::to_string(scatterCounter++);
      auto alloca = b.create<fir::AllocaOp>(loc, eleTy);
      auto temp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, /*shape=*/mlir::Value{});
      b.create<hlfir::AssignOp>(loc, source, temp.getResult(0));
      source = b.create<fir::LoadOp>(loc, temp.getResult(0));
    } else if (needsTemp) {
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

      auto gloop = b.create<fir::DoLoopOp>(loc, c1, mappedExtent, c1,
                                           /*unordered=*/false,
                                           /*finalCountValue=*/false);
      {
        mlir::OpBuilder::InsertionGuard const gg(b);
        b.setInsertionPointToStart(gloop.getBody());
        mlir::Value const giv = gloop.getInductionVar();
        mlir::Value const value = element(source, giv);
        auto slot = b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(eleTy), declOp.getResult(0),
                                                 mlir::ValueRange{giv});
        b.create<hlfir::AssignOp>(loc, value, slot.getResult());
      }
      source = declOp.getResult(0);
      srcIsExpr = false;
    }

    auto sloop = b.create<fir::DoLoopOp>(loc, c1, mappedExtent, c1,
                                         /*unordered=*/false,
                                         /*finalCountValue=*/false);
    b.setInsertionPointToStart(sloop.getBody());
    mlir::Value const iv = sloop.getInductionVar();
    mlir::Value const srcLoadVal = srcIsScalar ? source : element(source, iv);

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
