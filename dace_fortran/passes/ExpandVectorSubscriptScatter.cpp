// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// ExpandVectorSubscriptScatter.cpp  --  replace hlfir.region_assign with
// elemental_addr destination (Fortran array-based scatter) by an explicit DO
// loop.
// ============================================================================
//
// Pattern matched (Fortran ``d(cols) = source``  --  array-based scatter):
//
//     hlfir.region_assign {
//         hlfir.yield %source : !fir.ref<!fir.array<NxT>>
//     } to {
//         %idx_elem = hlfir.elemental %shape : (...) -> !hlfir.expr<Nxi64> {
//             ^bb(%i):  // gather cols(i)
//                 ...; hlfir.yield_element %col_i : i64
//         }
//         hlfir.elemental_addr %shape : !fir.shape<1> {
//             ^bb(%i):
//                 %idx = hlfir.apply %idx_elem, %i : (...) -> i64
//                 %addr = hlfir.designate %d (%idx) : ... -> !fir.ref<T>
//                 hlfir.yield %addr : !fir.ref<T>
//         } cleanup {
//             hlfir.destroy %idx_elem : !hlfir.expr<NxT>
//         }
//     }
//
// Rewrite to:
//
//     fir.do_loop %i = 1 to N step 1 {
//         %src_addr = hlfir.designate %source (%i)
//         %src_v    = fir.load %src_addr
//         // ... destination region body, with block arg -> %i ...
//         hlfir.assign %src_v to %dest_addr
//     }
//
// Why a separate pass from ExpandVectorSubscriptGather:
//     The gather case (rhs ``d(cols)``) flows through ``hlfir.associate`` of an
//     ``hlfir.elemental``  --  a value-producing expression that the bridge's
//     read path can hook into via the synth temp's ``hlfir.declare``.
//     The scatter case is destination-side: there's no value to materialise,
//     just a sequence of stores to a noncontiguous set of addresses.  The two
//     shapes need different lowerings even though both are "expand into a
//     loop with one indirection symbol per iteration".
//
// Constraints (loud-bail via ``op.emitError`` if violated):
//   * Source region must yield a single ``!fir.ref<!fir.array<NxT>>`` value
//     (a contiguous source).  Strided sources need a more careful walk;
//     defer.
//   * Destination ``hlfir.elemental_addr`` must be rank-1 with a constant
//     extent.  Same constraint as the gather pass  --  see
//     ExpandVectorSubscriptGather.cpp's header for the full DaCe-side
//     rationale.
// ============================================================================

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
      // Per Flang's TableGen, ``hlfir.region_assign``'s regions
      // are ``rhs_region`` (first, the source/value) and
      // ``lhs_region`` (second, the destination  --  where
      // ``hlfir.elemental_addr`` lives for vector-subscripted
      // assignments).  We only fire on the elemental_addr shape.
      bool found = false;
      for (auto& block : op.getLhsRegion())
        for (auto& inner : block)
          if (mlir::isa<hlfir::ElementalAddrOp>(inner)) {
            found = true;
            break;
          }
      if (found) targets.push_back(op);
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

    // --- Locate the elemental_addr inside the destination (lhs) region.
    hlfir::ElementalAddrOp eaddr;
    for (auto& block : op.getLhsRegion())
      for (auto& inner : block)
        if (auto e = mlir::dyn_cast<hlfir::ElementalAddrOp>(inner)) {
          eaddr = e;
          break;
        }
    if (!eaddr) return op.emitError("expected elemental_addr in lhs region");

    // --- Constant rank-1 extent guard.
    auto shapeOper = eaddr.getShape();
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeOper.getDefiningOp());
    if (!shapeOp || shapeOp.getExtents().size() != 1) {
      return op.emitError("hlfir-expand-vector-subscript-scatter: rank-")
             << (shapeOp ? shapeOp.getExtents().size() : 0) << " scatter not yet supported (rank-1 only)";
    }
    mlir::Value const extent = shapeOp.getExtents()[0];
    // ``cstExt`` is non-null only when the extent folds to a
    // compile-time constant.  Required ONLY when materialising a
    // scatter-source temp (the ``hlfir.expr`` path); dynamic-extent
    // allocas need fiddly type plumbing.  When the source is a
    // contiguous ``fir.ref``, the loop bound can be a runtime
    // symbol  --  each iteration reassigns one indirection-symbol
    // slot, exactly the pattern DaCe LoopRegions support natively.
    auto cstExt = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(extent.getDefiningOp());

    // --- Find the source region's yielded value (rhs region).
    mlir::Value srcVal;
    for (auto& block : op.getRhsRegion())
      for (auto& inner : block)
        if (auto y = mlir::dyn_cast<hlfir::YieldOp>(inner)) srcVal = y.getEntity();
    if (!srcVal) {
      return op.emitError("hlfir-expand-vector-subscript-scatter: source region has no yield");
    }
    // Source can be:
    //   * a contiguous ``fir.ref<!fir.array<NxT>>`` (constant-shape
    //     dummy ``source(N)``  --  ``designate + load`` per iter)
    //   * a ``fir.box<!fir.array<?xT>>`` (assumed-shape dummy
    //     ``source(:)``  --  same per-iter pattern; ``hlfir.designate``
    //     reads through the box)
    //   * a ``!hlfir.expr<NxT>`` from an ``hlfir.elemental`` (the
    //     ``a(write_idx) = c(read_idx)`` round-trip  --  gather
    //     expression directly consumed by the scatter).  Read
    //     per-element via ``hlfir.apply``.
    bool srcIsExpr = false;
    bool srcIsScalar = false;
    mlir::Type eleTy;
    // Peel any nesting of ref/box/heap/ptr wrappers down to the underlying array.
    // Post-inline, an allocatable/pointer scatter source arrives as fir.heap<array>,
    // fir.ptr<array>, or fir.box<fir.heap<array>> -- not only the bare fir.ref/fir.box
    // the original two cases covered (the h_psi USE-closure gap).
    if (auto seqTy = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(srcVal.getType()))) {
      eleTy = seqTy.getEleTy();
    } else if (auto exprTy = mlir::dyn_cast<hlfir::ExprType>(srcVal.getType())) {
      srcIsExpr = true;
      eleTy = exprTy.getElementType();
    } else if (!mlir::isa<fir::ReferenceType, fir::BoxType, fir::HeapType, fir::PointerType>(srcVal.getType())) {
      // Scalar-value RHS broadcast: ``a(vec_idx) = <scalar>`` (e.g. the h_psi USE-closure's
      // i32 fill).  Fortran evaluates the scalar ONCE and stores it to every scattered
      // element -- no per-element source read; the value is broadcast in the scatter loop.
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

    // --- Step 1: clone every op preceding the terminator out of
    //     each region (rhs first if the source is an expr, then
    //     lhs).  Records original->clone in ``map`` so cloned uses
    //     inside loops resolve to the new ops.
    {
      // Clone the RHS region ops -- source expression, section-slice computation, or a
      // scalar's one-time evaluation -- into the enclosing scope so ``map`` resolves
      // ``srcVal`` (and any source designate defined INSIDE the rhs region, e.g. a section
      // ``vin(lo:hi)``) when the scatter loop reads it.
      auto& rhsBlock = op.getRhsRegion().front();
      for (auto& inner : rhsBlock) {
        if (mlir::isa<hlfir::YieldOp>(inner)) break;
        b.clone(inner, map);
      }
    }
    auto& lhsBlock = op.getLhsRegion().front();
    for (auto& inner : lhsBlock) {
      if (mlir::isa<hlfir::ElementalAddrOp>(inner)) break;
      b.clone(inner, map);
    }

    mlir::Value const mappedExtent = map.lookupOrDefault(extent);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1));

    // --- Step 2: Fortran evaluates the RHS before writing the LHS, so a source
    //     that may share the destination's storage (``a(write_idx) =
    //     a(read_idx)``, or through a POINTER / TARGET) is evaluated into a
    //     transient ``<dst>_scatter_<id>`` first.  Any other source is read in
    //     the scatter loop itself.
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
          "_QF" + enclosingScopeName(op) + "E" + dstName + "_scatter_" + std::to_string(kScatterCounter++);
      auto alloca = b.create<fir::AllocaOp>(loc, eleTy);
      auto temp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, /*shape=*/mlir::Value{});
      b.create<hlfir::AssignOp>(loc, source, temp.getResult(0));
      source = b.create<fir::LoadOp>(loc, temp.getResult(0));
    } else if (needsTemp) {
      // Derive a "<dest>_scatter_<id>" uniq_name.  The scatter
      // temp belongs to the caller's local scope so the bridge's
      // extract_vars treats it like any other local transient.
      std::string enclName = "anon";
      if (auto fn = op->getParentOfType<mlir::func::FuncOp>()) {
        auto sym = fn.getSymName().str();
        if (sym.rfind("_QP", 0) == 0) {
          enclName = sym.substr(3);
        } else if (sym.rfind("_QM", 0) == 0) {
          auto p = sym.find('P', 3);
          if (p != std::string::npos)
            enclName = sym.substr(3, p - 3) + "_" + sym.substr(p + 1);
          else
            enclName = sym.substr(3);
        } else {
          enclName = sym;
        }
      }
      // Static vs dynamic extent.  The fresh shape is built from
      // the cloned ``mappedExtent`` regardless  --  only the alloca
      // and declare differ.  ``shapeOper`` from the original
      // ``elemental_addr`` still lives in the about-to-be-erased
      // lhs region; using it would dangle the new declare.
      std::optional<int64_t> staticExt;
      if (cstExt)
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
      std::string const uniqName = "_QF" + enclName + "E" + dstName + "_scatter_" + std::to_string(kScatterCounter++);
      auto newShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{mappedExtent});
      hlfir::DeclareOp declOp;
      if (staticExt.has_value()) {
        declOp = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, newShape.getResult());
      } else {
        // Dynamic-extent declare: result#0 is a ``fir.box`` so
        // downstream designate carries the runtime shape; the
        // explicit-types builder pins both result types.
        auto refTy = fir::ReferenceType::get(seqTy);
        auto boxTy = fir::BoxType::get(seqTy);
        declOp = hlfir_bridge::createDeclare(b, loc, /*resultType0=*/boxTy, /*resultType1=*/refTy,
                                             /*memref=*/alloca.getResult(),
                                             /*shape=*/newShape.getResult(),
                                             /*typeparams=*/mlir::ValueRange{},
                                             /*uniqName=*/b.getStringAttr(uniqName));
      }

      // Gather loop: ``tmp[i] = apply(elem, i)``.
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

    // --- Step 3: scatter loop.
    auto sloop = b.create<fir::DoLoopOp>(loc, c1, mappedExtent, c1,
                                         /*unordered=*/false,
                                         /*finalCountValue=*/false);
    b.setInsertionPointToStart(sloop.getBody());
    mlir::Value const iv = sloop.getInductionVar();

    // Source read: the temp materialised above, the gather expression or the
    // source array, element by element.  A scalar is broadcast.
    mlir::Value const srcLoadVal = srcIsScalar ? source : element(source, iv);

    // Destination: clone elemental_addr body inline.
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

    // --- Erase the region_assign.  Cleanup region's destroy ops
    //     refer to values inside the region and get cleared
    //     automatically.
    op.erase();
    return mlir::success();
  }

  unsigned kScatterCounter = 0;
};

}  // namespace

std::unique_ptr<mlir::Pass> createExpandVectorSubscriptScatterPass() {
  return std::make_unique<ExpandVectorSubscriptScatterPass>();
}

}  // namespace hlfir_bridge
