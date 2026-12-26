// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Rewrites sequence association (a scalar element passed to an array dummy) into an explicit slice.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

std::optional<int64_t> traceConstIndex(mlir::Value v);

/// The constant behind flang's ``__assoc_scalar`` adapter (a literal passed by reference): an alloca with exactly one
/// ``fir.store`` of a foldable value, seen through ``hlfir.declare`` re-declares.
std::optional<int64_t> traceStoredConstant(mlir::Value memref) {
  // Walk through hlfir.declare wrappers down to the underlying alloca.
  mlir::Value root = memref;
  for (int i = 0; i < 8; ++i) {
    auto* d = root.getDefiningOp();
    if (!d) return std::nullopt;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      root = decl.getMemref();
      continue;
    }
    if (mlir::isa<fir::AllocaOp>(d) || mlir::isa<fir::AllocMemOp>(d)) break;
    return std::nullopt;
  }
  // Collect all alias views (the alloca itself plus any hlfir.declare
  // re-declares of it) and look for a single fir.store among their users.
  llvm::SmallVector<mlir::Value, 4> aliases{root};
  for (auto* u : root.getUsers()) {
    if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
      aliases.push_back(d.getResult(0));
      aliases.push_back(d.getResult(1));
      for (auto* u2 : d.getResult(0).getUsers()) {
        if (auto d2 = mlir::dyn_cast<hlfir::DeclareOp>(u2)) {
          aliases.push_back(d2.getResult(0));
          aliases.push_back(d2.getResult(1));
        }
      }
    }
  }
  fir::StoreOp uniqueStore;
  int storeCount = 0;
  for (auto a : aliases) {
    for (auto* u : a.getUsers()) {
      if (auto s = mlir::dyn_cast<fir::StoreOp>(u)) {
        ++storeCount;
        uniqueStore = s;
      }
    }
  }
  if (storeCount != 1 || !uniqueStore) return std::nullopt;
  return traceConstIndex(uniqueStore.getValue());
}

/// The initial value (``fir.has_value``) of a ``parameter`` constant lowered to a ``fir.global``.
std::optional<int64_t> traceGlobalInitialiser(mlir::SymbolRefAttr name, mlir::Operation* anchor) {
  auto module = anchor->getParentOfType<mlir::ModuleOp>();
  if (!module) return std::nullopt;
  auto sym = module.lookupSymbol(name.getLeafReference());
  auto global = mlir::dyn_cast_or_null<fir::GlobalOp>(sym);
  if (!global) return std::nullopt;
  if (global.getRegion().empty()) return std::nullopt;
  for (auto& op : global.getRegion().front()) {
    if (auto hv = mlir::dyn_cast<fir::HasValueOp>(op)) return traceConstIndex(hv.getResval());
  }
  return std::nullopt;
}

/// Fold ``v`` to a constant: constants, converts, + - * /, selects (flang's nonneg-extent clamp) and loads of
/// single-store allocas or ``parameter`` globals.  nullopt for anything runtime-varying.
std::optional<int64_t> traceConstIndex(mlir::Value v) {
  for (int i = 0; i < 32 && v; ++i) {
    auto* def = v.getDefiningOp();
    if (!def) return std::nullopt;
    if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return ia.getInt();
      return std::nullopt;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
      continue;
    }
    if (mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::DivSIOp>(def)) {
      auto a = traceConstIndex(def->getOperand(0));
      auto b = traceConstIndex(def->getOperand(1));
      if (!a || !b) return std::nullopt;
      if (mlir::isa<mlir::arith::AddIOp>(def)) return *a + *b;
      if (mlir::isa<mlir::arith::SubIOp>(def)) return *a - *b;
      if (mlir::isa<mlir::arith::MulIOp>(def)) return *a * *b;
      if (*b == 0) return std::nullopt;
      return *a / *b;
    }
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      auto t = traceConstIndex(sel.getTrueValue());
      auto f = traceConstIndex(sel.getFalseValue());
      if (t && f && *t == *f) return t;
      if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(sel.getCondition().getDefiningOp())) {
        auto lhs = traceConstIndex(cmp.getLhs());
        auto rhs = traceConstIndex(cmp.getRhs());
        if (!lhs || !rhs) return std::nullopt;
        auto const taken = evalSignedCmp(cmp.getPredicate(), *lhs, *rhs);
        if (!taken) return std::nullopt;
        return *taken ? t : f;
      }
      return std::nullopt;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      if (auto fromStore = traceStoredConstant(ld.getMemref())) return fromStore;
      mlir::Value mem = ld.getMemref();
      for (int j = 0; j < 8 && mem; ++j) {
        auto* d = mem.getDefiningOp();
        if (!d) return std::nullopt;
        if (auto ao = mlir::dyn_cast<fir::AddrOfOp>(d)) return traceGlobalInitialiser(ao.getSymbol(), def);
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
          mem = cv.getValue();
          continue;
        }
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          mem = decl.getMemref();
          continue;
        }
        return std::nullopt;
      }
      return std::nullopt;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

/// The element designate behind a sequence-association adapter (``fir.convert`` of ``ref<T>`` to
/// ``ref<array<..xT>>``), null otherwise.
hlfir::DesignateOp matchSeqAdapter(fir::ConvertOp conv) {
  auto srcTy = conv.getValue().getType();
  auto dstTy = conv.getResult().getType();
  auto srcRef = mlir::dyn_cast<fir::ReferenceType>(srcTy);
  auto dstRef = mlir::dyn_cast<fir::ReferenceType>(dstTy);
  if (!srcRef || !dstRef) return {};
  auto srcEle = srcRef.getEleTy();
  auto dstEle = dstRef.getEleTy();
  auto dstSeq = mlir::dyn_cast<fir::SequenceType>(dstEle);
  if (!dstSeq) return {};
  if (mlir::isa<fir::SequenceType>(srcEle)) return {};
  if (srcEle != dstSeq.getEleTy()) return {};
  auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(conv.getValue().getDefiningOp());
  if (!dg) return {};
  if (llvm::is_contained(dg.getIsTriplet(), true)) return {};  // already a section
  if (dg.getIndices().empty()) return {};
  return dg;
}

/// The extent under flang's nonnegative clamp when ``v`` is one, else ``v``.  An extent that is negative gives an
/// empty array, which no element access reaches, so the clamp is dropped from indices.
mlir::Value peelExtentClamp(mlir::Value v) {
  auto sel = v.getDefiningOp<mlir::arith::SelectOp>();
  mlir::Value const extent = sel ? nonnegativeExtent(sel) : mlir::Value{};
  return extent ? extent : v;
}

/// Lower bound and extent of one parent dimension.  A null lower bound means 1.
struct ParentDim {
  mlir::Value lb;
  mlir::Value extent;
};

/// The dimensions of the array an element designate indexes, read from its ``hlfir.declare`` shape operand
/// (``fir.shape`` or ``fir.shape_shift``).  Empty when the parent is no declared array with a shape operand
/// (a component of a derived type, a loaded allocatable box).
llvm::SmallVector<ParentDim, 4> parentDims(hlfir::DesignateOp eltDg) {
  auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(eltDg.getMemref().getDefiningOp());
  if (!decl || !decl.getShape()) return {};
  auto* shapeDef = decl.getShape().getDefiningOp();
  llvm::SmallVector<ParentDim, 4> dims;
  if (auto shape = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeDef)) {
    for (mlir::Value const e : shape.getExtents()) dims.push_back({mlir::Value{}, peelExtentClamp(e)});
  } else if (auto shift = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
    for (auto [lb, e] : llvm::zip_equal(shift.getOrigins(), shift.getExtents()))
      dims.push_back({lb, peelExtentClamp(e)});
  }
  if (dims.size() != eltDg.getIndices().size()) return {};
  return dims;
}

/// True when the ``n`` elements from the parent element on stay inside the parent's first dimension, proven
/// from constants: then the section ``parent(e0:e0+n-1, e1, ...)`` names exactly the associated elements.
bool withinFirstDimension(hlfir::DesignateOp eltDg, llvm::ArrayRef<ParentDim> dims, std::optional<int64_t> n) {
  if (eltDg.getIndices().size() == 1) return true;
  if (!n || dims.empty()) return false;
  auto e0 = traceConstIndex(eltDg.getIndices()[0]);
  auto lb0 = dims[0].lb ? traceConstIndex(dims[0].lb) : std::optional<int64_t>{1};
  auto ext0 = traceConstIndex(dims[0].extent);
  return e0 && lb0 && ext0 && (*e0 - *lb0) + *n <= *ext0;
}

/// The element designates that reach the formal through its declare and through re-declares of the formal in
/// inlined callees (``init_zero_contiguous_dp(var, n)`` passing ``var`` on to ``init_contiguous_dp``).  False when
/// any other use exists, or a re-declare has lower bounds other than 1.
bool collectElementUses(hlfir::DeclareOp decl, llvm::SmallVectorImpl<hlfir::DesignateOp>& uses,
                        llvm::SmallVectorImpl<hlfir::DeclareOp>& redeclares) {
  for (mlir::Value const r : {decl.getResult(0), decl.getResult(1)}) {
    for (auto* u : r.getUsers()) {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
        bool const element = dg.getMemref() == r && dg.getIndices().size() == 1 && !dg.getComponentAttr() &&
                             dg.getSubstring().empty() && !dg.getComplexPart() &&
                             llvm::none_of(dg.getIsTriplet(), [](bool t) { return t; });
        if (!element) return false;
        uses.push_back(dg);
        continue;
      }
      if (auto inner = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        auto shape =
            inner.getShape() ? mlir::dyn_cast_or_null<fir::ShapeOp>(inner.getShape().getDefiningOp()) : fir::ShapeOp{};
        if (inner.getMemref() != r || !shape || shape.getExtents().size() != 1) return false;
        redeclares.push_back(inner);
        if (!collectElementUses(inner, uses, redeclares)) return false;
        continue;
      }
      return false;
    }
  }
  return true;
}

struct RewriteSequenceAssociationPass
    : public mlir::PassWrapper<RewriteSequenceAssociationPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewriteSequenceAssociationPass)

  llvm::StringRef getArgument() const final { return "hlfir-rewrite-sequence-association"; }
  llvm::StringRef getDescription() const final {
    return "Replace Fortran sequence-association adapters "
           "(scalar element passed to array dummy) with an "
           "explicit section designate of the parent array.";
  }

  void runOnOperation() override {
    llvm::SmallVector<fir::ConvertOp, 8> targets;
    getOperation().walk([&](fir::ConvertOp c) {
      if (matchSeqAdapter(c)) targets.push_back(c);
    });
    for (auto c : targets) rewrite(c);
  }

 private:
  /// Replace each ``formal(i)`` in ``uses`` by the parent element at offset ``i - 1`` from ``eltDg`` in array
  /// element order: carry the offset through the leading dimensions, ``j_d = lb_d + (o_d mod ext_d)``,
  /// ``o_{d+1} = o_d div ext_d``, with ``o_0 = (i - 1) + (e_0 - lb_0)`` and ``o_d`` gaining ``e_d - lb_d``; the last
  /// dimension takes ``e_last + o_last``.  Offsets are nonnegative, so signed division and remainder are exact.
  static void delineariseElementUses(hlfir::DesignateOp eltDg, llvm::ArrayRef<ParentDim> dims,
                                     llvm::ArrayRef<hlfir::DesignateOp> uses) {
    size_t const rank = dims.size();
    for (auto use : uses) {
      mlir::OpBuilder b(use);
      auto loc = use.getLoc();
      auto idxTy = b.getIndexType();
      auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1)).getResult();
      mlir::Value offset = b.create<mlir::arith::SubIOp>(loc, toIndexValue(b, loc, use.getIndices()[0]), c1);
      llvm::SmallVector<mlir::Value, 4> indices;
      for (size_t d = 0; d < rank; ++d) {
        mlir::Value const lb = dims[d].lb ? toIndexValue(b, loc, dims[d].lb) : c1;
        mlir::Value const e = toIndexValue(b, loc, eltDg.getIndices()[d]);
        if (d + 1 == rank) {
          indices.push_back(b.create<mlir::arith::AddIOp>(loc, e, offset));
          break;
        }
        mlir::Value const ext = toIndexValue(b, loc, dims[d].extent);
        mlir::Value const start = b.create<mlir::arith::SubIOp>(loc, e, lb);
        mlir::Value const o = b.create<mlir::arith::AddIOp>(loc, offset, start);
        indices.push_back(b.create<mlir::arith::AddIOp>(loc, lb, b.create<mlir::arith::RemSIOp>(loc, o, ext)));
        offset = b.create<mlir::arith::DivSIOp>(loc, o, ext);
      }
      llvm::SmallVector<bool, 4> const isTriplet(rank, false);
      auto element = b.create<hlfir::DesignateOp>(
          loc, use.getResult().getType(), eltDg.getMemref(), mlir::StringAttr{}, mlir::Value{},
          mlir::ValueRange{indices}, b.getDenseBoolArrayAttr(isTriplet), mlir::ValueRange{}, mlir::BoolAttr{},
          mlir::Value{}, mlir::ValueRange{}, fir::FortranVariableFlagsAttr{});
      use.getResult().replaceAllUsesWith(element.getResult());
      use.erase();
    }
  }

  static void rewrite(fir::ConvertOp conv) {
    auto eltDg = matchSeqAdapter(conv);
    if (!eltDg) return;

    auto formalDecl = firstUser<hlfir::DeclareOp>(conv.getResult());
    if (!formalDecl) return;

    // The formal's declared length, constant when it folds, else the runtime extent value.
    auto shapeVal = formalDecl.getShape();
    if (!shapeVal) return;
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeVal.getDefiningOp());
    if (!shapeOp || shapeOp.getExtents().size() != 1) return;
    mlir::Value const extentVal = shapeOp.getExtents()[0];
    auto Nopt = traceConstIndex(extentVal);
    if (Nopt && *Nopt <= 0) return;

    mlir::Value const lo = eltDg.getIndices()[0];

    // A multi-dimensional parent whose associated elements may run past its first dimension (ICON's
    // ``init_zero_contiguous_dp(z_rho_e(1, 1, jb), nproma * nlev * n)``): a section would index out of bounds and tie
    // the code to column-major layout, so each ``formal(i)`` becomes the parent element at the same array element
    // order position instead.
    {
      auto dims = parentDims(eltDg);
      llvm::SmallVector<hlfir::DesignateOp, 8> uses;
      llvm::SmallVector<hlfir::DeclareOp, 4> redeclares;
      if (!dims.empty() && !withinFirstDimension(eltDg, dims, Nopt) &&
          collectElementUses(formalDecl, uses, redeclares)) {
        delineariseElementUses(eltDg, dims, uses);
        for (auto it = redeclares.rbegin(); it != redeclares.rend(); ++it) it->erase();
        formalDecl.erase();
        conv.erase();
        if (eltDg.getResult().use_empty()) eltDg.erase();
        return;
      }
    }

    // Otherwise a section of the parent's FIRST dimension (the column-major one the formal strides over), with the
    // other indices passed through.  A callee reading single elements through the formal keeps its declare, repointed
    // to ``box_addr`` of the section, so that extract_vars composes ``cac(i) -> parent(i, ...)``.  Erasing it would
    // collapse the rank of the memlet.  That needs a constant extent: the section then precedes the declare.  A
    // runtime extent is only defined inside the inlined callee, so the section goes after the declare.
    bool elementAccess = false;
    for (mlir::Value const r : {formalDecl.getResult(0), formalDecl.getResult(1)})
      for (auto* u : r.getUsers())
        if (mlir::isa<hlfir::DesignateOp>(u)) elementAccess = true;
    bool const keepDeclare = elementAccess && Nopt;

    mlir::OpBuilder b(keepDeclare ? formalDecl.getOperation() : formalDecl->getNextNode());
    auto loc = conv.getLoc();
    auto idxTy = b.getIndexType();
    mlir::Value const loIdx = toIndexValue(b, loc, lo);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));

    mlir::Value hi;
    mlir::Value sectionShape;
    fir::SequenceType sectionSeqTy;
    auto refTy = mlir::cast<fir::ReferenceType>(conv.getResult().getType());
    auto eleTy = mlir::cast<fir::SequenceType>(refTy.getEleTy()).getEleTy();
    if (Nopt) {
      int64_t const N = *Nopt;
      auto cN = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N));
      auto cNm1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N - 1));
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, cNm1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{cN.getResult()}).getResult();
      sectionSeqTy = fir::SequenceType::get({N}, eleTy);
    } else {
      mlir::Value const extentIdx = toIndexValue(b, loc, extentVal);
      auto extentMinus1 = b.create<mlir::arith::SubIOp>(loc, extentIdx, c1.getResult()).getResult();
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, extentMinus1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{extentIdx}).getResult();
      sectionSeqTy = fir::SequenceType::get({fir::SequenceType::getUnknownExtent()}, eleTy);
    }
    auto boxTy = fir::BoxType::get(sectionSeqTy);

    auto parent = eltDg.getMemref();
    llvm::SmallVector<mlir::Value, 6> tripletOps{loIdx, hi, c1.getResult()};
    llvm::SmallVector<bool, 6> isTriplet{true};
    for (size_t i = 1; i < eltDg.getIndices().size(); ++i) {
      tripletOps.push_back(toIndexValue(b, loc, eltDg.getIndices()[i]));
      isTriplet.push_back(false);
    }
    auto sectionDg = b.create<hlfir::DesignateOp>(loc,
                                                  /*resultType0=*/boxTy,
                                                  /*memref=*/parent,
                                                  /*component=*/mlir::StringAttr{},
                                                  /*component_shape=*/mlir::Value{},
                                                  /*indices=*/mlir::ValueRange{tripletOps},
                                                  /*is_triplet=*/b.getDenseBoolArrayAttr(isTriplet),
                                                  /*substring=*/mlir::ValueRange{},
                                                  /*complex_part=*/mlir::BoolAttr{},
                                                  /*shape=*/sectionShape,
                                                  /*typeparams=*/mlir::ValueRange{},
                                                  /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});

    if (keepDeclare) {
      auto boxAddr = b.create<fir::BoxAddrOp>(loc, refTy, sectionDg.getResult());
      formalDecl.getMemrefMutable().assign(boxAddr.getResult());
      conv.erase();
      if (eltDg.getResult().use_empty()) eltDg.erase();
      return;
    }

    // Both results of the declare (box view and raw ref) resolve to the section.
    mlir::Value sectionResult = sectionDg.getResult();
    auto rewireResult = [&](mlir::Value r) {
      if (r.use_empty()) return;
      mlir::Value replacement = sectionResult;
      if (r.getType() != sectionResult.getType()) {
        // box to ref is an illegal fir.convert.  The section is contiguous (sequence association), so box_addr is
        // valid.
        if (mlir::isa<fir::ReferenceType>(r.getType()) && mlir::isa<fir::BaseBoxType>(sectionResult.getType())) {
          replacement = b.create<fir::BoxAddrOp>(loc, r.getType(), sectionResult).getResult();
        } else {
          replacement = b.create<fir::ConvertOp>(loc, r.getType(), sectionResult).getResult();
        }
      }
      r.replaceAllUsesWith(replacement);
    };
    rewireResult(formalDecl.getResult(0));
    rewireResult(formalDecl.getResult(1));

    formalDecl.erase();
    conv.erase();
    if (eltDg.getResult().use_empty()) eltDg.erase();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewriteSequenceAssociationPass() {
  return std::make_unique<RewriteSequenceAssociationPass>();
}

}  // namespace hlfir_bridge
