// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Stores reductions used inside an expression (MAX(a, MAXVAL(x))), and values assigned to an array that must be
// evaluated once, in a temporary before the assign.

#include "flang/Optimizer/Builder/Complex.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/Support/FIRContext.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// Array reductions ``buildExpr`` cannot render inline.
bool isReductionOp(mlir::Operation* op) {
  return mlir::isa<hlfir::SumOp, hlfir::ProductOp, hlfir::MinvalOp, hlfir::MaxvalOp, hlfir::AnyOp, hlfir::AllOp>(op);
}

/// Linalg intrinsics lowered as libcalls, which ``buildExpr`` renders as ``?`` when nested in an expression (QE
/// ``(MATMUL(TRANSPOSE(a), q)) / tpi``).
bool isLiftableLinalgOp(mlir::Operation* op) {
  return mlir::isa<hlfir::MatmulOp, hlfir::MatmulTransposeOp, hlfir::TransposeOp, hlfir::DotProductOp>(op);
}

/// ``hlfir.count`` is lifted like the others and lowers to ``CountLibraryNode``.
bool isLiftableOp(mlir::Operation* op) {
  return isReductionOp(op) || isLiftableLinalgOp(op) || mlir::isa<hlfir::CountOp>(op);
}

/// The liftable ops feeding ``rootOp``, ``rootOp`` itself excluded.
void collectNestedLiftable(mlir::Operation* rootOp, llvm::SmallVectorImpl<mlir::Operation*>& out) {
  llvm::SmallVector<mlir::Operation*, 8> stack;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;

  // Operands and region captures: flang computes a loop-invariant reduction (``c + MAXVAL(a+b-1)``) once outside the
  // consuming ``hlfir.elemental``, whose body captures it.  Body ops themselves must not be hoisted.
  auto pushFeeders = [&](mlir::Operation* op) {
    op->walk([&](mlir::Operation* inner) {
      for (auto v : inner->getOperands()) {
        auto* def = v.getDefiningOp();
        if (!def || op->isAncestor(def)) continue;
        if (seen.insert(def).second) stack.push_back(def);
      }
    });
  };

  pushFeeders(rootOp);
  while (!stack.empty()) {
    auto* op = stack.pop_back_val();
    if (isLiftableOp(op)) out.push_back(op);
    pushFeeders(op);
  }
}

/// Where the storage behind ``ref`` starts, through sections, descriptors and inlined dummies.  A global is its symbol.
std::pair<void*, mlir::Attribute> storageRoot(mlir::Value ref) {
  while (auto* def = ref.getDefiningOp()) {
    if (auto global = mlir::dyn_cast<fir::AddrOfOp>(def)) return {nullptr, global.getSymbol()};
    if (!mlir::isa<hlfir::DesignateOp, hlfir::DeclareOp, fir::LoadOp, fir::ConvertOp, fir::BoxAddrOp, fir::ReboxOp,
                   fir::EmboxOp>(def))
      break;
    ref = def->getOperand(0);
  }
  return {ref.getAsOpaquePointer(), {}};
}

/// True iff the scalar ``assign`` spreads over its array target must be computed before the first element is written:
/// it reads an element of the target, or any element when the target is a whole array, which has no loop to read it in.
bool mustEvaluateOnce(hlfir::AssignOp assign) {
  hlfir::Entity const lhs{assign.getLhs()};
  hlfir::Entity const rhs{assign.getRhs()};
  if (!lhs.isArray() || rhs.isArray() || !fir::isa_trivial(rhs.getFortranElementType())) return false;
  bool const whole = !assign.getLhs().getDefiningOp<hlfir::DesignateOp>();
  auto const target = storageRoot(assign.getLhs());
  llvm::SmallVector<mlir::Value, 8> stack{assign.getRhs()};
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  while (!stack.empty()) {
    auto* def = stack.pop_back_val().getDefiningOp();
    if (!def || !seen.insert(def).second) continue;
    if (auto element = mlir::dyn_cast<hlfir::DesignateOp>(def); element && !element.getIndices().empty())
      if (whole || storageRoot(element.getMemref()) == target) return true;
    stack.append(def->operand_begin(), def->operand_end());
  }
  return false;
}

/// A scalar local of ``func``, hoisted to the entry block as flang emits locals.
hlfir::DeclareOp declareScalarTemp(mlir::func::FuncOp func, mlir::Location loc, mlir::Type type, unsigned id) {
  auto* ctx = func.getContext();
  mlir::OpBuilder b(&func.front(), func.front().begin());
  auto refTy = fir::ReferenceType::get(type);
  auto alloca = b.create<fir::AllocaOp>(loc, type);
  mlir::NamedAttrList attrs;
  attrs.append("uniq_name", mlir::StringAttr::get(ctx, "_QQred_lift_" + std::to_string(id)));
  attrs.append(hlfir_bridge::declareSegments(b, /*hasShape=*/false));
  return b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy}, mlir::ValueRange{alloca.getResult()}, attrs);
}

/// The value a masked-out element contributes: the reduction's identity, HUGE of the kind for MINVAL / MAXVAL.
template <typename ReductionOp>
mlir::Value maskedOutValue(fir::FirOpBuilder& b, mlir::Location loc, mlir::Type eleTy) {
  bool constexpr isMin = std::is_same_v<ReductionOp, hlfir::MinvalOp>;
  bool constexpr isMax = std::is_same_v<ReductionOp, hlfir::MaxvalOp>;
  if (auto cplx = mlir::dyn_cast<mlir::ComplexType>(eleTy)) {
    llvm::APFloat::integerPart const real = std::is_same_v<ReductionOp, hlfir::ProductOp> ? 1 : 0;
    mlir::Value const re = b.createRealConstant(loc, cplx.getElementType(), real);
    mlir::Value const im = b.createRealZeroConstant(loc, cplx.getElementType());
    return fir::factory::Complex{b, loc}.createComplex(cplx, re, im);
  }
  if (auto ft = mlir::dyn_cast<mlir::FloatType>(eleTy)) {
    if (isMin || isMax) {
      auto huge = llvm::APFloat::getLargest(ft.getFloatSemantics(), /*Negative=*/isMax);
      return b.createRealConstant(loc, ft, huge);
    }
    return b.createRealConstant(loc, ft, llvm::APFloat::integerPart{std::is_same_v<ReductionOp, hlfir::ProductOp>});
  }
  unsigned const width = eleTy.getIntOrFloatBitWidth();
  if (isMin) return b.createIntegerConstant(loc, eleTy, llvm::APInt::getSignedMaxValue(width).getSExtValue());
  if (isMax) return b.createIntegerConstant(loc, eleTy, llvm::APInt::getSignedMinValue(width).getSExtValue());
  return b.createIntegerConstant(loc, eleTy, std::is_same_v<ReductionOp, hlfir::ProductOp> ? 1 : 0);
}

/// ``sum(a, mask=m)`` -> ``sum(merge(a, identity, m))``: the masked elements drop out of the plain reduction every
/// lowering path already handles.
template <typename ReductionOp>
void inlineMask(ReductionOp op, const fir::KindMapping& kinds) {
  if (!op.getMask()) return;
  fir::FirOpBuilder builder(op, kinds);
  auto loc = op.getLoc();
  hlfir::Entity const array{op.getArray()};
  hlfir::Entity const mask{op.getMask()};
  mlir::Type const eleTy = array.getFortranElementType();
  mlir::Value const identity = maskedOutValue<ReductionOp>(builder, loc, eleTy);
  auto kernel = [&](mlir::Location l, fir::FirOpBuilder& b, mlir::ValueRange indices) -> hlfir::Entity {
    auto keep = hlfir::loadElementAt(l, b, mask, indices);
    auto value = hlfir::loadElementAt(l, b, array, indices);
    mlir::Value const cond = b.createConvert(l, b.getI1Type(), keep);
    return hlfir::Entity{b.create<mlir::arith::SelectOp>(l, cond, value, identity).getResult()};
  };
  auto merged = hlfir::genElementalOp(loc, builder, eleTy, hlfir::genShape(loc, builder, array), {}, kernel, true);
  op.getArrayMutable().assign(merged);
  op.getMaskMutable().clear();
}

struct LiftReductionOperandsPass
    : public mlir::PassWrapper<LiftReductionOperandsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LiftReductionOperandsPass)

  llvm::StringRef getArgument() const final { return "hlfir-lift-reduction-operands"; }
  llvm::StringRef getDescription() const final {
    return "Lift array-reducing intrinsics that appear as inline "
           "expression operands into a preceding scalar-temp assign, "
           "so the AST extractor sees only top-level reductions and "
           "scalar loads in the consuming expression.";
  }

  void runOnOperation() override {
    auto kinds = fir::getKindMapping(getOperation());
    getOperation().walk([&](mlir::Operation* op) {
      if (auto r = mlir::dyn_cast<hlfir::SumOp>(op)) inlineMask(r, kinds);
      if (auto r = mlir::dyn_cast<hlfir::ProductOp>(op)) inlineMask(r, kinds);
      if (auto r = mlir::dyn_cast<hlfir::MinvalOp>(op)) inlineMask(r, kinds);
      if (auto r = mlir::dyn_cast<hlfir::MaxvalOp>(op)) inlineMask(r, kinds);
    });

    llvm::DenseMap<mlir::func::FuncOp, unsigned> liftCounter;

    // Collect first, then mutate.
    struct Job {
      hlfir::AssignOp consumer;
      mlir::Operation* redOp;
    };
    llvm::SmallVector<Job, 16> jobs;

    getOperation().walk([&](hlfir::AssignOp assign) {
      auto rhs = assign.getRhs();
      auto* rhsOp = rhs.getDefiningOp();
      if (!rhsOp) return;
      // A liftable RHS itself is handled by the dispatcher, only nested ones are lifted.  Its Reduce or library node
      // writes one element, so one value for a whole array or a section is lifted too and then spread as a scalar.
      llvm::SmallVector<mlir::Operation*, 4> nested;
      collectNestedLiftable(rhsOp, nested);
      auto exprTy = mlir::dyn_cast<hlfir::ExprType>(rhs.getType());
      if (isLiftableOp(rhsOp) && !exprTy && hlfir::Entity{assign.getLhs()}.isArray()) nested.push_back(rhsOp);
      for (auto* r : nested) jobs.push_back({assign, r});
    });

    for (auto& job : jobs) lift(job.consumer, job.redOp, liftCounter);

    // After the lifts above, which leave a reduction of the target as a scalar load.
    llvm::SmallVector<hlfir::AssignOp, 8> spreads;
    getOperation().walk([&](hlfir::AssignOp assign) {
      if (mustEvaluateOnce(assign)) spreads.push_back(assign);
    });
    for (auto assign : spreads) evaluateOnce(assign, liftCounter);
  }

  /// Store the value ``assign`` spreads in a temp local and spread that.
  static void evaluateOnce(hlfir::AssignOp assign, llvm::DenseMap<mlir::func::FuncOp, unsigned>& liftCounter) {
    auto func = assign->getParentOfType<mlir::func::FuncOp>();
    if (!func) return;
    auto loc = assign.getLoc();
    mlir::Type const type = hlfir::Entity{assign.getRhs()}.getFortranElementType();
    auto decl = declareScalarTemp(func, loc, type, liftCounter[func]++);
    mlir::OpBuilder b(assign);
    b.create<hlfir::AssignOp>(loc, assign.getRhs(), decl.getResult(0));
    auto load = b.create<fir::LoadOp>(loc, decl.getResult(0));
    assign.getRhsMutable().assign(load.getResult());
  }

  /// Materialise a nested liftable op's result in a temp local and make its users read that.
  void lift(hlfir::AssignOp consumer, mlir::Operation* redOp,
            llvm::DenseMap<mlir::func::FuncOp, unsigned>& liftCounter) {
    auto func = consumer->getParentOfType<mlir::func::FuncOp>();
    if (!func) return;
    if (redOp->getNumResults() != 1) return;
    auto resTy = redOp->getResult(0).getType();

    auto exprTy = mlir::dyn_cast<hlfir::ExprType>(resTy);
    bool const isScalar = !mlir::isa<fir::SequenceType>(resTy) && (!exprTy || exprTy.isScalar());

    if (!isScalar) {
      // A consumer needing a named array (reduction or linalg over linalg) reads a materialised temp through
      // ``hlfir.as_expr``, which ``traceToDecl`` peels.  Not lifted: apply / shape_of of an elemental (its
      // ``_libtmp_`` path), assign / destroy, and ``transpose`` into ``matmul`` (one GEMM with a transpose flag).
      bool needsMaterialise = false;
      bool anyArithInline = false;
      for (auto* user : redOp->getResult(0).getUsers()) {
        if (isReductionOp(user) || mlir::isa<hlfir::CountOp>(user)) {
          needsMaterialise = true;
        } else if (isLiftableLinalgOp(user)) {
          bool const fusedTranspose =
              mlir::isa<hlfir::TransposeOp>(redOp) && mlir::isa<hlfir::MatmulOp, hlfir::MatmulTransposeOp>(user);
          if (!fusedTranspose) needsMaterialise = true;
        } else if (mlir::isa<hlfir::ApplyOp>(user) || mlir::isa<hlfir::ShapeOfOp>(user) ||
                   mlir::isa<hlfir::AssignOp>(user) || user->getName().getStringRef() == "hlfir.destroy") {
        } else {
          anyArithInline = true;
        }
      }
      if (needsMaterialise) {
        liftArrayResult(func, redOp, liftCounter);
        return;
      }
      // A linalg result fed straight into arithmetic cannot be rendered element-wise.
      if (isLiftableLinalgOp(redOp) && anyArithInline) {
        redOp->emitError() << "hlfir-lift-reduction-operands: inline " << redOp->getName().getStringRef()
                           << " fed directly into a scalar/arith expression (no enclosing "
                           << "elemental) is not yet supported.  Workaround: assign the "
                           << "library result to a Fortran local first "
                           << "(``tmp = MATMUL(...); res = tmp / scalar``).";
        signalPassFailure();
      }
      return;
    }

    auto loc = redOp->getLoc();
    auto decl = declareScalarTemp(func, loc, resTy, liftCounter[func]++);

    // Assign and load right after the reduction: at the consumer they would not dominate its earlier uses.
    mlir::OpBuilder b(redOp->getContext());
    b.setInsertionPointAfter(redOp);
    auto liftedAssign = b.create<hlfir::AssignOp>(loc, redOp->getResult(0), decl.getResult(0));
    auto load = b.create<fir::LoadOp>(loc, decl.getResult(0));

    redOp->getResult(0).replaceAllUsesExcept(load.getResult(), liftedAssign);
  }

  /// As ``lift`` for an array result: a static-shape local, read back through ``hlfir.as_expr``.
  static void liftArrayResult(mlir::func::FuncOp func, mlir::Operation* redOp,
                              llvm::DenseMap<mlir::func::FuncOp, unsigned>& liftCounter) {
    unsigned const gid = liftCounter[func]++;
    auto loc = redOp->getLoc();
    auto* ctx = func.getContext();

    llvm::SmallVector<int64_t, 4> shape;
    mlir::Type eltTy;
    auto resTy = redOp->getResult(0).getType();
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(resTy)) {
      shape.assign(seq.getShape().begin(), seq.getShape().end());
      eltTy = seq.getEleTy();
    } else if (auto exprTy = mlir::dyn_cast<hlfir::ExprType>(resTy)) {
      shape.assign(exprTy.getShape().begin(), exprTy.getShape().end());
      eltTy = exprTy.getElementType();
    }
    // A dynamic extent cannot be pre-allocated: the inline reference stays.  getUnknownExtent() is kDynamic.
    if (shape.empty() || llvm::is_contained(shape, fir::SequenceType::getUnknownExtent())) return;

    mlir::OpBuilder b(&func.front(), func.front().begin());
    auto arrTy = fir::SequenceType::get(shape, eltTy);
    auto refTy = fir::ReferenceType::get(arrTy);
    auto alloca = b.create<fir::AllocaOp>(loc, arrTy);
    // The descriptor layer takes an intent-less array for a function-local transient only when the mangled name has a
    // function scope, else it leaks onto the SDFG signature.  Borrow the stem of a declare in this function.
    std::string scopePrefix;
    func.walk([&](hlfir::DeclareOp d) {
      if (!scopePrefix.empty()) return;
      auto un = d.getUniqName().str();
      auto e = un.rfind('E');
      if (e != std::string::npos) scopePrefix = un.substr(0, e + 1);
    });
    std::string const uniqName = scopePrefix + "QQlift_linalg_" + std::to_string(gid);
    mlir::NamedAttrList attrs;
    attrs.append("uniq_name", mlir::StringAttr::get(ctx, uniqName));
    llvm::SmallVector<mlir::Value, 4> extents;
    for (auto d : shape) {
      auto c = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(d));
      extents.push_back(c);
    }
    auto shapeOp = b.create<fir::ShapeOp>(loc, extents);
    attrs.append(hlfir_bridge::declareSegments(b, /*hasShape=*/true));
    auto decl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy},
                                           mlir::ValueRange{alloca.getResult(), shapeOp.getResult()}, attrs);

    // The consumers need an expression type, hence ``as_expr``.
    b.setInsertionPointAfter(redOp);
    auto liftedAssign = b.create<hlfir::AssignOp>(loc, redOp->getResult(0), decl.getResult(0));
    auto asExpr = b.create<hlfir::AsExprOp>(loc, resTy, decl.getResult(0),
                                            /*mustFree=*/mlir::Value{});

    redOp->getResult(0).replaceAllUsesExcept(asExpr.getResult(), liftedAssign);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLiftReductionOperandsPass() { return std::make_unique<LiftReductionOperandsPass>(); }

}  // namespace hlfir_bridge
