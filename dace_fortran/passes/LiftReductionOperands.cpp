// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// LiftReductionOperands.cpp  --  pre-lower reduction intrinsics that appear as
// inline expression operands.
// ============================================================================
//
// Motivation:
//     The bridge's ``buildExpr`` (expressions.cpp) handles scalar-shape
//     ops (arith.*, math.*, hlfir.designate, fir.load, ...) but has no
//     case for array-reducing intrinsics  --  ``hlfir.sum`` / ``maxval`` /
//     ``minval`` / ``product`` / ``any`` / ``all``.  Those map to scalar
//     values but can't be rendered as a tasklet expression: a tasklet
//     reads scalars, not array slices.
//
//     The dispatcher in ``dispatch.cpp`` already handles the top-level
//     case: ``target = MAXVAL(arr)`` routes to ``buildReduceNode`` /
//     ``buildSectionReduceAssign`` / ``buildElementalAnyAllReduce``.  The
//     gap is reductions used as INLINE operands:
//
//         max_vcfl_dyn = MAX(p_diag%max_vcfl_dyn, MAXVAL(vcflmax(s:e)))
//
//     ``buildExpr`` returns ``"?"`` for the inner ``MAXVAL``, the resulting
//     tasklet code ``_out = max(_in_..., ?)`` fails Python ``ast.parse``,
//     and the SDFG can't build.
//
// What the pass does:
//     For each ``hlfir.assign`` in the module, walk its RHS subtree for
//     any reduction op that is NOT the immediate RHS.  For each such
//     "nested" reduction:
//
//         1. Insert ``%tmp = fir.alloca T`` + ``%tmp_decl = hlfir.declare``
//            in the function entry, where T is the reduction's scalar
//            result type.
//         2. Insert ``hlfir.assign <reduction_op_result> to %tmp_decl#0``
//            immediately BEFORE the consuming assign.
//         3. Replace uses of the reduction op's result in the RHS subtree
//            with ``fir.load %tmp_decl#0``.
//
//     After this pass:
//         - The lifted ``temp = MAXVAL(slice)`` is a top-level reduction
//           assign  --  ``buildSectionReduceAssign`` handles it.
//         - The outer ``max_vcfl_dyn = MAX(p_diag_..., load(temp))``
//           sees only a scalar load  --  the existing buildExpr arith.maxnumf
//           handler renders it correctly.
//
//     The same temp holds a value assigned to a whole array or a section
//     that must be evaluated once: a reduction, ``count`` or linear algebra
//     result, or a scalar expression that reads an element of the target.
//
// Pipeline position:
//     After ``hlfir-flatten-structs`` (so designate chains on flattened
//     companions are already rewritten) and BEFORE the AST extractor's
//     dispatch (``buildAssignNode`` / ``buildExpr``).  Insertion point in
//     the bridge's DEFAULT_PIPELINE: directly before
//     ``hlfir-default-intent`` is fine.
//
// Out of scope:
//     * Reductions whose source is an ``hlfir.elemental`` (a compound
//       boolean expression).  The dispatcher's Mode-C path already
//       materialises a transient mask before calling the reduce; that
//       same path covers the lifted top-level case here.
// ============================================================================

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

/// True iff ``op`` is one of the array-reducing intrinsics that
/// ``buildExpr`` cannot render inline.
bool isReductionOp(mlir::Operation* op) {
  if (!op) return false;
  return mlir::isa<hlfir::SumOp, hlfir::ProductOp, hlfir::MinvalOp, hlfir::MaxvalOp, hlfir::AnyOp, hlfir::AllOp>(op);
}

/// True iff ``op`` is one of the dense-linalg intrinsics that the
/// dispatcher routes through a libcall (``hlfir.matmul`` /
/// ``hlfir.matmul_transpose`` / ``hlfir.transpose`` /
/// ``hlfir.dot_product``).  ``buildExpr`` returns ``?`` when these
/// appear nested inside a larger expression (e.g.
/// ``MATMUL(TRANSPOSE(a), q) / tpi`` -- the division consumes the
/// matmul result element-wise, the matmul itself never reaches the
/// libcall dispatcher).  Same lift-to-temp strategy as the reduction
/// path, but the temp is an array (or a scalar for ``dot_product``).
///
/// QE's ``vcut_get`` (and ``vexx_bp_k_gpu`` callees) trip this:
/// ``i_real = (MATMUL(TRANSPOSE(vcut % a), q)) / tpi`` lowers to an
/// ``hlfir.matmul_transpose`` whose result is consumed by an
/// ``hlfir.elemental`` (the per-element ``/`` over the rank-1
/// matmul result).  The bridge's elemental walker tries to render
/// the matmul value inline, fails, and emits ``?`` into the
/// tasklet body.  Lifting it to a top-level
/// ``temp = MATMUL_TRANSPOSE(...)`` assign lets the libcall
/// machinery materialise the GEMM (with the transpose flag, no
/// separate ``Transpose`` libcall on the input matrix) into an
/// explicit transient that the elemental can then load
/// element-by-element.
bool isLiftableLinalgOp(mlir::Operation* op) {
  if (!op) return false;
  return mlir::isa<hlfir::MatmulOp, hlfir::MatmulTransposeOp, hlfir::TransposeOp, hlfir::DotProductOp>(op);
}

/// ``hlfir.count`` is lifted like the others and lowers to ``CountLibraryNode``.
bool isLiftableOp(mlir::Operation* op) {
  return isReductionOp(op) || isLiftableLinalgOp(op) || mlir::isa<hlfir::CountOp>(op);
}

/// Find every liftable op transitively used by ``rootOp`` (the RHS of
/// an assign) -- except the rootOp itself.  "Liftable" covers both
/// array reductions (sum/product/min/max/any/all) and dense-linalg
/// libcalls (matmul/matmul_transpose/transpose/dot_product); see
/// ``isLiftableOp``.  Returns them in postorder so callers process
/// inner ops before outer (lifting an inner ``matmul`` to a temp
/// before its consumer is rewritten avoids dangling references in
/// the outer rewrite).
void collectNestedLiftable(mlir::Operation* rootOp, llvm::SmallVectorImpl<mlir::Operation*>& out) {
  if (!rootOp) return;
  llvm::SmallVector<mlir::Operation*, 8> stack;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;

  // True iff ``desc`` is ``anc`` itself or nested anywhere inside it.
  auto containedIn = [](mlir::Operation* anc, mlir::Operation* desc) {
    for (mlir::Operation* o = desc; o; o = o->getParentOp())
      if (o == anc) return true;
    return false;
  };

  // Push every op that FEEDS ``op``: its direct operands, PLUS any value
  // captured by ``op``'s nested regions but defined OUTSIDE them.  The
  // second case is the crux of the ``c + MAXVAL(a+b-1)`` broadcast: the
  // reduction's scalar result is loop-invariant, so flang computes it
  // ONCE outside the consuming ``hlfir.elemental`` and the elemental's
  // body references it as a region capture -- NOT as an operand of the
  // elemental op.  An operands-only walk silently skips it, the lift
  // never fires, and ``buildExpr`` later renders the inline reduction as
  // ``?`` (``emit_tasklet`` then aborts).  Walking ``op``'s regions and
  // collecting externally-defined captures (``containedIn`` excludes the
  // per-element body ops, which must NOT be hoisted) closes that gap.
  // ``op->walk`` visits ``op`` itself first, so its direct operands are
  // covered by the same loop (their defs are never contained in ``op``).
  auto pushFeeders = [&](mlir::Operation* op) {
    op->walk([&](mlir::Operation* inner) {
      for (auto v : inner->getOperands()) {
        auto* def = v.getDefiningOp();
        if (!def || containedIn(op, def)) continue;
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

    // Counter for unique temp names per function.
    llvm::DenseMap<mlir::func::FuncOp, unsigned> liftCounter;

    // Two-pass: collect first, mutate after  --  modifying the IR
    // mid-walk would invalidate iterators.
    struct Job {
      hlfir::AssignOp consumer;
      mlir::Operation* redOp;
    };
    llvm::SmallVector<Job, 16> jobs;

    getOperation().walk([&](hlfir::AssignOp assign) {
      auto rhs = assign.getRhs();
      auto* rhsOp = rhs.getDefiningOp();
      if (!rhsOp) return;
      // If the RHS itself is a liftable op, the dispatcher already
      // handles it  --  leave alone.  Only lift NESTED ones.
      // Its Reduce or library node writes one element, so one value for a whole
      // array or a section is lifted too and then spread as a scalar.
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

  /// Materialise a temp local for the liftable op's result, emit
  /// ``hlfir.assign <op> to <local>`` before the consuming assign,
  /// and rewrite the consuming RHS to read from the local.  Scalar
  /// results get a ``fir.alloca`` + ``fir.load`` pair; array
  /// results (``hlfir.matmul`` / ``transpose`` / dim-reduction)
  /// get a ``fir.alloca !fir.array<NxT>`` + ``hlfir.declare`` and
  /// uses are rewritten to the declare's box result.
  void lift(hlfir::AssignOp consumer, mlir::Operation* redOp,
            llvm::DenseMap<mlir::func::FuncOp, unsigned>& liftCounter) {
    auto func = consumer->getParentOfType<mlir::func::FuncOp>();
    if (!func) return;
    if (redOp->getNumResults() != 1) return;
    auto resTy = redOp->getResult(0).getType();

    // Classify the result shape: scalar, FIR-typed array, or
    // HLFIR-expr array.  Scalar results land in the original
    // alloca + fir.load pattern.  Array results need an HLFIR
    // associate (the FIR allocate-and-declare pattern matches a
    // Fortran-source local) so the consuming hlfir.elemental can
    // load element-by-element.
    bool isScalar = true;
    int64_t arrayRank = 0;
    mlir::Type arrayEltTy;
    if (mlir::isa<fir::SequenceType>(resTy)) {
      isScalar = false;
      auto seq = mlir::cast<fir::SequenceType>(resTy);
      arrayRank = seq.getDimension();
      arrayEltTy = seq.getEleTy();
    } else if (auto exprTy = mlir::dyn_cast<hlfir::ExprType>(resTy)) {
      if (!exprTy.isScalar()) {
        isScalar = false;
        arrayRank = exprTy.getShape().size();
        arrayEltTy = exprTy.getElementType();
      }
    }

    // Array-result lift: lifting via ``fir.alloca +
    // hlfir.declare + hlfir.assign + hlfir.as_expr`` does not work: the
    // downstream ``buildLibCallNode``'s ``traceToDecl`` does not
    // walk through ``hlfir.as_expr``, leaving the libcall source
    // name empty.  Until that gap is closed, only EMIT THE LOUD
    // ERROR for matmul/transpose ops whose result feeds a
    // non-liftable consumer (an arith op, an hlfir.elemental's
    // hlfir.apply, etc.) -- i.e. the actual inline-in-expression
    // case the bridge can't render.
    //
    // Skip the error when every user of the op's result is ANOTHER
    // liftable op (e.g. ``hlfir.matmul(hlfir.transpose(A), q)``:
    // the transpose's only user is the matmul, which is itself a
    // liftable op and will be processed by the libcall dispatcher
    // as a whole-assign ``MATMUL(TRANSPOSE(...))``).  Same for the
    // consuming ``hlfir.assign`` (if the lifted op IS the
    // assign's direct RHS, the dispatcher already handles it --
    // collectNestedLiftable would not have collected it but the
    // safety check stays explicit).
    if (!isScalar) {
      // GENERAL array-result lift.  A library op's array result is not a
      // Fortran-source array, so any consumer that needs a NAMED array
      // operand would otherwise resolve to an empty source.  Materialise the
      // op once into ``<scope>QQlift_linalg_N`` + ``hlfir.as_expr`` (a real
      // local transient) and let the consumer read it through the as_expr
      // (``traceToDecl`` peels the as_expr back to the declare).  This makes
      // ALL library-op-feeding-library-op compositions work uniformly:
      //
      //   SUM(MATMUL(a,b))            reduction over linalg
      //   MAXVAL(MATMUL(a,b))         "
      //   MATMUL(MATMUL(a,b), c)      linalg over linalg (non-fusing)
      //   DOT_PRODUCT(MATMUL(a,b), v) "
      //   SUM(MAXVAL(a, dim=1))       reduction over a dim-reduction
      //
      // Consumers that must NOT be lifted here:
      //   * hlfir.apply / hlfir.shape_of  -- an enclosing hlfir.elemental's
      //     body; control_flow.cpp's ``_libtmp_`` path already pre-emits a
      //     transient for the libcall result it reads element-by-element.
      //   * the GEMM transpose-flag fusion: a ``hlfir.transpose`` feeding a
      //     ``hlfir.matmul`` / ``matmul_transpose`` is rendered as ONE GEMM
      //     (with the transpose flag) by the libcall dispatcher.
      //   * a consuming ``hlfir.assign`` (the op is already stored to a
      //     named local) or ``hlfir.destroy`` (bufferization cleanup).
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
          // Apply / ShapeOf / Assign handled by the elemental ``_libtmp_`` path
          // or whole-assign; ``hlfir.destroy`` is bufferization cleanup -- ignore.
        } else {
          anyArithInline = true;
        }
      }
      if (needsMaterialise) {
        liftArrayResult(consumer, redOp, liftCounter, arrayRank, arrayEltTy);
        return;
      }
      // A linalg result fed STRAIGHT into a bare arith op (no elemental, no
      // library consumer) is the one inline shape the bridge still can't
      // render element-wise -- surface it loudly rather than emit a ``?``
      // tasklet.  (Array-result reductions only reach arith through an
      // enclosing elemental, which the ``_libtmp_`` path handles.)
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

    // Emit the lifted assign and load IMMEDIATELY AFTER the
    // reduction op  --  placing them at the consumer's location would
    // put the load AFTER existing uses of the reduction (e.g.
    // ``arith.cmpf %scalar, %maxval`` followed by
    // ``arith.select`` followed by the assign), and rewriting those
    // earlier uses to reference the load would violate dominance.
    // After-the-reduction placement keeps the load before every
    // existing use; the reduction op itself stays at its original
    // position and the new ``hlfir.assign`` plus ``fir.load`` form
    // a tight pair right behind it.  The dispatcher then sees the
    // lifted assign as a top-level ``temp = REDUCTION(...)`` and
    // routes through the existing reduce-emit machinery; consuming
    // sites read the scalar load uniformly.
    mlir::OpBuilder b(redOp->getContext());
    b.setInsertionPointAfter(redOp);
    auto liftedAssign = b.create<hlfir::AssignOp>(loc, redOp->getResult(0), decl.getResult(0));
    auto load = b.create<fir::LoadOp>(loc, decl.getResult(0));

    // Replace every existing use of ``redOp`` with the load,
    // EXCEPT the just-emitted ``hlfir.assign`` (which intentionally
    // takes the reduction's original result as its source).
    llvm::SmallPtrSet<mlir::Operation*, 4> const exceptions{liftedAssign};
    redOp->getResult(0).replaceAllUsesExcept(load.getResult(), exceptions);
  }

  /// Materialise an inline ``hlfir.matmul`` / ``transpose`` / dim-
  /// reducing intrinsic whose result is an array.  Emits a
  /// ``fir.alloca !fir.array<...x T>`` + ``hlfir.declare`` (matches
  /// the FIR shape Flang emits for a Fortran-source local), then
  /// ``hlfir.assign <op-result> to <declare-result>``, and rewrites
  /// every use of the op's result to read from the declare's box
  /// (#0) result.  The declare's #0 has the SAME box / ref type the
  /// consuming ``hlfir.elemental`` (or other array consumer) expects
  /// when the operand came from a normal Fortran-source array
  /// declaration -- so no per-consumer rewrite is needed beyond
  /// ``replaceAllUsesExcept``.
  static void liftArrayResult(hlfir::AssignOp consumer, mlir::Operation* redOp,
                              llvm::DenseMap<mlir::func::FuncOp, unsigned>& liftCounter, int64_t rank,
                              mlir::Type eltTy) {
    auto func = consumer->getParentOfType<mlir::func::FuncOp>();
    if (!func || rank <= 0 || !eltTy) return;

    unsigned const gid = liftCounter[func]++;
    auto loc = redOp->getLoc();
    auto* ctx = func.getContext();

    // Determine the shape from the op's first operand for matmul /
    // transpose; for dim-reductions the shape would need to be
    // computed from the source array minus the reduced dim, which
    // hlfir.expr<NxT> already encodes -- so we read the static
    // dims from the result type when we have them.  When a dim is
    // dynamic (``?``), we cannot pre-allocate a static array; bail
    // and leave the inline reference for the downstream emitter to
    // either handle or surface the ``?`` placeholder.
    llvm::SmallVector<int64_t, 4> shape;
    auto resTy = redOp->getResult(0).getType();
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(resTy)) {
      for (auto d : seq.getShape()) shape.push_back(d);
    } else if (auto exprTy = mlir::dyn_cast<hlfir::ExprType>(resTy)) {
      for (auto d : exprTy.getShape()) shape.push_back(d);
    } else {
      return;
    }
    for (auto d : shape)
      // ``fir::SequenceType::getUnknownExtent()`` IS ``mlir::ShapedType::kDynamic``
      // (same sentinel value), so one check covers both extent conventions.
      if (d == fir::SequenceType::getUnknownExtent()) return;  // dynamic shape -- can't pre-allocate statically.

    // ``fir.alloca !fir.array<N x T>`` + ``hlfir.declare`` at the
    // function entry block -- mirrors Flang's lowering for a
    // Fortran-source local of the same shape, so downstream passes
    // see a normal source-local declare to walk.
    mlir::OpBuilder b(&func.front(), func.front().begin());
    auto arrTy = fir::SequenceType::get(shape, eltTy);
    auto refTy = fir::ReferenceType::get(arrTy);
    auto alloca = b.create<fir::AllocaOp>(loc, arrTy);
    // Give the temp the enclosing function's LOCAL-scope uniq_name stem
    // (``_QM<mod>F<func>E...`` / ``_QF<func>E...``) rather than a bare
    // ``_QQlift_linalg_N``.  The descriptor layer classifies an intent-
    // empty ARRAY as a function-local TRANSIENT (vs a caller-bindable
    // module global) via ``_global_is_baked_constant``, whose proxy is the
    // ``F`` / ``EC`` scope marker in the mangled name.  A scope-less name
    // bottoms out as a module global and leaks onto the SDFG signature as a
    // required kwarg.  Steal the stem (up to and including the last ``E``)
    // from any existing declare in this function so the synthesized local
    // is scoped correctly across module-procedure / free-function forms.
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
    // Build a shape value for hlfir.declare -- one fir.shape with
    // the constant extents from ``shape``.
    llvm::SmallVector<mlir::Value, 4> extents;
    for (auto d : shape) {
      auto c = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(d));
      extents.push_back(c);
    }
    auto shapeOp = b.create<fir::ShapeOp>(loc, extents);
    attrs.append(hlfir_bridge::declareSegments(b, /*hasShape=*/true));
    auto decl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy},
                                           mlir::ValueRange{alloca.getResult(), shapeOp.getResult()}, attrs);

    // Emit ``hlfir.assign <op-result> to <decl#0>`` immediately
    // after the linalg op, then convert the materialised variable
    // back to an ``!hlfir.expr<...>`` via ``hlfir.as_expr`` so the
    // existing consumers (``hlfir.shape_of`` / ``hlfir.apply`` /
    // ``hlfir.elemental``) keep their expected operand type.  The
    // declare's #0 result (a ``!fir.ref<!fir.array<...x T>>``) can
    // NOT replace the op's result directly because those consumers
    // require the HLFIR expression type, not a FIR ref -- the
    // ``hlfir.as_expr`` round-trip recovers the type so use
    // replacement is a simple SSA swap.
    b.setInsertionPointAfter(redOp);
    auto liftedAssign = b.create<hlfir::AssignOp>(loc, redOp->getResult(0), decl.getResult(0));
    auto asExpr = b.create<hlfir::AsExprOp>(loc, resTy, decl.getResult(0),
                                            /*mustFree=*/mlir::Value{});

    // Replace every existing use of the op's result with the
    // as_expr result, EXCEPT the just-emitted hlfir.assign.
    llvm::SmallPtrSet<mlir::Operation*, 4> const exceptions{liftedAssign};
    redOp->getResult(0).replaceAllUsesExcept(asExpr.getResult(), exceptions);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLiftReductionOperandsPass() { return std::make_unique<LiftReductionOperandsPass>(); }

}  // namespace hlfir_bridge
