// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// RewriteSequenceAssociation.cpp  --  collapse Fortran's sequence-association
// adapter (scalar element passed to an array dummy) into an explicit slice.
// ============================================================================
//
// The Fortran 2003 standard (section12.4.1.5) lets a caller pass a single
// element of an array where the formal expects an explicit-shape or
// assumed-size array  --  the formal then sees ``N`` consecutive elements
// starting at the given element.  Flang lowers this with a deterministic
// IR shape:
//
//   %elt   = hlfir.designate %parent (%idx)            : !fir.ref<T>
//   %arr   = fir.convert     %elt                      : !fir.ref<T> ->
//   !fir.ref<!fir.array<?xT>> %decl  = hlfir.declare   %arr (%shape) {...} :
//   (!fir.ref<!fir.array<?xT>>, !fir.shape<1>) -> ...
//   ... uses of %decl#0 / #1 ...
//
// The ``fir.convert`` from a rank-0 ref to a rank-1 ref is the
// sequence-association marker  --  flang inserts it ONLY for this case;
// other rank changes lower through ``fir.embox`` / ``fir.rebox`` /
// ``hlfir.designate`` triplet sections, never through
// ``fir.convert``.  The scalar source's defining op is always an
// element-form ``hlfir.designate`` (no triplet, no shape operand).
//
// Detection signal is therefore deterministic, not heuristic.  See
// the references at the bottom of this comment for the IR shape and
// language semantics.
//
// Rewrite (this pass)
// -------------------
// Replace the converted view with a real section designate of
// ``%parent`` covering ``[idx, idx + N - 1]``:
//
//   %lo    = arith.constant <idx>                           : index
//   %hi    = arith.addi    %lo, <N - 1>                     : index
//   %sec   = hlfir.designate %parent (lo:hi:1) shape ...    :
//   !fir.box<!fir.array<NxT>>
//
// Every use of ``%decl#0`` / ``%decl#1`` is rewritten to the section's
// result.  The bridge's existing per-element designate / box-aware
// reduction lowering then handles the section like any other sliced
// view.  The declare, convert, and element-form designate become dead
// and are erased.
//
// Supported variants
// ------------------
// The Fortran-language patterns below all surface as the same IR
// adapter shape (rank-0 -> rank-1 ``fir.convert`` of an element designate)
//  --  the variants differ only in how the formal's *extent* and the
// *parent rank* travel into the IR.  Each row corresponds to a unit
// test in ``tests/rewrite_sequence_association_test.py``.
//
//   1. Constant literal extent: ``f(d(11), 5)``.
//      Extent reaches the inlined callee through flang's
//      ``__assoc_scalar`` adapter (alloca + single ``fir.store`` + load).
//      ``traceStoredConstant`` recovers the literal.
//
//   2. Constant arithmetic extent: ``f(d(11), 2*K + 1)`` with ``K``
//      itself a literal.  Extent expression folds through ``arith.muli``
//      / ``addi`` / ``subi`` / ``divsi`` after recursive trace.
//
//   3. Module / parameter constant extent: ``integer, parameter ::
//      NMAX = 50`` then ``f(d(11), NMAX)``.  Folds through
//      ``fir.address_of @global`` + the global's ``fir.global``
//      initialiser body.
//
//   4. Runtime-symbolic extent: ``f(d(11), sz)`` with ``sz`` computed at
//      runtime, OR extent pulled from another array's descriptor via
//      ``fir.box_dims``.  Cannot fold to a constant; we fall back to a
//      runtime-extent section ``box<array<?xT>>`` whose triplet upper
//      bound is the original extent value (``hi = lo + extent - 1``).
//      The bridge's section-aware reductions handle the runtime hi via
//      its existing buildIndexExpr machinery.
//
//   5. Multi-dim parent (the QE / BLAS pattern): ``ZGEMM(d(1, j), ldd,
//      ...)`` where ``d`` is rank-2.  Source designate has ``K`` scalar
//      indices.  We emit a section that places a triplet on the FIRST
//      dimension and passes the remaining indices through as scalars,
//      yielding a rank-1 view of length ``ldd`` along the column-major
//      contiguous dimension (e.g. ``d(1:ldd, j)`` for ``ZGEMM(d(1,j),
//      ldd, ...)``).
//
//   6. Multi-dim parent read and written element by element, where the
//      associated elements may run past the first dimension: ICON's
//      ``init_zero_contiguous_dp(z_rho_e(1, 1, jb), nproma * nlev * n)``.
//      Unless constants prove ``e0 - lb0 + N <= ext0``, every element
//      ``formal(i)`` becomes the parent element at the same position in
//      array element order (``delineariseElementUses``), so each index
//      stays inside its dimension and a layout change of the parent keeps
//      the program's meaning.
//
// Pipeline placement
// ------------------
// Runs AFTER ``hlfir-inline-all`` (so the inlined callee body's
// declare-of-converted-ref is visible) and BEFORE
// ``hlfir-flatten-structs`` (so the section view feeds into the
// usual designate-rewrite path).  The pass is a no-op on programs
// that don't use sequence association, so leaving it in the default
// pipeline costs nothing on programs that don't trigger it.
//
// Co-dependent change: ``bridge/ast/dispatch.cpp`` peels through
// ``fir.convert`` chains BEFORE pattern-matching ``hlfir.sum`` /
// ``minval`` / ``any`` / ``all`` / etc. against an ``hlfir.designate``.
// After this pass fires, the section it emits is sometimes wrapped in
// a box-shape canonicalisation convert (``box<array<NxT>>`` ->
// ``box<array<?xT>>``) before the reduction op consumes it.  Without
// the peel, the bridge would fall back to the whole-array reduce path
// instead of the section-aware one and produce wrong results.
//
// Caveats / NOT handled
// ---------------------
// * Insertion point is the line *after* ``formalDecl``.  This is
//   required for the runtime-symbolic case (variant 4): the extent
//   Value is defined inside the inlined callee and dominates only
//   uses below the declare.  The constant-N path inserts there too
//   for symmetry  --  constants don't have dominance issues anyway.
//
// * A formal used whole (``sum``, GEMM, passed on as an array) that may
//   run past the first dimension of a multi-dim parent becomes a view,
//   or an error if the storage behind the element is not contiguous.
//   Element-wise formals are delinearised instead (variant 6).
//
// * The pass walks the WHOLE module (all ``fir.convert`` ops in every
//   function).  Multiple sequence-association sites all rewrite
//   independently in a single pass.  Re-running the pass is a no-op:
//   the rewritten section designate is in triplet form, which
//   ``matchSeqAdapter`` rejects up-front.
//
// * CHARACTER substring sequence association  --  ``call sub(s(i:j))``
//   passing a substring slice  --  is a DIFFERENT IR shape (uses the
//   ``substring`` operand on ``hlfir.designate``).  We don't handle
//   it; it surfaces as the un-rewritten convert and the bridge's
//   downstream gate flags it.
//
// * Stride > 1 at the call site is impossible  --  Fortran call sites
//   can only pass a single element ``d(idx)``, not a strided
//   reference.  Triplet-form actuals (``d(lo:hi:s)``) are NOT
//   sequence association  --  they're real array sections that flang
//   lowers through ``hlfir.designate`` triplet without a convert.
//   Handled by the ``isTriplet -> reject`` early-out in
//   ``matchSeqAdapter``.
//
// * ``N == 0`` (constant): pass bails (returns without rewriting) so
//   no zero-extent section gets emitted.  ``N == 0`` (symbolic): we
//   emit the section unchanged; a runtime extent of 0 yields an
//   empty triplet which the bridge's section-reduce loop handles
//   natively (zero-iteration accumulator).
//
// * The pass requires a ``fir.shape`` defining op on the formal
//   declare's shape operand.  Programs whose extent comes from a
//   non-``fir.shape`` source (extremely rare  --  typically the
//   canonicaliser has already produced ``fir.shape``) are left
//   alone.
//
// References
// ----------
// * HLFIR design overview, ``hlfir.designate`` / ``hlfir.associate``
//   semantics  --  https://flang.llvm.org/docs/HighLevelFIR.html
// * Current HLFIR spec (main)  --
// https://github.com/llvm/llvm-project/blob/main/flang/docs/HighLevelFIR.md
// * Variable / Expression value concepts (LLVM 18.1.0)  --
//   https://releases.llvm.org/18.1.0/tools/flang/docs/HighLevelFIR.html
// * Fortran Discourse: explicit-shape and assumed-size arrays + sequence
// association  --
//   https://fortran-lang.discourse.group/t/explicit-shape-and-assumed-size-arrays-and-sequence-association/2783
// * FIR Language Reference (``fir.convert`` operand-shape rules)  --
//   https://flang.llvm.org/docs/FIRLangRef.html
// * Representation of Fortran function calls (LLVM 13.0.0)  --
//   https://releases.llvm.org/13.0.0/tools/flang/docs/Calls.html
// ============================================================================

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

// Forward decl: mutual recursion between traceConstIndex and
// traceStoredConstant.
static std::optional<int64_t> traceConstIndex(mlir::Value v);

/// Recover a constant value stored into an alloca.  Used to fold
/// flang's ``__assoc_scalar`` adapter (literal-passed-by-reference at a
/// call site): the literal lands in an alloca via a single
/// ``fir.store`` and is read back through ``fir.load`` of the formal
/// dummy's declare.  Walks through any number of ``hlfir.declare``
/// re-declares aliasing the same underlying alloca.  Returns nullopt
/// if the alloca has multiple stores (genuinely runtime-varying
/// value) or the stored value isn't itself a foldable constant.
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

/// Walk a ``fir.global`` to its initialiser constant.  Used to fold
/// ``integer, parameter :: NMAX = 50`` references  --  flang lowers
/// these to a ``fir.address_of @<global>`` + ``fir.load`` chain.  The
/// global's body is a tiny region whose terminating ``fir.has_value``
/// op carries the initial value.  A module or SAVE
/// variable also has one, which says nothing about its value later.
std::optional<int64_t> traceGlobalInitialiser(mlir::SymbolRefAttr name, mlir::Operation* anchor) {
  auto module = anchor->getParentOfType<mlir::ModuleOp>();
  if (!module) return std::nullopt;
  auto sym = module.lookupSymbol(name.getLeafReference());
  auto global = mlir::dyn_cast_or_null<fir::GlobalOp>(sym);
  if (!global || global.getConstant() != true) return std::nullopt;
  if (global.getRegion().empty()) return std::nullopt;
  for (auto& op : global.getRegion().front()) {
    if (auto hv = mlir::dyn_cast<fir::HasValueOp>(op)) return traceConstIndex(hv.getResval());
  }
  return std::nullopt;
}

/// Trace an MLIR Value back to a constant ``index`` value if possible.
/// Walks every fold-to-constant pattern flang emits for the formal's
/// extent operand on a sequence-association adapter:
///
///   * ``arith.constant`` (terminal).
///   * ``fir.convert`` (transparent  --  same value, different ABI type).
///   * ``arith.addi`` / ``subi`` / ``muli`` / ``divsi`` of constants  --
///     covers ``real :: arr(2*K+1)`` etc. when the operands fold.
///   * ``arith.select sgt(x,0), x, 0``  --  flang's nonneg-extent clamp
///     wrapping every dynamic-shape operand.
///   * ``fir.load`` of an alloca with a single dominating ``fir.store``
///     of a foldable value  --  the ``__assoc_scalar`` literal adapter
///     and the ``parameter`` constant address-of pattern.
///   * ``fir.address_of @global`` followed by ``fir.load``  --  module-
///     level ``parameter`` constants whose initialiser is itself a
///     constant.  The initialiser is read from the global's
///     ``fir.has_value`` terminator.
///
/// Returns nullopt for every other op (most importantly ``fir.load`` of
/// a multi-store variable, ``fir.box_dims``, or any reference that's
/// genuinely runtime-varying).  The caller falls back to the symbolic
/// rewrite in that case.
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
    if (auto add = mlir::dyn_cast<mlir::arith::AddIOp>(def)) {
      auto a = traceConstIndex(add.getLhs());
      auto b2 = traceConstIndex(add.getRhs());
      if (a && b2) return *a + *b2;
      return std::nullopt;
    }
    if (auto sub = mlir::dyn_cast<mlir::arith::SubIOp>(def)) {
      auto a = traceConstIndex(sub.getLhs());
      auto b2 = traceConstIndex(sub.getRhs());
      if (a && b2) return *a - *b2;
      return std::nullopt;
    }
    if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(def)) {
      auto a = traceConstIndex(mul.getLhs());
      auto b2 = traceConstIndex(mul.getRhs());
      if (a && b2) return *a * *b2;
      return std::nullopt;
    }
    if (auto div = mlir::dyn_cast<mlir::arith::DivSIOp>(def)) {
      auto a = traceConstIndex(div.getLhs());
      auto b2 = traceConstIndex(div.getRhs());
      if (a && b2 && *b2 != 0) return *a / *b2;
      return std::nullopt;
    }
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      // Both branches agree -> done.
      auto t = traceConstIndex(sel.getTrueValue());
      auto f = traceConstIndex(sel.getFalseValue());
      if (t && f && *t == *f) return t;
      // Otherwise resolve via the condition: ``select sgt(x,0), x, 0``
      // (flang's nonneg-extent clamp) folds when x is a known constant.
      if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(sel.getCondition().getDefiningOp())) {
        auto lhs = traceConstIndex(cmp.getLhs());
        auto rhs = traceConstIndex(cmp.getRhs());
        if (!lhs || !rhs) return std::nullopt;
        using P = mlir::arith::CmpIPredicate;
        bool taken = false;
        switch (cmp.getPredicate()) {
          case P::eq:
            taken = (*lhs == *rhs);
            break;
          case P::ne:
            taken = (*lhs != *rhs);
            break;
          case P::slt:
            taken = (*lhs < *rhs);
            break;
          case P::sle:
            taken = (*lhs <= *rhs);
            break;
          case P::sgt:
            taken = (*lhs > *rhs);
            break;
          case P::sge:
            taken = (*lhs >= *rhs);
            break;
          default:
            return std::nullopt;
        }
        return taken ? t : f;
      }
      return std::nullopt;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      // Try the ``__assoc_scalar`` (alloca + single store) path first.
      if (auto fromStore = traceStoredConstant(ld.getMemref())) return fromStore;
      // Fall through to the address_of @global path.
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

/// Recognise a SeqAssociation adapter: ``fir.convert`` from
/// ``fir.ref<T>`` (rank 0) to ``fir.ref<fir.array<...xT>>`` (rank 1+),
/// where the source is an element-form ``hlfir.designate``.  Returns
/// the source designate on match, null otherwise.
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
  // Must be element form (any-triplet -> already a section, skip).
  for (bool const b : dg.getIsTriplet())
    if (b) return {};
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

/// Lower bound and extent of one array dimension.  A null lower bound means 1.
struct Dim {
  mlir::Value lb;
  mlir::Value extent;
};

/// The dimensions a ``fir.shape`` / ``fir.shape_shift`` gives, empty for any other value.
llvm::SmallVector<Dim, 4> dimsOf(mlir::Value shapeVal) {
  auto* shapeDef = shapeVal ? shapeVal.getDefiningOp() : nullptr;
  llvm::SmallVector<Dim, 4> dims;
  if (auto shape = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeDef)) {
    for (mlir::Value const e : shape.getExtents()) dims.push_back({mlir::Value{}, peelExtentClamp(e)});
  } else if (auto shift = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
    for (auto [lb, e] : llvm::zip_equal(shift.getOrigins(), shift.getExtents()))
      dims.push_back({lb, peelExtentClamp(e)});
  }
  return dims;
}

/// The dimensions of the array an element designate indexes, read from the shape operand of its ``hlfir.declare`` or,
/// for an array member, of the designate itself.  Empty when there is none (a loaded allocatable box).
llvm::SmallVector<Dim, 4> parentDims(hlfir::DesignateOp eltDg) {
  mlir::Value shape = eltDg.getComponentShape();
  if (!eltDg.getComponentAttr())
    if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(eltDg.getMemref().getDefiningOp()))
      shape = decl.getShape();
  auto dims = dimsOf(shape);
  if (dims.size() != eltDg.getIndices().size()) return {};
  return dims;
}

/// A scalar variable or a scalar member of a record variable.
struct Variable {
  const void* id = nullptr;    ///< the variable: its symbol for a global, else the value that defines its storage
  mlir::StringAttr component;  ///< the member, null for the variable itself
  mlir::Value root;
  llvm::SmallVector<mlir::Value, 4> addresses;  ///< every address of the variable in the function
};

/// The variable behind the reference ``ref``, through re-declares.  No ``id`` for anything else, as an array element.
Variable variableOf(mlir::Value ref) {
  Variable var;
  for (var.root = peelFirConverts(ref); auto* def = var.root.getDefiningOp(); var.root = peelFirConverts(var.root)) {
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      var.root = decl.getMemref();
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def);
               dg && dg.getComponentAttr() && dg.getIndices().empty() && !var.component) {
      var.component = dg.getComponentAttr();
      var.root = dg.getMemref();
    } else {
      break;
    }
  }
  auto global = var.root.getDefiningOp<fir::AddrOfOp>();
  auto func = global ? global->getParentOfType<mlir::func::FuncOp>() : mlir::func::FuncOp{};
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(var.root);
  if (func) {
    var.id = global.getSymbol().getAsOpaquePointer();
    func.walk([&](fir::AddrOfOp other) {
      if (other.getSymbol() == global.getSymbol()) var.addresses.push_back(other.getResult());
    });
  } else if (var.root.getDefiningOp<fir::AllocaOp>() ||
             (arg && mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))) {
    var.id = var.root.getAsOpaquePointer();
    var.addresses.push_back(var.root);
  }
  return var;
}

/// What the function writes to a ``Variable``.
struct Writes {
  llvm::SmallVector<mlir::Value, 4> values;        ///< the values stored
  llvm::SmallVector<mlir::Operation*, 4> writers;  ///< the stores and the calls that may write it
};

/// The writes to ``var``, nullopt when one may be missed (its address goes somewhere unknown).
std::optional<Writes> writesTo(const Variable& var) {
  Writes writes;
  llvm::SmallVector<std::pair<mlir::Value, bool>, 8> aliases;  // and whether it is the record, not yet the member
  for (mlir::Value const address : var.addresses) aliases.emplace_back(address, static_cast<bool>(var.component));
  for (size_t i = 0; i < aliases.size(); ++i) {
    auto const [alias, record] = aliases[i];
    for (mlir::OpOperand& use : alias.getUses()) {
      mlir::Operation* const op = use.getOwner();
      auto store = mlir::dyn_cast<fir::StoreOp>(op);
      auto assign = mlir::dyn_cast<hlfir::AssignOp>(op);
      auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op);
      auto call = mlir::dyn_cast<fir::CallOp>(op);
      if (mlir::isa<fir::LoadOp, hlfir::EndAssociateOp>(op) || (assign && assign.getRhs() == alias)) continue;
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(op); decl && decl.getMemref() == alias) {
        aliases.emplace_back(decl.getResult(0), record);
        aliases.emplace_back(decl.getResult(1), record);
      } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(op); cv && mlir::isa<fir::ReferenceType>(cv.getType())) {
        aliases.emplace_back(cv.getResult(), record);
      } else if (record && dg && dg.getMemref() == alias && dg.getComponentAttr()) {
        if (dg.getComponentAttr() == var.component) aliases.emplace_back(dg.getResult(), false);
      } else if (!record && ((store && store.getMemref() == alias) || assign)) {
        writes.values.push_back(store ? store.getValue() : assign.getRhs());
        writes.writers.push_back(op);
      } else if (call) {
        if (!externalOnlyReads(call, use.getOperandNumber())) writes.writers.push_back(op);
      } else {
        return std::nullopt;
      }
    }
  }
  return writes;
}

/// Whether none of ``writers`` runs between ``a`` and ``b``, two operations of which one always runs before the other.
bool nothingBetween(mlir::Operation* a, mlir::Operation* b, llvm::ArrayRef<mlir::Operation*> writers) {
  if (a == b || writers.empty()) return true;
  mlir::Block* block = a->getBlock();
  while (block && !block->findAncestorOpInBlock(*b))
    block = block->getParentOp() ? block->getParentOp()->getBlock() : nullptr;
  if (!block) return false;
  mlir::Operation* first = block->findAncestorOpInBlock(*a);
  mlir::Operation* last = block->findAncestorOpInBlock(*b);
  if (last->isBeforeInBlock(first)) std::swap(first, last);
  return llvm::all_of(writers, [&](mlir::Operation* writer) {
    auto* at = block->findAncestorOpInBlock(*writer);
    return !at || at->isBeforeInBlock(first) || last->isBeforeInBlock(at);
  });
}

/// ``variable + offset`` with the value ``read`` finds in the variable, or ``offset`` alone.
struct Sum {
  const void* variable = nullptr;
  mlir::StringAttr component;
  int64_t offset = 0;
  mlir::Operation* read = nullptr;
  llvm::SmallVector<mlir::Operation*, 4> writers;  ///< what may change the variable

  /// Whether ``other`` has the same variable with the same value.
  bool sameVariable(const Sum& other) const {
    return variable == other.variable && component == other.component &&
           (!variable || nothingBetween(read, other.read, writers));
  }
};

/// ``v`` as a ``Sum``, through converts, the extent clamp, added constants and local variables written only once.
std::optional<Sum> sumOf(mlir::Value v) {
  int64_t offset = 0;
  for (int i = 0; i < 32 && v; ++i) {
    if (auto c = traceConstIndex(v)) return Sum{nullptr, {}, offset + *c};
    v = peelExtentClamp(v);
    auto* def = v.getDefiningOp();
    if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(def)) {
      v = cv.getValue();
    } else if (mlir::isa_and_nonnull<mlir::arith::AddIOp, mlir::arith::SubIOp>(def)) {
      bool const minus = mlir::isa<mlir::arith::SubIOp>(def);
      auto rhs = traceConstIndex(def->getOperand(1));
      auto lhs = rhs || minus ? std::nullopt : traceConstIndex(def->getOperand(0));
      if (!rhs && !lhs) return std::nullopt;
      offset += rhs ? (minus ? -*rhs : *rhs) : *lhs;
      v = def->getOperand(rhs ? 0 : 1);
    } else if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(def)) {
      auto const var = variableOf(ld.getMemref());
      if (auto temporary = var.root.getDefiningOp<hlfir::AssociateOp>()) {
        v = temporary.getSource();
        continue;
      }
      auto const writes = var.id ? writesTo(var) : std::nullopt;
      if (!writes) return std::nullopt;
      if (!var.root.getDefiningOp<fir::AllocaOp>() || writes->values.size() != 1 || writes->writers.size() != 1 ||
          !mlir::DominanceInfo().properlyDominates(writes->writers.front(), ld.getOperation()))
        return Sum{var.id, var.component, offset, ld.getOperation(), writes->writers};
      v = writes->values.front();
    } else {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

/// The dimensions of an allocatable at the element designate ``eltDg``: those of the only ALLOCATE of the variable in
/// the function, if it runs before every execution of ``eltDg``.  Empty when that is not certain.
llvm::SmallVector<Dim, 4> allocatedDims(hlfir::DesignateOp eltDg) {
  auto load = eltDg.getMemref().getDefiningOp<fir::LoadOp>();
  if (!load || eltDg.getComponentAttr()) return {};
  auto const var = variableOf(load.getMemref());
  if (!var.id || var.component) return {};
  auto func = eltDg->getParentOfType<mlir::func::FuncOp>();
  llvm::SmallVector<mlir::Value, 8> aliases(var.addresses.begin(), var.addresses.end());
  fir::StoreOp allocate;
  fir::EmboxOp box;
  for (size_t i = 0; i < aliases.size(); ++i) {
    mlir::Value const alias = aliases[i];
    for (mlir::Operation* const op : alias.getUsers()) {
      if (mlir::isa<fir::LoadOp>(op)) continue;
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(op)) {
        aliases.append({decl.getResult(0), decl.getResult(1)});
        continue;
      }
      auto store = mlir::dyn_cast<fir::StoreOp>(op);
      auto stored =
          store && store.getMemref() == alias ? store.getValue().getDefiningOp<fir::EmboxOp>() : fir::EmboxOp{};
      if (!stored) return {};
      if (peelFirConverts(stored.getMemref()).getDefiningOp<fir::ZeroOp>())
        continue;  // DEALLOCATE, or not allocated yet
      if (allocate) return {};
      allocate = store;
      box = stored;
    }
  }
  if (!allocate || !mlir::DominanceInfo(func).properlyDominates(allocate.getOperation(), load.getOperation()))
    return {};
  return dimsOf(box.getShape());
}

/// True when the ``n`` elements from the parent element on provably stay inside the parent's first dimension: then the
/// section ``parent(e0:e0+n-1, e1, ...)`` names exactly the associated elements.
bool withinFirstDimension(hlfir::DesignateOp eltDg, llvm::SmallVector<Dim, 4> dims, mlir::Value n) {
  if (eltDg.getIndices().size() == 1) return true;
  if (dims.empty()) dims = allocatedDims(eltDg);
  if (dims.size() != eltDg.getIndices().size()) return false;
  auto count = sumOf(n);
  auto e0 = sumOf(eltDg.getIndices()[0]);
  auto lb0 = dims[0].lb ? sumOf(dims[0].lb) : Sum{nullptr, {}, 1};
  auto ext0 = sumOf(dims[0].extent);
  if (!count || !e0 || !lb0 || !ext0 || !e0->sameVariable(*lb0) || !count->sameVariable(*ext0)) return false;
  return (e0->offset - lb0->offset) + count->offset <= ext0->offset;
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

/// Whether the elements from ``v`` on are contiguous in the bridge's storage, so that a dummy of rank 2 or more can be
/// a view with column-major strides over its own shape.  Not behind a copy-in, which the bridge reads as its strided
/// section, nor in a member of an array element, which it flattens with the record dimensions leading.
bool isContiguousStorage(mlir::Value v) {
  bool member = false;
  while (auto* def = v.getDefiningOp()) {
    if (mlir::isa<hlfir::CopyInOp>(def)) return false;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      if (member && !dg.getIndices().empty()) return false;
      member = member || static_cast<bool>(dg.getComponentAttr());
    } else if (!mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::LoadOp, fir::EmboxOp, fir::ReboxOp>(
                   def)) {
      break;
    }
    v = def->getOperand(0);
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
    for (auto c : targets)
      if (mlir::failed(rewrite(c))) {
        signalPassFailure();
        return;
      }
    if (mlir::failed(foldNestedSections())) signalPassFailure();
  }

 private:
  /// Rewrite every section taken directly of a section into one section of the latter's parent.  Removing a dummy's
  /// declare above leaves such chains, and everything downstream reads a designate's indices against its memref's
  /// declare, so the outer offset would be lost.  Element designates stay: the bridge composes one level.
  mlir::LogicalResult foldNestedSections() {
    llvm::SmallVector<hlfir::DesignateOp, 16> sections;
    getOperation().walk<mlir::WalkOrder::PreOrder>([&](hlfir::DesignateOp dg) {
      if (llvm::is_contained(dg.getIsTriplet(), true)) sections.push_back(dg);
    });
    // Program order folds a parent before its children, so one step reaches the root of any chain.
    for (auto dg : sections) {
      mlir::Value memref = dg.getMemref();
      while (auto cv = memref.getDefiningOp<fir::ConvertOp>()) memref = cv.getValue();
      auto parent = memref.getDefiningOp<hlfir::DesignateOp>();
      if (!parent || !llvm::is_contained(parent.getIsTriplet(), true)) continue;
      if (dg.getComponentAttr() || parent.getComponentAttr() || dg.getComplexPart() || parent.getComplexPart() ||
          !dg.getSubstring().empty() || !parent.getSubstring().empty())
        return dg.emitError(
            "hlfir-rewrite-sequence-association: a section of a section with a component, complex part or substring "
            "cannot be folded");

      mlir::OpBuilder b(dg);
      auto loc = dg.getLoc();
      auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(1)).getResult();
      auto const outerIdx = parent.getIndices();
      auto const innerIdx = dg.getIndices();
      auto const innerTriplets = dg.getIsTriplet();
      llvm::SmallVector<mlir::Value, 12> indices;
      llvm::SmallVector<bool, 4> isTriplet;
      unsigned outer = 0;
      unsigned inner = 0;
      size_t dim = 0;
      for (bool const sliced : parent.getIsTriplet()) {
        if (!sliced) {
          indices.push_back(outerIdx[outer++]);
          isTriplet.push_back(false);
          continue;
        }
        if (dim >= innerTriplets.size())
          return dg.emitError("hlfir-rewrite-sequence-association: a section has another rank than its parent section");
        mlir::Value const lo = toIndexValue(b, loc, outerIdx[outer]);
        mlir::Value const stride = toIndexValue(b, loc, outerIdx[outer + 2]);
        outer += 3;
        // Position ``p`` of the parent section is element ``lo + (p - 1) * stride`` of its own parent.
        auto position = [&](mlir::Value p) -> mlir::Value {
          mlir::Value const steps = b.create<mlir::arith::SubIOp>(loc, toIndexValue(b, loc, p), c1);
          return b.create<mlir::arith::AddIOp>(loc, lo, b.create<mlir::arith::MulIOp>(loc, steps, stride));
        };
        bool const triplet = innerTriplets[dim++];
        indices.push_back(position(innerIdx[inner]));
        if (triplet) {
          indices.push_back(position(innerIdx[inner + 1]));
          indices.push_back(b.create<mlir::arith::MulIOp>(loc, toIndexValue(b, loc, innerIdx[inner + 2]), stride));
          inner += 3;
        } else {
          inner += 1;
        }
        isTriplet.push_back(triplet);
      }
      if (dim != innerTriplets.size())
        return dg.emitError("hlfir-rewrite-sequence-association: a section has another rank than its parent section");
      dg.getIndicesMutable().assign(indices);
      dg.setIsTriplet(isTriplet);
      dg.getMemrefMutable().assign(parent.getMemref());
    }
    return mlir::success();
  }

  /// Replace each ``formal(i)`` in ``uses`` by the parent element at offset ``i - 1`` from ``eltDg`` in array
  /// element order: carry the offset through the leading dimensions, ``j_d = lb_d + (o_d mod ext_d)``,
  /// ``o_{d+1} = o_d div ext_d``, with ``o_0 = (i - 1) + (e_0 - lb_0)`` and ``o_d`` gaining ``e_d - lb_d``; the last
  /// dimension takes ``e_last + o_last``.  Offsets are nonnegative, so signed division and remainder are exact.
  static void delineariseElementUses(hlfir::DesignateOp eltDg, llvm::ArrayRef<Dim> dims,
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
          loc, use.getResult().getType(), eltDg.getMemref(), eltDg.getComponentAttr(), eltDg.getComponentShape(),
          mlir::ValueRange{indices}, b.getDenseBoolArrayAttr(isTriplet), mlir::ValueRange{}, mlir::BoolAttr{},
          mlir::Value{}, mlir::ValueRange{}, fir::FortranVariableFlagsAttr{});
      use.getResult().replaceAllUsesWith(element.getResult());
      use.erase();
    }
  }

  static mlir::LogicalResult rewrite(fir::ConvertOp conv) {
    auto eltDg = matchSeqAdapter(conv);
    if (!eltDg) return mlir::success();

    // Step 1: find the hlfir.declare that consumes the convert.
    // There should be exactly one (the formal's declare).
    hlfir::DeclareOp formalDecl;
    for (auto* u : conv.getResult().getUsers()) {
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        formalDecl = d;
        break;
      }
    }
    if (!formalDecl) return mlir::success();

    // Step 2: pull the formal's declared length from the declare's
    // shape.  Folds to a compile-time constant when possible (the
    // common case  --  literal extent, ``parameter`` constant,
    // constant arithmetic); otherwise we fall back to the runtime
    // extent value and emit a ``box<array<?xT>>`` section.
    auto shapeVal = formalDecl.getShape();
    if (!shapeVal) return mlir::success();
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeVal.getDefiningOp());
    // The bridge makes the dummy a view from the element on when the adapter stays.
    auto keepForView = [&](llvm::StringRef reach) -> mlir::LogicalResult {
      if (isContiguousStorage(eltDg.getResult())) return mlir::success();
      auto const uniq = formalDecl.getUniqName().str();
      return conv.emitError("hlfir-rewrite-sequence-association: an array element is passed to the dummy ``")
             << uniq.substr(uniq.rfind('E') + 1) << "`` " << reach
             << ", and the storage behind it is not contiguous (a strided section, or a member of an array of records)";
    };
    if (dimsOf(shapeVal).size() > 1) return keepForView("of rank 2 or more");
    if (!shapeOp) return mlir::success();
    mlir::Value const extentVal = shapeOp.getExtents()[0];
    auto Nopt = traceConstIndex(extentVal);
    if (Nopt && *Nopt <= 0) return mlir::success();

    // Step 3: pull the element start index from the source
    // designate.  ``hlfir.designate`` for an element form has one
    // scalar operand per parent dimension.  For a rank-K parent
    // (the QE / BLAS pattern: ``f(d(1, j), ldd)`` with ``d``
    // rank-2) we place the triplet on the FIRST dimension and
    // pass the remaining indices through unchanged  --  Fortran's
    // column-major contiguity makes that the dimension the formal
    // strides over.
    if (eltDg.getIndices().empty()) return mlir::success();
    if (!eltDg.getIsTriplet().empty())
      for (bool const t : eltDg.getIsTriplet())
        if (t) return mlir::success();
    mlir::Value const lo = eltDg.getIndices()[0];

    // Delinearised variant: a multi-dimensional parent whose associated elements may run past its first dimension
    // (ICON's ``init_zero_contiguous_dp(z_rho_e(1, 1, jb), nproma * nlev * n)``), read and written element by
    // element.  The section ``parent(e0:e0+n-1, e1, ...)`` would index the first dimension out of its bounds and
    // hold only for the column-major layout, which a layout transformation of the parent changes.  Each element
    // ``formal(i)`` becomes the parent element at the same position in array element order instead, every index
    // inside its dimension.  A formal used as a whole (``var = 0``, ``sum(var)``) has no single index to split and
    // becomes a view.
    if (auto dims = parentDims(eltDg); !withinFirstDimension(eltDg, dims, extentVal)) {
      llvm::SmallVector<hlfir::DesignateOp, 8> uses;
      llvm::SmallVector<hlfir::DeclareOp, 4> redeclares;
      if (!dims.empty() && collectElementUses(formalDecl, uses, redeclares)) {
        delineariseElementUses(eltDg, dims, uses);
        for (auto it = redeclares.rbegin(); it != redeclares.rend(); ++it) it->erase();
        formalDecl.erase();
        conv.erase();
        if (eltDg.getResult().use_empty()) eltDg.erase();
        return mlir::success();
      }
      return keepForView("that may reach past the first dimension of the array");
    }

    // Element-access variant: an inlined callee that reads the formal's
    // individual elements (``cac (1)`` ... in ``acr3d (..., acco (1, k),
    // ...)``) consumes the formal's ``hlfir.declare`` results through
    // ``hlfir.designate`` element ops, not as a whole-array box (the
    // sum / GEMM consumers below).  For those, KEEP the formal declare and
    // repoint its memref to ``box_addr`` of the section, so extract_vars'
    // ``section_alias`` / ``view_dim_map`` machinery composes
    // ``cac (i) -> parent (i, scalars...)``.  Erasing the declare (the
    // whole-array path below) would drop that mapping and emit a
    // rank-collapsed memlet on the multi-dim parent.  Only the
    // compile-time-constant extent case is handled here (the section is
    // built BEFORE the declare, so every operand -- parent, lo, the
    // pass-through scalar indices -- is already in scope; a runtime extent
    // is only defined after the declare and stays on the path below).
    bool elementAccess = false;
    for (mlir::Value const r : {formalDecl.getResult(0), formalDecl.getResult(1)})
      for (auto* u : r.getUsers())
        if (mlir::isa<hlfir::DesignateOp>(u)) elementAccess = true;
    if (auto Nconst =
            traceConstIndex(mlir::dyn_cast<fir::ShapeOp>(formalDecl.getShape().getDefiningOp()).getExtents()[0]);
        elementAccess && Nconst && *Nconst > 0) {
      int64_t const N = *Nconst;
      mlir::OpBuilder b(formalDecl);  // insertion point: before the declare
      auto loc = conv.getLoc();
      auto idxTy = b.getIndexType();
      mlir::Value const loIdx = toIndexValue(b, loc, lo);
      auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));
      auto cN = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N));
      auto cNm1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N - 1));
      mlir::Value const hi = b.create<mlir::arith::AddIOp>(loc, loIdx, cNm1).getResult();
      auto refTy = mlir::cast<fir::ReferenceType>(conv.getResult().getType());
      auto eleTy = mlir::cast<fir::SequenceType>(refTy.getEleTy()).getEleTy();
      auto boxTy = fir::BoxType::get(fir::SequenceType::get({N}, eleTy));
      mlir::Value const sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{cN.getResult()}).getResult();
      llvm::SmallVector<mlir::Value, 6> tripletOps{loIdx, hi, c1.getResult()};
      llvm::SmallVector<bool, 6> isTriplet{true};
      for (size_t i = 1; i < eltDg.getIndices().size(); ++i) {
        tripletOps.push_back(toIndexValue(b, loc, eltDg.getIndices()[i]));
        isTriplet.push_back(false);
      }
      auto sectionDg = b.create<hlfir::DesignateOp>(
          loc, boxTy, eltDg.getMemref(), eltDg.getComponentAttr(), eltDg.getComponentShape(),
          mlir::ValueRange{tripletOps}, b.getDenseBoolArrayAttr(isTriplet), mlir::ValueRange{}, mlir::BoolAttr{},
          sectionShape, mlir::ValueRange{}, fir::FortranVariableFlagsAttr{});
      auto boxAddr = b.create<fir::BoxAddrOp>(loc, refTy, sectionDg.getResult());
      formalDecl.getMemrefMutable().assign(boxAddr.getResult());
      conv.erase();
      if (eltDg.getResult().use_empty()) eltDg.erase();
      return mlir::success();
    }

    // Step 4: build the section designate over the parent array.
    // Insert AFTER the formal declare  --  for the runtime-symbolic
    // path the extent Value is only defined inside the inlined
    // callee scope (typically as ``arith.select sgt(load(dz), 0),
    // load(dz), 0``) which dominates the declare but not the
    // ``fir.convert`` call site.  Inserting after the declare keeps
    // both paths legal under SSA dominance.
    mlir::OpBuilder b(formalDecl->getNextNode());
    auto loc = conv.getLoc();
    auto idxTy = b.getIndexType();

    mlir::Value const loIdx = toIndexValue(b, loc, lo);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));

    // Decide constant-N vs runtime-N variant.  The runtime variant
    // emits a ``box<array<?xT>>`` and computes ``hi`` from the
    // original extent value at runtime.
    mlir::Value hi;
    mlir::Value sectionShape;
    fir::SequenceType sectionSeqTy;
    auto convDstSeq =
        mlir::cast<fir::SequenceType>(mlir::cast<fir::ReferenceType>(conv.getResult().getType()).getEleTy());
    auto eleTy = convDstSeq.getEleTy();
    if (Nopt) {
      int64_t const N = *Nopt;
      auto cN = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N));
      auto cNm1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N - 1));
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, cNm1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{cN.getResult()}).getResult();
      sectionSeqTy = fir::SequenceType::get({N}, eleTy);
    } else {
      // Runtime-extent path.  ``hi = lo + extent - 1`` with the
      // extent value carried straight from the formal declare.
      mlir::Value const extentIdx = toIndexValue(b, loc, extentVal);
      auto extentMinus1 = b.create<mlir::arith::SubIOp>(loc, extentIdx, c1.getResult()).getResult();
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, extentMinus1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{extentIdx}).getResult();
      sectionSeqTy = fir::SequenceType::get({fir::SequenceType::getUnknownExtent()}, eleTy);
    }
    auto boxTy = fir::BoxType::get(sectionSeqTy);

    // Pass-through scalar indices for parent dims 2..K.  Empty for
    // rank-1 parents (the textbook sequence-association case);
    // populated for the QE pattern's rank-2+ parent.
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
                                                  /*component=*/eltDg.getComponentAttr(),
                                                  /*component_shape=*/eltDg.getComponentShape(),
                                                  /*indices=*/mlir::ValueRange{tripletOps},
                                                  /*is_triplet=*/b.getDenseBoolArrayAttr(isTriplet),
                                                  /*substring=*/mlir::ValueRange{},
                                                  /*complex_part=*/mlir::BoolAttr{},
                                                  /*shape=*/sectionShape,
                                                  /*typeparams=*/mlir::ValueRange{},
                                                  /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});

    // Step 5: redirect uses of the formal declare's results to the
    // new section view.  The declare emits two results (box view
    // + raw ref); both should resolve to the section.  When the
    // result types differ, insert a fir.convert.
    mlir::Value sectionResult = sectionDg.getResult();
    auto rewireResult = [&](mlir::Value r) {
      if (r.use_empty()) return;
      mlir::Value replacement = sectionResult;
      if (r.getType() != sectionResult.getType()) {
        // Builder ``b`` already sits after the formal declare,
        // so its insertion point is right after the section.
        //
        // The section designate yields a ``box``.  When the consumer is
        // an explicit-shape formal that an inlined callee accesses by
        // element (``cac (1)`` ... in ``acr3d (..., acco (1, k), ...)``),
        // its ``hlfir.declare`` result is a raw ``ref<array<N>>`` -- a
        // plain ``fir.convert`` from ``box`` to ``ref`` is an illegal FIR
        // type conversion.  Extract the data pointer with ``fir.box_addr``
        // instead.  Sequence association guarantees the associated
        // elements are contiguous (a full leading dimension of the
        // parent), so the section box is contiguous and ``box_addr`` is
        // valid.  A non-box target (e.g. a different box kind) keeps the
        // plain convert.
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

    // Erase the declare, the convert, and the element designate
    // (if no other users remain).
    formalDecl.erase();
    conv.erase();
    if (eltDg.getResult().use_empty()) eltDg.erase();
    return mlir::success();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewriteSequenceAssociationPass() {
  return std::make_unique<RewriteSequenceAssociationPass>();
}

}  // namespace hlfir_bridge
