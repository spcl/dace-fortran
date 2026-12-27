// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// RewritePointerAssigns.cpp  --  collapse Fortran pointer rebinding under the
// strict-no-aliasing assumption.
// ============================================================================
//
// The bridge assumes distinct names never alias the same storage at runtime
// (a relaxation Fortran's strict semantics do NOT grant  --  the language
// allows ``POINTER`` rebinds to overlap with ``TARGET`` declarations and
// even with each other).  Under this relaxation, ``tmp => target`` is a
// pure rename: every read or write of ``tmp`` after the rebind is an
// access to ``target``'s storage.  We materialise that rename by
// rewriting all uses of the pointer declare to the target declare.
//
// Uniform "always rebase to parent" strategy (TARGET design)
// ===========================================================
// Every pointer rebind has the same logical shape:
//
//     ptr => <parent>(<chain-indices>)
//
// where ``<parent>`` is a single ``hlfir.declare`` (the original
// caller-side or local-side TARGET storage) and ``<chain-indices>`` is
// a possibly-empty list of designate steps (whole-array, section
// triplets, scalar element selection) flang lowered between the
// rebind value and the parent declare.
//
// The rewrite is the same for every shape: replace each access through
// the pointer with a direct designate over the PARENT, merging the
// chain's indices with the access (the Fortran source author's
// ``p(i, j)``):
//
//   ``ptr => x``               =>  ``p(i, j)``     ->  ``x(i, j)``
//   ``ptr => x(2:5)``          =>  ``p(i)``        ->  ``x(i + 1)``
//   ``ptr => x(:, j)``         =>  ``p(i)``        ->  ``x(i, j)``
//   ``ptr => arr(i)`` (scalar) =>  ``p`` (scalar)  ->  ``arr(i)``
//   ``ptr => s%a`` (after flatten) =>  ``p(i)``    ->  ``s_a(i)``
//   ``ptr => s%a(2:5)`` (after flatten) => ``p(i)`` ->  ``s_a(i + 1)``
//
// All of these reduce to the same operation:
//   1. Walk the rebind value through ``fir.embox`` / ``fir.rebox`` /
//      ``fir.convert`` and ``hlfir.designate`` ops to find the parent
//      declare and capture each designate's (indices, isTriplet)
//      record into a CHAIN.
//   2. For every downstream access through ``fir.load %ptrDecl#0``
//      (designate user OR box_addr user) build a fresh designate
//      over the parent with merged indices: triplet positions
//      consume one access index (rebased by ``lo - 1``); scalar
//      positions take the chain's literal value verbatim; whole-
//      array (no chain entry) passes the access indices through
//      untouched.
//   3. Erase the load, the rebind store, the alloca / init chain,
//      and the pointer declare.
//
// This collapses the per-variant special cases (plain target,
// slice target, element rebind) into one rewrite step.  The
// box_addr legacy fast path stays only for the empty-chain whole-
// scalar case where the user expects a raw ``!fir.ptr<T>`` (before
// any designate).  Inlined-callee pointer aliases get the same
// per-load designate-rewrite applied independently.
//
// Why now (before flatten-structs):
//   * Pointer declares carry ``fir.box<fir.ptr<...>>`` types.  Letting
//     them survive into flatten-structs would either inflate the
//     all-or-nothing flatten gate (every pointer member becomes a
//     non-flat member) or require treating a pointer slot as another
//     allocatable-style runtime-shape variable.  Collapsing the alias
//     here keeps flatten-structs's input clean: just declares + scalar
//     stores / loads, no ``fir.box`` indirection on what is effectively
//     a renamed reference.
//   * Downstream allocatable / pointer struct-member lowering only
//     needs to deal with TRUE runtime-shape members (POINTER /
//     ALLOCATABLE arrays as struct fields), not with name-aliasing
//     pointer locals.  Splitting these two concerns simplifies both
//     passes.
//
// ============================================================================
// I-level design  --  uniform "rebase to parent" rewrite
// ============================================================================
//
// Every Fortran pointer rebind has the same logical shape:
//
//     ptr => <parent>(<chain>)
//
// where ``<parent>`` is a single ``hlfir.declare`` (the original
// caller-side or local-side TARGET storage) and ``<chain>`` is a
// possibly-empty list of ``hlfir.designate`` steps (whole-array,
// section triplets, scalar element selection) flang lowered between
// the rebind value and the parent.  After this pass, every access
// through ``ptr`` lands on a direct ``hlfir.designate`` of the
// parent with indices merged from the chain and the access:
//
//   ``ptr => x``               =>  ``p(i, j)``     ->  ``x(i, j)``
//   ``ptr => x(2:5)``          =>  ``p(i)``        ->  ``x(i + 1)``
//   ``ptr => x(:, j)``         =>  ``p(i)``        ->  ``x(i, j)``
//   ``ptr => arr(i)`` (scalar) =>  ``p`` (scalar)  ->  ``arr(i)``
//   ``ptr => s%a`` (after flatten) =>  ``p(i)``    ->  ``s_a(i)``
//   ``ptr => s%a(2:5)`` (after flatten) => ``p(i)`` ->  ``s_a(i + 1)``
//
// All variants reduce to the same three-step rewrite.  Throughout
// this pass, ``access_indices`` means "the indices supplied by the
// Fortran source author's access through the pointer"  --  e.g.
// ``p(i, j)`` produces ``access_indices = [i, j]``.  Spelt out
// "access" rather than "user" because MLIR already has ``user`` as
// the SSA-downstream consumer of a value (``Op->getUsers()``); the
// two are unrelated and the bare term ``user`` would be
// ambiguous in a pass-level comment.
//
//   1. Walk the rebind value through ``fir.embox`` / ``fir.rebox`` /
//      ``fir.convert`` and ``hlfir.designate`` ops to find the
//      parent declare and capture each designate's
//      (indices, isTriplet) record into a CHAIN.
//   2. For every downstream access through ``fir.load %ptrDecl#0``
//       --  ``hlfir.designate`` users (array pointers) AND
//      ``fir.box_addr`` users (scalar pointers)  --  build a fresh
//      designate over the parent with merged indices.  Triplet
//      positions in the chain consume one access index (rebased
//      by ``lo - 1``); scalar positions take the chain's literal
//      value verbatim; whole-array (no chain entry) passes the
//      access indices through untouched.
//   3. Erase the load + chain (all dead after the rewrite),
//      the rebind store, the alloca / init chain, and the
//      pointer declare.
//
// Helper interface (defined below):
//
//   struct RebindChain {
//       hlfir::DeclareOp         parent;   // root TARGET declare
//       SmallVector<hlfir::DesignateOp, 2> chain;  // walks-back order:
//                                                  // outermost designate first
//   };
//
//   /// Trace a rebind value through embox/rebox/convert/designate
//   /// chains to the parent declare; returns ``parent == nullptr``
//   /// if the chain doesn't end at a declare.
//   static RebindChain traceRebindChain(mlir::Value rebindValue);
//
//   /// ``access_indices``  --  the indices supplied by the Fortran
//   /// source author's access through the pointer (e.g.
//   /// ``p(i, j)`` -> access_indices = [i, j]).  "Access"
//   /// disambiguates from MLIR's SSA ``user`` (Op->getUsers()).
//   /// Compose them with the chain's per-step indices into a
//   /// flat index list over the parent's storage.  The result
//   /// list has one entry per parent dim, ready to drop into a
//   /// new ``hlfir.designate %parent (...)`` op.  Emits any rebase
//   /// arithmetic (``access_idx + lo - 1``) at the supplied
//   /// builder / loc.  Returns false if the merge can't be
//   /// expressed (rare: section-of-section with overlapping
//   /// triplet / access-index counts that don't reconcile).
//   static bool mergeIndices(const RebindChain &c,
//                            mlir::ValueRange access_indices,
//                            mlir::OpBuilder &b, mlir::Location loc,
//                            SmallVectorImpl<mlir::Value> &out);
//
// Bail-loud guards (preflight, run BEFORE the rewrite):
//
//   * INTERLEAVED REBIND/READ  --  ``ptr => A; use; ptr => B; use``.
//     A read between two distinct rebinds observes the EARLIER
//     target; collapsing to one would lose that semantics.
//     Sequential dead-store rebinds (no reads between) are fine  --
//     the last rebind is the only observable one.
//   * BOUNDS REMAP  --  ``ptr(0:n-1) => src(1:n)``.  The user pointer's
//     lower bound differs from the section box's natural ``lo=1``.
//     Flang emits a ``fir.shift`` / ``fir.shape_shift`` operand on
//     the rebox to record the remap; forwarding silently would
//     shift every access by ``remap_lo - 1``.
//   * REBOX SLICE OPERAND  --  defensive reject (flang doesn't
//     typically emit this for pointer rebinds; would mean an
//     additional stride/section overlay we don't model).
//
// Each guard is independent of the rewrite: preflight scans the
// rebind value's chain BEFORE invoking ``traceRebindChain``.
//
// FIR/HLFIR box & shape primer (essential context for the chain
// walker)
// =============================================================
// Pointer rebinds operate on box-typed values.  The exact wrapper
// shape and shape-encoding choice flang makes determines whether
// the bridge can collapse the rebind safely.
//
//  Wrapper types (outer -> inner):
//   * ``fir.ref<T>``          --  plain pointer-to-T, no metadata.
//   * ``fir.box<T>``          --  descriptor: data pointer + shape /
//                              stride / type info.
//   * ``fir.ptr<T>``          --  Fortran POINTER indirection.
//   * ``fir.heap<T>``         --  Fortran ALLOCATABLE indirection.
//
//  Shape ops on the box/declare:
//   * ``fir.shape``        --  extents only; bounds default to 1.
//   * ``fir.shift``        --  lower bounds only (REMAP marker).
//   * ``fir.shape_shift``  --  both extents and bounds (also REMAP).
//
//  Rebind value forms collapsed into the unified path:
//   * ``embox(declare)``                           --  chain = []
//   * ``embox(designate(declare, indices))``       --  chain = [dg]
//   * ``rebox(embox(... designate ...))``          --  chain = [dg]
//                                                   (rebox is a
//                                                   metadata retag,
//                                                   bounds-preserving
//                                                   if its shape is a
//                                                   plain fir.shape)
//   * ``embox(designate(d, scalar_idx))``          --  chain = [dg]
//                                                   (element rebind:
//                                                   access_indices
//                                                   empty, chain
//                                                   provides all
//                                                   indices)
//   * ``embox(zero_bits)``                         --  initial nullify;
//                                                   skipped (no
//                                                   rebind store).
//
// Survivor declares (NOT loud failures)
// =====================================
// A pointer declare that survives this pass with live uses is
// passed through to ``extract_vars``, which gates pointer-attr
// peeling on use-emptiness  --  so a pointer declare with no live
// uses gets erased here, and one with live uses (cross-procedure
// pointer dummy, complex chained target the pass couldn't
// recognise, etc.) stays as a SCALAR passthrough downstream
// rather than a phantom rank>0 array on the SDFG signature.
// This keeps the pipeline smooth for cases the pass doesn't
// recognise without forcing them all to be loud-failures.
//
// Inlined-callee aliases
// ======================
// When ``hlfir-inline-all`` splices a module-contained call's
// body into the caller, the callee's pointer dummy declare
// becomes a fresh ``hlfir.declare %callerDecl#0 dummy_scope %dsc
// {pointer, uniq_name="..."}`` whose ``memref`` operand is the
// caller's ``ptrDecl#0``.  The unified rewrite walks each alias
// declare's loads in lockstep with the parent's, applying the
// same merge to every downstream user.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <optional>

#include "bridge/trace_utils.h"  // kCallerDeallocationsAttr
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"
#include "passes/subscript_snapshot.h"

namespace hlfir_bridge {

namespace {

/// Static presence of an OPTIONAL dummy, resolved after ``hlfir-inline-all``.
/// Once a call is inlined, an omitted optional flows in as ``fir.absent`` and a
/// passed one as a concrete box/embox of the actual; only the ENTRY function's
/// own optionals stay genuinely runtime.
enum class OptPresence : std::uint8_t { Absent, Present, Unknown };

/// Trace a ``fir.is_present`` operand back through the declare / convert /
/// rebox / load / box_addr chain the inliner leaves, classifying it as
/// statically Absent (``fir.absent``), statically Present (boxed/declared from
/// a concrete address), or Unknown (a genuine runtime optional -- an entry-arg
/// with ``fir.optional``, or a value we can't prove).  Sound by construction:
/// only the two definite cases are ever returned non-Unknown.
OptPresence traceOptionalPresence(mlir::Value v) {
  for (unsigned i = 0; i < 16 && v; ++i) {
    if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      auto* owner = ba.getOwner();
      auto func = mlir::dyn_cast_or_null<mlir::func::FuncOp>(owner->getParentOp());
      if (func && owner->isEntryBlock()) {
        // An entry-arg flagged ``fir.optional`` is the real runtime case; any
        // other entry arg is unconditionally present.
        if (func.getArgAttr(ba.getArgNumber(), "fir.optional")) return OptPresence::Unknown;
        return OptPresence::Present;
      }
      return OptPresence::Unknown;
    }
    auto* d = v.getDefiningOp();
    if (!d) return OptPresence::Unknown;
    if (mlir::isa<fir::AbsentOp>(d)) return OptPresence::Absent;
    // Boxing / addressing a concrete object proves presence.
    if (mlir::isa<fir::EmboxOp, fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp, hlfir::DesignateOp>(d))
      return OptPresence::Present;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
      v = rb.getBox();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
      v = ld.getMemref();
      continue;
    }
    if (auto bx = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      v = bx.getVal();
      continue;
    }
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      v = decl.getMemref();
      continue;
    }
    return OptPresence::Unknown;
  }
  return OptPresence::Unknown;
}

/// Fold every ``fir.if`` whose condition is a statically-resolvable
/// ``PRESENT(optional)`` down to its live branch, hoisting that branch's body
/// in front of the ``if`` and erasing the conditional.
///
/// ICON's ``_onBlock`` subset idiom rebinds a pointer in both arms of such a
/// guard (``IF (PRESENT(subset_range)) cells_subset => subset_range ELSE
/// cells_subset => patch%cells%in_domain``) -- a runtime selection between two
/// rebind targets, which the View model can't represent.  After
/// ``hlfir-inline-all`` each inlined copy's ``PRESENT`` is compile-time
/// constant, so exactly one branch is live; folding it here makes the rebind
/// straight-line (one store, its target computed BEFORE the reads it must
/// dominate) so the per-pointer rewrite below handles it normally.
///
/// Done explicitly rather than via ``canonicalize`` for two reasons: plain
/// canonicalize does NOT fold ``fir.is_present`` (the operand sits behind
/// ``hlfir.declare``, not a bare ``fir.absent``), and a general canonicalize
/// at this pipeline slot would run before ``hlfir-preserve-mutable-globals``
/// and prematurely fold mutable-global loads.  This touches only
/// ``is_present``-conditioned ``fir.if`` ops.  Fixpoint loop with a fresh walk
/// per fold so erasing a dead branch never leaves a stale ``IfOp`` handle.
void foldPresenceGuardedIfs(mlir::func::FuncOp func) {
  while (true) {
    fir::IfOp target;
    OptPresence presence = OptPresence::Unknown;
    func.walk([&](fir::IfOp ifOp) {
      if (target) return;
      auto isPresent = mlir::dyn_cast_or_null<fir::IsPresentOp>(ifOp.getCondition().getDefiningOp());
      if (!isPresent) return;
      auto p = traceOptionalPresence(isPresent.getVal());
      if (p == OptPresence::Unknown) return;
      target = ifOp;
      presence = p;
    });
    if (!target) return;

    mlir::Region& live = (presence == OptPresence::Present) ? target.getThenRegion() : target.getElseRegion();
    if (!live.empty()) {
      mlir::Block& blk = live.front();
      if (auto* term = blk.getTerminator(); term && target.getNumResults())
        for (auto [res, val] : llvm::zip(target.getResults(), term->getOperands())) res.replaceAllUsesWith(val);
      // Hoist the live body (sans terminator) just before the ``if``, keeping
      // source order so each moved op's operands still dominate it.
      llvm::SmallVector<mlir::Operation*, 8> body;
      for (auto& o : blk.without_terminator()) body.push_back(&o);
      for (auto* o : body) o->moveBefore(target);
    }
    target.erase();
  }
}

/// One step of an ``hlfir.designate`` chain captured during a
/// rebind-value trace.  Records the indices and per-dim triplet
/// flags exactly as flang lowered them, so ``mergeIndices`` can
/// recombine them with the access (the Fortran source author's
/// ``p(i, j)``) without re-walking the IR.
struct ChainStep {
  /// The original designate op  --  kept for source-loc / verifier
  /// hints; not strictly required for the merge.
  hlfir::DesignateOp dg;
  /// Indices in HLFIR designate operand order: each triplet dim
  /// contributes 3 entries (lo, hi, step); each scalar dim
  /// contributes 1.  ``triplets[d]`` says which case ``d`` is.
  llvm::SmallVector<mlir::Value, 6> indices;
  llvm::SmallVector<bool, 4> triplets;
};

/// Output of ``traceRebindChain``: the parent declare and the chain
/// of designate steps that produced the rebind value.  ``parent``
/// is null when the trace doesn't terminate at an ``hlfir.declare``
/// (rare; the rewriter bails for those cases).
///
/// Chain order is walks-back: ``chain[0]`` is the OUTERMOST
/// designate (closest to the rebind value), ``chain.back()`` is
/// the INNERMOST (closest to the parent).  Since hlfir.designate
/// composes inside-out (``designate(designate(parent, A), B)``
/// applies B to the result of A), the OUTERMOST step is the one
/// the access (the Fortran source author's ``p(i, j)``) binds
/// against  --  its triplet positions consume access indices first.
/// ``mergeIndices`` walks the chain in outer-first order to apply
/// access indices at the right level.
struct RebindChain {
  hlfir::DeclareOp parent;
  llvm::SmallVector<ChainStep, 2> chain;
};

/// If ``t`` is a (ref / ptr / heap / box) wrapper around a DERIVED-TYPE
/// (``fir.type``) value -- and NOT an array of one -- return that record
/// type; otherwise null.  Used to distinguish a pointer rebound to a whole
/// derived-type member (``p => x%a%in_domain``, whose reads are component
/// selects ``p%c``) from a pointer rebound to an array section (whose reads
/// are index access and compose through ``mergeIndices``).  The component
/// case can't collapse to a flat index list -- it re-roots the user's
/// designate on the target ref directly.
fir::RecordType recordRefOf(mlir::Type t) {
  mlir::Type inner = t;
  for (;;) {
    if (auto r = mlir::dyn_cast<fir::ReferenceType>(inner)) {
      inner = r.getEleTy();
      continue;
    }
    if (auto p = mlir::dyn_cast<fir::PointerType>(inner)) {
      inner = p.getEleTy();
      continue;
    }
    if (auto h = mlir::dyn_cast<fir::HeapType>(inner)) {
      inner = h.getEleTy();
      continue;
    }
    if (auto b = mlir::dyn_cast<fir::BaseBoxType>(inner)) {
      inner = b.getEleTy();
      continue;
    }
    break;
  }
  return mlir::dyn_cast<fir::RecordType>(inner);
}

/// Trace a rebind value back through ``fir.embox``/``fir.rebox``/
/// ``fir.convert``/``hlfir.designate`` ops to the originating
/// ``hlfir.declare``.  Each designate encountered is captured into
/// the chain so ``mergeIndices`` can compose them with the
/// access indices (see the term explanation on
/// ``mergeIndices``).  Returns ``parent == nullptr`` when the
/// chain hits something the rewriter doesn't model (e.g. an
/// ``hlfir.declare`` with no parent storage, or an unsupported
/// op shape).
RebindChain traceRebindChain(mlir::Value v) {
  RebindChain out;
  for (int i = 0; i < 128 && v; ++i) {
    auto* def = v.getDefiningOp();
    if (!def) return out;
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
      v = rb.getBox();
      continue;
    }
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
      v = eb.getMemref();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      // ALLOCATABLE / POINTER parent: its section designate reads a LOADED
      // box (``%b = fir.load %decl#0``).  Walk through the load to reach the
      // declare -- without this the chain stops at the load and the rebind
      // is reported as unsupported (parent == nullptr).  Same gap class as
      // the bounds-remap-view source trace in extract_vars.cpp.
      v = ld.getMemref();
      continue;
    }
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(def)) {
      // POINTER-to-derived parent reached through ``fir.box_addr`` of a
      // loaded descriptor: ``designate(box_addr(load %ptr_decl)){comp}``.
      // The box_addr unwraps the box to its raw data pointer; walk through
      // it (like ``fir.load``) so a rebind whose target is a member of a
      // POINTER dummy (``p => patch%verts%in_domain``) reaches the parent
      // declare instead of bailing (parent == nullptr) at this op.
      v = ba.getVal();
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      ChainStep step;
      step.dg = dg;
      step.indices.assign(dg.getIndices().begin(), dg.getIndices().end());
      for (bool const t : dg.getIsTriplet()) step.triplets.push_back(t);
      out.chain.push_back(std::move(step));
      v = dg.getMemref();
      continue;
    }
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      out.parent = dc;
      return out;
    }
    // Unsupported op in the chain  --  return with parent=null so
    // the caller bails.
    return out;
  }
  return out;
}

/// ``value`` for an op built by ``b``.  A subscript computed under the IF of the pointer assignment does not reach an
/// access under the same condition written separately: the ops behind it are cloned there.
mlir::Value reaching(mlir::OpBuilder& b, mlir::Value value) {
  mlir::Operation* const def = value.getDefiningOp();
  if (!def || mlir::DominanceInfo().properlyDominates(def, &*b.getInsertionPoint())) return value;
  mlir::IRMapping map;
  for (mlir::Value const operand : def->getOperands()) map.map(operand, reaching(b, operand));
  return b.clone(*def, map)->getResult(mlir::cast<mlir::OpResult>(value).getResultNumber());
}

/// Compose ``access_indices`` with the chain's per-step indices
/// into a flat index list over the parent's storage, suitable for
/// ``hlfir.designate %parent (...result...)``.
///
/// ``access_indices``  --  the indices supplied by the Fortran source
/// author's access through the pointer (e.g. ``p(i, j)`` ->
/// ``access_indices = [i, j]``).  Spelt "access" rather than "user"
/// because MLIR already uses ``user`` for the SSA-downstream
/// consumer of a value (``Op->getUsers()``); the two are unrelated.
///
/// Algorithm: walk the chain INNER-first (the chain itself is
/// stored in walks-back / outer-first order, so we iterate
/// ``rbegin..rend``).  At each step:
///   * triplet positions consume one access index (with rebase);
///   * scalar  positions take the chain's literal value verbatim.
/// The output of one step becomes the access-index list for the
/// next-outer step.  After the outermost step's merge, the
/// resulting list has one entry per parent dim and is ready to
/// drop into ``hlfir.designate %parent (...)``.
///
/// In practice the bridge rarely sees chains of length > 1 because
/// ``hlfir-flatten-structs`` has already collapsed component
/// chains; the recursion is for completeness (section-of-section).
///
/// Empty chain -> ``access_indices`` pass through unchanged (the
/// whole-rebind case ``ptr => x``; ``p(i, j)`` |-> ``x(i, j)``).
///
/// Returns ``true`` when the merge is well-defined.  ``false`` when
/// triplet / access-index counts don't reconcile (rare; the
/// rewriter leaves the access alone in that case).
///
/// Index rebase: a triplet ``(lo, hi, step)`` with ``lo == 1``
/// passes the access index through unchanged.  Otherwise emits
/// ``access_idx + (lo - 1)`` as plain ``arith.addi`` over
/// ``index``.  The ``step`` and ``hi`` are not used in element
/// rebasing (they only shape extents, which DaCe gets from the
/// parent declare's own shape).
bool mergeIndices(const RebindChain& c, mlir::ValueRange access_indices, mlir::OpBuilder& b, mlir::Location loc,
                  llvm::SmallVectorImpl<mlir::Value>& out) {
  if (c.chain.empty()) {
    for (auto v : access_indices) out.push_back(v);
    return true;
  }
  auto idxTy = b.getIndexType();
  auto rebase = [&](mlir::Value access_idx, mlir::Value lo) -> mlir::Value {
    // Constant-fold ``lo == 1`` to keep the IR clean.
    if (auto loCst = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(lo.getDefiningOp())) {
      if (auto a = mlir::dyn_cast<mlir::IntegerAttr>(loCst.getValue())) {
        if (a.getInt() == 1) return toIndexValue(b, loc, access_idx);
      }
    }
    mlir::Value const aIdx = toIndexValue(b, loc, access_idx);
    mlir::Value const loIdx = toIndexValue(b, loc, lo);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));
    auto adj = b.create<mlir::arith::SubIOp>(loc, loIdx, c1.getResult());
    return b.create<mlir::arith::AddIOp>(loc, aIdx, adj.getResult()).getResult();
  };

  // Apply each chain step in INNER-first order.  Walk
  // ``chain.back()`` (innermost) first; result becomes the input
  // for the next-outer step (towards chain[0]).  Final result is
  // the index list against the parent's storage.
  llvm::SmallVector<mlir::Value, 6> cur(access_indices.begin(), access_indices.end());
  for (auto it = c.chain.rbegin(); it != c.chain.rend(); ++it) {
    const ChainStep& s = *it;
    llvm::SmallVector<mlir::Value, 6> next;
    unsigned cursor = 0;        // walks s.indices
    unsigned accessCursor = 0;  // walks cur (the access-index list)
    for (unsigned d = 0; d < s.triplets.size(); ++d) {
      if (s.triplets[d]) {
        if (cursor + 2 >= s.indices.size() || accessCursor >= cur.size()) {
          return false;
        }
        next.push_back(rebase(cur[accessCursor], reaching(b, s.indices[cursor])));
        cursor += 3;  // lo, hi, step
        ++accessCursor;
      } else {
        if (cursor >= s.indices.size()) return false;
        next.push_back(toIndexValue(b, loc, reaching(b, s.indices[cursor])));
        cursor += 1;
      }
    }
    if (accessCursor != cur.size()) return false;
    cur = std::move(next);
  }
  out.append(cur.begin(), cur.end());
  return true;
}

// --- Shift-identity predicates (shared by the pointer-declare rewrite and the
// array member-slot path).  flang attaches a ``fir.shift`` to every rebox even
// for a plain ``ptr => src(..)`` with no bounds remap: the shift carries each
// lb as either the literal ``1`` (Fortran's default) or the source box's own
// ``fir.box_dims`` (re-asserting the runtime lb).  Both are observationally an
// identity; the bounds-remap guards only fire when an lb is neither. ---
bool shiftOriginIsOne(mlir::Value lb) {
  if (!lb) return false;
  auto* def = lb.getDefiningOp();
  if (!def) return false;
  if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
    if (auto a = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return a.getInt() == 1;
  return false;
}

bool shiftOriginIsBoxDimsOf(mlir::Value lb, mlir::Value srcBox) {
  // Match ``lb = fir.box_dims %srcBox, %i -> (#0, #1, #2)`` at result #0 (the
  // lower bound); the extent/stride results are not lower bounds.
  if (!lb || !srcBox) return false;
  auto opRes = mlir::dyn_cast<mlir::OpResult>(lb);
  if (!opRes || opRes.getResultNumber() != 0) return false;
  auto bd = mlir::dyn_cast<fir::BoxDimsOp>(opRes.getOwner());
  if (!bd) return false;
  return bd.getVal() == srcBox;
}

bool shiftIsIdentity(mlir::Operation* shapeDef, mlir::Value srcBox) {
  auto checkLb = [&](mlir::Value lb) { return shiftOriginIsOne(lb) || shiftOriginIsBoxDimsOf(lb, srcBox); };
  if (auto s = mlir::dyn_cast_or_null<fir::ShiftOp>(shapeDef)) {
    auto origins = s.getOrigins();
    return std::all_of(origins.begin(), origins.end(), checkLb);
  }
  if (auto s = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
    auto pairs = s.getPairs();
    for (size_t i = 0; i < pairs.size(); i += 2)
      if (!checkLb(pairs[i])) return false;
    return true;
  }
  return false;
}

// Recover the source box behind an ``fir.embox`` of ``fir.box_addr %srcBox``
// (a whole-array rebind onto an allocatable/pointer member emboxes the source's
// raw address and re-asserts its lbs via ``box_dims %srcBox``).  Null when the
// embox memref is not that shape.
mlir::Value boxBehindEmboxedAddress(fir::EmboxOp eb) {
  for (mlir::Value mem = eb.getMemref(); mem;) {
    auto* mdef = mem.getDefiningOp();
    if (!mdef) break;
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(mdef)) return ba.getVal();
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(mdef)) {
      mem = cv.getValue();
      continue;
    }
    break;
  }
  return {};
}

/// The initial ``embox(zero_bits)`` nullify store flang emits before a real
/// pointer rebind.
bool isNullifyStore(fir::StoreOp st) {
  auto embox = mlir::dyn_cast_or_null<fir::EmboxOp>(st.getValue().getDefiningOp());
  return embox && mlir::isa_and_nonnull<fir::ZeroOp>(embox.getMemref().getDefiningOp());
}

bool isPointerDecl(hlfir::DeclareOp d) {
  auto attrs = d.getFortranAttrs();
  return attrs && bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer);
}

fir::LoadOp firstUndominatedLoad(const mlir::DominanceInfo& dom, mlir::Operation* store,
                                 llvm::ArrayRef<fir::LoadOp> loads) {
  for (auto ld : loads)
    if (!dom.dominates(store, ld.getOperation())) return ld;
  return {};
}

/// True when ``a`` runs before ``b``.  Dominance alone misses a rebind inside an earlier ``IF`` or loop body.
bool precedes(const mlir::DominanceInfo& dom, mlir::Operation* a, mlir::Operation* b) {
  if (dom.dominates(a, b)) return true;
  for (mlir::Operation* x = a; x->getBlock(); x = x->getParentOp())
    if (mlir::Operation* y = x->getBlock()->findAncestorOpInBlock(*b)) return x != y && x->isBeforeInBlock(y);
  return false;
}

// ``IF (c) p => a``: a pointer assignment that not every later access runs through.

/// True when some call of the function skips ``op``.
bool runsOnSomePathsOnly(mlir::Operation* op) {
  mlir::Operation* top = op;
  for (auto* up = op->getParentOp(); !mlir::isa<mlir::func::FuncOp>(up); top = up, up = up->getParentOp())
    if (mlir::isa<fir::IfOp, fir::DoLoopOp, fir::IterWhileOp>(up)) return true;
  auto func = mlir::cast<mlir::func::FuncOp>(top->getParentOp());
  mlir::PostDominanceInfo const post(func);
  return !post.postDominates(top->getBlock(), &func.getBody().front());
}

/// True when ``access`` can run after ``rebind``: later in the same block, in a block reachable from it, or in a loop
/// around both.  The other arm of an IF cannot.
bool mayRunAfter(mlir::Operation* access, mlir::Operation* rebind) {
  for (mlir::Operation* from = rebind; !mlir::isa<mlir::func::FuncOp>(from); from = from->getParentOp()) {
    if (mlir::Operation* to = from->getParentRegion()->findAncestorOpInRegion(*access)) {
      llvm::SmallPtrSet<mlir::Block*, 8> reached;
      llvm::SmallVector<mlir::Block*, 8> todo(from->getBlock()->getSuccessors());
      while (!todo.empty()) {
        mlir::Block* const block = todo.pop_back_val();
        if (reached.insert(block).second) llvm::append_range(todo, block->getSuccessors());
      }
      if (reached.contains(to->getBlock())) return true;
      if (to != from && to->getBlock() == from->getBlock() && from->isBeforeInBlock(to)) return true;
    }
    mlir::Operation* const parent = from->getParentOp();
    if (mlir::isa<fir::DoLoopOp, fir::IterWhileOp>(parent) && parent->isAncestor(access)) return true;
  }
  return false;
}

// ``comp%p => target``: the association of a pointer component lives in its struct.  The reads are found through every
// declare of the struct's storage, inlined dummies included.  The slot then becomes a local pointer variable, which the
// declare path lowers.  An assignment disappears only when every read is accounted for.

/// A variable and the steps from it: ``%name`` a component, ``*`` a descriptor load, ``()`` an array element.
struct SlotPath {
  mlir::Value root;        // alloca, allocmem or entry argument, null for a module variable
  llvm::StringRef global;  // the module variable
  llvm::SmallVector<std::string, 4> steps;
};

std::optional<SlotPath> slotPath(mlir::Value v) {
  SlotPath path;
  for (int depth = 0; depth < 128 && v; ++depth) {
    mlir::Operation* const def = v.getDefiningOp();
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (!mlir::isa<mlir::func::FuncOp>(argument.getOwner()->getParentOp())) return std::nullopt;
      path.root = v;
    } else if (auto address = mlir::dyn_cast<fir::AddrOfOp>(def)) {
      path.global = address.getSymbol().getRootReference().getValue();
    } else if (mlir::isa<fir::AllocaOp, fir::AllocMemOp>(def)) {
      path.root = v;
    } else {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
        if (!dg.getIndices().empty()) path.steps.emplace_back("()");
        if (auto component = dg.getComponent()) path.steps.push_back("%" + component->getValue().str());
      } else if (mlir::isa<fir::LoadOp>(def)) {
        path.steps.emplace_back("*");
      } else if (!mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::ReboxOp, fir::EmboxOp>(def)) {
        return std::nullopt;
      }
      v = def->getOperand(0);
      continue;
    }
    std::reverse(path.steps.begin(), path.steps.end());
    return path;
  }
  return std::nullopt;
}

/// The path of ``ref`` when it is a POINTER component of one variable, with no array element on the way.
std::optional<SlotPath> componentSlotPath(mlir::Value ref) {
  auto box = mlir::dyn_cast_or_null<fir::BaseBoxType>(fir::dyn_cast_ptrEleTy(ref.getType()));
  if (!box || !mlir::isa<fir::PointerType>(box.getEleTy())) return std::nullopt;
  auto path = slotPath(ref);
  if (!path || path->steps.empty() || path->steps.back()[0] != '%' || llvm::is_contained(path->steps, "()"))
    return std::nullopt;
  return path;
}

/// Every use of the storage at a path.  ``unseen`` are the operands through which it is reached in a way the walk
/// cannot follow: a call, a whole-struct assignment, its address kept in a pointer.
struct StorageUses {
  llvm::SmallVector<fir::LoadOp, 8> reads;
  llvm::SmallVector<fir::StoreOp, 4> rebinds, nullifies;
  llvm::SmallVector<mlir::OpOperand*, 4> unseen;
};

StorageUses storageUses(mlir::func::FuncOp func, const SlotPath& path) {
  llvm::SmallVector<std::pair<mlir::Value, unsigned>, 32> todo;
  if (path.root)
    todo.emplace_back(path.root, 0);
  else
    func.walk([&](fir::AddrOfOp address) {
      if (address.getSymbol().getRootReference().getValue() == path.global) todo.emplace_back(address.getResult(), 0);
    });
  StorageUses uses;
  while (!todo.empty()) {
    auto const [value, at] = todo.pop_back_val();
    llvm::StringRef const step = at < path.steps.size() ? llvm::StringRef(path.steps[at]) : llvm::StringRef();
    for (mlir::OpOperand& use : value.getUses()) {
      mlir::Operation* const user = use.getOwner();
      auto const follow = [&, user](unsigned next) {
        for (mlir::Value const result : user->getResults()) todo.emplace_back(result, next);
      };
      auto store = mlir::dyn_cast<fir::StoreOp>(user);
      auto call = mlir::dyn_cast<fir::CallOp>(user);
      if (mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::ReboxOp, fir::EmboxOp>(user) &&
          use.getOperandNumber() == 0) {
        follow(at);
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user); dg && use.getOperandNumber() == 0) {
        auto component = dg.getComponent();
        if (!component)
          follow(at);
        else if (!step.empty() && step.drop_front() == component->getValue() && step.front() == '%') {
          if (dg.getIndices().empty())
            follow(at + 1);
          else
            uses.unseen.push_back(&use);
        }
      } else if (auto load = mlir::dyn_cast<fir::LoadOp>(user)) {
        if (step.empty())
          uses.reads.push_back(load);
        else if (step == "*")
          follow(at + 1);
        else
          uses.unseen.push_back(&use);
      } else if (store && use.getOperandNumber() == 1) {
        // A write into an enclosing variable reads nothing.
        if (step.empty()) (isNullifyStore(store) ? uses.nullifies : uses.rebinds).push_back(store);
      } else if (!mlir::isa<fir::BoxDimsOp>(user) &&
                 !(call && call.getCallee() &&
                   (call.getCallee()->getRootReference().getValue().starts_with("_FortranAInitialize") ||
                    call.getCallee()->getRootReference().getValue().starts_with("_FortranADestroy")))) {
        uses.unseen.push_back(&use);
      }
    }
  }
  return uses;
}

/// True when ``later``, evaluated before ``at``, has the value of ``earlier``: the same SSA value, or computed the same
/// way from variables that nothing writes in between.
bool sameCondition(mlir::Value earlier, mlir::Value later, mlir::Operation* at) {
  if (earlier == later) return true;
  mlir::Operation* const a = earlier.getDefiningOp();
  mlir::Operation* const b = later.getDefiningOp();
  if (!a || !b || a->getName() != b->getName()) return false;
  if (auto load = mlir::dyn_cast<fir::LoadOp>(a)) {
    auto x = slotPath(load.getMemref());
    auto y = slotPath(mlir::cast<fir::LoadOp>(b).getMemref());
    if (!x || !y || !x->steps.empty() || !y->steps.empty() || x->root != y->root || x->global != y->global)
      return false;
    StorageUses const uses = storageUses(a->getParentOfType<mlir::func::FuncOp>(), *x);
    auto const between = [&](mlir::Operation* write) { return mayRunAfter(write, a) && mayRunAfter(at, write); };
    return llvm::none_of(uses.rebinds, between) && llvm::none_of(uses.nullifies, between) &&
           llvm::none_of(uses.unseen, [&](mlir::OpOperand* use) {
             bool const onlyRead = mlir::isa<hlfir::AssignOp>(use->getOwner()) && use->getOperandNumber() == 0;
             return !onlyRead && between(use->getOwner());
           });
  }
  if (!mlir::isMemoryEffectFree(a) || a->getNumOperands() != b->getNumOperands() ||
      a->getResultTypes() != b->getResultTypes() || a->getAttrDictionary() != b->getAttrDictionary() ||
      a->getPropertiesAsAttribute() != b->getPropertiesAsAttribute())
    return false;
  for (auto [x, y] : llvm::zip_equal(a->getOperands(), b->getOperands()))
    if (!sameCondition(x, y, at)) return false;
  return true;
}

/// True when ``write`` has run whenever ``read`` runs.  Either it dominates the read, or each IF around ``write`` alone
/// has a counterpart around ``read``: same condition, same arm.
bool runsBefore(const mlir::DominanceInfo& dom, mlir::Operation* write, mlir::Operation* read) {
  if (dom.dominates(write, read)) return true;
  mlir::Operation* outer = write;
  for (mlir::Operation* up = write->getParentOp(); !mlir::isa<mlir::func::FuncOp>(up) && !up->isAncestor(read);
       up = up->getParentOp()) {
    auto branch = mlir::dyn_cast<fir::IfOp>(up);
    if (!branch) return false;
    bool const thenArm = branch.getThenRegion().isAncestor(outer->getParentRegion());
    bool matched = false;
    for (auto other = read->getParentOfType<fir::IfOp>(); other && !matched;
         other = other->getParentOfType<fir::IfOp>())
      matched = (thenArm ? other.getThenRegion() : other.getElseRegion()).findAncestorOpInRegion(*read) &&
                sameCondition(branch.getCondition(), other.getCondition(), read);
    if (!matched) return false;
    outer = up;
  }
  return outer != write && dom.dominates(outer, read);
}

/// The line of ``op`` in the HLFIR, the callee's for inlined code.
unsigned sourceLine(mlir::Operation* op) {
  mlir::Location loc = op->getLoc();
  while (auto call = mlir::dyn_cast<mlir::CallSiteLoc>(loc)) loc = call.getCallee();
  auto file = mlir::dyn_cast<mlir::FileLineColLoc>(loc);
  return file ? file.getLine() : 0;
}

/// Erase ``op`` and the values only it used.  Variables stay.
void eraseWithDeadValues(mlir::Operation* op) {
  llvm::SmallVector<mlir::Value, 4> const operands(op->getOperands());
  op->erase();
  llvm::SmallPtrSet<mlir::Operation*, 4> seen;
  llvm::SmallVector<mlir::Operation*, 4> defs;
  for (mlir::Value const operand : operands)
    if (mlir::Operation* const def = operand.getDefiningOp(); def && seen.insert(def).second) defs.push_back(def);
  for (mlir::Operation* const def : defs)
    if (def->use_empty() && !mlir::isa<hlfir::DeclareOp, fir::AllocaOp, fir::AllocMemOp>(def)) eraseWithDeadValues(def);
}

/// Point ``operand`` at ``address``, dropping the old address if nothing else uses it.
void redirect(mlir::OpOperand& operand, mlir::Value address) {
  mlir::Operation* const old = operand.get().getDefiningOp<hlfir::DesignateOp>();
  operand.set(address);
  if (old && old->use_empty()) eraseWithDeadValues(old);
}

/// True for ``r(2)`` of a dummy array of records that was not split into its members: flattening splits it only when
/// the kernel also names a member directly (``r(1)%w``), and a rewritten ``q%w`` has no array to read otherwise.
bool isElementOfUnsplitRecordArray(hlfir::DesignateOp element, hlfir::DeclareOp array) {
  if (element.getComponent() || element.getIndices().empty() || llvm::is_contained(element.getIsTriplet(), true) ||
      !mlir::isa<mlir::BlockArgument>(array.getMemref()) || !recordRefOf(element.getResult().getType()))
    return false;
  std::string const members = array.getUniqName().str() + "_";
  return !array->getParentOfType<mlir::func::FuncOp>()
              .walk([&](hlfir::DeclareOp other) {
                return other.getUniqName().getValue().starts_with(members) ? mlir::WalkResult::interrupt()
                                                                           : mlir::WalkResult::advance();
              })
              .wasInterrupted();
}

/// Read: of one element (of the target, for a scalar pointer). Write: through the pointer. Status: ``associated(p)``.
/// Other: the pointer's value passed on, as a whole, a section or its bounds.
enum class AccessKind { Read, Write, Status, Other };

struct PointerAccess {
  AccessKind kind;
  mlir::Operation* address = nullptr;  // Read: the element ``hlfir.designate``, or the scalar's ``fir.box_addr``
  mlir::OpOperand* use = nullptr;      // Read: the operand that reads it
};

bool isPlainElementAddress(mlir::Operation* op, mlir::Value box) {
  mlir::Type type;
  if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op)) {
    if (dg.getMemref() != box || dg.getComponent() || dg.getIndices().empty() ||
        llvm::is_contained(dg.getIsTriplet(), true))
      return false;
    type = dg.getResult().getType();
  } else if (auto address = mlir::dyn_cast<fir::BoxAddrOp>(op)) {
    type = address.getType();
  } else {
    return false;
  }
  mlir::Type const element = fir::dyn_cast_ptrEleTy(type);
  return element && fir::isa_trivial(element) && !mlir::isa<fir::CharacterType>(element);
}

/// ``associated(p)`` on the value ``load`` read from a pointer.
bool isStatusQuery(fir::LoadOp load) {
  return llvm::any_of(load->getUsers(), [](mlir::Operation* user) {
    return mlir::isa<fir::BoxAddrOp>(user) && llvm::any_of(user->getResult(0).getUsers(), [](mlir::Operation* by) {
             return mlir::isa<fir::ConvertOp>(by) && llvm::all_of(by->getUsers(), llvm::IsaPred<mlir::arith::CmpIOp>);
           });
  });
}

/// The pointer whose association ``st`` takes (``p => q``, ``p => s%w``), null for any other target.  Lowered as it
/// stands the store copies the data.
mlir::Value copiedSlot(fir::StoreOp st) {
  mlir::Value value = st.getValue();
  while (auto rebox = value.getDefiningOp<fir::ReboxOp>()) {
    if (rebox.getShape() || rebox.getSlice()) return {};
    value = rebox.getBox();
  }
  auto load = value.getDefiningOp<fir::LoadOp>();
  if (!load || load.getMemref().getType() != st.getMemref().getType()) return {};
  mlir::Value const slot = load.getMemref();
  if (auto decl = slot.getDefiningOp<hlfir::DeclareOp>()) return isPointerDecl(decl) ? slot : mlir::Value{};
  auto member = slot.getDefiningOp<hlfir::DesignateOp>();
  return member && member.getComponent() ? slot : mlir::Value{};
}

/// Point ``loads`` at ``slot``, the pointer whose association ``copy`` takes, so that writes reach its target.  False,
/// with nothing changed, when that pointer may not hold the association at one of them.
bool redirectToSlot(fir::StoreOp copy, mlir::Value slot, llvm::ArrayRef<fir::LoadOp> loads) {
  auto const path = slotPath(slot);
  auto const own = slotPath(copy.getMemref());
  if (!path || !own) return false;
  // ``p => p%next``: the right-hand side is reached through ``p`` itself.
  if (own->steps.empty() && own->root == path->root && own->global == path->global) return false;
  StorageUses const uses = storageUses(copy->getParentOfType<mlir::func::FuncOp>(), *path);
  auto const spoils = [&](mlir::Operation* change) {
    // A change earlier in the copy's block is followed by the copy on every way to a read.
    if (change->getBlock() == copy->getBlock() && change->isBeforeInBlock(copy)) return false;
    return mayRunAfter(change, copy) && llvm::any_of(loads, [&](fir::LoadOp ld) { return mayRunAfter(ld, change); });
  };
  // A procedure given the enclosing struct, and not the pointer itself, is taken to leave its members associated:
  // QE passes ``dfftt`` to the FFT and reads ``dfftt%nl_d`` through a pointer afterwards.
  auto const unseen = [&](mlir::OpOperand* use) {
    mlir::Value value = use->get();
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return (!mlir::isa<fir::CallOp>(use->getOwner()) || value.getType() == slot.getType()) && spoils(use->getOwner());
  };
  if (llvm::any_of(uses.rebinds, spoils) || llvm::any_of(uses.nullifies, spoils) || llvm::any_of(uses.unseen, unseen))
    return false;

  mlir::DominanceInfo const dom;
  auto member = slot.getDefiningOp<hlfir::DesignateOp>();
  auto const reaches = [&](fir::LoadOp ld) {
    return ld.getMemref().getType() == slot.getType() &&
           (dom.dominates(slot, ld.getOperation()) ||
            (member &&
             llvm::all_of(member->getOperands(), [&](mlir::Value v) { return dom.dominates(v, ld.getOperation()); })));
  };
  if (!llvm::all_of(loads, reaches)) return false;
  for (fir::LoadOp ld : loads) {
    mlir::Value const at =
        dom.dominates(slot, ld.getOperation()) ? slot : mlir::OpBuilder(ld).clone(*member.getOperation())->getResult(0);
    redirect(ld->getOpOperand(0), at);
  }
  return true;
}

/// ``p => q`` on a pointer variable that is not an inlined callee's dummy.
bool copiesAnAssociation(hlfir::DeclareOp decl) {
  mlir::Value storage = decl.getMemref();
  while (auto convert = storage.getDefiningOp<fir::ConvertOp>()) storage = convert.getValue();
  if (auto base = storage.getDefiningOp<hlfir::DeclareOp>(); base && isPointerDecl(base)) return false;
  return llvm::any_of(decl.getResult(0).getUsers(), [](mlir::Operation* user) {
    auto st = mlir::dyn_cast<fir::StoreOp>(user);
    return st && copiedSlot(st);
  });
}

/// Sort what uses the value ``load`` read from a pointer.
void classifyAccesses(fir::LoadOp load, llvm::SmallVectorImpl<PointerAccess>& out) {
  auto const assignedTo = [](mlir::OpOperand& use) {
    return mlir::isa<hlfir::AssignOp, fir::StoreOp>(use.getOwner()) && use.getOperandNumber() == 1;
  };
  mlir::Value const box = load.getResult();
  for (mlir::OpOperand& use : box.getUses()) {
    mlir::Operation* const user = use.getOwner();
    if (!isPlainElementAddress(user, box)) {
      // ``p = x`` and ``p(:) = x``
      bool written = assignedTo(use);
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user))
        written = llvm::any_of(dg.getResult().getUses(), assignedTo);
      out.push_back({written ? AccessKind::Write : AccessKind::Other});
      continue;
    }
    for (mlir::OpOperand& at : user->getResult(0).getUses()) {
      mlir::Operation* const by = at.getOwner();
      auto const convert = mlir::dyn_cast<fir::ConvertOp>(by);
      if (mlir::isa<fir::LoadOp>(by) || (mlir::isa<hlfir::AssignOp>(by) && at.getOperandNumber() == 0))
        out.push_back({AccessKind::Read, user, &at});
      else if (assignedTo(at))
        out.push_back({AccessKind::Write});
      else if (convert && mlir::isa<fir::BoxAddrOp>(user) &&
               llvm::all_of(convert->getUsers(), [](mlir::Operation* u) { return mlir::isa<mlir::arith::CmpIOp>(u); }))
        out.push_back({AccessKind::Status});
      else
        out.push_back({AccessKind::Other});
    }
  }
}

/// Set on a local pointer that stands for a pointer component, or for a pointer variable from its assignment on:
/// its name for the messages.  Every access through it is proved to run after the assignment.
constexpr llvm::StringLiteral kSourceNameAttr = "hlfir_bridge.source_name";

/// The Fortran name in a uniq name.  A flattened member has no ``E`` scope in its name.
llvm::StringRef shortName(llvm::StringRef uniq) { return uniq.contains('E') ? uniq.rsplit('E').second : uniq; }

llvm::StringRef variableName(hlfir::DeclareOp decl) {
  if (auto component = decl->getAttrOfType<mlir::StringAttr>(kSourceNameAttr)) return component.getValue();
  return shortName(decl.getUniqName().getValue());
}

/// The mangled name of a variable, the source name of a component.
std::string messageName(hlfir::DeclareOp decl) {
  if (auto component = decl->getAttrOfType<mlir::StringAttr>(kSourceNameAttr)) return component.getValue().str();
  return decl.getUniqName().str();
}

/// True when the caller sees the pointer's association: a dummy of the kernel, or a module variable.
bool callerSeesAssociation(hlfir::DeclareOp decl) {
  mlir::Value const storage = decl.getMemref();
  if (mlir::isa<mlir::BlockArgument>(storage)) return true;
  auto address = storage.getDefiningOp<fir::AddrOfOp>();
  // ``_QM<module>E<name>``; a procedure's saved variable has an ``F`` scope before the ``E``.
  return address && !address.getSymbol().getRootReference().getValue().rsplit('E').first.contains('F');
}

/// True when the pointer can have a target the rebind under the condition does not replace: what the caller or the
/// module associated, or what a callee did.
bool hasOtherTarget(hlfir::DeclareOp decl) {
  if (!mlir::isa_and_nonnull<fir::AllocaOp>(decl.getMemref().getDefiningOp())) return callerSeesAssociation(decl);
  return llvm::any_of(decl->getResults(), [](mlir::Value result) {
    return llvm::any_of(result.getUsers(), [](mlir::Operation* u) { return !mlir::isa<fir::LoadOp, fir::StoreOp>(u); });
  });
}

/// A new variable of ``func`` named ``stem``, or ``stem`` and a number.
hlfir::DeclareOp localVariable(mlir::func::FuncOp func, llvm::StringRef stem, mlir::Location loc, mlir::Type type,
                               fir::FortranVariableFlagsAttr flags = {}) {
  llvm::StringSet<> taken;
  func.walk([&](hlfir::DeclareOp other) { taken.insert(shortName(other.getUniqName())); });
  std::string name = stem.str();
  for (unsigned n = 1; taken.contains(llvm::StringRef(name).rsplit('E').second); ++n)
    name = stem.str() + std::to_string(n);
  mlir::OpBuilder b(func.getContext());
  b.setInsertionPointToStart(&func.getBody().front());
  auto alloca = b.create<fir::AllocaOp>(loc, type);
  return hlfir_bridge::createDeclare(b, loc, alloca.getType(), alloca.getType(), alloca, {}, {}, b.getStringAttr(name),
                                     flags);
}

/// Add to the reasons for which the bindings refuse the kernel.  A direct ``sdfg()`` call is not affected.
void refuseBinding(mlir::ModuleOp module, llvm::StringRef reason) {
  llvm::SmallVector<mlir::Attribute, 4> reasons;
  if (auto old = module->getAttrOfType<mlir::ArrayAttr>(hlfir_bridge::kCallerDeallocationsAttr))
    llvm::append_range(reasons, old);
  reasons.push_back(mlir::StringAttr::get(module.getContext(), reason));
  module->setAttr(hlfir_bridge::kCallerDeallocationsAttr, mlir::ArrayAttr::get(module.getContext(), reasons));
}

// ``associated(p)``: the bridge renders it as ``<p>_allocated``, which only ALLOCATE and DEALLOCATE set.  The queries
// of a pointer the kernel assigns or nullifies are answered here.

/// What ``associated`` answers at one place: a constant, the status of ``ask`` (a pointer or allocatable the kernel
/// does not assign), or what the caller gave the pointer itself (``Keep``).
struct Association {
  enum Kind { Associated, Disassociated, Keep, Ask, Unknown };
  Kind kind;
  mlir::Value ask = {};
  mlir::Operation* nullify = nullptr;  // Unknown: a ``nullify`` that may have run
};

/// What the pointer assignment ``st`` gives: ``Ask`` names the pointer or allocatable on its right-hand side.
Association assignedBy(fir::StoreOp st) {
  if (isNullifyStore(st)) return {Association::Disassociated};
  mlir::Value value = st.getValue();
  while (mlir::Operation* const def = value.getDefiningOp()) {
    if (auto load = mlir::dyn_cast<fir::LoadOp>(def)) {
      if (mlir::isa<fir::BaseBoxType>(load.getType())) return {Association::Ask, load.getMemref()};
      return {Association::Unknown};
    }
    if (mlir::isa<hlfir::DeclareOp, hlfir::DesignateOp, fir::AllocMemOp, fir::AllocaOp, fir::AddrOfOp>(def))
      return {Association::Associated};
    if (!mlir::isa<fir::ConvertOp, fir::EmboxOp, fir::ReboxOp, fir::BoxAddrOp>(def)) return {Association::Unknown};
    value = def->getOperand(0);
  }
  return {Association::Associated};
}

/// A store of a null descriptor that ``DEALLOCATE`` made.
bool isDeallocation(fir::StoreOp st) {
  for (mlir::Operation* op = st->getPrevNode(); op && !mlir::isa<fir::StoreOp, fir::CallOp>(op); op = op->getPrevNode())
    if (mlir::isa<fir::FreeMemOp>(op)) return true;
  return false;
}

/// ``nullify(p)`` and ``p => null()``, against the store that opens the life of a local pointer or ends ``DEALLOCATE``.
bool isNullifyStatement(fir::StoreOp st) {
  return !st.getMemref().getDefiningOp<fir::AllocaOp>() && !isDeallocation(st);
}

/// The null descriptor ``ALLOCATE`` of a pointer stores ahead of its runtime calls.
bool opensAllocation(fir::StoreOp st) {
  auto const taken = [&](mlir::Value value) {
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return value == st.getMemref();
  };
  for (mlir::Operation* op = st->getNextNode(); op; op = op->getNextNode()) {
    if (auto next = mlir::dyn_cast<fir::StoreOp>(op); next && next.getMemref() == st.getMemref()) break;
    if (auto call = mlir::dyn_cast<fir::CallOp>(op); call && llvm::any_of(call.getArgs(), taken))
      return call.getCallee() && call.getCallee()->getRootReference().getValue().starts_with("_FortranAPointer");
  }
  return false;
}

/// Drop every ``nullify(p)`` and ``p => null()``.  A nullify writes no data and every ``associated`` it decides is
/// answered, while the bridge would lower the store as ``p = 0`` into the target or into the caller's storage.  A
/// caller's pointer keeps the association it came in with, as no new association is handed back.
void eraseNullifyStatements(mlir::ModuleOp module) {
  llvm::SmallVector<fir::StoreOp, 8> statements;
  module.walk([&](fir::StoreOp st) {
    auto box = mlir::dyn_cast<fir::BaseBoxType>(fir::unwrapRefType(st.getMemref().getType()));
    if (box && mlir::isa<fir::PointerType>(box.getEleTy()) && isNullifyStore(st) && isNullifyStatement(st) &&
        !opensAllocation(st))
      statements.push_back(st);
  });
  for (fir::StoreOp st : statements) eraseWithDeadValues(st);
}

/// True when a use ``storageUses`` cannot follow may give the pointer at ``slot`` another association.  A procedure
/// given the enclosing struct, and not the pointer itself, is taken to leave its members associated, as
/// ``redirectToSlot`` does.
bool mayReassociate(mlir::OpOperand* use, mlir::Value slot) {
  mlir::Operation* const owner = use->getOwner();
  if (mlir::isa<hlfir::AssignOp>(owner)) return use->getOperandNumber() == 1;
  if (auto kept = mlir::dyn_cast<fir::StoreOp>(owner))
    return llvm::any_of(kept.getMemref().getUsers(), llvm::IsaPred<fir::LoadOp>);
  if (mlir::isa<fir::CallOp>(owner)) {
    mlir::Value value = use->get();
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return value.getType() == slot.getType();
  }
  return !mlir::isMemoryEffectFree(owner);
}

/// The path of a pointer whose association can be followed: a variable or a component, no array element on the way.
std::optional<SlotPath> statusPath(mlir::Value slot) {
  auto path = slotPath(slot);
  if (path && llvm::is_contained(path->steps, "()")) return std::nullopt;
  return path;
}

/// True when the pointer is the caller's: a dummy of the kernel or a module variable, or a component of either.
/// ``_QM<module>E<name>``; a procedure's saved variable has an ``F`` scope before the ``E``.
bool isCallers(const SlotPath& path) {
  return path.root ? mlir::isa<mlir::BlockArgument>(path.root) : !path.global.rsplit('E').first.contains('F');
}

/// True when ``value`` is the address of the pointer at ``path``.
bool isPointerAt(mlir::Value value, const SlotPath& path) {
  while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
  auto const named = statusPath(value);
  return named && named->root == path.root && named->global == path.global && named->steps == path.steps;
}

/// True when ``op`` is the runtime call ``_FortranAPointer<what>...`` on the pointer at ``path``.
bool isPointerRuntimeCall(mlir::Operation* op, llvm::StringRef what, const SlotPath& path) {
  auto call = mlir::dyn_cast<fir::CallOp>(op);
  if (!call || !call.getCallee() || call.getArgs().empty()) return false;
  llvm::StringRef name = call.getCallee()->getRootReference().getValue();
  return name.consume_front("_FortranAPointer") && name.starts_with(what) && isPointerAt(call.getArgs().front(), path);
}

/// The load of the pointer at ``path`` that ``condition == holds`` asks about, and whether it then is associated.
std::optional<std::pair<fir::LoadOp, bool>> asksAssociation(mlir::Value condition, bool holds, const SlotPath& path) {
  mlir::Operation* const def = condition.getDefiningOp();
  if (!def) return std::nullopt;
  if (auto convert = mlir::dyn_cast<fir::ConvertOp>(def)) return asksAssociation(convert.getValue(), holds, path);
  if (auto flip = mlir::dyn_cast<mlir::arith::XOrIOp>(def)) {
    if (!mlir::matchPattern(flip.getRhs(), mlir::m_One())) return std::nullopt;
    return asksAssociation(flip.getLhs(), !holds, path);
  }
  // A true ``.AND.`` and a false ``.OR.`` tell what each operand is.
  if (mlir::isa<mlir::arith::AndIOp, mlir::arith::OrIOp>(def)) {
    if (mlir::isa<mlir::arith::AndIOp>(def) == holds)
      for (mlir::Value const operand : def->getOperands())
        if (auto asked = asksAssociation(operand, holds, path)) return asked;
    return std::nullopt;
  }
  auto compare = mlir::dyn_cast<mlir::arith::CmpIOp>(def);
  if (!compare || !mlir::matchPattern(compare.getRhs(), mlir::m_Zero())) return std::nullopt;
  auto const predicate = compare.getPredicate();
  if (predicate != mlir::arith::CmpIPredicate::ne && predicate != mlir::arith::CmpIPredicate::eq) return std::nullopt;
  mlir::Value address = compare.getLhs();
  while (auto convert = address.getDefiningOp<fir::ConvertOp>()) address = convert.getValue();
  auto of = address.getDefiningOp<fir::BoxAddrOp>();
  auto load = of ? of.getVal().getDefiningOp<fir::LoadOp>() : fir::LoadOp{};
  if (!load || !isPointerAt(load.getMemref(), path)) return std::nullopt;
  return std::make_pair(load, (predicate == mlir::arith::CmpIPredicate::ne) == holds);
}

/// The condition and arms of a structured IF: ``fir.if``, or the ``scf.if`` an early ``RETURN`` is structurized into.
struct Branch {
  mlir::Value condition;
  mlir::Region* whenTrue;
  mlir::Region* whenFalse;
};

bool isLoop(mlir::Operation* op) {
  return mlir::isa<fir::DoLoopOp, fir::IterWhileOp, mlir::scf::ForOp, mlir::scf::WhileOp>(op);
}

std::optional<Branch> branchOf(mlir::Operation* op) {
  if (auto branch = mlir::dyn_cast<fir::IfOp>(op))
    return Branch{branch.getCondition(), &branch.getThenRegion(), &branch.getElseRegion()};
  if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
    return Branch{branch.getCondition(), &branch.getThenRegion(), &branch.getElseRegion()};
  return std::nullopt;
}

/// The IF that leaves the pointer at ``path`` associated: ``allocation`` is in its ``.NOT. ASSOCIATED`` arm, the other
/// arm has it associated, and nothing else in the IF changes it.  Null when there is none.
mlir::Operation* guardOf(fir::CallOp allocation, const SlotPath& path) {
  mlir::Operation* const parent = allocation->getParentOp();
  auto const branch = branchOf(parent);
  if (!branch) return nullptr;
  bool const inTrue = branch->whenTrue == allocation->getParentRegion();
  auto const here = asksAssociation(branch->condition, inTrue, path);
  auto const there = asksAssociation(branch->condition, !inTrue, path);
  if (!here || here->second || !there || !there->second) return nullptr;
  bool const changedAgain =
      parent
          ->walk([&](mlir::Operation* op) {
            auto st = mlir::dyn_cast<fir::StoreOp>(op);
            auto call = mlir::dyn_cast<fir::CallOp>(op);
            bool const changes = (st && isPointerAt(st.getMemref(), path) && !opensAllocation(st)) ||
                                 (call && call != allocation && !isPointerRuntimeCall(op, "SetBounds", path) &&
                                  llvm::any_of(call.getArgs(), [&](mlir::Value v) { return isPointerAt(v, path); }));
            return changes ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
          })
          .wasInterrupted();
  return changedAgain ? nullptr : parent;
}

/// True when the SDFG does nothing in the arm of ``guard`` that holds ``allocation``: the runtime calls are dropped, so
/// a loop may take the arm again although the bridge does not see that the pointer is now associated.
bool onlyAllocates(mlir::Operation* guard, fir::CallOp allocation, const SlotPath& path) {
  return !allocation->getParentRegion()
              ->walk([&](mlir::Operation* op) {
                auto st = mlir::dyn_cast<fir::StoreOp>(op);
                bool const more = (st && !opensAllocation(st)) ||
                                  mlir::isa<hlfir::AssignOp, hlfir::CopyOutOp, fir::SaveResultOp>(op) ||
                                  (mlir::isa<fir::CallOp>(op) && !isPointerRuntimeCall(op, "SetBounds", path) &&
                                   !isPointerRuntimeCall(op, "Allocate", path));
                return more ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
              })
              .wasInterrupted();
}

/// The answer of ``associated`` for the pointer at ``slot`` when ``at`` runs.
Association associationAt(mlir::func::FuncOp func, mlir::Value slot, mlir::Operation* at, int depth = 0) {
  auto const path = statusPath(slot);
  if (!path || depth > 16) return {Association::Unknown};
  StorageUses const uses = storageUses(func, *path);
  // Only ALLOCATE and DEALLOCATE of an ALLOCATABLE: the bridge tracks those, and not the ones of a POINTER.
  auto const byAllocate = [](fir::StoreOp st) {
    auto embox = st.getValue().getDefiningOp<fir::EmboxOp>();
    return embox && embox.getMemref().getDefiningOp<fir::AllocMemOp>();
  };
  auto const allocates = [&](mlir::OpOperand* use) { return isPointerRuntimeCall(use->getOwner(), "Allocate", *path); };
  // The null descriptor an ``ALLOCATE`` stores ahead of its runtime calls is no ``nullify``.
  auto const nullifies = [](fir::StoreOp st) { return isNullifyStatement(st) && !opensAllocation(st); };
  if (llvm::all_of(uses.rebinds, byAllocate) && llvm::none_of(uses.nullifies, nullifies) &&
      llvm::none_of(uses.unseen, allocates))
    return {Association::Keep};

  llvm::SmallVector<std::pair<mlir::Operation*, Association>, 8> events;
  auto const add = [&](mlir::Operation* op, Association gives) {
    if (mayRunAfter(at, op)) events.emplace_back(op, gives);
  };
  for (fir::StoreOp st : uses.rebinds) add(st, assignedBy(st));
  for (fir::StoreOp st : uses.nullifies)
    if (!opensAllocation(st)) add(st, {Association::Disassociated, {}, isNullifyStatement(st) ? st : nullptr});
  for (mlir::OpOperand* const use : uses.unseen) {
    mlir::Operation* const user = use->getOwner();
    if (isPointerRuntimeCall(user, "SetBounds", *path)) continue;
    if (!allocates(use)) {
      if (mayReassociate(use, slot)) add(user, {Association::Unknown});
      continue;
    }
    auto allocation = mlir::cast<fir::CallOp>(user);
    mlir::Operation* const guard = guardOf(allocation, *path);
    if (!guard) {
      add(user, {Association::Associated});
      continue;
    }
    // The guard of a caller's pointer asking again, in a loop, when its arm does nothing in the SDFG.
    auto const branch = branchOf(guard);
    auto asked = asksAssociation(branch->condition, branch->whenTrue != allocation->getParentRegion(), *path);
    if (asked->first.getOperation() == at && isCallers(*path) && onlyAllocates(guard, allocation, *path)) continue;
    // Past the IF the pointer is associated, whichever arm ran.
    add(guard->isAncestor(at) ? user : guard, {Association::Associated});
  }
  // The caller, or the previous call for a saved pointer, set the association of what is not a local variable.
  if (events.empty())
    return {!path->root || mlir::isa<mlir::BlockArgument>(path->root) ? Association::Keep : Association::Disassociated};

  mlir::DominanceInfo const dom;
  auto const certain = [&](auto const& event) { return runsBefore(dom, event.first, at); };
  Association::Kind const first = events.front().second.kind;
  if ((first == Association::Associated || first == Association::Disassociated) && llvm::any_of(events, certain) &&
      llvm::all_of(events, [&](auto const& event) { return event.second.kind == first; }))
    return {first};
  auto const* const last = llvm::find_if(events, [&](auto const& event) {
    return certain(event) && llvm::none_of(events, [&](auto const& other) {
             return other.first != event.first && mayRunAfter(other.first, event.first);
           });
  });
  if (last == events.end()) {
    for (auto const& event : events)
      if (event.second.nullify) return {Association::Unknown, {}, event.second.nullify};
    return {Association::Unknown};
  }
  if (last->second.kind != Association::Ask) return last->second;

  // ``p => q``: what ``q`` had at the assignment.
  mlir::Value const source = last->second.ask;
  Association taken = associationAt(func, source, last->first, depth + 1);
  if (taken.kind == Association::Keep) taken = {Association::Ask, source};
  if (taken.kind != Association::Ask) return taken;
  auto const from = statusPath(taken.ask);
  if (!from) return {Association::Unknown};
  StorageUses const later = storageUses(func, *from);
  auto const between = [&](mlir::Operation* op) { return mayRunAfter(op, last->first) && mayRunAfter(at, op); };
  if (llvm::any_of(later.rebinds, between) || llvm::any_of(later.nullifies, between) ||
      llvm::any_of(later.unseen,
                   [&](mlir::OpOperand* use) { return mayReassociate(use, taken.ask) && between(use->getOwner()); }))
    return {Association::Unknown};
  return taken;
}

/// True when nothing depends on ``value``.  A stripped ``CALL finish`` leaves its IF behind with the character
/// temporaries of the call: nothing in it writes or calls.
bool decidesNothing(mlir::Value value) {
  return llvm::all_of(value.getUsers(), [](mlir::Operation* user) {
    if (auto branch = mlir::dyn_cast<fir::IfOp>(user))
      return branch->getNumResults() == 0 &&
             !branch
                  ->walk([](mlir::Operation* op) {
                    return mlir::isa<fir::CallOp, fir::StoreOp, fir::SaveResultOp, fir::UnreachableOp, hlfir::AssignOp,
                                     hlfir::CopyOutOp>(op)
                               ? mlir::WalkResult::interrupt()
                               : mlir::WalkResult::advance();
                  })
                  .wasInterrupted();
    return mlir::isMemoryEffectFree(user) && llvm::all_of(user->getResults(), decidesNothing);
  });
}

/// The name in the source of the pointer at ``slot``.
std::string pointerName(mlir::Value slot) {
  auto const path = slotPath(slot);
  if (!path) return "the pointer";
  std::string uniq = path->global.str();
  if (path->root)
    for (mlir::Operation* const user : path->root.getUsers())
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(user)) uniq = decl.getUniqName().str();
  std::string name = shortName(uniq).str();
  for (auto const& step : path->steps)
    if (step != "*") name += step;
  return name;
}

/// Replace every ``associated`` of ``func`` that a pointer assignment or a ``nullify`` of the kernel answers.  False,
/// with the errors emitted, when one of them has no single answer.
bool answerAssociationQueries(mlir::func::FuncOp func) {
  llvm::SmallVector<std::pair<mlir::arith::CmpIOp, Association>, 8> answers;
  bool answered = true;
  func.walk([&](mlir::arith::CmpIOp compare) {
    auto const predicate = compare.getPredicate();
    if (predicate != mlir::arith::CmpIPredicate::ne && predicate != mlir::arith::CmpIPredicate::eq) return;
    if (!mlir::matchPattern(compare.getRhs(), mlir::m_Zero())) return;
    mlir::Value address = compare.getLhs();
    while (auto convert = address.getDefiningOp<fir::ConvertOp>()) address = convert.getValue();
    auto of = address.getDefiningOp<fir::BoxAddrOp>();
    auto load = of ? of.getVal().getDefiningOp<fir::LoadOp>() : fir::LoadOp{};
    auto box = load ? mlir::dyn_cast<fir::BaseBoxType>(load.getType()) : fir::BaseBoxType{};
    if (!box || !mlir::isa<fir::PointerType>(box.getEleTy()) || !statusPath(load.getMemref())) return;
    Association answer = associationAt(func, load.getMemref(), load);
    if (answer.kind == Association::Unknown && decidesNothing(compare.getResult()))
      answer = {Association::Disassociated};
    if (answer.kind != Association::Unknown) {
      answers.emplace_back(compare, answer);
      return;
    }
    std::string const name = pointerName(load.getMemref());
    std::string const query = "``associated(" + name + ")`` (HLFIR line " + std::to_string(sourceLine(load)) + ")";
    if (answer.nullify)
      load.emitError("hlfir-rewrite-pointer-assigns: ``" + name + "`` is nullified (HLFIR line " +
                     llvm::Twine(sourceLine(answer.nullify)) + ") on some ways to " + query +
                     " and not on others, which is unsupported: nullify or assign it on every way there");
    else
      load.emitError(
          "hlfir-rewrite-pointer-assigns: " + query +
          " where no one pointer assignment is certain to have run last (a condition, a loop, several assignments, "
          "ALLOCATE or a call), which is unsupported: assign it once on every way there");
    answered = false;
  });
  // ``associated(p, t)`` compares addresses and shapes in the Fortran runtime, which the bridge does not lower.
  func.walk([&](fir::CallOp call) {
    auto const callee = call.getCallee();
    if (!callee || callee->getRootReference().getValue() != "_FortranAPointerIsAssociatedWith") return;
    mlir::Value box = call.getArgs().front();
    while (auto convert = box.getDefiningOp<fir::ConvertOp>()) box = convert.getValue();
    auto load = box.getDefiningOp<fir::LoadOp>();
    call.emitError("hlfir-rewrite-pointer-assigns: ``associated(" +
                   (load ? pointerName(load.getMemref()) : std::string("the pointer")) + ", ...)`` (HLFIR line " +
                   llvm::Twine(sourceLine(call)) +
                   "), the test against a target, is unsupported: keep which target the pointer has in a variable");
    answered = false;
  });
  if (!answered) return false;

  for (auto& [compare, answer] : answers) {
    if (answer.kind == Association::Keep) continue;
    mlir::OpBuilder b(compare);
    mlir::Location const loc = compare.getLoc();
    mlir::Value result;
    if (answer.kind == Association::Ask) {
      mlir::Value const box = b.create<fir::LoadOp>(loc, reaching(b, answer.ask));
      mlir::Value const address = b.create<fir::BoxAddrOp>(loc, box);
      result = b.create<mlir::arith::CmpIOp>(loc, compare.getPredicate(),
                                             b.create<fir::ConvertOp>(loc, compare.getLhs().getType(), address),
                                             compare.getRhs());
    } else {
      bool const holds =
          (answer.kind == Association::Associated) == (compare.getPredicate() == mlir::arith::CmpIPredicate::ne);
      result = b.create<mlir::arith::ConstantOp>(loc, b.getBoolAttr(holds));
    }
    compare.getResult().replaceAllUsesWith(result);
    eraseWithDeadValues(compare);
  }
  return true;
}

/// True when the caller's pointer at ``path`` has no target whenever ``allocation`` runs: it runs under
/// ``.NOT. ASSOCIATED`` of the pointer, nothing between changes it, and no ``DEALLOCATE`` or ``nullify`` came before.
bool allocatesWithoutATarget(mlir::func::FuncOp func, fir::CallOp allocation, const SlotPath& path) {
  // ``SetBounds`` is the first half of an ALLOCATE, and a stored null descriptor leaves no target.
  auto const changes = [&](mlir::Operation& op) {
    return op
        .walk([&](mlir::Operation* inner) {
          auto st = mlir::dyn_cast<fir::StoreOp>(inner);
          auto call = mlir::dyn_cast<fir::CallOp>(inner);
          bool const changed = (st && !isNullifyStore(st) && isPointerAt(st.getMemref(), path)) ||
                               (call && !isPointerRuntimeCall(inner, "SetBounds", path) &&
                                llvm::any_of(call.getArgs(), [&](mlir::Value v) { return isPointerAt(v, path); }));
          return changed ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
        })
        .wasInterrupted();
  };
  // As the caller passed it, or already allocated under such a guard, which leaves the arm dead.
  auto const asks = [&](mlir::Value condition, bool holds) {
    auto const asked = asksAssociation(condition, holds, path);
    if (!asked || asked->second) return false;
    fir::LoadOp load = asked->first;
    Association::Kind const kind = associationAt(func, load.getMemref(), load).kind;
    return kind == Association::Keep || kind == Association::Associated;
  };
  for (mlir::Operation* op = allocation; op != func.getOperation(); op = op->getParentOp()) {
    for (mlir::Operation* before = op->getPrevNode(); before; before = before->getPrevNode())
      if (changes(*before)) return false;
    mlir::Operation* const parent = op->getParentOp();
    if (isLoop(parent)) return false;
    auto const branch = branchOf(parent);
    if (branch && asks(branch->condition, branch->whenTrue == op->getParentRegion())) return true;
  }
  return false;
}

/// Refuse the ``ALLOCATE`` of a pointer whose memory is not the kernel's own.  The runtime call is dropped, so the zero
/// descriptor stored ahead of it and every later write reach the target the pointer has.  A caller's pointer that has
/// none, see ``allocatesWithoutATarget``, takes the buffer the caller passes: that stored descriptor is collected in
/// ``zeroings``.  False, with the errors emitted, when an ``ALLOCATE`` is refused.
bool refuseAllocatedPointers(mlir::func::FuncOp func, llvm::SmallVectorImpl<fir::StoreOp>& zeroings) {
  bool accepted = true;
  func.walk([&](fir::CallOp call) {
    auto const callee = call.getCallee();
    if (!callee || !callee->getRootReference().getValue().starts_with("_FortranAPointerAllocate")) return;
    mlir::Value slot = call.getArgs().front();
    while (auto convert = slot.getDefiningOp<fir::ConvertOp>()) slot = convert.getValue();
    auto const path = slotPath(slot);
    if (!path) return;
    bool const inModule = !path->root && isCallers(*path);
    std::string const allocated = "ALLOCATEd (HLFIR line " + std::to_string(sourceLine(call)) + ")";
    StorageUses const uses = storageUses(func, *path);
    // QE's ``gshells`` picks ``gl => gg`` or ``ALLOCATE(gl)`` of a module pointer in the two arms of an IF, and is
    // inlined several times: such a pointer is left as it is.
    auto const inTheOtherArm = [&](fir::StoreOp st) {
      for (auto branch = call->getParentOfType<fir::IfOp>(); branch; branch = branch->getParentOfType<fir::IfOp>()) {
        bool const inThen = branch.getThenRegion().isAncestor(call->getParentRegion());
        if ((inThen ? branch.getElseRegion() : branch.getThenRegion()).isAncestor(st->getParentRegion())) return true;
      }
      return false;
    };
    if (inModule && llvm::any_of(uses.rebinds, inTheOtherArm)) return;
    if (!uses.rebinds.empty()) {
      call.emitError("hlfir-rewrite-pointer-assigns: ``" + pointerName(slot) +
                     "`` is assigned with ``=>`` (HLFIR line " + llvm::Twine(sourceLine(uses.rebinds.front())) +
                     ") and " + allocated +
                     ", which is unsupported: use two pointers, one for the assignment and one for the ALLOCATE");
      accepted = false;
      return;
    }
    if (!isCallers(*path)) return;
    if (auto const followed = statusPath(slot); followed && allocatesWithoutATarget(func, call, *followed)) {
      for (mlir::Operation* op = call->getPrevNode(); op; op = op->getPrevNode())
        if (auto st = mlir::dyn_cast<fir::StoreOp>(op); st && st.getMemref() == slot) {
          if (isNullifyStore(st)) zeroings.push_back(st);
          break;
        }
      return;
    }
    bool looped = false;
    for (mlir::Operation* up = call->getParentOp(); up != func.getOperation(); up = up->getParentOp())
      looped |= isLoop(up);
    call.emitError(
        "hlfir-rewrite-pointer-assigns: ``" + pointerName(slot) + "``, a pointer of the caller, is " + allocated +
        (looped ? " in a loop, which is unsupported unless its IF (.NOT. ASSOCIATED(...)) holds the ALLOCATE "
                  "alone: the kernel does not see the ALLOCATE of an earlier iteration.  ALLOCATE ahead of "
                  "the loop"
                : " where it may have a target or after its DEALLOCATE, which is unsupported: the new memory "
                  "is not handed back and the caller's old one would be written, with no check of its size.  "
                  "ALLOCATE under IF (.NOT. ASSOCIATED(...)), outside the kernel, or use a local pointer"));
    accepted = false;
  });
  return accepted;
}

struct RewritePointerAssignsPass
    : public mlir::PassWrapper<RewritePointerAssignsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewritePointerAssignsPass)

  llvm::StringRef getArgument() const final { return "hlfir-rewrite-pointer-assigns"; }
  llvm::StringRef getDescription() const final {
    return "Collapse Fortran ``ptr => target`` rebinds under the "
           "strict-no-aliasing assumption: every use of ``ptr`` after "
           "the rebind becomes a use of ``target``.  Pinned rule: the "
           "bridge assumes distinct names never alias.";
  }

  void runOnOperation() override {
    // First collapse any ``PRESENT(optional)``-guarded ``fir.if`` to its live
    // branch (statically known post-inline) so a pointer rebound in both arms
    // becomes a single straight-line rebind whose target dominates its reads.
    getOperation().walk([](mlir::func::FuncOp f) { foldPresenceGuardedIfs(f); });

    // Before any rewrite: the assignments the answers are read from are still there.
    bool answered = true;
    llvm::SmallVector<fir::StoreOp, 4> zeroings;
    getOperation().walk(
        [&](mlir::func::FuncOp f) { answered &= refuseAllocatedPointers(f, zeroings) && answerAssociationQueries(f); });
    if (!answered) return signalPassFailure();
    for (fir::StoreOp st : zeroings) eraseWithDeadValues(st);
    eraseNullifyStatements(getOperation());

    // Collect candidates first; rewriting mutates the IR and would
    // invalidate a fused walk.
    llvm::SmallVector<hlfir::DeclareOp, 8> ptrDecls;
    getOperation().walk([&](hlfir::DeclareOp d) {
      auto attrs = d.getFortranAttrs();
      if (!attrs) return;
      if (bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) ptrDecls.push_back(d);
    });

    // A rewrite erases the inlined-callee ALIASES of the pointer it collapses,
    // and those aliases are pointer declares too -- so they are already in this
    // snapshot.  Skip the ones a previous iteration freed rather than handing
    // ``rewrite`` a dangling op.  Comparing addresses is safe where reading them
    // is not: the snapshot predates every erase, so an op MLIR later allocates
    // at a recycled address is never itself in ``ptrDecls``.
    // ``q => p`` first: its reads move to ``p``, whose own rebind then covers them.
    std::stable_partition(ptrDecls.begin(), ptrDecls.end(), copiesAnAssociation);
    for (auto ptrDecl : ptrDecls) {
      if (erasedDecls.contains(ptrDecl.getOperation())) continue;
      rewrite(ptrDecl);
    }

    // Second class: ``comp%p => target``.  First drop what nothing reads, which leaves ``comp%p => free%p`` with no
    // reader of ``free%p`` either.  Then lower the rest in program order, a chain's source before its copy.
    llvm::SmallVector<fir::StoreOp, 8> componentStores;
    getOperation().walk([&](fir::StoreOp st) {
      if (!isNullifyStore(st) && componentSlotPath(st.getMemref())) componentStores.push_back(st);
    });
    for (bool changed = true; changed;) {
      changed = false;
      for (auto st : componentStores)
        if (!erasedStores.contains(st.getOperation())) changed |= rewriteComponent(st, /*lift=*/false);
    }
    for (auto st : componentStores)
      if (!erasedStores.contains(st.getOperation())) rewriteComponent(st, /*lift=*/true);

    // Nothing may be left that lowers as a copy of the data.
    getOperation().walk([&](fir::StoreOp st) {
      auto decl = st.getMemref().getDefiningOp<hlfir::DeclareOp>();
      if (!decl || !isPointerDecl(decl) || !copiedSlot(st) || refused.contains(decl)) return;
      if (llvm::none_of(decl.getResult(0).getUsers(), llvm::IsaPred<fir::LoadOp>)) return;
      st.emitError("hlfir-rewrite-pointer-assigns: ``" + messageName(decl) +
                   "`` takes the association of another pointer in a way that cannot be followed, which is "
                   "unsupported: its writes would go to a copy");
      signalPassFailure();
    });

    // Sweep: any pointer declare with use_empty results after
    // the rewrites is dead  --  erase to keep extract_vars clean.
    // Pointer declares that survived with live uses are passed
    // through to extract_vars, which gates pointer-attr peeling
    // on use-emptiness so a never-collapsed pointer stays as a
    // scalar passthrough rather than a phantom rank>0 array.
    // (Cross-procedure pointer dummy rebinds, complex chained
    // targets, and other unsupported rebind shapes all flow
    // through this path; they surface as either a working
    // scalar passthrough or a clean downstream error rather than
    // a hard pass-failure here.)
    getOperation().walk([&](hlfir::DeclareOp d) {
      auto attrs = d.getFortranAttrs();
      if (!attrs) return;
      if (!bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) return;
      if (d.getResult(0).use_empty() && d.getResult(1).use_empty()) d.erase();
    });
  }

 private:
  /// Pointer declares already erased by a ``rewrite``.  The candidate list is a
  /// snapshot, so an entry can be freed by an EARLIER iteration; this keeps a
  /// later one from dereferencing it.
  llvm::SmallPtrSet<mlir::Operation*, 16> erasedDecls;
  llvm::SmallPtrSet<mlir::Operation*, 16> erasedStores;
  /// Pointer declares whose assignment has its error already.
  llvm::SmallPtrSet<mlir::Operation*, 4> refused;
  unsigned snapshotCount = 0;

  /// The rewrite moves the subscripts of ``chain`` to the reads through ``loads``, past any reassignment of them.
  void keepSubscripts(RebindChain& chain, llvm::ArrayRef<fir::LoadOp> loads) {
    if (chain.chain.empty()) return;
    llvm::SmallVector<mlir::Operation*, 8> uses;
    for (auto ld : loads) uses.append(SubscriptSnapshots::usesOf(ld.getResult()));
    hlfir::DesignateOp front = chain.chain.front().dg;
    SubscriptSnapshots snapshots(front->getParentOfType<mlir::func::FuncOp>(), "_atp_", snapshotCount);
    for (ChainStep& step : chain.chain) {
      snapshots.keep(step.dg, uses);
      // A subscript that was the load itself is the snapshot's reload now.
      step.indices.assign(step.dg.getIndices().begin(), step.dg.getIndices().end());
    }
  }

  /// ``p`` has a target of its own besides the one assigned under the condition.  ``p`` keeps the former, a new pointer
  /// gets the latter and a flag says which an element read takes, so neither target is written.
  void selectByFlag(hlfir::DeclareOp ptrDecl, fir::StoreOp rebindStore, llvm::ArrayRef<fir::LoadOp> loads,
                    llvm::StringRef target) {
    llvm::SmallVector<PointerAccess, 8> accesses;
    for (auto ld : loads)
      if (mayRunAfter(ld, rebindStore)) classifyAccesses(ld, accesses);
    llvm::StringRef const pointer = variableName(ptrDecl);
    for (auto const& access : accesses) {
      if (access.kind == AccessKind::Read) continue;
      auto error = rebindStore.emitError("hlfir-rewrite-pointer-assigns: after the conditional ``")
                   << pointer << " => " << target << "``, ``" << pointer << "`` ";
      if (access.kind == AccessKind::Write)
        error << "is assigned through (``" << pointer << "(...) = ...``), which is unsupported: the assignment may go "
              << "to either target. Assign to the target under the same IF instead";
      else if (access.kind == AccessKind::Status)
        error << "is asked for its association status, which is unsupported";
      else
        error << "is used other than to read one element (whole, as a section, for its bounds or as an argument), "
              << "which is unsupported: the two targets may differ in shape";
      signalPassFailure();
      return;
    }

    auto func = ptrDecl->getParentOfType<mlir::func::FuncOp>();
    mlir::MLIRContext* const ctx = &getContext();
    mlir::OpBuilder b(ctx);
    auto const loc = rebindStore.getLoc();
    auto const logical = fir::LogicalType::get(ctx, 4);
    auto flag = localVariable(func, (ptrDecl.getUniqName().getValue() + "_rebound").str(), loc, logical);
    auto const setFlag = [&](bool value) {
      auto bit = b.create<mlir::arith::ConstantOp>(loc, b.getBoolAttr(value));
      b.create<hlfir::AssignOp>(loc, b.create<fir::ConvertOp>(loc, logical, bit), flag.getResult(0));
    };
    b.setInsertionPointAfter(flag);
    setFlag(false);
    auto other = localVariable(func, (ptrDecl.getUniqName().getValue() + "_target").str(), loc,
                               fir::unwrapRefType(ptrDecl.getResult(0).getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    rebindStore.getMemrefMutable().assign(other.getResult(0));
    b.setInsertionPointAfter(rebindStore);
    setFlag(true);

    for (auto const& access : accesses) {
      mlir::Value const address = access.address->getResult(0);
      auto value = localVariable(func, (ptrDecl.getUniqName().getValue() + "_read").str(), loc,
                                 fir::dyn_cast_ptrEleTy(address.getType()));
      b.setInsertionPoint(access.use->getOwner());
      auto taken = b.create<fir::ConvertOp>(loc, b.getI1Type(), b.create<fir::LoadOp>(loc, flag.getResult(0)));
      auto branch = b.create<fir::IfOp>(loc, taken, /*withElseRegion=*/true);
      for (mlir::Region* region : {&branch.getThenRegion(), &branch.getElseRegion()}) {
        mlir::Block& block = region->front();
        if (block.empty() || !block.back().hasTrait<mlir::OpTrait::IsTerminator>()) {
          b.setInsertionPointToEnd(&block);
          b.create<fir::ResultOp>(loc);
        }
      }
      b.setInsertionPoint(branch.getThenRegion().front().getTerminator());
      mlir::IRMapping map;
      map.map(access.address->getOperand(0), b.create<fir::LoadOp>(loc, other.getResult(0)).getResult());
      mlir::Value const rebound = b.clone(*access.address, map)->getResult(0);
      b.create<hlfir::AssignOp>(loc, b.create<fir::LoadOp>(loc, rebound), value.getResult(0));
      b.setInsertionPoint(branch.getElseRegion().front().getTerminator());
      b.create<hlfir::AssignOp>(loc, b.create<fir::LoadOp>(loc, address), value.getResult(0));
      access.use->set(value.getResult(0));
    }
    rewrite(other);
  }

  /// A local pointer with no other target: a View of the one it gets under the condition is what every valid read
  /// sees.  False, with an error, for what that View would get wrong.
  bool viewCoversLocal(hlfir::DeclareOp ptrDecl, fir::StoreOp rebindStore, llvm::ArrayRef<fir::LoadOp> loads,
                       const RebindChain& chain) {
    mlir::DominanceInfo const dom;
    llvm::SmallVector<PointerAccess, 8> accesses;
    bool pastLoop = false;
    for (auto ld : loads) {
      if (dom.dominates(rebindStore.getOperation(), ld.getOperation())) continue;
      classifyAccesses(ld, accesses);
      for (auto* up = rebindStore->getParentOp(); up; up = up->getParentOp())
        if (mlir::isa<fir::DoLoopOp, fir::IterWhileOp>(up) && !up->isAncestor(ld)) pastLoop = true;
    }
    llvm::StringRef const pointer = variableName(ptrDecl);
    llvm::StringRef const target = variableName(chain.parent);
    char const* problem = nullptr;
    for (auto const& access : accesses) {
      if (access.kind == AccessKind::Write)
        problem = "is assigned through outside the branch that associates it, which is unsupported";
      else if (access.kind == AccessKind::Status)
        problem = "is asked for its association status, which is unsupported";
    }
    if (pastLoop && !chain.chain.empty())
      problem = "is read after the loop that associates it with a section, which is unsupported";
    if (!problem) return true;
    rebindStore.emitError("hlfir-rewrite-pointer-assigns: after the conditional ``")
        << pointer << " => " << target << "``, ``" << pointer << "`` " << problem;
    signalPassFailure();
    return false;
  }

  /// What moving the accesses ``after`` ``rebind`` away from the pointer ``name`` would miss: the pointer itself passed
  /// on.  Empty when nothing.  Collects the stores of a null descriptor.
  std::string missedByMoving(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp rebind, llvm::StringRef name,
                             llvm::SmallVectorImpl<fir::StoreOp>& nullifies) {
    for (auto decl : decls)
      for (mlir::Value const result : decl->getResults())
        for (mlir::OpOperand& use : result.getUses()) {
          mlir::Operation* const user = use.getOwner();
          if (auto st = mlir::dyn_cast<fir::StoreOp>(user); st && use.getOperandNumber() == 1) {
            if (isNullifyStore(st)) nullifies.push_back(st);
            continue;
          }
          auto convert = mlir::dyn_cast<fir::ConvertOp>(user);
          if (mlir::isa<fir::LoadOp, hlfir::DeclareOp>(user) ||
              (convert && llvm::all_of(convert->getUsers(), llvm::IsaPred<hlfir::DeclareOp>)) ||
              !mayRunAfter(user, rebind))
            continue;
          return ("``" + name + "`` itself is passed on (HLFIR line " + llvm::Twine(sourceLine(user)) + ")").str();
        }
    return {};
  }

  /// ``y = p(1); p => a``: the earlier read keeps ``p``'s association, so the assignment and the accesses after it move
  /// to a local pointer of their own.  ``decls`` is ``p`` followed by the inlined callees' dummies declared on it.
  void splitAtAssignment(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp rebind,
                         llvm::ArrayRef<fir::StoreOp> rebinds, llvm::ArrayRef<fir::LoadOp> after,
                         llvm::StringRef target) {
    hlfir::DeclareOp pointer = decls.front();
    llvm::StringRef const name = variableName(pointer);
    llvm::SmallVector<fir::StoreOp, 4> nullifies;
    std::string missed = missedByMoving(decls, rebind, name, nullifies);
    if (missed.empty() && llvm::any_of(after, isStatusQuery))
      missed = ("``" + name + "`` is read before the assignment and asked for its association status after it").str();
    if (!missed.empty()) {
      rebind.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " + target +
                       "`` (HLFIR line " + llvm::Twine(sourceLine(rebind)) + "), " + missed + ", which is unsupported");
      signalPassFailure();
      return;
    }
    if (callerSeesAssociation(pointer))
      refuseBinding(pointer->getParentOfType<mlir::ModuleOp>(),
                    ("the pointer '" + name +
                     "' is associated with another target in the kernel, and the new association is not handed back to "
                     "the caller, which is unsupported. Call the SDFG directly, or associate it outside the kernel")
                        .str());
    if (after.empty()) {
      for (fir::StoreOp st : rebinds) eraseWithDeadValues(st);
      return;
    }
    mlir::MLIRContext* const ctx = &getContext();
    auto local = localVariable(pointer->getParentOfType<mlir::func::FuncOp>(),
                               (pointer.getUniqName().getValue() + "_assoc").str(), rebind.getLoc(),
                               fir::unwrapRefType(pointer.getResult(0).getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    local->setAttr(kSourceNameAttr, mlir::StringAttr::get(ctx, name));
    for (fir::StoreOp st : rebinds) redirect(st->getOpOperand(1), local.getResult(0));
    for (fir::LoadOp ld : after) redirect(ld->getOpOperand(0), local.getResult(0));
    rewrite(local);
  }

  /// ``p => q`` and ``p => s%w`` with a pointer on the right: the reads of ``p`` take the right-hand descriptor.
  /// ``decls`` is ``p`` followed by the inlined callees' dummies declared on it.
  void redirectCopy(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp copy, mlir::Value slot,
                    llvm::ArrayRef<fir::StoreOp> rebinds, llvm::ArrayRef<fir::LoadOp> loads, const RebindChain& chain) {
    std::string const name = variableName(decls.front()).str();
    std::string target = variableName(chain.parent).str();
    for (auto step : llvm::reverse(chain.chain))
      if (auto component = step.dg.getComponent()) target += "%" + component->str();
    hlfir::DeclareOp pointer = decls.front();
    auto const refuse = [&](const llvm::Twine& problem) {
      refused.insert(pointer.getOperation());
      copy.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " + target +
                     "`` (HLFIR line " + llvm::Twine(sourceLine(copy)) + "), " + problem + ", which is unsupported");
      signalPassFailure();
    };

    llvm::SmallVector<fir::LoadOp, 8> after;
    llvm::copy_if(loads, std::back_inserter(after), [&](fir::LoadOp ld) { return mayRunAfter(ld, copy); });

    llvm::SmallVector<fir::StoreOp, 4> nullifies;
    if (std::string const missed = missedByMoving(decls, copy, name, nullifies); !missed.empty()) {
      refuse(missed);
      return;
    }
    if (!redirectToSlot(copy, slot, after)) {
      refuse("``" + target + "`` is assigned again, passed on or out of reach before a later read of ``" + name + "``");
      return;
    }
    if (callerSeesAssociation(pointer))
      refuseBinding(pointer->getParentOfType<mlir::ModuleOp>(),
                    "the pointer '" + name +
                        "' takes another pointer's target, and the new association is not handed back to the caller, "
                        "which is unsupported. Call the SDFG directly, or associate it outside the kernel");
    for (fir::StoreOp st : rebinds) eraseWithDeadValues(st);
    // A local pointer that nothing reads any more needs no initial ``nullify`` either.
    auto const unread = [](hlfir::DeclareOp decl) {
      return llvm::none_of(decl.getResult(0).getUsers(), llvm::IsaPred<fir::LoadOp>);
    };
    hlfir::DeclareOp base = decls.front();
    if (auto storage = base.getMemref().getDefiningOp<fir::AllocaOp>(); storage && llvm::all_of(decls, unread)) {
      // Flang nullifies a local pointer through its storage, ahead of the declare.
      for (mlir::Operation* const user : llvm::make_early_inc_range(storage->getUsers()))
        if (auto st = mlir::dyn_cast<fir::StoreOp>(user)) eraseWithDeadValues(st);
      for (fir::StoreOp st : nullifies) eraseWithDeadValues(st);
    }
    for (auto alias : decls.drop_front())
      if (alias->use_empty()) {
        erasedDecls.insert(alias.getOperation());
        alias->erase();
      }
  }

  void rewrite(hlfir::DeclareOp ptrDecl) {
    // Skip pointers that ``hlfir-mark-bounds-remap-views`` already
    // identified as Fortran 2003 bounds-remapping views
    // (``ptr(1:N*K) => target(:, slice)``).  Those are handled at
    // SDFG construction by emitting a DaCe ``View`` node aliasing
    // the parent array; the index-rewriting model below cannot
    // express a rank reshape and would either fail (rank-mismatch
    // in ``mergeIndices``) or, worse, silently produce wrong
    // accesses.  Leaving the rebind IR intact lets the bridge's
    // descriptors.py path consume it directly.
    if (ptrDecl->hasAttr("hlfir_bridge.bounds_remap_view")) return;

    // Find the rebind store(s): ``fir.store %targetBox to
    // %ptrDecl#0``.  Three forms:
    //   * Initial nullify (``embox(zero_bits)``): skipped.
    //   * Plain target  (``embox(declare)``):           collapse.
    //   * Slice target  (``rebox(designate(declare))``): forward.
    //
    // Loud-failure cases (we abort the pass with an emitError so
    // the bridge surfaces a clean unsupported message rather
    // than silently producing wrong code):
    //
    //   * Multiple non-nullify rebinds in scope (``ptr => A; ...;
    //     ptr => B``)  --  would silently bind every read to the
    //     FIRST rebind's target.  Same for conditional rebinds
    //     across branches.
    //   * Element-form designate target (``ptr => arr(i)``,
    //     scalar pointer rebound to one element)  --  different IR
    //     shape than the supported slice rebind.
    //   * Bounds remap (``ptr(0:n-1) => src(1:n)``)  --  flang adds
    //     a ``fir.shift`` operand on the rebox to record the
    //     remapped lower bound.  Forwarding the rebind value
    //     as-is would silently produce off-by-(remap_lo-1)
    //     indices on every read.
    // Inlined callee dummies declared on this pointer are the same storage.  Left alone they would surface as
    // independent arrays with their own ``<alias>_d0`` symbols.
    llvm::SmallVector<hlfir::DeclareOp, 4> aliasDecls;
    if (auto func = ptrDecl->getParentOfType<mlir::func::FuncOp>()) {
      func.walk([&](hlfir::DeclareOp other) {
        if (other == ptrDecl || !isPointerDecl(other)) return;
        mlir::Value mr = other.getMemref();
        for (int i = 0; i < 128 && mr; ++i) {
          if (mr == ptrDecl.getResult(0) || mr == ptrDecl.getResult(1)) {
            aliasDecls.push_back(other);
            return;
          }
          auto* d = mr.getDefiningOp();
          if (!d) return;
          if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
            mr = cv.getValue();
            continue;
          }
          if (auto inner = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
            mr = inner.getMemref();
            continue;
          }
          return;
        }
      });
    }

    // A callee reads and rebinds the pointer through its alias, so both count here.
    llvm::SmallVector<fir::StoreOp, 4> nonNullifyStores;
    llvm::SmallVector<fir::LoadOp, 4> loads;
    llvm::SmallVector<hlfir::DeclareOp, 4> decls{ptrDecl};
    decls.append(aliasDecls);
    for (auto decl : decls)
      for (auto* u : decl.getResult(0).getUsers()) {
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) loads.push_back(ld);
        if (auto st = mlir::dyn_cast<fir::StoreOp>(u))
          if (!isNullifyStore(st)) nonNullifyStores.push_back(st);
      }
    if (nonNullifyStores.empty()) return;

    // The effective rebind is the one every other rebind runs before.  Earlier ones are dead stores.
    mlir::DominanceInfo const dom;
    auto const* const last = llvm::find_if(nonNullifyStores, [&](fir::StoreOp s) {
      return llvm::all_of(nonNullifyStores, [&](fir::StoreOp other) { return precedes(dom, other, s); });
    });

    // A read between two rebinds observes the earlier target, which one View / collapse cannot express.  Checked by
    // dominance: a read inside a nested ``scf`` region has no IR order against the stores.
    if (nonNullifyStores.size() > 1) {
      // Rebinds on exclusive paths have no last one.
      auto undominated = last == nonNullifyStores.end() ? (loads.empty() ? fir::LoadOp{} : loads.front())
                                                        : firstUndominatedLoad(dom, *last, loads);
      if (undominated) {
        undominated.emitError("hlfir-rewrite-pointer-assigns: pointer ``" + messageName(ptrDecl) +
                              "`` is read between two rebind sites (interleaved "
                              "rebind)  --  the bridge lowers a rebind as a View of "
                              "a single source, so a read that may observe an "
                              "earlier target cannot be lowered.  Refactor to use "
                              "distinct pointer variables, or guard the single "
                              "rebind site behind a runtime selection.");
        signalPassFailure();
        return;
      }
    }
    if (last == nonNullifyStores.end()) return;
    fir::StoreOp rebindStore = *last;

    // Preflight bail-loud guards on the rebind value's chain.
    // Each guard is independent of the chain trace below so
    // unsupported shapes surface a clean error rather than a
    // miscompile.
    //   * BOUNDS REMAP  --  ``fir.rebox`` with ``fir.shift`` /
    //     ``fir.shape_shift`` operand encodes a remapped lower
    //     bound (``ptr(0:..) => src``).  Forwarding silently
    //     shifts every access by ``remap_lo - 1``.
    //   * REBOX SLICE OPERAND  --  defensive; flang doesn't emit
    //     this for pointer rebinds today, but it would mean an
    //     extra stride/section overlay we don't model.
    // Identity check for ``fir.shift`` / ``fir.shape_shift`` operands.
    // flang attaches a default ``fir.shift`` to every rebox even when the
    // user did NOT write a bounds remap (a plain ``ptr => src(..)`` with
    // no ``ptr(<lo>:..) =>`` reshape).  The bounds-remap guard below
    // must NOT fire for those: the shift carries every lower-bound as
    // either (a) the literal ``1`` (Fortran's default lb) or (b) the
    // same source box's own ``fir.box_dims %src, %i -> #0``  --  flang
    // emits the latter to re-assert the source's runtime lower bounds.
    // Both shapes are observationally identical to an unshifted rebind,
    // so the guard arms only when an lb operand is neither of those.
    // ``shiftIsIdentity`` / ``shiftOriginIsOne`` / ``shiftOriginIsBoxDimsOf``
    // are file-scope (shared with the array member-slot path).

    // Extract every lower-bound operand of a ``fir.shift`` /
    // ``fir.shape_shift`` as a compile-time constant.  Returns false (leaving
    // ``out`` cleared) if any lb is non-constant -- a non-default lb we cannot
    // model as a View's access offset, so the rebind stays unsupported.
    auto constLbValue = [](mlir::Value lb) -> std::optional<int64_t> {
      if (!lb) return std::nullopt;
      auto* def = lb.getDefiningOp();
      // Newer flang materialises the lb as ``fir.convert(arith.constant : i64) -> index``.
      while (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(def)) def = cv.getValue().getDefiningOp();
      if (!def) return std::nullopt;
      if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
        if (auto a = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return a.getInt();
      return std::nullopt;
    };
    auto tryExtractConstLbs = [&](mlir::Operation* shapeDef, llvm::SmallVectorImpl<int64_t>& out) -> bool {
      out.clear();
      if (auto s = mlir::dyn_cast_or_null<fir::ShiftOp>(shapeDef)) {
        for (mlir::Value const lb : s.getOrigins()) {
          auto cv = constLbValue(lb);
          if (!cv) return false;
          out.push_back(*cv);
        }
        return true;
      }
      if (auto s = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
        auto pairs = s.getPairs();
        for (size_t i = 0; i < pairs.size(); i += 2) {
          auto cv = constLbValue(pairs[i]);
          if (!cv) return false;
          out.push_back(*cv);
        }
        return true;
      }
      return false;
    };

    // Non-default constant lower bounds from a bounds-remap rebind
    // (``w(0:n-1) => src(1:n)``).  Captured during the value-chain walk
    // below; stamped as ``hlfir_bridge.pointer_view_lb`` when the rebind is
    // tagged as a View, or used to reject loudly if it falls to the rewrite.
    llvm::SmallVector<int64_t, 4> remapLbs;

    for (mlir::Value v = rebindStore.getValue(); v;) {
      auto* def = v.getDefiningOp();
      if (!def) break;
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
        if (mlir::Value const shape = rb.getShape()) {
          auto* shapeDef = shape.getDefiningOp();
          bool const isShift =
              mlir::isa_and_nonnull<fir::ShiftOp>(shapeDef) || mlir::isa_and_nonnull<fir::ShapeShiftOp>(shapeDef);
          if (isShift && !shiftIsIdentity(shapeDef, rb.getBox())) {
            // Bounds remap (``w(0:n-1) => src(1:n)``): the rebox shift
            // rebases the pointer's lower bound.  If every lb is a
            // compile-time constant we model it as a View whose access
            // offset is that lb -- capture the constants here; the tag
            // block stamps them on ``pointer_view_lb`` and descriptors.py
            // turns them into ``offset_<w>_d<d>``.  A non-constant /
            // box-derived shift can't be modelled this way -> reject.
            if (!tryExtractConstLbs(shapeDef, remapLbs)) {
              rebindStore.emitError(
                  "hlfir-rewrite-pointer-assigns: pointer "
                  "rebind with non-constant bounds remap "
                  "(``ptr(<lo>:..) => src(..)``) not supported  --  "
                  "flang encodes the remapped lower bound on the "
                  "rebox's shift operand and forwarding the rebound "
                  "box would silently shift every read by "
                  "``remap_lo - 1``.");
              signalPassFailure();
              return;
            }
          }
        }
        if (rb.getSlice()) {
          rebindStore.emitError(
              "hlfir-rewrite-pointer-assigns: pointer "
              "rebind with rebox slice operand not "
              "supported.");
          signalPassFailure();
          return;
        }
        v = rb.getBox();
        continue;
      }
      // Literal-extent section rebind (``w(0:9) => src(1:10)`` with a
      // compile-time ``src(10)``) lowers via ``fir.embox`` carrying a
      // ``fir.shape_shift`` rather than a ``fir.rebox``.  Same bounds-remap
      // capture as the rebox arm: a non-identity shift's constant lb(s)
      // become the view's access offset.  Embox is the leaf of the rebind
      // value, so stop after inspecting it.
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
        if (mlir::Value const shape = eb.getShape()) {
          auto* shapeDef = shape.getDefiningOp();
          bool const isShift =
              mlir::isa_and_nonnull<fir::ShiftOp>(shapeDef) || mlir::isa_and_nonnull<fir::ShapeShiftOp>(shapeDef);
          // A plain whole-array rebind onto an allocatable/pointer member
          // (``my_arr2 => my_arr%w``) is NOT a bounds remap: flang emboxes
          // ``fir.box_addr %srcBox`` and re-asserts the source's OWN runtime
          // lower bounds via ``fir.box_dims %srcBox`` on the shape_shift.
          // That shift is an IDENTITY (lb = source's lb), so recover the
          // source box behind the embox'd address and hand it to
          // shiftIsIdentity -- mirroring the rebox arm's ``rb.getBox()`` --
          // otherwise the box_dims-of-source lbs read as a non-constant
          // remap and the rebind is wrongly rejected.
          mlir::Value const srcBox = boxBehindEmboxedAddress(eb);
          if (isShift && !shiftIsIdentity(shapeDef, srcBox)) {
            if (!tryExtractConstLbs(shapeDef, remapLbs)) {
              rebindStore.emitError(
                  "hlfir-rewrite-pointer-assigns: pointer "
                  "rebind with non-constant bounds remap "
                  "(``ptr(<lo>:..) => src(..)``) not supported.");
              signalPassFailure();
              return;
            }
          }
        }
        break;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        v = cv.getValue();
        continue;
      }
      break;
    }

    // Trace the rebind value to (parent, chain).  Bail out if the
    // chain doesn't terminate at an ``hlfir.declare``  --  leave the
    // pointer declare alive; downstream extract_vars treats it as
    // a scalar passthrough.
    RebindChain chain = traceRebindChain(rebindStore.getValue());
    if (!chain.parent) return;
    if (runsOnSomePathsOnly(rebindStore) && callerSeesAssociation(ptrDecl))
      refuseBinding(ptrDecl->getParentOfType<mlir::ModuleOp>(),
                    ("the pointer '" + variableName(ptrDecl) +
                     "' is associated under a condition, and the new association is not handed back to the caller, "
                     "which is unsupported. Call the SDFG directly, or associate it outside the kernel")
                        .str());
    bool const proved = ptrDecl->hasAttr(kSourceNameAttr);
    // The accesses the assignment can reach, and whether it has certainly run at each: straight-line code after it, or
    // the condition it is under.  ``associated`` counts only where the assignment dominates it.
    llvm::SmallVector<fir::LoadOp, 4> after(loads);
    llvm::erase_if(after, [&](fir::LoadOp ld) { return !mayRunAfter(ld, rebindStore); });
    // A copy is lowered by moving the reads after it, which leaves the earlier ones alone anyway.
    bool const copies = copiedSlot(rebindStore) != mlir::Value{};
    bool const split = after.size() != loads.size();
    // A pointer with no other target has nothing for an earlier access to mean: those keep the handling below.
    bool const certain =
        proved || ((!split || copies || hasOtherTarget(ptrDecl)) && llvm::all_of(after, [&](fir::LoadOp ld) {
                     return dom.dominates(rebindStore.getOperation(), ld.getOperation()) ||
                            (!isStatusQuery(ld) && runsBefore(dom, rebindStore, ld));
                   }));
    if (!proved && !copies && certain && split) {
      splitAtAssignment(decls, rebindStore, nonNullifyStores, after, variableName(chain.parent));
      return;
    }
    // ``IF (c) p => a`` with an access that can run without the rebind.
    if (!certain && aliasDecls.empty() &&
        firstUndominatedLoad(dom, rebindStore.getOperation(), copies ? after : loads)) {
      if (hasOtherTarget(ptrDecl)) {
        selectByFlag(ptrDecl, rebindStore, loads, variableName(chain.parent));
        return;
      }
      if (!viewCoversLocal(ptrDecl, rebindStore, loads, chain)) return;
    }
    keepSubscripts(chain, loads);

    // An inlined POINTER dummy has its own declare, which the handling above does not cover: the rewrite would apply
    // the rebind unconditionally.
    if (!certain && !aliasDecls.empty())
      for (auto ld : loads)
        if (!dom.dominates(rebindStore.getOperation(), ld.getOperation()) &&
            !precedes(dom, ld.getOperation(), rebindStore.getOperation())) {
          ld.emitError("hlfir-rewrite-pointer-assigns: pointer ``" + messageName(ptrDecl) +
                       "`` is rebound under a condition and passed to a procedure with a POINTER dummy, which is not "
                       "supported");
          signalPassFailure();
          return;
        }

    if (mlir::Value const slot = copiedSlot(rebindStore)) {
      redirectCopy(decls, rebindStore, slot, nonNullifyStores, loads, chain);
      return;
    }

    // ----- P3: lower a plain SECTION rebind as a DaCe View -----
    // A same-rank section rebind (``p => a(:, j)`` / ``p => store(2:5)``
    // / ``p => a(:,:,k)``) aliases a slab of the parent.  Rather than the
    // index-rewrite below, TAG the pointer declare so ``extract_vars``
    // emits a ``view_alias`` (reusing the bounds-remap-view trace + the
    // view_alias stride path, which gets NON-packed strides right).
    // Scoped to the single-designate, has-a-triplet, no-inlined-alias
    // shape; the other shapes (whole-array, scalar element, struct
    // member, inlined alias) still rewrite below and migrate next.
    if (aliasDecls.empty()) {
      bool tagAsView = false;
      bool tagScalarView = false;
      if (chain.chain.size() == 1) {
        // Section rebind (``p => a(:, j)``): a single designate with at
        // least one triplet dim.
        for (bool const t : chain.chain[0].triplets)
          if (t) {
            tagAsView = true;
            break;
          }
      } else if (chain.chain.empty()) {
        // Whole-array rebind (``p => a`` / ``p => s%w``): no designate,
        // the view spans the entire parent.  Only for an ARRAY pointer --
        // a scalar pointer (``tmp => x`` / ``tmp => arr(i)``) is a
        // separate not-yet-migrated shape and still rewrites below.
        mlir::Type t = ptrDecl.getResult(0).getType();
        for (int i = 0; i < 6; ++i) {
          if (auto r = mlir::dyn_cast<fir::ReferenceType>(t)) {
            t = r.getEleTy();
            continue;
          }
          if (auto box = mlir::dyn_cast<fir::BoxType>(t)) {
            t = box.getEleTy();
            continue;
          }
          if (auto p = mlir::dyn_cast<fir::PointerType>(t)) {
            t = p.getElementType();
            continue;
          }
          if (auto h = mlir::dyn_cast<fir::HeapType>(t)) {
            t = h.getElementType();
            continue;
          }
          break;
        }
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
          if (seq.getDimension() > 0) tagAsView = true;
        } else if (!mlir::isa<fir::RecordType>(t)) {
          // Scalar pointer rebind (``tmp => x``, ``x`` a scalar TARGET):
          // the pointer peeled to a non-array element type.  Lower as a
          // length-1-array View of the target -- extract_vars emits ``tmp``
          // as a length-1 ``view_alias`` and re-classifies the target as a
          // length-1 Array (a View cannot alias a const Scalar source).
          tagScalarView = true;
        }
        // A whole-RECORD pointer rebind (``params_oce => v_params``) is neither
        // an array View nor a scalar View -- its reads/writes are ``p % member``
        // component selects.  Leave it UNTAGGED so the rewrite path's
        // ``recordTarget`` re-roots each ``p % m`` onto the target record
        // (the empty-chain case handled alongside ``p => x % a % member``).
      }
      // Both View paths ``return`` below, so they never reach the store cleanup
      // at the end of this function -- drop the DEAD-STORE rebinds here.
      // ``extract_vars`` mints the view from the LAST store; a surviving earlier
      // store lowers as a real assignment INTO that view, giving the View access
      // node two in-edges, which DaCe rejects as an ambiguous view.  Interleaved
      // reads were already rejected above, so every non-last store is dead.
      if (tagAsView || tagScalarView) {
        for (fir::StoreOp dead : nonNullifyStores) {
          if (dead == rebindStore) continue;
          auto* valDef = dead.getValue().getDefiningOp();
          dead.erase();
          if (valDef && valDef->use_empty()) valDef->erase();
        }
      }
      if (tagAsView) {
        ptrDecl->setAttr("hlfir_bridge.pointer_view", mlir::UnitAttr::get(&getContext()));
        // Bounds-remap lower bound(s) captured during the value-chain
        // walk (``w(0:n-1) => src(1:n)``): forward them to extract_vars,
        // which surfaces them as the view's ``lower_bounds`` so
        // descriptors.py stamps ``offset_<w>_d<d> = lb``.  Absent for a
        // default-lb section rebind (identity shift -> remapLbs empty).
        if (!remapLbs.empty())
          ptrDecl->setAttr("hlfir_bridge.pointer_view_lb", mlir::DenseI64ArrayAttr::get(&getContext(), remapLbs));
        return;
      }
      if (tagScalarView) {
        ptrDecl->setAttr("hlfir_bridge.pointer_view_scalar", mlir::UnitAttr::get(&getContext()));
        return;
      }
    }

    // A non-default lower-bound rebind we captured but could NOT tag as a
    // View (scalar pointer, inlined-alias, or other not-yet-migrated shape)
    // cannot be index-rewritten without silently shifting every read by
    // ``lb - 1`` -- preserve the loud-failure contract.
    if (!remapLbs.empty()) {
      rebindStore.emitError(
          "hlfir-rewrite-pointer-assigns: pointer rebind with bounds "
          "remap (``ptr(<lo>:..) => src(..)``) not supported for this "
          "rebind shape (only array section / whole-array rebinds lower "
          "as Views).");
      signalPassFailure();
      return;
    }

    if (chain.chain.size() == 1 && !loads.empty() &&
        isElementOfUnsplitRecordArray(chain.chain.front().dg, chain.parent)) {
      rebindStore.emitError("hlfir-rewrite-pointer-assigns: ``" + variableName(ptrDecl) + " => " +
                            variableName(chain.parent) +
                            "(...)`` points to an element of an array of records that is a "
                            "dummy argument and none of whose members is named directly, which is unsupported: use the "
                            "element itself in place of the pointer");
      signalPassFailure();
      return;
    }

    ptrDecl.emitWarning() << "hlfir-rewrite-pointer-assigns: collapsing pointer "
                          << "rebind ``" << messageName(ptrDecl) << " => " << chain.parent.getUniqName().str()
                          << "(...chain...)`` under the strict-no-aliasing "
                          << "assumption.  Every access through the pointer is "
                          << "rewritten to a direct designate of the parent's "
                          << "storage; if your program relies on alias semantics "
                          << "this rewrite is unsafe.";

    // Unified rewrite: for every ``fir.load %ptrDecl#0`` (and
    // every load through an aliased pointer declare  --  the
    // inlined-callee shape), walk its users and rewrite each:
    //
    //   * ``hlfir.designate %loaded (access_indices)``
    //     -> ``hlfir.designate %parent (mergeIndices(chain,
    //                                               access_indices))``
    //   * ``fir.box_addr %loaded``
    //     -> ``%parent.getResult(0)`` if chain is empty (whole
    //                                rebind), else a direct
    //                                designate over parent
    //                                using the chain's indices
    //                                with no access-index
    //                                contribution (element
    //                                rebind / scalar view).
    //                                Any type mismatch with
    //                                the box_addr's result
    //                                is bridged with a
    //                                ``fir.convert``.
    //
    // SSA dominance: load sites use the loaded box AFTER the
    // store, so substituting the store's input value is
    // dominance-correct for any load that comes after the
    // store.  Loads BEFORE the rebind would be reads of an
    // unbound pointer  --  undefined behaviour we don't model.
    llvm::SmallVector<mlir::Operation*, 8> deadReaders;

    // Helper closure: rewrites all users of one load.
    auto rewriteLoadUsers = [&](fir::LoadOp ld) {
      // Skip loads that happen BEFORE the rebind in the same
      // block (reads of an unbound pointer).  Loads in nested
      // blocks (typical: inside a do_loop body) report as
      // "different blocks"  --  treat them as "after" since they
      // can only execute after the enclosing block reaches
      // the loop.
      if (ld->getBlock() == rebindStore->getBlock() && ld->isBeforeInBlock(rebindStore)) return;
      // When the pointer aliases a whole DERIVED-TYPE member
      // (``p => x%a%in_domain``), the rebind target is a record ref, not an
      // array, and its reads are component selects (``p%c``) that can't
      // compose through ``mergeIndices`` (which collapses array sections to a
      // flat index list and would drop the component).  Capture the target
      // ref directly: the outermost chain designate's result is the
      // already-computed ``x%a%in_domain``, which dominates every read after
      // the rebind store and survives cleanup (``deadReaders`` is
      // use_empty-swept and we add a live user below).  Reads then re-root on
      // this target instead of on the parent's index storage.
      mlir::Value recordTarget;
      mlir::OpBuilder atLoad(ld);
      if (!chain.chain.empty() && recordRefOf(chain.chain.front().dg.getResult().getType()))
        recordTarget = reaching(atLoad, chain.chain.front().dg.getResult());
      // Whole-RECORD pointer rebind (``params_oce => v_params``, empty chain):
      // the target IS the parent declare (a module global / dummy record), and
      // ``p % member`` reads/writes re-root onto it -- the member spelling then
      // matches the marshalled ``v_params % member`` used directly elsewhere.
      else if (chain.chain.empty() && chain.parent && recordRefOf(ptrDecl.getResult(0).getType()))
        recordTarget = chain.parent.getResult(0);
      // A pointer rebound to an ARRAY member reached through a
      // MULTI-designate struct-member chain (``p => patch_3d %
      // p_patch_1d(1) % dolic_c`` whole, or ``... % zdistance(:, :, blk)``
      // section).  ``mergeIndices`` + ``chain.parent`` can't handle these:
      // the parent is the ROOT struct, not an indexable array, so a flat
      // ``designate %patch_3d (...)`` is invalid.  Re-root reads on the
      // MEMBER instead -- the exact spelling the struct flatten + marshal
      // path already lowers for a direct ``s % m(...)`` access elsewhere in
      // the kernel -- so the pointer collapses with no leftover transient.
      // Two shapes, keyed on the outermost (section) designate:
      //   * whole member (no triplet): its result is the member's box SLOT
      //     (``!fir.ref<!fir.box<...>>``), identical in type to the pointer's
      //     own slot -- redirect the pointer LOAD to it; element designates
      //     downstream read the member box unchanged.
      //   * section (>=1 triplet): its MEMREF is the addressed member box;
      //     compose ONLY that section's indices with the access indices
      //     (the fixed ``blk`` / ``jc`` selectors ride along) so each read
      //     ``p(i, j)`` becomes a single ``designate(member, i, j, blk)``.
      // ``recordRefOf`` (whole-RECORD member) is taken above; only ARRAY
      // members reach here.  A plain single-designate section / whole-array
      // rebind is already a P3 View (tagged + returned before the rewrite),
      // so only STRUCT-MEMBER designate chains (``p => s % m`` /
      // ``p => s % m(:,:,blk)``, any depth incl. a lone member designate)
      // reach here and need re-rooting.
      mlir::Value sectionMemberBox;  // section arm: loaded member box (s % m)
      mlir::Value wholeMemberSlot;   // whole  arm: member box slot (ref<box>)
      if (!recordTarget && !chain.chain.empty()) {
        ChainStep& front = chain.chain.front();
        bool frontHasTriplet = false;
        for (bool const t : front.triplets)
          if (t) {
            frontHasTriplet = true;
            break;
          }
        if (frontHasTriplet) {
          sectionMemberBox = reaching(atLoad, front.dg.getMemref());
        } else if (auto ref = mlir::dyn_cast<fir::ReferenceType>(front.dg.getResult().getType())) {
          // Whole-member: the component designate yields the member's box
          // SLOT (``!fir.ref<!fir.box<...>>``).  Accept any box element
          // class (``ptr`` vs ``heap`` may differ from the pointer's own
          // ``ptr`` slot) -- the reads re-root on a fresh load of it below.
          // Restricted to an ARRAY member (the leak class); a scalar-member
          // pointer keeps its own (scalar-view / element-rebind) path.
          if (auto box = mlir::dyn_cast<fir::BaseBoxType>(ref.getEleTy())) {
            mlir::Type inner = box.getEleTy();
            if (auto p = mlir::dyn_cast<fir::PointerType>(inner))
              inner = p.getElementType();
            else if (auto h = mlir::dyn_cast<fir::HeapType>(inner))
              inner = h.getElementType();
            if (mlir::isa<fir::SequenceType>(inner)) wholeMemberSlot = reaching(atLoad, front.dg.getResult());
          }
        }
      }
      auto retagTo = [](mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, mlir::Type want) -> mlir::Value {
        if (v.getType() == want) return v;
        return b.create<fir::ConvertOp>(loc, want, v).getResult();
      };

      // Whole-member rebind: load the member's box ONCE, right before this
      // pointer load (the member-slot designate at the rebind dominates it),
      // so every element designate below re-roots on the member box.  A fresh
      // load (not an operand redirect) so a ``heap`` member box binds cleanly
      // to a ``ptr`` pointer read -- the redirect would leave the load's
      // result typed for the wrong box class.
      mlir::Value wholeMemberBox;
      if (wholeMemberSlot) {
        mlir::OpBuilder b(ld);
        wholeMemberBox = b.create<fir::LoadOp>(ld.getLoc(), wholeMemberSlot).getResult();
      }

      // Snapshot users  --  we rewrite in place and the user
      // list mutates as we go.
      llvm::SmallVector<mlir::Operation*, 4> userOps;
      for (auto* uu : ld.getResult().getUsers()) userOps.push_back(uu);
      for (auto* uu : userOps) {
        if (auto userDg = mlir::dyn_cast<hlfir::DesignateOp>(uu)) {
          mlir::OpBuilder b(userDg);
          auto loc = userDg.getLoc();
          // Record-member target: never run the index-merge path (it drops
          // the component and emits an invalid designate).  Re-root the
          // designate on the target ref directly -- but only when the user's
          // memref type matches the target exactly, so the clone verifies
          // (the common record read goes load -> box_addr -> designate, where
          // the component designate is a user of box_addr, handled below; a
          // direct designate on the loaded box is left alone rather than
          // risk a mistyped op).
          if (recordTarget) {
            if (userDg.getMemref().getType() == recordTarget.getType()) {
              auto* cloned = b.clone(*userDg.getOperation());
              cloned->setOperand(0, recordTarget);
              userDg.getResult().replaceAllUsesWith(cloned->getResult(0));
              deadReaders.push_back(userDg);
            }
            continue;
          }
          // Whole-member target: re-root the read on the loaded member box
          // with the SAME indices -- ``p(i, j, k)`` becomes
          // ``designate(s % m, i, j, k)``.  No index composition (a whole
          // rebind preserves rank and bounds).
          if (wholeMemberBox) {
            auto wDg = b.create<hlfir::DesignateOp>(loc,
                                                    /*result_type=*/userDg.getResult().getType(),
                                                    /*memref=*/wholeMemberBox,
                                                    /*indices=*/userDg.getIndices());
            userDg.getResult().replaceAllUsesWith(wDg.getResult());
            deadReaders.push_back(userDg);
            continue;
          }
          // Array-section member target: compose ONLY the outermost section
          // with the access indices and re-root on the member box, so
          // ``p(i, j)`` becomes ``designate(s % m, i, j, blk)`` -- a single
          // designate on the already-flattenable member.
          if (sectionMemberBox) {
            RebindChain sectionOnly;
            sectionOnly.chain.push_back(chain.chain.front());
            llvm::SmallVector<mlir::Value, 6> secMerged;
            if (!mergeIndices(sectionOnly, userDg.getIndices(), b, loc, secMerged)) continue;
            auto secDg = b.create<hlfir::DesignateOp>(loc,
                                                      /*result_type=*/userDg.getResult().getType(),
                                                      /*memref=*/sectionMemberBox,
                                                      /*indices=*/mlir::ValueRange{secMerged});
            userDg.getResult().replaceAllUsesWith(secDg.getResult());
            deadReaders.push_back(userDg);
            continue;
          }
          llvm::SmallVector<mlir::Value, 6> merged;
          if (!mergeIndices(chain, userDg.getIndices(), b, loc, merged))
            continue;  // leave userDg alive; bail-loud
                       // path or downstream surfaces
                       // the unsupported shape
          auto newDg = b.create<hlfir::DesignateOp>(loc,
                                                    /*result_type=*/userDg.getResult().getType(),
                                                    /*memref=*/chain.parent.getResult(0),
                                                    /*indices=*/mlir::ValueRange{merged});
          userDg.getResult().replaceAllUsesWith(newDg.getResult());
          deadReaders.push_back(userDg);
          continue;
        }
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(uu)) {
          // A section-member target composes indices per element designate;
          // a whole-array ``box_addr`` of it has no single flat rewrite, so
          // leave it (the surviving pointer keeps the read resolvable).  The
          // ``chain.parent`` path below is invalid for a struct-member chain
          // (parent is the root struct), so it must not run here.
          if (sectionMemberBox) continue;
          mlir::OpBuilder b(ba);
          auto loc = ba.getLoc();
          mlir::Value replacement;
          // Whole-member target: ``box_addr`` of the member box gives the
          // member's raw data address directly.
          if (wholeMemberBox) {
            replacement =
                retagTo(b, loc, b.create<fir::BoxAddrOp>(loc, wholeMemberBox).getResult(), ba.getResult().getType());
            ba.getResult().replaceAllUsesWith(replacement);
            deadReaders.push_back(ba);
            continue;
          }
          // Record-member target: box_addr of the loaded descriptor yields
          // the member's raw address = the target ref (retagged to the
          // box_addr's result type).  Downstream component designates then
          // read ``target%c`` directly.
          if (recordTarget) {
            replacement = retagTo(b, loc, recordTarget, ba.getResult().getType());
            ba.getResult().replaceAllUsesWith(replacement);
            deadReaders.push_back(ba);
            continue;
          }
          if (chain.chain.empty()) {
            // Whole rebind  --  box_addr resolves directly
            // to the parent's ref.
            replacement = chain.parent.getResult(0);
          } else {
            // Chained rebind  --  build a designate over
            // the parent using the chain's own indices
            // with no access-index contribution.  This
            // is the element-rebind shape
            // (``ptr => arr(i)``) and the rare
            // scalar-view-of-section.
            llvm::SmallVector<mlir::Value, 6> merged;
            if (!mergeIndices(chain, /*access_indices=*/{}, b, loc, merged)) continue;
            // Result type follows the original box_addr's
            // result; designate yields a ref into the
            // parent's storage at the chain's position.
            replacement = b.create<hlfir::DesignateOp>(loc, ba.getResult().getType(), chain.parent.getResult(0),
                                                       mlir::ValueRange{merged})
                              .getResult();
          }
          if (replacement.getType() != ba.getResult().getType()) {
            replacement = b.create<fir::ConvertOp>(loc, ba.getResult().getType(), replacement);
          }
          ba.getResult().replaceAllUsesWith(replacement);
          deadReaders.push_back(ba);
          continue;
        }
        if (auto cin = mlir::dyn_cast<hlfir::CopyInOp>(uu)) {
          // A pointer rebound to a CONTIGUOUS whole target (empty chain)
          // passed to a contiguous-dummy callee (e.g. a ``bind(c)`` external)
          // is wrapped by Flang in ``copy_in`` / ``copy_out`` around a temp.
          // The copy is unnecessary here: fold each ``box_addr`` of the copied
          // box straight to the parent's ref and drop the ``copy_in`` /
          // ``copy_out`` pair, so the callee reads / writes the target in
          // place (the external then connects to the target array, not an
          // unnameable copy buffer).  A chained / sectioned rebind keeps its
          // copy  --  that may be a genuine non-contiguous materialisation.
          llvm::SmallVector<mlir::Operation*, 2> const boxUsers(cin.getResult(0).getUsers().begin(),
                                                                cin.getResult(0).getUsers().end());
          // Only fold when the rebind is a whole contiguous target AND every
          // use of the copied box is a box_addr (so eliding the copy is
          // complete -- a non-box_addr use would dangle once copy_in/out go).
          bool foldable = chain.chain.empty() && !boxUsers.empty();
          for (auto* cu : boxUsers)
            if (!mlir::isa<fir::BoxAddrOp>(cu)) {
              foldable = false;
              break;
            }
          if (foldable) {
            for (auto* cu : boxUsers) {
              auto ba = mlir::cast<fir::BoxAddrOp>(cu);
              mlir::OpBuilder b(ba);
              // box_addr wants the target's raw data address; the declare's
              // result #1 is that memref (result #0 may be a dynamic-extent
              // box, which does not fir.convert to a ref/ptr).
              mlir::Value replacement = chain.parent.getResult(1);
              if (replacement.getType() != ba.getResult().getType())
                replacement = b.create<fir::ConvertOp>(ba.getLoc(), ba.getResult().getType(), replacement);
              ba.getResult().replaceAllUsesWith(replacement);
              deadReaders.push_back(ba);
            }
            // Drop the matching copy_out (it consumes the copy_in flag).
            llvm::SmallVector<mlir::Operation*, 2> const flagUsers(cin.getResult(1).getUsers().begin(),
                                                                   cin.getResult(1).getUsers().end());
            for (auto* fu : flagUsers)
              if (mlir::isa<hlfir::CopyOutOp>(fu)) deadReaders.push_back(fu);
            deadReaders.push_back(cin);
          }
          continue;
        }
        // Other user shapes (rare)  --  leave alone.  The
        // surviving load + ptr declare keep them
        // resolvable downstream as a scalar passthrough.
      }
      // Always queue the load  --  use_empty is checked at
      // sweep time.  Without this, the load is checked here
      // while user ops still reference it and is never
      // pushed for erase, leaving the pointer declare with a
      // live user.
      deadReaders.push_back(ld);
    };

    // ``loads`` covers the aliased pointer declares too: each load returns the same box.
    for (auto ld : loads) rewriteLoadUsers(ld);

    // Erase user ops first (they hold the only uses on each
    // load), then the loads themselves, in iteration order.
    // ``op->use_empty()`` at the moment of erase decides whether
    // each is safe to drop.
    for (auto* op : deadReaders)
      if (op->use_empty()) op->erase();

    // Erase use-empty alias declares.
    for (auto alias : aliasDecls) {
      if (alias.getResult(0).use_empty() && alias.getResult(1).use_empty()) {
        erasedDecls.insert(alias.getOperation());
        alias.erase();
      }
    }

    // Erase the rebind store + the entire alloca/init chain feeding
    // ptrDecl.  The alloca's only remaining users at this point are
    // the ``hlfir.declare`` itself and the (now dead) initial
    // nullify chain.
    rebindStore.erase();

    mlir::Value const ptrAlloca = ptrDecl.getMemref();
    // Sweep dead init ops in reverse so each erase's only users are
    // already gone.  Pattern:
    //   %a = fir.alloca
    //   %z = fir.zero_bits
    //   %e = fir.embox %z
    //   fir.store %e to %a   -- initial nullify
    //   hlfir.declare %a
    llvm::SmallVector<mlir::Operation*, 4> deadInit;
    for (auto* u : ptrAlloca.getUsers()) {
      if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) deadInit.push_back(st);
    }
    for (auto* op : deadInit) op->erase();

    if (ptrDecl.getResult(0).use_empty() && ptrDecl.getResult(1).use_empty()) ptrDecl.erase();

    // Sweep the dangling embox + zero_bits + alloca if no users
    // remain.
    if (auto* def = ptrAlloca.getDefiningOp())
      if (def->use_empty()) def->erase();
  }

  /// ``comp%p => target`` for the component ``store`` assigns, see ``slotPath``.  With ``lift`` false only the
  /// assignments that nothing reads are dropped.  True when the IR changed.
  bool rewriteComponent(fir::StoreOp store, bool lift) {
    auto path = componentSlotPath(store.getMemref());
    if (!path) return false;
    auto func = store->getParentOfType<mlir::func::FuncOp>();
    StorageUses uses = storageUses(func, *path);
    // ``ALLOCATE`` stores a descriptor with no variable behind it: no pointer assignment to lower.
    if (llvm::none_of(uses.rebinds, [](fir::StoreOp st) { return traceRebindChain(st.getValue()).parent != nullptr; }))
      return false;
    auto const runsAfterARebind = [&](mlir::Operation* op) {
      return llvm::any_of(uses.rebinds, [&](fir::StoreOp st) { return mayRunAfter(op, st); });
    };

    // The variable the struct is declared as, for the message and the name of the local pointer.
    std::string uniq = path->global.str();
    if (path->root)
      for (mlir::Operation* const user : path->root.getUsers())
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(user)) uniq = decl.getUniqName().str();
    std::string name = llvm::StringRef(uniq).rsplit('E').second.str();
    for (auto const& step : path->steps)
      if (step != "*") {
        name += step;
        uniq += "_" + step.substr(1);
      }
    auto const refuse = [&](const llvm::Twine& problem) {
      auto const target = traceRebindChain(store.getValue()).parent;
      store.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " +
                      (target ? variableName(target) : "...") + "`` (HLFIR line " + llvm::Twine(sourceLine(store)) +
                      "), " + problem);
      signalPassFailure();
    };

    for (mlir::OpOperand* const use : uses.unseen) {
      mlir::Operation* const user = use->getOwner();
      auto kept = mlir::dyn_cast<fir::StoreOp>(user);
      // An address kept in a pointer that nothing loads is what a lowered pointer assignment leaves behind.
      bool const reached =
          kept ? llvm::any_of(kept.getMemref().getUsers(), llvm::IsaPred<fir::LoadOp>) : runsAfterARebind(user);
      if (!reached) continue;
      if (lift)
        refuse("the struct of the component pointer is used as a whole (HLFIR line " + llvm::Twine(sourceLine(user)) +
               ": a call, an assignment or a pointer to it), where the reads of ``" + name + "`` cannot be followed");
      return false;
    }

    llvm::SmallVector<fir::LoadOp, 8> after;
    llvm::copy_if(uses.reads, std::back_inserter(after), [&](fir::LoadOp ld) { return runsAfterARebind(ld); });
    if (after.empty()) {
      for (fir::StoreOp st : uses.rebinds) {
        erasedStores.insert(st.getOperation());
        eraseWithDeadValues(st);
      }
      return true;
    }
    if (!lift) return false;

    mlir::DominanceInfo const dom;
    auto const* const last = llvm::find_if(uses.rebinds, [&](fir::StoreOp s) {
      return llvm::all_of(uses.rebinds, [&](fir::StoreOp other) { return precedes(dom, other, s); });
    });
    auto const* const missed =
        llvm::find_if(after, [&](fir::LoadOp ld) { return last == uses.rebinds.end() || !runsBefore(dom, *last, ld); });
    if (missed != after.end()) {
      refuse("``" + name + "`` is read (HLFIR line " + llvm::Twine(sourceLine(*missed)) +
             ") where no one assignment is certain to have run last (a condition, a loop or several assignments), " +
             "which is unsupported: assign it once on every path to the read");
      return false;
    }

    // ``comp%p => q`` with ``q`` a pointer: the reads take ``q``'s own descriptor.
    if (mlir::Value const slot = copiedSlot(*last)) {
      if (!redirectToSlot(*last, slot, after)) {
        refuse("``" + name +
               "`` takes the association of a pointer that is assigned again, passed on or out of reach before a "
               "later read, which is unsupported: assign the target itself");
        return false;
      }
      for (fir::StoreOp st : uses.rebinds) {
        erasedStores.insert(st.getOperation());
        eraseWithDeadValues(st);
      }
      return true;
    }

    mlir::MLIRContext* const ctx = &getContext();
    // Not ``<struct>_<component>``, which the bridge gives the component itself.
    auto local = localVariable(func, uniq + "_assoc", store.getLoc(), fir::unwrapRefType(store.getMemref().getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    local->setAttr(kSourceNameAttr, mlir::StringAttr::get(ctx, name));
    for (fir::StoreOp st : uses.rebinds) redirect(st->getOpOperand(1), local.getResult(0));
    for (fir::LoadOp ld : after) redirect(ld->getOpOperand(0), local.getResult(0));
    rewrite(local);
    return true;
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewritePointerAssignsPass() { return std::make_unique<RewritePointerAssignsPass>(); }

}  // namespace hlfir_bridge
