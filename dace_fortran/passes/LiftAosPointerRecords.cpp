// Copyright 2026 ETH Zurich and the dace-fortran authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// LiftAosPointerRecords.cpp  --  Lower AoS-of-pointer-records to flat
// per-member concatenation arrays.
// ============================================================================
//
// Motivating pattern (Graupel ``q``):
//
//     TYPE t_qx_ptr
//       REAL(wp), POINTER :: p(:), x(:,:)
//     END TYPE
//     TYPE(t_qx_ptr) :: q(N)
//
//     q(c1)%x => qv      ! N rebinds at function entry, ``c`` constant
//     q(c2)%x => qc
//     ...
//
//     ... = q(idx)%x(i, j)        ! ``idx`` may be a runtime value
//     q(idx)%x(i, j) = ...
//
// ``hlfir-flatten-structs`` rejects this shape (its docstring lists
// ``AoS-with-pointer-members`` as out of scope) and ``hlfir-rewrite-
// pointer-assigns`` rebinds only top-level pointer declares.  The
// result is the bridge emits ``q[(_i-1), (_j-1)]`` against a scalar-
// shape descriptor.
//
// Transformation
// --------------
// For each AoS-of-pointer-records ``q`` of static outer extent ``N``,
// per pointer-typed member ``m`` allocate a flat top-level transient
// ``q_<m>`` of shape ``(N, target_inner_shape...)``:
//
//   * Each rebind ``q(c)%m => target_c`` becomes an element-wise copy
//     loop into ``q_<m>(c, ...)`` at the rebind site.
//   * Each access ``q(idx)%m(i, j, ...)`` is rewritten to a direct
//     ``hlfir.designate`` over ``q_<m>(idx, i, j, ...)``.
//   * Before each ``func.return`` the matching copy-out loop writes
//     ``q_<m>(c, ...)`` back to ``target_c`` so the original sees any
//     in-body updates the alias made.
//   * Between the rebind and that copy-out the concat is the live copy, so a
//     direct access to ``target_c`` there is redirected to it: an element
//     access ``target_c(i, j)`` becomes ``q_<m>(c, i, j)``; any other use
//     (whole-array, call) is bracketed by a copy-out before and a copy-in after.
//
// Pipeline placement: BEFORE ``hlfir-flatten-structs`` so flatten
// never sees the unsupported shape, and BEFORE ``hlfir-rewrite-
// pointer-assigns`` because the rebinds we eliminate here are not
// top-level pointer rebinds the sibling pass would handle anyway.
// ============================================================================

#include <algorithm>
#include <optional>
#include <string>
#include <tuple>
#include <variant>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

struct MemberSpec {
  std::string name;
  fir::BoxType boxTy;
};

/// Resolved shape of a rebind target's storage.  ``shape`` carries the
/// per-dim static extent (the literal int from a static-shape target's
/// sequence type or from a fir.shape with constant operands);
/// ``extentVals`` carries the per-dim SSA value (for dynamic shapes,
/// from the target declare's shape operand).  Exactly one of the two
/// is populated per dim -- a static dim leaves the corresponding
/// ``extentVals`` slot null; a dynamic dim leaves the corresponding
/// ``shape`` slot equal to ``fir::SequenceType::getUnknownExtent()``.
/// ``lbVals`` carries the per-dim lower bound of the Fortran index space
/// (a null slot is the default 1).  The flat concat spans the union of the
/// targets' index spaces, so it shares an index with every target.
struct InnerShape {
  mlir::Type elemTy;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<mlir::Value, 4> extentVals;
  llvm::SmallVector<mlir::Value, 4> lbVals;
  /// Box value to query at use-site via ``fir.box_dims`` when no
  /// extent is statically known and no ``fir.shape`` op exposes the
  /// SSA extents.  Always null when one of the above already provides
  /// the per-dim extents.
  mlir::Value boxSource;

  /// Returns true when every dim has a static int extent (so the
  /// concat array can be allocated as a fully-typed static alloca).
  bool allStatic() const {
    for (auto d : shape)
      if (d == fir::SequenceType::getUnknownExtent()) return false;
    return !shape.empty();
  }
};

struct Candidate {
  hlfir::DeclareOp aosDecl;
  fir::SequenceType seqTy;
  fir::RecordType recordTy;
  int64_t N;
  /// The outer extent didn't fold to a compile-time constant (a DYNAMIC-extent
  /// AoS -- ICON ``recv_sp(nfields_sp)`` where ``nfields_sp`` is a runtime
  /// dummy).  ``N`` is left 0 by ``matchCandidate`` and filled in from the max
  /// 1-based rebind index in ``processCandidate`` (the concat only needs to
  /// cover the static ``recv1..recvM`` rebind slots the access loop indexes).
  bool dynamicExtent = false;
  /// Outer lower bound of the AoS: ``outerLbStatic`` when it folds to a
  /// literal, ``outerLb`` when it is a runtime SSA value (the concat carries
  /// it as a ``fir.shape_shift`` origin, so outer indices stay verbatim).
  int64_t outerLbStatic = 1;
  mlir::Value outerLb;
  /// Runtime outer extent when the sequence type is dynamic but the declare's
  /// shape operand exposes it -- the exact size of the concat's outer dim.
  mlir::Value outerExtentVal;
  llvm::SmallVector<MemberSpec, 4> members;
};

struct Rebind {
  int64_t outerIdx;  ///< raw Fortran outer index (may be 0-based for a shifted AoS)
  std::string memberName;
  hlfir::DeclareOp targetDecl;
  fir::StoreOp store;
  mlir::Value boxValue;  ///< the pointer box assigned by the rebind (the view's target box)
  bool partial = false;  ///< bound to a part of ``targetDecl``, which is unsupported
};

/// ``foldConstIntMinimal`` that ALSO forwards through the storage-transparent + clamp +
/// store-then-load shapes Flang emits for a loop counter or a dummy bound to a
/// literal: ``fir.convert``, the ``max(x, 0)`` automatic-array clamp
/// (``arith.select`` with a constant-0 arm), and ``fir.load %ref`` resolved to
/// the nearest preceding ``fir.store`` / ``hlfir.assign`` of a constant in the
/// SAME block (peeling ``hlfir.declare`` aliases of the storage).  ICON's
/// ``mult_mixprec`` builds ``recv_dp(nfields_dp)`` and rebinds
/// ``recv_dp(icount)%p`` via an incremented ``icount`` counter -- both the AoS
/// extent and the per-rebind index are store-then-load literals that the
/// arith.constant-only ``foldConstIntMinimal`` misses (nothing in the pipeline folds them
/// because the counter/dummy stores are never store-to-load forwarded).  The
/// rebind setup is straight-line, so same-block nearest-store resolution is
/// sufficient; cross-block shapes fall back to ``nullopt`` (candidate skipped).
std::optional<int64_t> constIntForwarded(mlir::Value v) {
  auto isZeroConst = [](mlir::Value x) -> bool {
    if (auto c = x.getDefiningOp<mlir::arith::ConstantOp>())
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return ia.getInt() == 0;
    return false;
  };
  for (int hop = 0; hop < 64 && v; ++hop) {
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
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      // ``max(x, 0)`` automatic-array clamp: one arm is the constant 0; follow
      // the other.  A genuine non-zero ``select`` is not a known constant.
      if (isZeroConst(sel.getFalseValue())) {
        v = sel.getTrueValue();
        continue;
      }
      if (isZeroConst(sel.getTrueValue())) {
        v = sel.getFalseValue();
        continue;
      }
      return std::nullopt;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      // The load's storage and every ``hlfir.declare`` aliasing it (a store may
      // target the declare RESULT or its underlying memref -- both the same
      // storage).
      llvm::SmallVector<mlir::Value, 4> refs;
      for (mlir::Value r = ld.getMemref(); r;) {
        refs.push_back(r);
        auto dc = r.getDefiningOp<hlfir::DeclareOp>();
        if (!dc || refs.size() >= 4) break;
        r = dc.getMemref();
      }
      mlir::Operation* best = nullptr;
      mlir::Value bestVal;
      auto consider = [&](mlir::Operation* op, mlir::Value target, mlir::Value value) {
        if (op->getBlock() != ld->getBlock() || !op->isBeforeInBlock(ld)) return;
        bool match = false;
        for (auto rr : refs)
          if (rr == target) match = true;
        if (!match) return;
        if (!best || best->isBeforeInBlock(op)) {
          best = op;
          bestVal = value;
        }
      };
      for (auto rr : refs)
        for (auto* u : rr.getUsers()) {
          if (auto st = mlir::dyn_cast<fir::StoreOp>(u))
            consider(st, st.getMemref(), st.getValue());
          else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(u))
            consider(as, as.getOperand(1), as.getOperand(0));
        }
      if (!best) return std::nullopt;
      v = bestVal;
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

/// Placeholder inner shape from the member box TYPE alone, for a matched AoS
/// with NO rebinds (the dead ``recv_sp`` exchange scaffolding when
/// ``nfields_sp`` folds to 0).  With no rebind target there is no source for
/// the assumed-shape ``?x?...`` extents, but every access to such an AoS is in
/// a 0-trip exchange loop (dead, never executed), so a size-1 record per inner
/// dim is a safe, fully-static placeholder: it keeps the concat transient
/// static (no dynamic extents to resolve), registers the ``<name>_p``
/// descriptor the dead accesses need, and is never touched at runtime.
std::optional<InnerShape> innerShapeFromMemberBox(fir::BoxType boxTy) {
  auto inner = boxTy.getEleTy();
  if (auto p = mlir::dyn_cast<fir::PointerType>(inner)) inner = p.getEleTy();
  if (auto h = mlir::dyn_cast<fir::HeapType>(inner)) inner = h.getEleTy();
  auto seq = mlir::dyn_cast<fir::SequenceType>(inner);
  if (!seq) return std::nullopt;
  InnerShape s;
  s.elemTy = seq.getEleTy();
  unsigned const rank = seq.getShape().size();
  s.shape.assign(rank, 1);
  s.extentVals.assign(rank, mlir::Value{});
  s.lbVals.assign(rank, mlir::Value{});
  return s;
}

/// Resolve a rebind target's static inner shape.  The target is the
/// declare that owns the original storage (e.g. ``qa(n, k)``); its
/// memref type is a ``ref<array<? x ? x f64>>`` (assumed-shape from
/// the dummy-arg ABI).  When the target is a dummy, walk to its
/// ``hlfir.declare`` ``shape`` operand and extract per-dim extents from
/// the produced ``fir.shape`` op.  When the target is local with a
/// static-shape declaration the sequence type itself carries the
/// extents.
/// Look at ``targetDecl``'s memref / result types and extract the
/// element type + per-dim static extents.  ``shape`` slots with
/// ``getUnknownExtent`` are dynamic; ``extentVals`` slots with a
/// non-null Value carry an SSA extent that already dominates the
/// declare.  Slots where the dim is dynamic AND no SSA extent is
/// available leave ``extentVals[d]`` null -- the caller emits a
/// ``fir.box_dims`` at the insertion point to recover it.
/// Per-dim extents of a ``fir.shape`` or ``fir.shape_shift``; empty for anything else.
llvm::SmallVector<mlir::Value, 4> shapeExtents(mlir::Value shape) {
  auto* def = shape ? shape.getDefiningOp() : nullptr;
  if (auto sh = mlir::dyn_cast_or_null<fir::ShapeOp>(def)) return llvm::SmallVector<mlir::Value, 4>(sh.getExtents());
  if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(def)) {
    auto exts = ss.getExtents();
    return llvm::SmallVector<mlir::Value, 4>(exts.begin(), exts.end());
  }
  return {};
}

/// Per-dim lower-bound operands of a ``fir.shape`` / ``fir.shape_shift`` /
/// ``fir.shift``; a null entry is Fortran's default lower bound 1.  Empty for
/// anything that is not a shape-like op (no bound information at all).
llvm::SmallVector<mlir::Value, 4> shapeLowerBounds(mlir::Value shape) {
  auto* def = shape ? shape.getDefiningOp() : nullptr;
  if (auto sh = mlir::dyn_cast_or_null<fir::ShapeOp>(def))
    return llvm::SmallVector<mlir::Value, 4>(sh.getExtents().size(), mlir::Value{});
  if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(def)) {
    auto origins = ss.getOrigins();
    return llvm::SmallVector<mlir::Value, 4>(origins.begin(), origins.end());
  }
  if (auto s = mlir::dyn_cast_or_null<fir::ShiftOp>(def)) {
    auto origins = s.getOrigins();
    return llvm::SmallVector<mlir::Value, 4>(origins.begin(), origins.end());
  }
  return {};
}

/// The declare whose shape operand gives ``decl``'s extents: ``decl`` itself when it has one, else the storage an
/// assumed-shape dummy's box wraps through unsliced embox / rebox / convert.  Null when a slice or anything else
/// sits in between.
hlfir::DeclareOp storageDecl(hlfir::DeclareOp decl) {
  for (int hop = 0; hop < 32 && decl; ++hop) {
    if (decl.getShape()) return decl;
    mlir::Value v = decl.getMemref();
    decl = {};
    while (auto* def = v.getDefiningOp()) {
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        v = cv.getValue();
      } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def); rb && !rb.getSlice()) {
        v = rb.getBox();
      } else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def); eb && !eb.getSlice()) {
        v = eb.getMemref();
      } else {
        decl = mlir::dyn_cast<hlfir::DeclareOp>(def);
        break;
      }
    }
  }
  return {};
}

/// True when ``decl`` declares an OPTIONAL dummy whose inlined actual is ``fir.absent``.
bool isAbsentTarget(hlfir::DeclareOp decl) {
  mlir::Value v = decl.getMemref();
  while (auto* def = v.getDefiningOp()) {
    if (mlir::isa<fir::AbsentOp>(def)) return true;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
    } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
      v = rb.getBox();
    } else if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      v = d.getMemref();
    } else {
      return false;
    }
  }
  return false;
}

std::optional<InnerShape> innerShapeFromTargetDecl(hlfir::DeclareOp targetDecl) {
  mlir::Type eleTy;
  unsigned rank = 0;
  // Find the element type + rank from whichever typed view of the
  // declare carries them (the memref or the box-typed result).
  auto memrefTy = targetDecl.getMemref().getType();
  if (auto refTy = mlir::dyn_cast<fir::ReferenceType>(memrefTy)) {
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(refTy.getEleTy())) {
      eleTy = seq.getEleTy();
      rank = seq.getShape().size();
    }
  } else if (auto boxTy = mlir::dyn_cast<fir::BoxType>(memrefTy)) {
    auto inner = boxTy.getEleTy();
    if (auto p = mlir::dyn_cast<fir::PointerType>(inner)) inner = p.getEleTy();
    if (auto h = mlir::dyn_cast<fir::HeapType>(inner)) inner = h.getEleTy();
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(inner)) {
      eleTy = seq.getEleTy();
      rank = seq.getShape().size();
    }
  }
  if (!eleTy || rank == 0) return std::nullopt;

  InnerShape s;
  s.elemTy = eleTy;

  // Extents: the ``shape`` operand of the declare, or of the storage an
  // assumed-shape dummy's box wraps unsliced (an inlined call): it gives
  // ready-to-use SSA per-dim extents.  ICON's ``z_dwdz_dd(nproma, kstart:nlev, nblks)``
  // has no extent symbol of its own, so a ``fir.box_dims`` on the dummy renders as nothing.
  // Lower bounds: the TARGET DECLARE's own shape only.  An assumed-shape dummy
  // re-bases its actual to lb 1, so the actual's lower bounds must NOT be
  // inherited (``z(4, 3:5, 3)`` passed to ``b(:,:,:)`` is still 1-based inside),
  // while a genuinely shifted target declare carries its origin itself.
  // ``fir.shape`` has none (default 1); ``fir.shape_shift`` / ``fir.shift``
  // carry origins -- possibly runtime values.
  mlir::Value shapeVal;
  if (auto storage = storageDecl(targetDecl)) shapeVal = storage.getShape();
  auto lbs = shapeLowerBounds(targetDecl.getShape());
  if (auto exts = shapeExtents(shapeVal); exts.size() == rank) {
    for (size_t d = 0; d < exts.size(); ++d) {
      auto ext = exts[d];
      if (auto c = foldConstIntMinimal(ext)) {
        s.shape.push_back(*c);
        s.extentVals.push_back(mlir::Value{});
      } else {
        s.shape.push_back(fir::SequenceType::getUnknownExtent());
        s.extentVals.push_back(ext);
      }
      s.lbVals.push_back(d < lbs.size() ? lbs[d] : mlir::Value{});
    }
    return s;
  }

  // Fallback: pure-static seq type, no shape operand needed.
  if (auto refTy = mlir::dyn_cast<fir::ReferenceType>(memrefTy)) {
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(refTy.getEleTy())) {
      bool allStatic = true;
      for (auto d : seq.getShape()) {
        if (d == fir::SequenceType::getUnknownExtent()) {
          allStatic = false;
          break;
        }
      }
      if (allStatic) {
        for (auto d : seq.getShape()) {
          s.shape.push_back(d);
          s.extentVals.push_back(mlir::Value{});
          s.lbVals.push_back(mlir::Value{});
        }
        return s;
      }
    }
  }

  // Last resort: assumed-shape box-of-array dummy.  Record the box
  // value as the "source" so ``emitBoxDims`` can extract extents at
  // the insertion point.  Keep any lower-bound origins the shape operand
  // did expose (a shifted dummy is a ``fir.shift``, which has no extents).
  s.shape.assign(rank, fir::SequenceType::getUnknownExtent());
  s.extentVals.assign(rank, mlir::Value{});
  for (size_t d = 0; d < rank; ++d) s.lbVals.push_back(d < lbs.size() ? lbs[d] : mlir::Value{});
  s.boxSource = targetDecl.getResult(0);
  return s;
}

std::optional<Candidate> matchCandidate(hlfir::DeclareOp d) {
  auto refTy = mlir::dyn_cast<fir::ReferenceType>(d.getMemref().getType());
  if (!refTy) return std::nullopt;
  auto seqTy = mlir::dyn_cast<fir::SequenceType>(refTy.getEleTy());
  if (!seqTy) return std::nullopt;
  if (seqTy.getShape().size() != 1) return std::nullopt;
  auto N = seqTy.getShape()[0];
  mlir::Value outerLb;
  mlir::Value outerExtentVal;
  int64_t outerLbStatic = 1;
  if (auto shapeVal = d.getShape()) {
    auto exts = shapeExtents(shapeVal);
    if (N == fir::SequenceType::getUnknownExtent() && exts.size() == 1) {
      // Dynamic-shaped AoS whose outer EXTENT OPERAND is a compile-time constant
      // (ICON ``recv_dp(nfields_dp)`` -- ``nfields_dp`` folds to a literal 2/3
      // after monomorphisation but the alloca stays ``array<?>``).  Recover the
      // constant from the declare's shape operand so the flat ``(N, inner)``
      // transient can still be allocated with a static outer dim; a genuinely
      // runtime extent is kept as the exact outer size of the concat.
      if (auto c = constIntForwarded(exts[0]))
        N = *c;
      else
        outerExtentVal = exts[0];
    }
    auto lbs = shapeLowerBounds(shapeVal);
    if (!lbs.empty() && lbs[0]) {
      if (auto c = constIntForwarded(lbs[0]))
        outerLbStatic = *c;
      else
        outerLb = lbs[0];
    }
  }
  // ``N`` still UNKNOWN after the constant-forward attempt is a DYNAMIC-extent
  // AoS: ICON ``recv_sp(nfields_sp)`` where ``nfields_sp`` is a runtime dummy
  // that never folds (unlike ``recv_dp``'s ``nfields_dp`` in the ``seq``
  // variants).  Don't skip it -- its ``recv_sp(k)%p`` accesses (a
  // ``DO k = 1, nfields_sp`` exchange loop) still emit ``<name>_p`` SDFG access
  // nodes, so the flat transient MUST be registered or ``prune_unused_arrays``
  // hits a KeyError on the dangling access.  The rebinds are the STATIC
  // ``recv1_sp .. recvM_sp`` slots and the loop index is bounded by
  // ``nfields_sp <= M``, so ``processCandidate`` fills ``N`` with the max
  // 1-based rebind index -- a static ``(M, inner)`` concat that covers every
  // access.  A genuinely EMPTY static AoS (``N == 0``) gets a size-1 placeholder
  // in ``createConcatStorage`` (all uses dead).  Only a negative extent is
  // unliftable.
  bool const dynamicExtent = (N == fir::SequenceType::getUnknownExtent());
  if (!dynamicExtent && N < 0) return std::nullopt;
  auto recordTy = mlir::dyn_cast<fir::RecordType>(seqTy.getEleTy());
  if (!recordTy) return std::nullopt;
  Candidate c;
  c.aosDecl = d;
  c.seqTy = seqTy;
  c.recordTy = recordTy;
  c.N = dynamicExtent ? 0 : N;  // dynamic: filled from the max rebind index in processCandidate
  c.dynamicExtent = dynamicExtent;
  c.outerLbStatic = outerLbStatic;
  c.outerLb = outerLb;
  c.outerExtentVal = outerExtentVal;
  for (auto& member : recordTy.getTypeList()) {
    auto boxTy = mlir::dyn_cast<fir::BoxType>(member.second);
    if (!boxTy) return std::nullopt;
    auto inner = boxTy.getEleTy();
    // Only POINTER members (``fir.ptr``) belong to this pass -- it lifts the
    // ``q(c)%m => target`` rebind pattern.  An ALLOCATABLE member
    // (``fir.heap``) is never rebound with ``=>``; it is allocated with
    // ``allocate(A(i)%m(...))`` and belongs to flatten-structs' Phase 5c-A
    // (padded AoS companion) / ``hlfir-lift-alloc-array-of-records``.  Matching
    // a heap member here mints a bogus size-1 placeholder companion via the
    // ``rebinds.empty()`` "dead exchange" path and silently steals the live
    // member reads, so leave it for the alloc path.
    if (!mlir::isa<fir::PointerType>(inner)) return std::nullopt;
    c.members.push_back({member.first, boxTy});
  }
  if (c.members.empty()) return std::nullopt;
  return c;
}

/// ``v`` without converts, the ``max(x, 0)`` extent clamp and the ``1 + extent - 1`` of an upper bound.
mlir::Value stripExtent(mlir::Value v) {
  auto isConst = [](mlir::Value x, int64_t c) {
    auto k = constIntForwarded(x);
    return k && *k == c;
  };
  for (int hop = 0; hop < 16 && v; ++hop) {
    if (auto cv = v.getDefiningOp<fir::ConvertOp>()) {
      v = cv.getValue();
    } else if (auto sel = v.getDefiningOp<mlir::arith::SelectOp>(); sel && isConst(sel.getFalseValue(), 0)) {
      v = sel.getTrueValue();
    } else if (auto sub = v.getDefiningOp<mlir::arith::SubIOp>(); sub && isConst(sub.getRhs(), 1)) {
      auto add = sub.getLhs().getDefiningOp<mlir::arith::AddIOp>();
      if (!add || !isConst(add.getLhs(), 1)) break;
      v = add.getRhs();
    } else {
      break;
    }
  }
  return v;
}

/// True if the upper bound ``hi`` is the extent of dim ``d`` of ``decl``.
bool isExtentOf(mlir::Value hi, hlfir::DeclareOp decl, unsigned d) {
  mlir::Value const h = stripExtent(hi);
  auto const known = constIntForwarded(h);
  auto const seq = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(decl.getMemref().getType()));
  if (seq && d < seq.getShape().size() && known && seq.getShape()[d] == *known) return true;
  if (auto dims = h.getDefiningOp<fir::BoxDimsOp>()) {
    mlir::Value const box = dims.getVal();
    auto const dim = constIntForwarded(dims.getDim());
    return h == dims.getResult(1) && dim && *dim == d &&
           (box == decl.getResult(0) || box == decl.getResult(1) || box == decl.getMemref());
  }
  auto exts = shapeExtents(decl.getShape());
  if (d >= exts.size()) return false;
  mlir::Value const e = stripExtent(exts[d]);
  if (h == e || (known && constIntForwarded(e) == known)) return true;
  auto hiLoad = h.getDefiningOp<fir::LoadOp>();
  auto extLoad = e.getDefiningOp<fir::LoadOp>();
  return hiLoad && extLoad && hiLoad.getMemref() == extLoad.getMemref();
}

/// True if the section ``dg`` is all of its array with every lower bound 1, so an access through a pointer to it takes
/// the same indices as one to the array.
bool isWholeSection(hlfir::DesignateOp dg) {
  auto decl = dg.getMemref().getDefiningOp<hlfir::DeclareOp>();
  if (!decl || dg.getComplexPart()) return false;
  auto lbs = shapeLowerBounds(decl.getShape());
  auto idxs = dg.getIndices();
  unsigned cursor = 0;
  unsigned d = 0;
  for (bool const triplet : dg.getIsTriplet()) {
    if (!triplet) return false;
    auto lo = constIntForwarded(idxs[cursor]);
    auto stride = constIntForwarded(idxs[cursor + 2]);
    if (!lo || *lo != 1 || !stride || *stride != 1) return false;
    if (d < lbs.size() && lbs[d])
      if (auto lb = constIntForwarded(lbs[d]); !lb || *lb != 1) return false;
    if (!isExtentOf(idxs[cursor + 1], decl, d)) return false;
    cursor += 3;
    ++d;
  }
  return true;
}

/// The declare a rebound box points into. ``partial`` is set if it points at only a part of that array, or renumbers
/// its indices.
hlfir::DeclareOp traceTarget(mlir::Value v, bool& partial) {
  for (int hop = 0; hop < 128 && v; ++hop) {
    auto* def = v.getDefiningOp();
    if (!def) return {};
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
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      if (!dg.getComponentAttr() && !isWholeSection(dg)) partial = true;
      v = dg.getMemref();
      continue;
    }
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      return decl;
    }
    return {};
  }
  return {};
}

std::optional<Rebind> matchRebindStore(fir::StoreOp store, const Candidate& cand) {
  auto memberSlot = mlir::dyn_cast_or_null<hlfir::DesignateOp>(store.getMemref().getDefiningOp());
  if (!memberSlot) return std::nullopt;
  auto memberOpt = memberSlot.getComponent();
  if (!memberOpt.has_value()) return std::nullopt;
  auto memberName = memberOpt->getValue();
  if (memberName.empty()) return std::nullopt;
  auto elemRef = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memberSlot.getMemref().getDefiningOp());
  if (!elemRef) return std::nullopt;
  auto srcDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(elemRef.getMemref().getDefiningOp());
  if (!srcDecl || srcDecl != cand.aosDecl) return std::nullopt;
  auto idxs = elemRef.getIndices();
  if (idxs.size() != 1) return std::nullopt;
  // ``recv_dp(icount)%p => ...`` rebinds index via an incremented counter, so
  // the element index is a forwarded store-then-load literal, not a bare
  // arith.constant -- resolve it through the counter's nearest store.
  auto outerC = constIntForwarded(idxs[0]);
  if (!outerC) return std::nullopt;
  Rebind r;
  r.outerIdx = *outerC;
  r.memberName = memberName.str();
  r.store = store;
  r.boxValue = store.getValue();
  r.targetDecl = traceTarget(store.getValue(), r.partial);
  if (!r.targetDecl) return std::nullopt;
  return r;
}

// --------------------------------------------------------------------------
// Materialisation helpers.
// --------------------------------------------------------------------------

/// Extent of inner dim ``d`` of ``s`` as an index value at the builder's insertion point.
mlir::Value extentValue(mlir::OpBuilder& b, mlir::Location loc, const InnerShape& s, size_t d) {
  auto idxTy = b.getIndexType();
  if (s.shape[d] != fir::SequenceType::getUnknownExtent())
    return b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(s.shape[d])).getResult();
  if (mlir::Value ext = s.extentVals[d])
    return ext.getType() == idxTy ? ext : b.create<fir::ConvertOp>(loc, idxTy, ext).getResult();
  if (!s.boxSource) return {};
  auto dimC = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(d)).getResult();
  return b.create<fir::BoxDimsOp>(loc, idxTy, idxTy, idxTy, s.boxSource, dimC).getResult(1);
}

/// Lower bound of inner dim ``d`` of ``s`` as an index value at the builder's
/// insertion point: the shape operand's own origin, else Fortran's default 1.
/// Deliberately NOT queried from ``boxSource``: a ``fir.box_dims`` lb is a
/// runtime value that the SDFG cannot trace through the arithmetic a rebase
/// would need, and an assumed-shape dummy whose declare carries no shift is
/// 1-based (a shifted dummy records the origin on its declare's fir.shift).
mlir::Value lbValue(mlir::OpBuilder& b, mlir::Location loc, const InnerShape& s, size_t d) {
  auto idxTy = b.getIndexType();
  if (d < s.lbVals.size() && s.lbVals[d]) {
    mlir::Value const lb = s.lbVals[d];
    return lb.getType() == idxTy ? lb : b.create<fir::ConvertOp>(loc, idxTy, lb).getResult();
  }
  return b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1)).getResult();
}

/// ``lo + extent - 1`` -- the upper Fortran index of ``lo .. lo+extent-1``,
/// folded to just ``extent`` for the default ``lo == 1``.
mlir::Value upperIndex(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lo, mlir::Value extent) {
  if (auto c = constIntForwarded(lo); c && *c == 1) return extent;
  auto const one = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1)).getResult();
  auto const adj = b.create<mlir::arith::SubIOp>(loc, extent, one).getResult();
  return b.create<mlir::arith::AddIOp>(loc, lo, adj).getResult();
}

/// ``hi - lo + 1`` -- the number of indices in ``lo .. hi``, folded for the
/// common ``lo == 0`` / ``lo == 1``.
mlir::Value spanSize(mlir::OpBuilder& b, mlir::Location loc, mlir::Value lo, mlir::Value hi) {
  auto const one = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1)).getResult();
  if (auto c = constIntForwarded(lo)) {
    if (*c == 1) return hi;
    if (*c == 0) return b.create<mlir::arith::AddIOp>(loc, hi, one).getResult();
  }
  auto const span = b.create<mlir::arith::SubIOp>(loc, hi, lo).getResult();
  return b.create<mlir::arith::AddIOp>(loc, span, one).getResult();
}

/// ``min`` of two index values, folded when they are the same or both literal.
mlir::Value minIndex(mlir::OpBuilder& b, mlir::Location loc, mlir::Value a, mlir::Value c) {
  if (a == c) return a;
  auto ca = constIntForwarded(a);
  auto cc = constIntForwarded(c);
  if (ca && cc) return *ca <= *cc ? a : c;
  return b.create<mlir::arith::MinSIOp>(loc, a, c).getResult();
}

/// ``max`` of two index values, folded when they are the same or both literal.
mlir::Value maxIndex(mlir::OpBuilder& b, mlir::Location loc, mlir::Value a, mlir::Value c) {
  if (a == c) return a;
  auto ca = constIntForwarded(a);
  auto cc = constIntForwarded(c);
  if (ca && cc) return *ca >= *cc ? a : c;
  return b.create<mlir::arith::MaxSIOp>(loc, a, c).getResult();
}

/// The concat of one member and the inner extents of each rebind target in it,
/// keyed by the outer index.  The concat's index space is the UNION of the
/// targets' Fortran index spaces: its per-dim lower bound is the minimum lb and
/// its size the span to the maximum upper index, so an access at a target index
/// is reparented verbatim whichever target a runtime outer index selects.
struct Concat {
  hlfir::DeclareOp decl;
  llvm::SmallVector<std::pair<int64_t, llvm::SmallVector<mlir::Value, 4>>, 4> extentsByIdx;
  /// Per rebind outer index, the per-inner-dim lower bound of that target
  /// (index-typed), for answering LBOUND and slicing the target's own range.
  llvm::SmallVector<std::pair<int64_t, llvm::SmallVector<mlir::Value, 4>>, 4> lbsByIdx;
};

/// Select the per-dim entry of ``entries`` matching the runtime outer index
/// ``outer``: a constant index picks its entry directly, a runtime one builds an
/// ``arith.select`` chain.  ``fallback`` (when given) seeds the chain, so an
/// index no rebind names keeps it; otherwise the first entry is the default.
mlir::Value selectByOuter(mlir::OpBuilder& b, mlir::Location loc, mlir::Value outer,
                          llvm::ArrayRef<std::pair<int64_t, llvm::SmallVector<mlir::Value, 4>>> entries, size_t d,
                          mlir::Value fallback = {}) {
  mlir::Value val = fallback;
  if (!val && !entries.empty() && d < entries.front().second.size()) val = entries.front().second[d];
  auto constIdx = constIntForwarded(outer);
  for (size_t e = fallback ? 0 : 1; e < entries.size(); ++e) {
    if (d >= entries[e].second.size()) continue;
    mlir::Value const own = entries[e].second[d];
    if (!own || own == val) continue;
    if (!val) {
      val = own;
      continue;
    }
    if (constIdx) {
      if (*constIdx == entries[e].first) val = own;
      continue;
    }
    auto c = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(entries[e].first)).getResult();
    auto eq = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, outer, c);
    val = b.create<mlir::arith::SelectOp>(loc, eq, own, val).getResult();
  }
  return val;
}

/// Create a top-level concat transient ``q_<member>`` at the start of ``func``, each inner dim as large as the
/// largest of ``shapes`` (the rebind targets, which may differ: ICON's ``recv_dp`` holds ``w(:, nlev+1, :)`` and
/// ``z_dwdz_dd(:, kstart:nlev, :)``).  ``outerIdxs[i]`` is the outer index ``shapes[i]`` is rebound at.
std::optional<Concat> createConcatStorage(mlir::OpBuilder& b, mlir::Location loc, mlir::func::FuncOp func,
                                          Candidate& cand, const MemberSpec& member, llvm::ArrayRef<InnerShape> shapes,
                                          llvm::ArrayRef<int64_t> outerIdxs, mlir::Operation* insertAfter,
                                          int64_t allocId) {
  mlir::OpBuilder::InsertionGuard const g(b);
  if (insertAfter)
    b.setInsertionPointAfter(insertAfter);
  else
    b.setInsertionPointToStart(&func.getBody().front());

  // An EMPTY AoS (``cand.N == 0``) allocates a size-1 PLACEHOLDER outer dim: a
  // zero-extent transient trips DaCe's memlet/shape validation, and every use
  // of this storage is in a dead 0-trip loop, so a 1-record placeholder that is
  // never touched is the safe registration.
  int64_t const allocN = cand.N > 0 ? cand.N : 1;
  size_t const rank = shapes.front().shape.size();
  // Each target's own extent and lower bound, materialised once.
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 4>, 4> ownExtents;
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 4>, 4> ownLbs;
  for (const auto& s : shapes) {
    llvm::SmallVector<mlir::Value, 4> ext;
    llvm::SmallVector<mlir::Value, 4> lbs;
    for (size_t d = 0; d < rank; ++d) {
      mlir::Value const e = extentValue(b, loc, s, d);
      if (!e) return std::nullopt;
      ext.push_back(e);
      lbs.push_back(lbValue(b, loc, s, d));
    }
    ownExtents.push_back(std::move(ext));
    ownLbs.push_back(std::move(lbs));
  }

  // The concat spans the UNION of the targets' index spaces per dim: lb is the
  // minimum lower bound, size the span to the maximum upper index.  A target
  // access is then reparented verbatim.
  bool allStatic = !cand.outerExtentVal;
  llvm::SmallVector<int64_t, 4> typeDims{cand.outerExtentVal ? fir::SequenceType::getUnknownExtent() : allocN};
  llvm::SmallVector<mlir::Value, 4> sizes;
  llvm::SmallVector<mlir::Value, 4> minLbs;
  for (size_t d = 0; d < rank; ++d) {
    mlir::Value minLb = ownLbs[0][d];
    mlir::Value maxHi = upperIndex(b, loc, ownLbs[0][d], ownExtents[0][d]);
    auto const lb0 = constIntForwarded(ownLbs[0][d]);
    auto const e0 = constIntForwarded(ownExtents[0][d]);
    bool dimStatic = lb0 && e0;
    int64_t mn = dimStatic ? *lb0 : 0;
    int64_t mx = dimStatic ? mn + *e0 - 1 : 0;
    for (size_t i = 1; i < shapes.size(); ++i) {
      minLb = minIndex(b, loc, minLb, ownLbs[i][d]);
      maxHi = maxIndex(b, loc, maxHi, upperIndex(b, loc, ownLbs[i][d], ownExtents[i][d]));
      auto lbC = constIntForwarded(ownLbs[i][d]);
      auto eC = constIntForwarded(ownExtents[i][d]);
      if (!lbC || !eC)
        dimStatic = false;
      else if (dimStatic) {
        mn = std::min(mn, *lbC);
        mx = std::max(mx, *lbC + *eC - 1);
      }
    }
    if (dimStatic) {
      typeDims.push_back(mx - mn + 1);
    } else {
      typeDims.push_back(fir::SequenceType::getUnknownExtent());
      allStatic = false;
    }
    minLbs.push_back(minLb);
    sizes.push_back(spanSize(b, loc, minLb, maxHi));
  }
  auto seqTy = fir::SequenceType::get(typeDims, shapes.front().elemTy);

  Concat out;
  for (size_t i = 0; i < shapes.size(); ++i) {
    out.extentsByIdx.push_back({outerIdxs[i], ownExtents[i]});
    out.lbsByIdx.push_back({outerIdxs[i], ownLbs[i]});
  }
  llvm::SmallVector<mlir::Value, 4> extents;
  if (cand.outerExtentVal) {
    mlir::Value ext = cand.outerExtentVal;
    if (ext.getType() != b.getIndexType()) ext = b.create<fir::ConvertOp>(loc, b.getIndexType(), ext).getResult();
    extents.push_back(ext);
  } else {
    extents.push_back(b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(allocN)).getResult());
  }
  extents.append(sizes.begin(), sizes.end());

  fir::AllocaOp alloca;
  if (allStatic) {
    alloca = b.create<fir::AllocaOp>(loc, seqTy);
  } else {
    alloca = b.create<fir::AllocaOp>(loc, seqTy, /*uniqName=*/llvm::StringRef{},
                                     /*bindcName=*/llvm::StringRef{},
                                     /*typeparams=*/mlir::ValueRange{},
                                     /*shape=*/mlir::ValueRange{extents});
  }
  // The concat carries the AoS's outer lower bound and each dim's union lower
  // bound as shape_shift origins, so every reparented index stays verbatim.
  bool unitShape = (!cand.outerLb && cand.outerLbStatic == 1);
  for (auto lb : minLbs)
    if (auto c = constIntForwarded(lb); !c || *c != 1) unitShape = false;
  mlir::Value shapeOper;
  if (unitShape) {
    shapeOper = b.create<fir::ShapeOp>(loc, extents).getResult();
  } else {
    llvm::SmallVector<mlir::Value, 8> pairs;
    mlir::Value outerLbIdx = cand.outerLb;
    if (!outerLbIdx)
      outerLbIdx = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(cand.outerLbStatic)).getResult();
    else if (outerLbIdx.getType() != b.getIndexType())
      outerLbIdx = b.create<fir::ConvertOp>(loc, b.getIndexType(), outerLbIdx).getResult();
    pairs.push_back(outerLbIdx);
    pairs.push_back(extents.front());
    for (size_t d = 0; d < rank; ++d) {
      pairs.push_back(minLbs[d]);
      pairs.push_back(sizes[d]);
    }
    shapeOper = b.create<fir::ShapeShiftOp>(
                     loc, fir::ShapeShiftType::get(b.getContext(), static_cast<unsigned>(rank + 1)), pairs)
                    .getResult();
  }
  auto uniqName = "_QXaos_lift_" + cand.aosDecl.getUniqName().str() + "_" + member.name + "_" + std::to_string(allocId);
  out.decl = b.create<hlfir::DeclareOp>(loc, alloca.getResult(), uniqName, shapeOper);
  return out;
}

/// Emit a nested ``fir.do_loop`` tree that copies between two arrays of
/// shape ``innerShape``, with an additional fixed outer index for one
/// side.  The loops run over the target's real Fortran index range
/// ``lb .. lb + extent - 1``; the concat is indexed in the same Fortran index
/// space (its lb is the union minimum), so target and concat share indices.
///
/// ``directionCopyIn = true``  copies ``target(i...)`` into ``concat(c, i...)``
/// ``directionCopyIn = false`` copies ``concat(c, i...)`` into ``target(i...)``.
/// Final copy-outs use the common concat iteration domain so same-member maps
/// can fuse; accesses beyond a smaller target's own extents are guarded off.
void emitCopyLoop(mlir::OpBuilder& b, mlir::Location loc, mlir::Operation* insertBefore, hlfir::DeclareOp concatDecl,
                  int64_t outerC, hlfir::DeclareOp targetDecl, const InnerShape& innerShape, bool directionCopyIn,
                  bool commonConcatDomain = false) {
  mlir::OpBuilder::InsertionGuard const g(b);
  b.setInsertionPoint(insertBefore);
  auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1)).getResult();
  auto outerVal = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(outerC)).getResult();

  llvm::SmallVector<mlir::Value, 4> concatExtents;
  if (commonConcatDomain) {
    concatExtents = shapeExtents(concatDecl.getShape());
    assert(concatExtents.size() == innerShape.shape.size() + 1);
  }
  llvm::SmallVector<mlir::Value, 4> ivs;
  for (size_t d = 0; d < innerShape.shape.size(); ++d) {
    mlir::Value const hi = commonConcatDomain ? concatExtents[d + 1] : extentValue(b, loc, innerShape, d);
    if (!hi) return;
    mlir::Value const lb = lbValue(b, loc, innerShape, d);
    mlir::Value lower = c1;
    mlir::Value upper = hi;
    auto const lbC = constIntForwarded(lb);
    if (!lbC || *lbC != 1) {
      lower = lb;
      upper = upperIndex(b, loc, lb, hi);
    }
    auto loop = b.create<fir::DoLoopOp>(loc, lower, upper, c1,
                                        /*unordered=*/false,
                                        /*finalCountValue=*/false);
    ivs.push_back(loop.getInductionVar());
    b.setInsertionPointToStart(loop.getBody());
  }

  if (commonConcatDomain) {
    mlir::Value inBounds;
    for (size_t d = 0; d < innerShape.shape.size(); ++d) {
      if (concatExtents[d + 1] == innerShape.extentVals[d]) continue;
      mlir::Value const own = extentValue(b, loc, innerShape, d);
      if (!own) return;
      mlir::Value const lb = lbValue(b, loc, innerShape, d);
      auto const lbC = constIntForwarded(lb);
      mlir::Value const last = (!lbC || *lbC != 1) ? upperIndex(b, loc, lb, own) : own;
      mlir::Value const within = b.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sle, ivs[d], last);
      inBounds = inBounds ? b.create<mlir::arith::AndIOp>(loc, inBounds, within).getResult() : within;
    }
    if (inBounds) {
      auto ifOp = b.create<fir::IfOp>(loc, inBounds, /*withElseRegion=*/false);
      mlir::Block& then = ifOp.getThenRegion().front();
      if (then.empty() || !then.back().hasTrait<mlir::OpTrait::IsTerminator>()) {
        b.setInsertionPointToEnd(&then);
        b.create<fir::ResultOp>(loc);
      }
      b.setInsertionPoint(then.getTerminator());
    }
  }

  llvm::SmallVector<mlir::Value, 5> concatIdxs{outerVal};
  concatIdxs.append(ivs.begin(), ivs.end());

  auto elemRefTy = fir::ReferenceType::get(innerShape.elemTy);
  mlir::Value const srcRef = directionCopyIn ? targetDecl.getResult(0) : concatDecl.getResult(0);
  mlir::Value const dstRef = directionCopyIn ? concatDecl.getResult(0) : targetDecl.getResult(0);
  mlir::ValueRange const srcIdxs = directionCopyIn ? mlir::ValueRange{ivs} : mlir::ValueRange{concatIdxs};
  mlir::ValueRange const dstIdxs = directionCopyIn ? mlir::ValueRange{concatIdxs} : mlir::ValueRange{ivs};

  auto srcDg = b.create<hlfir::DesignateOp>(loc, elemRefTy, srcRef, srcIdxs);
  auto loaded = b.create<fir::LoadOp>(loc, srcDg.getResult());
  auto dstDg = b.create<hlfir::DesignateOp>(loc, elemRefTy, dstRef, dstIdxs);
  // ``hlfir.assign``, not ``fir.store``: the bridge turns a raw store into an access node on the loop iterator.
  b.create<hlfir::AssignOp>(loc, loaded.getResult(), dstDg.getResult(),
                            /*realloc=*/false,
                            /*keep_lhs_length_if_realloc=*/false,
                            /*temporary_lhs=*/false);
}

/// Rewrite one element designate ``q(idx)%m(i, j, ...)`` (reached through the box
/// load) to a direct scalar designate over ``concat(idx, i, j, ...)``.  Scalar
/// subscripts only -- safe to feed loop bounds / conditions / interstate edges.
/// The concat's index space is the union of the targets' Fortran index spaces,
/// so the inner subscripts are reparented verbatim.
void rewriteAccess(mlir::OpBuilder& b, hlfir::DesignateOp innerDg, mlir::Value outerIdxVal,
                   hlfir::DeclareOp concatDecl) {
  mlir::OpBuilder::InsertionGuard const g(b);
  b.setInsertionPoint(innerDg);
  auto idxTy = b.getIndexType();
  mlir::Value outerCast = outerIdxVal;
  if (outerCast.getType() != idxTy)
    outerCast = b.create<fir::ConvertOp>(innerDg.getLoc(), idxTy, outerCast).getResult();
  llvm::SmallVector<mlir::Value, 5> newIdxs;
  newIdxs.push_back(outerCast);
  for (auto idx : innerDg.getIndices()) newIdxs.push_back(idx);
  auto newDg = b.create<hlfir::DesignateOp>(innerDg.getLoc(), innerDg.getResult().getType(), concatDecl.getResult(0),
                                            mlir::ValueRange{newIdxs});
  innerDg.getResult().replaceAllUsesWith(newDg.getResult());
}

/// Build a box of the gather-buffer slice ``concat(idx, lb:ub:1, ...)`` -- the
/// idx-th rebind target's own Fortran index range in the concat -- typed to
/// match the original pointer box ``loadBoxTy`` so it can replace a
/// ``fir.load`` of ``q(idx)%member`` directly.  Every whole-box use (element
/// designate, ``fir.box_dims`` shape query, ``fir.rebox``) then retargets to
/// the concat with no per-use rewrite.  The extents and lower bounds are the
/// idx-th target's own, selected at runtime when ``idx`` is not a constant:
/// ``SIZE(recv_dp(n)%p, 2)`` must give field n's level count, not the concat's
/// (ICON sized its pack buffer by the true sum, so the concat extent overran
/// it), and ``LBOUND`` must give its own lower bound.
mlir::Value buildConcatSliceBox(mlir::OpBuilder& b, mlir::Location loc, const Concat& concat, mlir::Value outerIdx,
                                mlir::Type loadBoxTy, llvm::SmallVectorImpl<mlir::Value>& extents,
                                llvm::SmallVectorImpl<mlir::Value>& lbs) {
  // The original access is a box load, so the type is a box; bail (no rewrite)
  // if not.  The per-target extents were materialised at the concat's creation
  // site, which dominates every read site we rewrite here.
  hlfir::DeclareOp decl = concat.decl;  // op handle; MLIR accessors are non-const
  auto loadBox = mlir::dyn_cast<fir::BoxType>(loadBoxTy);
  if (!loadBox) return {};
  auto allExtents = shapeExtents(decl.getShape());
  auto allLower = shapeLowerBounds(decl.getShape());
  if (allExtents.size() < 2) return {};
  auto idxTy = b.getIndexType();
  mlir::Value outerCast = outerIdx;
  if (outerCast.getType() != idxTy) outerCast = b.create<fir::ConvertOp>(loc, idxTy, outerCast).getResult();
  mlir::Value const one = b.create<mlir::arith::ConstantOp>(loc, b.getIndexAttr(1)).getResult();
  using Subscript = std::variant<mlir::Value, std::tuple<mlir::Value, mlir::Value, mlir::Value>>;
  llvm::SmallVector<Subscript, 5> subs;
  subs.push_back(outerCast);                          // scalar outer index -> drops the N dim
  for (unsigned d = 1; d < allExtents.size(); ++d) {  // skip the leading outer-N dim
    mlir::Value ext = selectByOuter(b, loc, outerCast, concat.extentsByIdx, d - 1, allExtents[d]);
    mlir::Value fallbackLb = d < allLower.size() ? allLower[d] : mlir::Value{};
    mlir::Value lb = selectByOuter(b, loc, outerCast, concat.lbsByIdx, d - 1, fallbackLb);
    if (!lb) lb = one;
    extents.push_back(ext);
    lbs.push_back(lb);
    subs.push_back(std::make_tuple(lb, upperIndex(b, loc, lb, ext), one));
  }
  mlir::Value shape;
  if (llvm::all_of(lbs, [](mlir::Value v) {
        auto c = constIntForwarded(v);
        return c && *c == 1;
      })) {
    shape = b.create<fir::ShapeOp>(loc, extents).getResult();
  } else {
    llvm::SmallVector<mlir::Value, 8> pairs;
    for (size_t d = 0; d < extents.size(); ++d) {
      mlir::Value lb = d < lbs.size() && lbs[d] ? lbs[d] : one;
      pairs.push_back(lb);
      pairs.push_back(extents[d]);
    }
    shape = b.create<fir::ShapeShiftOp>(
                 loc, fir::ShapeShiftType::get(b.getContext(), static_cast<unsigned>(extents.size())), pairs)
                .getResult();
  }
  mlir::Type innerEle = loadBox.getEleTy();
  if (auto pt = mlir::dyn_cast<fir::PointerType>(innerEle))
    innerEle = pt.getEleTy();
  else if (auto ht = mlir::dyn_cast<fir::HeapType>(innerEle))
    innerEle = ht.getEleTy();
  auto sliceBoxTy = fir::BoxType::get(innerEle);
  mlir::Value sliceBox = b.create<hlfir::DesignateOp>(loc, sliceBoxTy, decl.getResult(0), llvm::StringRef{},
                                                      mlir::Value{}, subs, mlir::ValueRange{}, std::optional<bool>{},
                                                      shape, mlir::ValueRange{}, fir::FortranVariableFlagsAttr{})
                             .getResult();
  if (sliceBox.getType() != loadBoxTy) sliceBox = b.create<fir::ConvertOp>(loc, loadBoxTy, sliceBox).getResult();
  return sliceBox;
}

/// Answer ``SIZE`` / ``LBOUND`` queries (``fir.box_dims`` with a constant dim) on a slice box with the extents it
/// was built from and the target's lower bounds.  A runtime-selected extent keeps ``fir.box_dims`` from folding,
/// and the bridge would render it as the concat's own extent symbol, which nothing defines.
void answerShapeQueries(mlir::OpBuilder& b, mlir::Value sliceBox, llvm::ArrayRef<mlir::Value> extents,
                        llvm::ArrayRef<mlir::Value> lbs) {
  llvm::SmallVector<mlir::Value, 4> boxes{sliceBox};
  for (size_t i = 0; i < boxes.size(); ++i)
    for (auto* u : llvm::make_early_inc_range(boxes[i].getUsers())) {
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
        boxes.push_back(cv.getResult());
        continue;
      }
      auto bd = mlir::dyn_cast<fir::BoxDimsOp>(u);
      auto dim = bd ? foldConstIntMinimal(bd.getDim()) : std::nullopt;
      if (!dim || *dim < 0 || static_cast<size_t>(*dim) >= extents.size()) continue;
      mlir::OpBuilder::InsertionGuard const g(b);
      b.setInsertionPoint(bd);
      mlir::Value lb = *dim < lbs.size() && lbs[*dim] ? lbs[*dim] : mlir::Value{};
      if (!lb) lb = b.create<mlir::arith::ConstantOp>(bd.getLoc(), b.getIndexAttr(1)).getResult();
      bd.getResult(0).replaceAllUsesWith(lb);
      bd.getResult(1).replaceAllUsesWith(extents[*dim]);
      if (bd.getResult(2).use_empty()) bd.erase();
    }
}

/// Replace every box load of ``q(idx)%member`` with a slice box of the gather
/// buffer (``concat(idx, ...)``).  Element designates, shape queries and reboxes
/// over that box then all read the concat; the now-dead load / member-slot /
/// element-designate chain is swept by ``eraseDeadAosChain``.  Reads reach the
/// slot directly or behind a re-``hlfir.declare`` / ``fir.rebox`` / ``fir.embox`` /
/// ``fir.convert`` alias the fresh flang IR interposes -- follow those forward.
unsigned rewriteAllAccesses(mlir::OpBuilder& b, Candidate& cand,
                            const llvm::DenseMap<llvm::StringRef, Concat>& concatByMember) {
  unsigned rewritten = 0;
  llvm::SmallVector<hlfir::DesignateOp, 8> elemDesignates;
  llvm::SmallVector<mlir::Value, 4> aliasRoots{cand.aosDecl.getResult(0), cand.aosDecl.getResult(1)};
  llvm::SmallPtrSet<mlir::Operation*, 8> seenAlias;
  for (size_t ai = 0; ai < aliasRoots.size(); ++ai) {
    mlir::Value const root = aliasRoots[ai];
    if (!root) continue;
    for (auto* u : root.getUsers()) {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
        if (dg.getIndices().size() == 1) elemDesignates.push_back(dg);
      } else if (auto rd = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        if (seenAlias.insert(rd).second) {
          aliasRoots.push_back(rd.getResult(0));
          aliasRoots.push_back(rd.getResult(1));
        }
      } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(u)) {
        if (seenAlias.insert(rb).second) aliasRoots.push_back(rb.getResult());
      } else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(u)) {
        if (seenAlias.insert(eb).second) aliasRoots.push_back(eb.getResult());
      } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
        if (seenAlias.insert(cv).second) aliasRoots.push_back(cv.getResult());
      }
    }
  }
  for (auto elemDg : elemDesignates) {
    mlir::Value const outerIdx = elemDg.getIndices()[0];
    llvm::SmallVector<hlfir::DesignateOp, 4> memberDgs;
    for (auto* u : elemDg.getResult().getUsers())
      if (auto md = mlir::dyn_cast<hlfir::DesignateOp>(u)) memberDgs.push_back(md);
    for (auto memberDg : memberDgs) {
      auto memberOpt = memberDg.getComponent();
      if (!memberOpt.has_value()) continue;
      auto memberName = memberOpt->getValue();
      auto it = concatByMember.find(memberName);
      if (it == concatByMember.end()) continue;
      llvm::SmallVector<fir::LoadOp, 4> loads;
      for (auto* u : memberDg.getResult().getUsers())
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) loads.push_back(ld);
      for (auto load : loads) {
        // Step 1: rewrite the element designates (scalar) reached through the box
        // load -- directly or behind a ``fir.box_addr`` / ``fir.rebox`` /
        // ``fir.convert`` reinterpret -- to direct designates over the concat.
        // Scalar subscripts keep loop bounds and conditions (interstate edges)
        // range-free, so element-only kernels (Graupel ``q``) need no view.
        llvm::SmallVector<hlfir::DesignateOp, 4> innerDgs;
        llvm::SmallVector<mlir::Operation*, 8> peelOps;
        llvm::SmallVector<mlir::Value, 4> boxVals{load.getResult()};
        llvm::SmallPtrSet<mlir::Operation*, 8> seenBox;
        for (size_t bi = 0; bi < boxVals.size(); ++bi)
          for (auto* u : boxVals[bi].getUsers()) {
            if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
              innerDgs.push_back(dg);
            } else if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(u)) {
              if (seenBox.insert(ba).second) {
                boxVals.push_back(ba.getResult());
                peelOps.push_back(ba);
              }
            } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(u)) {
              if (seenBox.insert(rb).second) {
                boxVals.push_back(rb.getResult());
                peelOps.push_back(rb);
              }
            } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
              if (seenBox.insert(cv).second) {
                boxVals.push_back(cv.getResult());
                peelOps.push_back(cv);
              }
            }
          }
        for (auto innerDg : innerDgs) {
          rewriteAccess(b, innerDg, outerIdx, it->second.decl);
          innerDg.erase();
          rewritten++;
        }
        // Erase the now-dead reinterpret chain (innermost first) so the load's
        // surviving users are only genuine whole-box uses.
        for (int pi = static_cast<int>(peelOps.size()) - 1; pi >= 0; --pi)
          if (peelOps[pi]->use_empty()) peelOps[pi]->erase();
        // Step 2: any surviving whole-box use -- a ``fir.box_dims`` shape query or
        // a whole-array rebox/pass -- cannot be an element designate, so re-point
        // it at a concat slice box.  Element-only loads are use-empty here, so no
        // range view is created for them (keeps Graupel ``q`` conditions scalar).
        if (!load.getResult().use_empty()) {
          b.setInsertionPointAfter(load);
          llvm::SmallVector<mlir::Value, 4> extents;
          llvm::SmallVector<mlir::Value, 4> lbs;
          mlir::Value const sliceBox =
              buildConcatSliceBox(b, load.getLoc(), it->second, outerIdx, load.getResult().getType(), extents, lbs);
          if (sliceBox) {
            load.getResult().replaceAllUsesWith(sliceBox);
            answerShapeQueries(b, sliceBox, extents, lbs);
            rewritten++;
          }
        }
      }
    }
  }
  return rewritten;
}

/// After the gather replaces every read with a concat slice box and the copy-in
/// erases the rebind stores, the AoS pointer array's designate / load / box
/// chain is dead.  Sweep the use-less VALUE-producing ops in the forest rooted at
/// the AoS declare so the lowered SDFG never mints the flattened
/// ``<aos>_<member>`` symbol those dead designates would surface.  Side-effecting
/// stores (no results, so trivially ``use_empty``) are skipped -- the copy-in
/// already erased the rebinds, and sweeping a store would double-free it.
void eraseDeadAosChain(Candidate& cand) {
  llvm::SmallPtrSet<mlir::Operation*, 32> seen;
  llvm::SmallVector<mlir::Operation*, 32> forest{cand.aosDecl.getOperation()};
  seen.insert(cand.aosDecl.getOperation());
  llvm::SmallVector<mlir::Value, 8> roots{cand.aosDecl.getResult(0), cand.aosDecl.getResult(1)};
  for (size_t i = 0; i < roots.size(); ++i) {
    if (!roots[i]) continue;
    for (auto* u : roots[i].getUsers())
      if (seen.insert(u).second) {
        forest.push_back(u);
        for (auto res : u->getResults()) roots.push_back(res);
      }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto*& op : forest)
      if (op && op->getNumResults() > 0 && op->use_empty()) {
        op->erase();
        op = nullptr;
        changed = true;
      }
  }
}

// --------------------------------------------------------------------------
// Direct accesses to a rebind target while its alias lives in the concat.
// --------------------------------------------------------------------------

/// Where one rebind's alias is live: from the rebind out through the enclosing ``IF`` then-blocks toward the AoS's
/// own block (ICON ``IF (PRESENT(recv1_dp)) ... recv_dp(1)%p => recv1_dp``), so the copy-out after the exchange loop
/// sees the loop's writes.  ``levels[k]`` holds a block of the chain and the op in it the window starts after: the
/// rebind, then each enclosing ``fir.if``.
struct LiveScope {
  llvm::SmallVector<std::pair<mlir::Block*, mlir::Operation*>, 4> levels;
  /// The conditions of the ``fir.if`` ops the scope left; the copy-out runs under their conjunction.
  llvm::SmallVector<mlir::Value, 4> guards;
};

/// True when ``v`` is in scope at the end of ``block``.
bool availableAtEnd(mlir::Value v, mlir::Block* block) {
  mlir::Block* def = v.getParentBlock();
  return def == block || def->findAncestorOpInBlock(*block->getParentOp()) != nullptr;
}

/// True when the guard is in scope at the end of ``block`` or its pure defining op can be cloned there.
bool guardAvailableAtEnd(mlir::Value guard, mlir::Block* block) {
  if (availableAtEnd(guard, block)) return true;
  auto* def = guard.getDefiningOp();
  if (!def || !mlir::isMemoryEffectFree(def)) return false;
  return llvm::all_of(def->getOperands(), [&](mlir::Value o) { return availableAtEnd(o, block); });
}

/// Leave the rebind's block through enclosing ``fir.if`` then-regions while still inside the AoS's block and while
/// the copy loop's operands and the guards stay in scope.
LiveScope liveScope(Rebind& r, mlir::Block* aosBlock, const InnerShape& shape) {
  LiveScope s;
  s.levels.push_back({r.store->getBlock(), r.store.getOperation()});
  auto inScope = [&](mlir::Block* block, llvm::ArrayRef<mlir::Value> guards) {
    llvm::SmallVector<mlir::Value, 8> vals{r.targetDecl.getResult(0), r.targetDecl.getResult(1), shape.boxSource};
    vals.append(shape.extentVals.begin(), shape.extentVals.end());
    vals.append(shape.lbVals.begin(), shape.lbVals.end());
    return llvm::all_of(vals, [&](mlir::Value v) { return !v || availableAtEnd(v, block); }) &&
           llvm::all_of(guards, [&](mlir::Value g) { return guardAvailableAtEnd(g, block); });
  };
  while (s.levels.back().first != aosBlock) {
    mlir::Block* block = s.levels.back().first;
    auto ifOp = mlir::dyn_cast_or_null<fir::IfOp>(block->getParentOp());
    if (!ifOp || block->getParent() != &ifOp.getThenRegion() || !aosBlock->findAncestorOpInBlock(*ifOp)) break;
    llvm::SmallVector<mlir::Value, 4> guards(s.guards);
    guards.push_back(ifOp.getCondition());
    if (!inScope(ifOp->getBlock(), guards)) break;
    s.guards = std::move(guards);
    s.levels.push_back({ifOp->getBlock(), ifOp.getOperation()});
  }
  return s;
}

/// The accesses to one rebind's target between the rebind and its copy-out, the window in which the concat holds
/// the live values.
struct TargetWindow {
  /// Element designates ``target(i, j)``, redirected to ``concat(c, i, j)``.
  llvm::SmallVector<hlfir::DesignateOp, 8> elements;
  /// Any other access; the concat and the target are synchronised around it.
  llvm::SmallVector<mlir::Operation*, 4> others;
  /// Accesses that neither redirect nor synchronisation can serve.
  llvm::SmallVector<mlir::Operation*, 2> unsupported;
};

/// True when a designate selects one element by scalar subscripts alone: no section, component or substring.
bool isElementDesignate(hlfir::DesignateOp dg) {
  if (dg.getComponent().has_value() || !dg.getTypeparams().empty()) return false;
  for (bool const triplet : dg.getIsTriplet())
    if (triplet) return false;
  return mlir::isa<fir::ReferenceType>(dg.getResult().getType());
}

/// True when the declare maps Fortran subscripts one-to-one to the concat's 1-based inner subscripts, i.e. it has
/// no lower-bound shift.
bool hasUnitLowerBounds(hlfir::DeclareOp decl) {
  mlir::Value const shape = decl.getShape();
  return !shape || mlir::isa_and_nonnull<fir::ShapeOp>(shape.getDefiningOp());
}

/// Collect the accesses to ``r.targetDecl`` that follow the rebind in any level of its live scope, looking through
/// the re-declares, reboxes and converts that alias it (an inlined callee's dummy argument).  Call BEFORE the store
/// is erased; ``clipTargetWindow`` later drops the accesses past the copy-out.
TargetWindow collectTargetWindow(const Rebind& r, const LiveScope& scope) {
  TargetWindow w;
  auto inWindow = [&](mlir::Operation* user) {
    return llvm::any_of(scope.levels, [&](const auto& level) {
      auto* anc = level.first->findAncestorOpInBlock(*user);
      return anc && level.second->isBeforeInBlock(anc);
    });
  };
  llvm::SmallVector<mlir::Value, 8> roots;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  // Whether an element designate on ``root`` subscripts like the target: every alias on the way must keep its
  // lower bounds.
  llvm::DenseMap<mlir::Value, bool> unitBounds;
  auto addRoots = [&](mlir::Operation* op, bool unit) {
    for (auto res : op->getResults()) {
      roots.push_back(res);
      unitBounds[res] = unit;
    }
  };
  addRoots(r.targetDecl, hasUnitLowerBounds(r.targetDecl));
  for (auto root : roots) {
    bool const unit = unitBounds[root];
    for (auto* u : root.getUsers()) {
      if (auto rd = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        if (seen.insert(rd).second) addRoots(rd, unit && hasUnitLowerBounds(rd));
      } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(u)) {
        if (seen.insert(rb).second) addRoots(rb, unit && !rb.getShape() && !rb.getSlice());
      } else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(u)) {
        if (seen.insert(eb).second) addRoots(eb, unit && !eb.getSlice());
      } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
        if (seen.insert(cv).second) addRoots(cv, unit);
      } else if (!inWindow(u) || mlir::isa<fir::BoxDimsOp>(u)) {
        continue;  // outside the window, or a shape query: it never touches the data
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
        if (dg.getMemref() != root) continue;  // a subscript operand, not the designated array
        if (isElementDesignate(dg) && unit)
          w.elements.push_back(dg);
        else
          w.unsupported.push_back(dg);  // a section aliases the target past this op
      } else if (seen.insert(u).second) {
        w.others.push_back(u);
      }
    }
  }
  return w;
}

/// Drop the window's accesses that follow ``end`` in ``block``: after the copy-out the target holds the values.
void clipTargetWindow(TargetWindow& w, mlir::Block* block, mlir::Operation* end) {
  auto after = [&](mlir::Operation* op) {
    auto* anc = block->findAncestorOpInBlock(*op);
    return anc && end->isBeforeInBlock(anc);
  };
  llvm::erase_if(w.elements, [&](hlfir::DesignateOp dg) { return after(dg); });
  llvm::erase_if(w.others, after);
  llvm::erase_if(w.unsupported, after);
}

/// The last op of the scope's outermost block that uses ``concatDecl``: the copy-out goes right after it, before a
/// later inlined exchange can touch the same target.
mlir::Operation* lastConcatUse(const LiveScope& scope, hlfir::DeclareOp concatDecl) {
  mlir::Block* block = scope.levels.back().first;
  mlir::Operation* last = scope.levels.back().second;
  for (auto res : concatDecl->getResults())
    for (auto* user : res.getUsers())
      if (auto* anc = block->findAncestorOpInBlock(*user); anc && last->isBeforeInBlock(anc)) last = anc;
  return last;
}

/// Copy the concat back before ``at`` on the paths where the rebind is still live.  Every entry in
/// ``superseding`` is a later rebind's guard conjunction: its execution revokes this rebind's copy-out.
void emitCopyOutAt(mlir::OpBuilder& b, mlir::Location loc, mlir::Operation* at, hlfir::DeclareOp concatDecl,
                   const Rebind& r, const InnerShape& shape, llvm::ArrayRef<mlir::Value> guards,
                   llvm::ArrayRef<const LiveScope*> superseding = {}, bool commonConcatDomain = false) {
  if (guards.empty() && superseding.empty()) {
    emitCopyLoop(b, loc, at, concatDecl, r.outerIdx, r.targetDecl, shape, /*directionCopyIn=*/false,
                 commonConcatDomain);
    return;
  }
  mlir::OpBuilder::InsertionGuard const g(b);
  b.setInsertionPoint(at);
  auto materialize = [&](mlir::Value guard) -> mlir::Value {
    if (availableAtEnd(guard, at->getBlock())) return guard;
    return b.clone(*guard.getDefiningOp())->getResult(mlir::cast<mlir::OpResult>(guard).getResultNumber());
  };
  auto conjunction = [&](llvm::ArrayRef<mlir::Value> terms) {
    mlir::Value cond;
    for (auto guard : terms) {
      mlir::Value const v = materialize(guard);
      cond = cond ? b.create<mlir::arith::AndIOp>(loc, cond, v).getResult() : v;
    }
    return cond;
  };
  mlir::Value cond = conjunction(guards);
  for (const LiveScope* later : superseding) {
    mlir::Value const yes = b.create<mlir::arith::ConstantIntOp>(loc, b.getI1Type(), 1);
    mlir::Value const notLater = b.create<mlir::arith::XOrIOp>(loc, conjunction(later->guards), yes);
    cond = cond ? b.create<mlir::arith::AndIOp>(loc, cond, notLater).getResult() : notLater;
  }
  auto ifOp = b.create<fir::IfOp>(loc, cond, /*withElseRegion=*/false);
  mlir::Block& then = ifOp.getThenRegion().front();
  if (then.empty() || !then.back().hasTrait<mlir::OpTrait::IsTerminator>()) {
    b.setInsertionPointToEnd(&then);
    b.create<fir::ResultOp>(loc);
  }
  emitCopyLoop(b, loc, then.getTerminator(), concatDecl, r.outerIdx, r.targetDecl, shape, /*directionCopyIn=*/false,
               commonConcatDomain);
}

/// Copy the concat back right after ``last``.
void emitCopyOut(mlir::OpBuilder& b, const LiveScope& scope, mlir::Operation* last, hlfir::DeclareOp concatDecl,
                 const Rebind& r, const InnerShape& shape, llvm::ArrayRef<const LiveScope*> superseding = {}) {
  mlir::Operation* at = last->getNextNode();
  emitCopyOutAt(b, at->getLoc(), at, concatDecl, r, shape, scope.guards, superseding,
                /*commonConcatDomain=*/true);
}

/// Redirect and synchronise the window's accesses to the concat.  Call after the copy-in is emitted and before the
/// final copy-out is.
void applyTargetWindow(mlir::OpBuilder& b, const Rebind& r, const TargetWindow& w, hlfir::DeclareOp concatDecl,
                       const InnerShape& shape) {
  for (auto dg : w.elements) {
    mlir::OpBuilder::InsertionGuard const g(b);
    b.setInsertionPoint(dg);
    auto outer = b.create<mlir::arith::ConstantOp>(dg.getLoc(), b.getIndexAttr(r.outerIdx)).getResult();
    rewriteAccess(b, dg, outer, concatDecl);
    dg.erase();
  }
  for (auto* op : w.others) {
    // The op reads and may write the target itself: bring the target up to date first, the concat after.
    emitCopyLoop(b, op->getLoc(), op, concatDecl, r.outerIdx, r.targetDecl, shape, /*directionCopyIn=*/false);
    if (auto* next = op->getNextNode())
      emitCopyLoop(b, op->getLoc(), next, concatDecl, r.outerIdx, r.targetDecl, shape, /*directionCopyIn=*/true);
  }
}

// --------------------------------------------------------------------------
// Pass.
// --------------------------------------------------------------------------

struct LiftAosPointerRecordsPass
    : public mlir::PassWrapper<LiftAosPointerRecordsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LiftAosPointerRecordsPass)

  llvm::StringRef getArgument() const final { return "hlfir-lift-aos-pointer-records"; }
  llvm::StringRef getDescription() const final {
    return "Lift AoS-of-records-with-pointer-only members to flat per-"
           "member concatenation transients with copy-in / copy-out.";
  }

  void runOnOperation() override {
    auto module = getOperation();
    for (auto func : llvm::make_early_inc_range(module.getOps<mlir::func::FuncOp>())) {
      if (!processFunction(func)) {
        signalPassFailure();
        return;
      }
    }
  }

  static bool processFunction(mlir::func::FuncOp func) {
    llvm::SmallVector<Candidate, 2> cands;
    func.walk([&](hlfir::DeclareOp d) {
      if (auto c = matchCandidate(d)) cands.push_back(*c);
    });
    int allocId = 0;
    for (auto& c : cands)
      if (!processCandidate(func, c, allocId)) return false;
    return true;
  }

  static bool processCandidate(mlir::func::FuncOp func, Candidate& cand, int& allocId) {
    llvm::SmallVector<Rebind, 8> rebinds;
    func.walk([&](fir::StoreOp store) {
      if (auto r = matchRebindStore(store, cand)) rebinds.push_back(*r);
    });
    // A rebind to an absent OPTIONAL actual sits in a dead ``IF (PRESENT(...))`` branch
    // (ICON ``recv3_dp`` in a two-field exchange); its extents exist nowhere, so drop it.
    llvm::erase_if(rebinds, [](Rebind& r) {
      if (!isAbsentTarget(r.targetDecl)) return false;
      r.store.erase();
      return true;
    });
    for (auto& r : rebinds) {
      if (!r.partial) continue;
      r.store->emitError("hlfir-lift-aos-pointer-records: member ``" + r.memberName + "`` of an element of ``" +
                         cand.aosDecl.getUniqName().str() + "`` is pointed at a section of ``" +
                         r.targetDecl.getUniqName().str() +
                         "``, which is unsupported: point it at the whole array, with lower bounds 1");
      return false;
    }
    if (rebinds.empty()) {
      // A matched AoS-of-pointer-records with NO rebinds is DEAD exchange
      // scaffolding: ICON ``recv_sp`` when ``nfields_sp`` folds to 0 (no
      // single-precision fields this config) is allocated but never rebound.
      // After ``hlfir-inline-all`` folds the exchange worker into the caller,
      // its ``recv_sp(k)%p`` reads survive as 0-trip-loop bodies (dead, never
      // executed) -- so the AoS declare is NOT ``use_empty`` and cannot simply
      // be erased.  Those dead accesses still emit ``<name>_p`` SDFG access
      // nodes, so the flat transient MUST be registered here -- otherwise
      // ``hlfir-flatten-structs`` mints a broken ``recv_sp_p`` companion for the
      // unsupported AoS-of-pointer shape and ``prune_unused_arrays`` KeyErrors
      // on the dangling access.  With no rebind target to derive the
      // assumed-shape inner extents from, size each member concat to a size-1
      // placeholder from the member box TYPE (``innerShapeFromMemberBox``); the
      // accesses are all dead, so the placeholder is never touched and
      // ``prune_unused_arrays`` then drops the whole concat as unused.
      mlir::OpBuilder b(func.getContext());
      llvm::DenseMap<llvm::StringRef, Concat> concatByMember;
      mlir::Operation* insertAfter = cand.aosDecl.getOperation();
      for (auto& spec : cand.members) {
        auto s = innerShapeFromMemberBox(spec.boxTy);
        if (!s) break;
        auto concat = createConcatStorage(b, func.getLoc(), func, cand, spec, {*s}, {1}, insertAfter, allocId++);
        if (!concat) break;
        insertAfter = concat->decl.getOperation();
        concatByMember[llvm::StringRef(spec.name)] = std::move(*concat);
      }
      if (concatByMember.size() == cand.members.size()) rewriteAllAccesses(b, cand, concatByMember);
      eraseDeadAosChain(cand);
      return true;
    }

    // DYNAMIC-extent AoS (matchCandidate couldn't fold the outer extent): size
    // the concat by the max 1-based rebind index -- the rebinds are the static
    // ``recv1_sp .. recvM_sp`` slots and the exchange loop index is bounded by
    // ``nfields_sp <= M``, so a static ``(M, inner)`` concat covers every access.
    if (cand.dynamicExtent) {
      int64_t maxIdx = 0;
      for (auto& r : rebinds) maxIdx = std::max<int64_t>(maxIdx, r.outerIdx);
      // The concat's outer dim carries the AoS's own lb, so it must cover
      // ``maxIdx - lb + 1`` records.  A runtime lb with no outer extent on the
      // declare falls back to ``maxIdx + 1`` (safe for any lb >= 0).
      if (!cand.outerLb)
        cand.N = std::max<int64_t>(1, maxIdx - cand.outerLbStatic + 1);
      else
        cand.N = maxIdx + 1;
    }

    // Stamp the recognition attribute on the function unconditionally
    // -- this surfaces the matched candidates to debug tools and the
    // test suite regardless of whether materialisation runs (the
    // materialiser bails when shapes can't fold to static integers).
    {
      auto* ctx = func.getContext();
      std::string const key = ("hlfir.aos_ptr_records." + cand.aosDecl.getUniqName().str());
      llvm::SmallVector<mlir::Attribute, 8> entries;
      for (auto& r : rebinds) {
        llvm::SmallVector<mlir::NamedAttribute, 3> kv;
        kv.push_back(
            {mlir::StringAttr::get(ctx, "outer"), mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 64), r.outerIdx)});
        kv.push_back({mlir::StringAttr::get(ctx, "member"), mlir::StringAttr::get(ctx, r.memberName)});
        kv.push_back(
            {mlir::StringAttr::get(ctx, "target"), mlir::StringAttr::get(ctx, r.targetDecl.getUniqName().str())});
        entries.push_back(mlir::DictionaryAttr::get(ctx, kv));
      }
      func->setAttr(key, mlir::ArrayAttr::get(ctx, entries));
    }

    // Gather path: materialise a flat ``(N, inner...)`` concat transient and copy
    // each rebind target in / out, rewriting accesses to index it.  Required when a
    // read index is a runtime value (no single target to alias) -- e.g. a
    // runtime-indexed select over the rebound pointers.
    // Each rebind target's own inner shape.  Targets of one member may differ in
    // extent (ICON ``recv_dp``: ``w`` has nlev+1 levels, ``z_dwdz_dd`` fewer), so the
    // concat takes the largest per dim and every copy uses its own target's shape.
    llvm::SmallVector<InnerShape, 8> rebindShapes;
    llvm::DenseMap<llvm::StringRef, llvm::SmallVector<size_t, 4>> rebindsByMember;
    for (size_t i = 0; i < rebinds.size(); ++i) {
      auto s = innerShapeFromTargetDecl(rebinds[i].targetDecl);
      if (!s) return true;
      auto& same = rebindsByMember[llvm::StringRef(rebinds[i].memberName)];
      if (!same.empty() && rebindShapes[same.front()].shape.size() != s->shape.size()) return true;
      same.push_back(i);
      rebindShapes.push_back(*s);
    }

    mlir::OpBuilder b(func.getContext());
    // Find the latest declare that contributes a shape extent we depend
    // on, so the concat declare is inserted in a position that sees
    // every required SSA value.  At minimum the AoS declare itself
    // must be visible (so its uniq_name is in scope for our derived
    // name).  Targets dominated by their hlfir.declare ops feed the
    // concat's per-dim extents.
    mlir::Operation* insertAfter = cand.aosDecl.getOperation();
    auto pushDep = [&](mlir::Value v) {
      if (!v) return;
      auto* def = v.getDefiningOp();
      if (!def) return;
      // A value of an enclosing block dominates the whole AoS block already.
      if (def->getBlock() == insertAfter->getBlock() && insertAfter->isBeforeInBlock(def)) insertAfter = def;
    };
    for (auto& shape : rebindShapes) {
      for (auto v : shape.extentVals) pushDep(v);
      for (auto v : shape.lbVals) pushDep(v);
      pushDep(shape.boxSource);
    }
    pushDep(cand.outerLb);
    pushDep(cand.outerExtentVal);
    // Per-rebind: also account for the target declare itself, which is
    // the SSA producer of any box-source the copy loops will read.
    for (auto& r : rebinds) {
      pushDep(r.targetDecl.getResult(0));
      pushDep(r.targetDecl.getResult(1));
    }
    llvm::DenseMap<llvm::StringRef, Concat> concatByMember;
    for (auto& spec : cand.members) {
      auto memberKey = llvm::StringRef(spec.name);
      auto rIt = rebindsByMember.find(memberKey);
      if (rIt == rebindsByMember.end()) continue;  // member never rebound
      llvm::SmallVector<InnerShape, 4> shapes;
      llvm::SmallVector<int64_t, 4> outerIdxs;
      for (size_t i : rIt->second) {
        shapes.push_back(rebindShapes[i]);
        outerIdxs.push_back(rebinds[i].outerIdx);
      }
      auto concat = createConcatStorage(b, func.getLoc(), func, cand, spec, shapes, outerIdxs, insertAfter, allocId++);
      if (!concat) return true;
      insertAfter = concat->decl.getOperation();
      concatByMember[memberKey] = std::move(*concat);
    }

    // Copy-in at each rebind; the store goes, so the pointer slot is no longer written.  The live scope and the
    // target window are taken first, while the store still marks where the alias starts.
    llvm::SmallVector<std::optional<LiveScope>, 4> scopes(rebinds.size());
    llvm::SmallVector<TargetWindow, 4> windows(rebinds.size());
    for (size_t i = 0; i < rebinds.size(); ++i) {
      auto& r = rebinds[i];
      if (concatByMember.find(r.memberName) == concatByMember.end()) continue;
      scopes[i] = liveScope(r, cand.aosDecl->getBlock(), rebindShapes[i]);
      windows[i] = collectTargetWindow(r, *scopes[i]);
    }

    // Same-slot rebinds share one concat slot.  Remember their structural order
    // before deleting the stores; a shape without a common ordered scope cannot
    // be given sound path-sensitive copy-out guards.
    llvm::SmallVector<llvm::SmallVector<char, 4>, 4> ordered(rebinds.size());
    for (auto& row : ordered) row.resize(rebinds.size(), false);
    for (size_t i = 0; i < rebinds.size(); ++i) {
      if (!scopes[i]) continue;
      auto* sink = scopes[i]->levels.back().first;
      for (size_t j = i + 1; j < rebinds.size(); ++j) {
        if (!scopes[j] || rebinds[i].memberName != rebinds[j].memberName || rebinds[i].outerIdx != rebinds[j].outerIdx)
          continue;
        auto* later = sink->findAncestorOpInBlock(*rebinds[j].store);
        bool const canOrder =
            scopes[j]->levels.back().first == sink && later && scopes[i]->levels.back().second->isBeforeInBlock(later);
        if (!canOrder) {
          rebinds[j].store->emitError("hlfir-lift-aos-pointer-records: cannot order same-slot rebinds of ``" +
                                      cand.aosDecl.getUniqName().str() + "(" + std::to_string(rebinds[i].outerIdx) +
                                      ")%" + rebinds[i].memberName + "`` across their guard scopes");
          return false;
        }
        ordered[i][j] = true;
      }
    }

    for (size_t j = 0; j < rebinds.size(); ++j) {
      if (!scopes[j]) continue;
      auto& r = rebinds[j];
      auto it = concatByMember.find(r.memberName);
      // Flush every earlier target still live on this path before its concat
      // slot is overwritten by the later target's copy-in.
      for (size_t i = 0; i < j; ++i) {
        if (!ordered[i][j]) continue;
        llvm::SmallVector<const LiveScope*, 2> intervening;
        bool live = true;
        for (size_t k = i + 1; k < j; ++k) {
          if (!ordered[i][k] || !ordered[k][j]) continue;
          if (scopes[k]->guards.empty()) {
            live = false;
            break;
          }
          intervening.push_back(&*scopes[k]);
        }
        if (live)
          emitCopyOutAt(b, r.store.getLoc(), r.store, it->second.decl, rebinds[i], rebindShapes[i], scopes[i]->guards,
                        intervening);
      }
      emitCopyLoop(b, r.store.getLoc(), r.store, it->second.decl, r.outerIdx, r.targetDecl, rebindShapes[j],
                   /*directionCopyIn=*/true);
      scopes[j]->levels.front().second = r.store->getPrevNode();
      r.store.erase();
    }

    // Rewrite access chains.
    rewriteAllAccesses(b, cand, concatByMember);

    // The copy-out follows the last concat use in the scope's outermost block (ICON: after the exchange loop, and
    // before a later inlined exchange that rebinds the same field).  Anchors are taken before any copy-out exists.
    llvm::SmallVector<mlir::Operation*, 4> lastUse(rebinds.size(), nullptr);
    for (size_t i = 0; i < rebinds.size(); ++i)
      if (scopes[i]) lastUse[i] = lastConcatUse(*scopes[i], concatByMember.find(rebinds[i].memberName)->second.decl);

    // Between a rebind and its copy-out the concat holds the live values, so route the target's own accesses there.
    for (size_t i = 0; i < rebinds.size(); ++i) {
      if (!scopes[i]) continue;
      auto& r = rebinds[i];
      clipTargetWindow(windows[i], scopes[i]->levels.back().first, lastUse[i]);
      if (!windows[i].unsupported.empty()) {
        windows[i].unsupported.front()->emitError("hlfir-lift-aos-pointer-records: a section of the pointer target ``" +
                                                  r.targetDecl.getUniqName().str() + "`` is taken while ``" +
                                                  cand.aosDecl.getUniqName().str() + "(" + std::to_string(r.outerIdx) +
                                                  ")%" + r.memberName + "`` points at it; its values would be stale");
        return false;
      }
      applyTargetWindow(b, r, windows[i], concatByMember.find(r.memberName)->second.decl, rebindShapes[i]);
    }

    for (size_t i = 0; i < rebinds.size(); ++i) {
      if (!scopes[i]) continue;
      llvm::SmallVector<const LiveScope*, 2> superseding;
      bool live = true;
      for (size_t j = i + 1; j < rebinds.size(); ++j) {
        if (!ordered[i][j]) continue;
        if (scopes[j]->guards.empty()) {
          live = false;
          break;
        }
        superseding.push_back(&*scopes[j]);
      }
      if (live)
        emitCopyOut(b, *scopes[i], lastUse[i], concatByMember.find(rebinds[i].memberName)->second.decl, rebinds[i],
                    rebindShapes[i], superseding);
    }
    eraseDeadAosChain(cand);
    return true;
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLiftAosPointerRecordsPass() { return std::make_unique<LiftAosPointerRecordsPass>(); }

}  // namespace hlfir_bridge
