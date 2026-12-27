// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// LiftAllocArrayOfRecords.cpp  --  lift alloc-array-of-records struct members
// into direct accesses on the pointer-rebind target storage.
// ============================================================================
//
// Motivation:
//     Fortran pattern (canonical ICON shape, see
//     ``icon-artifacts/solve_nh/solve_nh_fake.f90:1576``):
//
//         type t_inner
//           real(kind=8), pointer, contiguous :: w(:, :, :)
//         end type t_inner
//         type t_outer
//           type(t_inner), allocatable :: items(:)   ! alloc-array of records
//         end type t_outer
//
//         type(t_outer) :: p_nh
//         real(kind=8), target :: storage(...)
//         allocate(p_nh%items(N))
//         do n = 1, N
//           p_nh%items(n)%w => storage(..., n)
//         end do
//         ! User code (with const or runtime element index ``jg``):
//         val = p_nh%items(jg)%w(jc, jk, jb)
//
//     FlattenStructs bails on ``box<heap|ptr<seq<? x record>>>`` members
//     because there's no static way to enumerate the alloc-array's
//     elements.  This pass closes the gap by exploiting a fundamental
//     fact: the runtime pointer rebinds inside the kernel bind each
//     element's pointer member to a slice of an existing storage array.
//     After those rebinds, ``p_nh%items(jg)%w(jc, jk, jb)`` is
//     observably equivalent to ``storage(jc, jk, jb, jg)`` (or some
//     other re-shaped slice access).
//
// What the pass does:
//
//     1. **Discovery**  --  walk for ``hlfir.designate %X{"<member>"}``
//        where the result's element type peels to
//        ``box<heap|ptr<seq<? x record>>>``.  Collect every distinct
//        ``(parent_decl, member_name)`` pair.
//
//     2. **Rebind tracking**  --  walk for ``fir.store %embox to
//        %dest`` where ``%dest`` is the per-element-pointer field
//        ``hlfir.designate (hlfir.designate (load
//        %parent_member))(%idx){"<inner>"}``. Parse the embox source (a
//        designate over an existing storage declare).  Record:
//           ``(parent_decl, member_name, element_idx_value, inner_member_name)
//             -> (storage_decl, slice_chain)``
//
//     3. **Access rewrite**  --  walk for ``fir.load %addr`` where
//        ``%addr`` is the same per-element-pointer field shape as in
//        Phase 2.  For each load of the box, find downstream
//        ``hlfir.designate %loaded_box (<access_indices>)`` ops.
//        Look up the matching rebind by tuple and replace the terminal
//        designate with a new designate over the storage parent that
//        merges the slice indices with the access indices.
//
//     4. **Cleanup**  --  erase the now-orphan setup ops:
//          * ``fir.call @_FortranAAllocatableAllocate / Deallocate``
//            whose first arg traces back to the parent member.
//          * The rebind ``fir.store`` ops (their target designates
//            have no remaining users).
//          * Walk the function once more to delete dead designate /
//            load / embox / fir.shape chains rooted in the parent
//            member.  Trust the canonicalizer that runs after this
//            pass to clean up anything we miss.
//
// Pipeline position:
//     After ``hlfir-inline-all`` (so inlined-callee element-alias
//     declares are visible) and BEFORE ``hlfir-flatten-structs`` (so
//     flatten sees clean top-level arrays after the lift).
//
// Uniformity contract:
//     Each element's inner pointer-member must be rebound (the
//     pattern requires the user to perform the rebind before any
//     access).  Non-uniform per-element shape is not statically
//     verified  --  trust the user-side contract.
//
// Out of scope:
//     - Multiple rebinds for the same `(idx, inner)` slot interleaved
//       with accesses: bail loudly with ``emitError``.
//     - Whole-AoS copies (``a = p%items``): hard-fail in validation.
//     - Reallocate-in-kernel of the alloc-array: hard-fail (the
//       discovery's allocate-site check rejects multi-allocate).
// ============================================================================

#include "bridge/trace_utils.h"  // limits::kAliasMemrefWalkDepth
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

// ``allocOrPtrArrayOfRecordsMember`` moved to ``bridge/trace_utils``
// (shared with ``hlfir-flatten-structs``; the two passes must agree).

// ---------------------------------------------------------------------------
// Per-(parent, member) lift state
// ---------------------------------------------------------------------------

/// A discovered ``(parent_decl, member_name)`` pair.  This is the
/// outer-struct slot we're lifting away.
struct LiftTarget {
  hlfir::DeclareOp parent;      // The struct holding the alloc-array member.
  std::string memberName;       // The member field name.
  fir::RecordType innerRecord;  // The element record type.
};

/// One rebind site: ``parent%member(idx)%inner_member => storage_chain``.
///
/// ``idx`` is the SSA value selecting the element (const or runtime).
/// ``sliceOp`` is the ``hlfir.designate`` op that produces the slice
/// of the parent storage, OR null if the bind target is the storage
/// declare itself (whole-array bind).
struct RebindInfo {
  fir::StoreOp storeOp;
  mlir::Value elemIdx;           // SSA value of the element index.
  std::string innerMemberName;   // The inner record's field name.
  hlfir::DeclareOp storageDecl;  // The backing storage declare.
  hlfir::DesignateOp sliceOp;    // Designate of the slice (may be null).
  // When the rebind store is inside a ``fir.do_loop`` whose induction
  // variable feeds ``elemIdx``, this rebind is a "wildcard"  --  it
  // symbolically establishes the equivalence
  //   ``parent%member(<I>)%inner === storage(<slice with I substituted>)``
  // for ANY value of ``I``.  Access sites with a runtime elemIdx
  // (not a constant, not the same SSA as any rebind's elemIdx) match
  // the wildcard rebind and substitute their own elemIdx for the
  // loop iter in the slice.
  bool isLoopIter = false;
  mlir::Value loopIterStorage;  // The alloca / declare that the
                                // loop counter writes into; used
                                // to identify slice scalars that
                                // reference the iter.
};

// ---------------------------------------------------------------------------
// Phase 1  --  Discovery
// ---------------------------------------------------------------------------

/// Walk a function and collect every distinct ``(parent_decl, member)``
/// pair where the member is alloc-array-of-records.
void discoverLiftTargets(mlir::func::FuncOp func, llvm::SmallVectorImpl<LiftTarget>& out) {
  llvm::StringMap<unsigned> seen;

  func.walk([&](hlfir::DesignateOp dg) {
    auto compAttr = dg.getComponentAttr();
    if (!compAttr) return;
    std::string const memberName = compAttr.str();

    auto resTy = dg.getResult().getType();
    mlir::Type peeled = resTy;
    if (auto rt = mlir::dyn_cast<fir::ReferenceType>(peeled)) peeled = rt.getEleTy();
    auto innerRec = allocOrPtrArrayOfRecordsMember(peeled);
    if (!innerRec) return;

    mlir::Value mr = dg.getMemref();
    hlfir::DeclareOp parentDecl;
    for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && mr; ++hops) {
      auto* def = mr.getDefiningOp();
      if (!def) break;
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
        parentDecl = d;
        break;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        mr = cv.getValue();
        continue;
      }
      if (auto bx = mlir::dyn_cast<fir::EmboxOp>(def)) {
        mr = bx.getMemref();
        continue;
      }
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
        mr = rb.getBox();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
        mr = ld.getMemref();
        continue;
      }
      break;
    }
    if (!parentDecl) return;

    std::string const key = std::to_string(reinterpret_cast<uintptr_t>(parentDecl.getOperation())) + "::" + memberName;
    auto [it, inserted] = seen.try_emplace(key, static_cast<unsigned>(out.size()));
    if (inserted) {
      LiftTarget t;
      t.parent = parentDecl;
      t.memberName = memberName;
      t.innerRecord = innerRec;
      out.push_back(std::move(t));
    }
  });
}

// ---------------------------------------------------------------------------
// Chain matching helpers
// ---------------------------------------------------------------------------

/// Match a value of the shape
///   ``hlfir.designate (load (hlfir.designate %parent{"<member>"})) (%idx)``
/// against a known ``(parent, member)`` pair.  On match, returns the
/// SSA value of the element index (``%idx``) AND the inner element-
/// selection designate op.  On non-match, returns ``{null, null}``.
struct ElemMatch {
  mlir::Value elemIdx;
  hlfir::DesignateOp elemDg;
};

ElemMatch matchElementSelect(mlir::Value v, hlfir::DeclareOp parent, llvm::StringRef memberName) {
  ElemMatch r{};
  // Peel through any intermediate ``hlfir.declare`` aliases  --  inlined
  // callees materialise these on per-element selections (e.g. the
  // inlined ``stuff`` alias declare between ``designate(elem_idx)``
  // and ``designate{"<inner>"}``).
  for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && v; ++hops) {
    auto* vd = v.getDefiningOp();
    if (!vd) return r;
    auto aliasDecl = mlir::dyn_cast<hlfir::DeclareOp>(vd);
    if (!aliasDecl) break;
    v = aliasDecl.getMemref();
  }
  auto* def = v.getDefiningOp();
  if (!def) return r;
  auto elemDg = mlir::dyn_cast<hlfir::DesignateOp>(def);
  if (!elemDg) return r;
  // Element-select designate: has no component name, takes a single
  // index operand.
  if (elemDg.getComponentAttr()) return r;
  auto idxs = elemDg.getIndices();
  if (idxs.size() != 1) return r;

  // The memref must trace back to load(designate %parent{"<member>"}).
  mlir::Value mr = elemDg.getMemref();
  for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && mr; ++hops) {
    auto* mdef = mr.getDefiningOp();
    if (!mdef) return r;
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(mdef)) {
      auto* ldef = ld.getMemref().getDefiningOp();
      if (auto memberDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(ldef)) {
        auto comp = memberDg.getComponentAttr();
        if (!comp || comp.str() != memberName.str()) return r;
        // Check the memberDg's memref is parent's result.
        if (memberDg.getMemref() != parent.getResult(0) && memberDg.getMemref() != parent.getResult(1)) return r;
        r.elemIdx = idxs[0];
        r.elemDg = elemDg;
        return r;
      }
      return r;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(mdef)) {
      mr = cv.getValue();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(mdef)) {
      mr = rb.getBox();
      continue;
    }
    return r;
  }
  return r;
}

/// Match ``hlfir.designate <elem_value>{"<inner_member>"}``.
/// Returns the inner-member designate op, or null.
hlfir::DesignateOp matchInnerMember(mlir::Value v) {
  auto* def = v.getDefiningOp();
  if (!def) return {};
  auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def);
  if (!dg) return {};
  if (!dg.getComponentAttr()) return {};
  return dg;
}

/// Walk an embox source value to find a (storage_decl, slice_op) pair.
/// Handles:
///   * ``fir.embox %slice`` where ``%slice = hlfir.designate %decl (...)``.
///   * ``fir.rebox %inner_box`` similarly.
std::pair<hlfir::DeclareOp, hlfir::DesignateOp> parseEmboxSource(mlir::Value emboxVal) {
  auto* def = emboxVal.getDefiningOp();
  while (def) {
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
      def = rb.getBox().getDefiningOp();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      def = cv.getValue().getDefiningOp();
      continue;
    }
    break;
  }
  auto embox = mlir::dyn_cast_or_null<fir::EmboxOp>(def);
  if (!embox) return {{}, {}};

  // The embox operand is typically ``fir.convert`` of the slice designate (the static
  // ``ref<array<2x3x2xf64>>`` slice is cast to the pointer's ``ref<array<?x?x?xf64>>``).
  mlir::Value src = embox.getMemref();
  for (int hops = 0; hops < limits::kConvertChainDepth && src; ++hops) {
    auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(src.getDefiningOp());
    if (!cv) break;
    src = cv.getValue();
  }
  auto* srcDef = src.getDefiningOp();
  if (!srcDef) return {{}, {}};

  // The embox source may be a designate of a storage declare, or the
  // declare itself.
  if (auto sliceDg = mlir::dyn_cast<hlfir::DesignateOp>(srcDef)) {
    // Walk the slice's memref back to the storage declare.
    mlir::Value mr = sliceDg.getMemref();
    for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && mr; ++hops) {
      auto* mdef = mr.getDefiningOp();
      if (!mdef) break;
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(mdef)) return {d, sliceDg};
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(mdef)) {
        mr = cv.getValue();
        continue;
      }
      break;
    }
    return {{}, {}};
  }
  if (auto declOp = mlir::dyn_cast<hlfir::DeclareOp>(srcDef)) return {declOp, hlfir::DesignateOp{}};
  return {{}, {}};
}

// ---------------------------------------------------------------------------
// Phase 2  --  Rebind tracking
// ---------------------------------------------------------------------------

/// True for the box of a disassociated pointer, as ``=> null()`` and NULLIFY store it.
bool isNullBox(mlir::Value v) {
  for (int hops = 0; hops < limits::kConvertChainDepth && v; ++hops) {
    auto* def = v.getDefiningOp();
    if (auto rb = mlir::dyn_cast_or_null<fir::ReboxOp>(def)) {
      v = rb.getBox();
    } else if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(def)) {
      v = cv.getValue();
    } else if (auto bx = mlir::dyn_cast_or_null<fir::EmboxOp>(def)) {
      v = bx.getMemref();
    } else {
      return mlir::isa_and_nonnull<fir::ZeroOp>(def);
    }
  }
  return false;
}

/// Walk a value back through ``fir.convert`` / ``fir.load`` peels and
/// return the underlying ``hlfir.declare`` (or ``fir.alloca``) memref
/// if the chain bottoms out at one, else null.  Used to identify when
/// an SSA value is "the loop counter alloca" so a rebind inside a
/// ``fir.do_loop`` can be recognised as a wildcard rebind.
mlir::Value traceToCounterAlloca(mlir::Value v) {
  for (int i = 0; i < limits::kConvertChainDepth && v; ++i) {
    auto* def = v.getDefiningOp();
    if (!def) return {};
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      return ld.getMemref();
    }
    return {};
  }
  return {};
}

/// True if ``storage`` is the DO variable of a loop around ``op``.
bool isLoopVariable(mlir::Operation* op, mlir::Value storage) {
  for (auto loop = op->getParentOfType<fir::DoLoopOp>(); loop; loop = loop->getParentOfType<fir::DoLoopOp>())
    for (auto store : loop.getBody()->getOps<fir::StoreOp>()) {
      if (store.getMemref() != storage) continue;
      mlir::Value value = store.getValue();
      if (auto cv = value.getDefiningOp<fir::ConvertOp>()) value = cv.getValue();
      auto arg = mlir::dyn_cast<mlir::BlockArgument>(value);
      if (arg && arg.getOwner() == loop.getBody()) return true;
    }
  return false;
}

/// Walk a function and collect every rebind store targeting an
/// inner-pointer-member of ``target.parent``'s alloc-array-of-records.
/// ``unknown`` collects the members that are also pointed somewhere this pass
/// cannot follow.
void collectRebinds(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& out,
                    llvm::SmallVectorImpl<std::string>& unknown) {
  func.walk([&](fir::StoreOp store) {
    // The dest must be the inner-member designate.
    auto destDg = matchInnerMember(store.getMemref());
    if (!destDg) return;

    // The dest's memref must be the element-select chain.
    auto em = matchElementSelect(destDg.getMemref(), target.parent, target.memberName);
    if (!em.elemDg) return;

    // The stored value must be an embox of a slice / declare.
    auto [storageDecl, sliceDg] = parseEmboxSource(store.getValue());
    if (!storageDecl) {
      if (!isNullBox(store.getValue())) unknown.push_back(destDg.getComponentAttr().str());
      return;
    }

    RebindInfo info;
    info.storeOp = store;
    info.elemIdx = em.elemIdx;
    info.innerMemberName = destDg.getComponentAttr().str();
    info.storageDecl = storageDecl;
    info.sliceOp = sliceDg;

    // Detect loop-iter rebind: the elemIdx traces back through
    // ``convert/load`` to the DO variable of a loop around the store.  Only
    // then is the rebind a TEMPLATE valid for any element index.
    if (auto counter = traceToCounterAlloca(em.elemIdx); counter && isLoopVariable(store, counter)) {
      info.isLoopIter = true;
      info.loopIterStorage = counter;
    }
    out.push_back(std::move(info));
  });
}

// ---------------------------------------------------------------------------
// Phase 3  --  Access rewrite
// ---------------------------------------------------------------------------

/// An element access through an inner member: which element of the records, and which member.
struct AccessMatch {
  mlir::Value elemIdx;
  std::string innerMemberName;
};

/// The value of an integer ``arith.constant``.
std::optional<int64_t> constantIndex(mlir::Value v) {
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>())
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return ia.getInt();
  return std::nullopt;
}

/// ``h%f(:)%p``, for diagnostics.
std::string spelling(const LiftTarget& target, llvm::StringRef innerMemberName) {
  hlfir::DeclareOp parent = target.parent;
  return "'" + extractName(parent.getUniqName().str()) + "%" + target.memberName + "(:)%" + innerMemberName.str() + "'";
}

/// Accesses are matched to a rebind by element and member name, not by control flow. So each member needs one rebind
/// per constant element, or a single one in a loop over the elements. Emits an error otherwise.
bool checkRebinds(const LiftTarget& target, llvm::ArrayRef<RebindInfo> rebinds, llvm::ArrayRef<std::string> unknown) {
  for (size_t i = 0; i < rebinds.size(); ++i) {
    const RebindInfo& r = rebinds[i];
    fir::StoreOp store = r.storeOp;
    if (llvm::is_contained(unknown, r.innerMemberName)) {
      store.emitError() << "hlfir-lift-alloc-array-of-records: " << spelling(target, r.innerMemberName)
                        << " is also pointed at a target this pass cannot follow";
      return false;
    }
    auto const elem = constantIndex(r.elemIdx);
    for (const RebindInfo& other : rebinds.take_front(i)) {
      if (other.innerMemberName != r.innerMemberName) continue;
      auto const otherElem = constantIndex(other.elemIdx);
      if (!r.loopIterStorage && !other.loopIterStorage && elem && otherElem && *elem != *otherElem) continue;
      store.emitError() << "hlfir-lift-alloc-array-of-records: " << spelling(target, r.innerMemberName)
                        << " is pointer-assigned several times for what may be one element, which is unsupported: "
                           "assign each element once, at a constant index, or all of them in one loop";
      return false;
    }
    if (!r.loopIterStorage || !r.sliceOp) continue;
    hlfir::DesignateOp slice = r.sliceOp;
    auto sliceIdxs = slice.getIndices();
    unsigned cursor = 0;
    for (bool const triplet : slice.getIsTriplet()) {
      if (!triplet && !constantIndex(sliceIdxs[cursor]) &&
          traceToCounterAlloca(sliceIdxs[cursor]) != r.loopIterStorage) {
        store.emitError() << "hlfir-lift-alloc-array-of-records: the target of " << spelling(target, r.innerMemberName)
                          << " has a subscript that is neither a constant nor the loop variable, which is unsupported";
        return false;
      }
      cursor += triplet ? 3 : 1;
    }
  }
  return true;
}

/// Try to look up a rebind matching ``(elemIdx, innerMemberName)``.
/// Idx matching is structural: same SSA value, OR same constant.
///
/// Returns the first matching rebind, or null on no match.
RebindInfo* findRebind(llvm::SmallVectorImpl<RebindInfo>& rebinds, mlir::Value elemIdx,
                       llvm::StringRef innerMemberName) {
  // Try same-value match first.
  for (auto& r : rebinds) {
    if (r.innerMemberName != innerMemberName.str()) continue;
    if (r.elemIdx == elemIdx) return &r;
  }
  // Constant-value fallback.
  std::optional<int64_t> needed;
  if (auto* def = elemIdx.getDefiningOp())
    if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) needed = ia.getInt();
  if (needed) {
    for (auto& r : rebinds) {
      if (r.innerMemberName != innerMemberName.str()) continue;
      if (auto* def = r.elemIdx.getDefiningOp())
        if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
          if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
            if (ia.getInt() == *needed) return &r;
    }
  }
  // Wildcard (loop-iter template) fallback  --  symbolic match.
  //
  // When a rebind is inside a ``fir.do_loop`` whose iter feeds the
  // rebind's elemIdx, the rebind establishes a symbolic template
  // ``parent%member(<I>)%inner === storage(<slice with I substituted>)``
  // for any element index ``I``.  Match on inner_member name alone
  // and let ``buildLiftedAccess`` substitute the access's elemIdx
  // into the slice's loop-iter-referencing scalar slots.
  for (auto& r : rebinds) {
    if (!r.isLoopIter) continue;
    if (r.innerMemberName != innerMemberName.str()) continue;
    return &r;
  }
  return nullptr;
}

/// Materialise an access through the lifted-out chain as a direct
/// designate over the rebind's storage parent.
///
/// Inputs:
///   * ``accessDg``  --  the user-side designate selecting one element
///     of the rebound pointer-array (e.g. ``%w_box(%c1, %c1)``).  Its
///     result type is ``ref<T>`` for some scalar T.
///   * ``rebind``  --  the matching rebind site.
///   * ``elemIdx``  --  the per-access element index value (matches the
///     rebind's same-element).
///
/// Returns a fresh ``hlfir::DesignateOp`` whose result has the SAME
/// type as ``accessDg`` and accesses the equivalent location in the
/// rebind's storage parent.  Insertion point is set immediately
/// before ``accessDg``.
///
/// Strategy: build new indices = ``rebind.sliceOp``'s scalar indices
/// PLUS ``accessDg``'s indices.  For example:
///   * rebind ``storage(:, :, jg)`` (slice = triplet, triplet, scalar=jg)
///   * access ``w_box(i, j)`` (indices = i, j)
///   * merged: ``storage(i, j, jg)``
///
/// The triplet entries in the slice get consumed by the access
/// indices (rebased by ``lo - 1`` if non-1, but for ``(:, :, jg)``
/// the lower bounds are 1, so no rebase).  Scalar entries pass
/// through verbatim from the slice.
mlir::Value buildLiftedAccess(mlir::OpBuilder& b, hlfir::DesignateOp accessDg, RebindInfo& rebind,
                              mlir::Value accessElemIdx) {
  auto loc = accessDg.getLoc();
  b.setInsertionPoint(accessDg);

  auto accessIdxs = accessDg.getIndices();
  llvm::SmallVector<mlir::Value, 6> newIdxs;

  // For a wildcard (loop-iter) rebind, the slice's scalar slot that
  // references the loop counter alloca gets substituted with the
  // access-site element index.  Helper: given a slice scalar value,
  // walk through ``fir.convert`` / ``fir.load`` to see if it traces
  // to the same counter alloca recorded on the rebind.  If yes,
  // return the access elemIdx (with a type-matching ``fir.convert``
  // if the slice slot's i64-ness disagrees with the access elemIdx).
  auto substIfLoopIter = [&](mlir::Value sliceScalar) -> mlir::Value {
    if (!rebind.isLoopIter) return sliceScalar;
    if (!rebind.loopIterStorage) return sliceScalar;
    if (auto traced = traceToCounterAlloca(sliceScalar)) {
      if (traced == rebind.loopIterStorage) {
        // Type-match: if the slice scalar is i64 and the access
        // elemIdx is i32 (or vice versa), insert a convert.
        if (accessElemIdx.getType() != sliceScalar.getType()) {
          return b.create<fir::ConvertOp>(loc, sliceScalar.getType(), accessElemIdx).getResult();
        }
        return accessElemIdx;
      }
    }
    // A constant defined inside the rebind's loop does not dominate the access.
    if (auto cst = sliceScalar.getDefiningOp<mlir::arith::ConstantOp>()) return b.clone(*cst)->getResult(0);
    return sliceScalar;
  };

  if (rebind.sliceOp) {
    auto sliceIdxs = rebind.sliceOp.getIndices();
    auto sliceTriplets = rebind.sliceOp.getIsTriplet();
    unsigned cursor = 0;
    unsigned accessCursor = 0;
    for (bool const sliceTriplet : sliceTriplets) {
      if (sliceTriplet) {
        // Triplet  --  consume one access index.  The access index is
        // 1-based into the VIEW; the storage index is
        // ``triplet_lo + (access - 1)``.  Every AoR slice rebind in the
        // corpus uses a unit lower bound (``storage(:, :, jg)``), so the
        // access index passes straight through.  A KNOWN non-unit lower
        // bound would need a ``+ (lo - 1)`` rebase that isn't emitted
        // here; rather than silently address the wrong element, bail so
        // the access falls back to hlfir-rewrite-pointer-assigns.  A
        // symbolic / unknown lower bound keeps the old unit assumption
        // (unchanged behaviour).
        if (accessCursor >= accessIdxs.size()) return {};  // Shape mismatch: bail.
        auto tripLo = traceConstInt(sliceIdxs[cursor]);
        if (tripLo && *tripLo != 1) return {};  // non-unit slice lower bound: unsupported, fall back.
        newIdxs.push_back(accessIdxs[accessCursor++]);
        cursor += 3;
      } else {
        // Scalar  --  pass through from the slice, unless this is
        // a wildcard rebind and the scalar references the loop
        // counter (in which case substitute access elemIdx).
        newIdxs.push_back(substIfLoopIter(sliceIdxs[cursor]));
        cursor += 1;
      }
    }
    // Any remaining access indices (shouldn't happen  --  the slice
    // should have one triplet per access index): bail.
    if (accessCursor != accessIdxs.size()) return {};
  } else {
    // Whole-array bind: storage parent is accessed directly with
    // the access indices.
    for (auto idx : accessIdxs) newIdxs.push_back(idx);
  }

  // Build the result designate over the storage parent.  Use the
  // short-form builder which handles all the operand-segment-sizes
  // and ``is_triplet`` attributes (all-false for an element-access
  // designate, which is what we always produce).
  auto declRef = rebind.storageDecl.getResult(0);
  auto newDg = b.create<hlfir::DesignateOp>(loc, accessDg.getResult().getType(), declRef, mlir::ValueRange{newIdxs});
  return newDg.getResult();
}

/// Walk a function for every access through the lifted chain and
/// rewrite each one.  Emits an error for an access to a rebound member that
/// cannot be rewritten, since ``cleanup`` erases the rebind it would read
/// through.
bool rewriteAccesses(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& rebinds) {
  // Pattern to match the access shape:
  //   ``%addr = hlfir.designate %inner_box (<access_indices>)``
  //   where ``%inner_box = fir.load %field_addr``
  //   where ``%field_addr = hlfir.designate %elem{"<inner>"}``
  //   where ``%elem = hlfir.designate (load (designate %parent{"<member>"}))
  //   (%idx)``
  mlir::OpBuilder b(func.getContext());

  llvm::SmallVector<std::pair<hlfir::DesignateOp, AccessMatch>, 8> jobs;
  func.walk([&](hlfir::DesignateOp accessDg) {
    // Element-access designate: no component, has indices.
    if (accessDg.getComponentAttr()) return;
    if (accessDg.getIndices().empty()) return;

    // Walk the memref: must be a load of an inner-member designate.
    auto* mdef = accessDg.getMemref().getDefiningOp();
    auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(mdef);
    if (!ld) return;
    auto innerDg = matchInnerMember(ld.getMemref());
    if (!innerDg) return;
    auto em = matchElementSelect(innerDg.getMemref(), target.parent, target.memberName);
    if (!em.elemDg) return;

    // Only the members this pass rebinds are its business.
    std::string const innerName = innerDg.getComponentAttr().str();
    if (llvm::any_of(rebinds, [&](const RebindInfo& r) { return r.innerMemberName == innerName; }))
      jobs.push_back({accessDg, {em.elemIdx, innerName}});
  });

  mlir::DominanceInfo const dom(func);
  for (auto& [accessDg, access] : jobs) {
    RebindInfo* rebind = findRebind(rebinds, access.elemIdx, access.innerMemberName);
    mlir::Value newVal;
    bool const isSection = llvm::is_contained(accessDg.getIsTriplet(), true);
    if (rebind && !isSection && dom.dominates(rebind->storageDecl.getOperation(), accessDg.getOperation()))
      newVal = buildLiftedAccess(b, accessDg, *rebind, access.elemIdx);
    if (!newVal) {
      accessDg.emitError() << "hlfir-lift-alloc-array-of-records: cannot resolve this access to "
                           << spelling(target, access.innerMemberName)
                           << ": it takes a section, its element has no pointer assignment at a matching index, or the "
                              "target section has a lower bound other than 1";
      return false;
    }
    accessDg.getResult().replaceAllUsesWith(newVal);
    accessDg.erase();
  }
  return true;
}

/// After the element accesses are rewritten, any other use of a rebound member would read a pointer that ``cleanup``
/// leaves unassociated. Emits an error for one.
bool checkNoWholeUses(mlir::func::FuncOp func, const LiftTarget& target, llvm::ArrayRef<RebindInfo> rebinds) {
  auto const walk = func.walk([&](hlfir::DesignateOp innerDg) {
    auto component = innerDg.getComponentAttr();
    if (!component || llvm::none_of(rebinds, [&](const RebindInfo& r) { return r.innerMemberName == component.str(); }))
      return mlir::WalkResult::advance();
    if (!matchElementSelect(innerDg.getMemref(), target.parent, target.memberName).elemDg)
      return mlir::WalkResult::advance();
    for (mlir::Operation* user : innerDg.getResult().getUsers()) {
      if (mlir::isa<fir::StoreOp>(user)) continue;
      if (auto load = mlir::dyn_cast<fir::LoadOp>(user); load && load.getResult().use_empty()) continue;
      user->emitError() << "hlfir-lift-alloc-array-of-records: " << spelling(target, component.getValue())
                        << " is used as a whole. Only element accesses are supported";
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return !walk.wasInterrupted();
}

// ---------------------------------------------------------------------------
// Phase 3b  --  alias-without-rebind redirection
// ---------------------------------------------------------------------------
//
// Some test patterns (notably ``type_arg`` with callee inlining) have
// NO explicit rebind in scope  --  the user calls a subroutine that takes
// the inner pointer-array as an assumed-shape dummy.  After
// ``hlfir-inline-all``, Flang materialises an alias declare on the
// loaded pointer box (``%my_arr = hlfir.declare (fir.rebox (fir.load
// %w_field)))``).  That alias is what the bridge already registers
// as a top-level variable.
//
// But Flang also emits a SECOND access through the bare designate
// chain (the original Fortran-source-author's read in main).  That
// chain doesn't go through the inlined alias  --  it walks the
// ``designate{member} -> load -> designate(idx) -> designate{inner_member}
// -> load -> designate(access_indices)`` shape directly.  ``traceToDecl``
// on its terminal element returns the OUTER struct's name (``p_prog``)
// instead of the inlined alias's name (``my_arr``), and the bridge
// emits an access against ``p_prog`` which isn't a registered array.
//
// Fix: walk the function for inlined-callee alias declares whose
// memref chain matches ``rebox?(load(designate(elemSelect, member)))``
// on a known (parent, member) target.  Record
// ``(parent, member, elemIdx_const, inner_member) -> alias_decl``.
// Then walk for access chains matching the same shape but ending
// at the bare ``fir.load`` (no alias declare).  Rewrite the terminal
// designate to use the alias declare's result instead.

struct AliasInfo {
  hlfir::DeclareOp aliasDecl;   // The inlined-callee alias declare.
  mlir::Value elemIdx;          // The element index value.
  std::string innerMemberName;  // The inner member name.
};

/// Walk a function and find every inlined-callee alias declare whose
/// memref chain matches the (parent, member) target.
void collectAliases(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<AliasInfo>& out) {
  func.walk([&](hlfir::DeclareOp decl) {
    if (decl == target.parent) return;
    // The alias's memref must peel back through rebox / load to
    // an inner-member designate chain.
    mlir::Value mr = decl.getMemref();
    for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && mr; ++hops) {
      auto* mdef = mr.getDefiningOp();
      if (!mdef) return;
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(mdef)) {
        mr = rb.getBox();
        continue;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(mdef)) {
        mr = cv.getValue();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(mdef)) {
        // Got the load  --  the load's memref is an inner-member
        // designate.
        auto innerDg = matchInnerMember(ld.getMemref());
        if (!innerDg) return;
        auto em = matchElementSelect(innerDg.getMemref(), target.parent, target.memberName);
        if (!em.elemDg) return;
        AliasInfo info;
        info.aliasDecl = decl;
        info.elemIdx = em.elemIdx;
        info.innerMemberName = innerDg.getComponentAttr().str();
        out.push_back(std::move(info));
        return;
      }
      return;
    }
  });
}

/// Find an alias matching ``(elemIdx, innerMemberName)``, using the
/// same SSA-value-or-constant matching as ``findRebind``.
AliasInfo* findAlias(llvm::SmallVectorImpl<AliasInfo>& aliases, mlir::Value elemIdx, llvm::StringRef innerMemberName) {
  for (auto& a : aliases) {
    if (a.innerMemberName != innerMemberName.str()) continue;
    if (a.elemIdx == elemIdx) return &a;
  }
  std::optional<int64_t> needed;
  if (auto* def = elemIdx.getDefiningOp())
    if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) needed = ia.getInt();
  if (!needed) return nullptr;
  for (auto& a : aliases) {
    if (a.innerMemberName != innerMemberName.str()) continue;
    if (auto* def = a.elemIdx.getDefiningOp())
      if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
        if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
          if (ia.getInt() == *needed) return &a;
  }
  return nullptr;
}

/// Walk the function for direct-chain accesses that match an alias's
/// shape but use the bare load chain instead of the alias declare.
/// Rewrite each one to use the alias's result.
bool redirectAccessesToAliases(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<AliasInfo>& aliases) {
  if (aliases.empty()) return false;
  bool changed = false;
  mlir::OpBuilder b(func.getContext());

  llvm::SmallVector<std::pair<hlfir::DesignateOp, AliasInfo*>, 8> jobs;
  func.walk([&](hlfir::DesignateOp accessDg) {
    // Element access: no component, has indices.
    if (accessDg.getComponentAttr()) return;
    if (accessDg.getIndices().empty()) return;
    // Memref must be a load of inner-member designate.
    auto* mdef = accessDg.getMemref().getDefiningOp();
    auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(mdef);
    if (!ld) return;
    auto innerDg = matchInnerMember(ld.getMemref());
    if (!innerDg) return;
    auto em = matchElementSelect(innerDg.getMemref(), target.parent, target.memberName);
    if (!em.elemDg) return;
    // Find matching alias.
    // NOLINTNEXTLINE(misc-const-correctness): stored non-const into ``jobs`` (pair<..., AliasInfo*>).
    AliasInfo* a = findAlias(aliases, em.elemIdx, innerDg.getComponentAttr().str());
    if (!a) return;
    // Skip if this access is already rooted at the alias.
    if (em.elemDg == nullptr) return;  // guard for null
    jobs.push_back({accessDg, a});
  });

  mlir::DominanceInfo const dom(func);
  for (auto& [accessDg, a] : jobs) {
    // The alias declare must dominate the access it is rerouted to.  Aliases
    // are matched to accesses by (element index, inner-member name) only, so a
    // per-iteration alias materialised inside a loop can match an access on a
    // path it does not dominate; rerouting anyway yields ``operand does not
    // dominate this use``.  Skip such an access and leave its original chain.
    if (!dom.dominates(a->aliasDecl.getOperation(), accessDg.getOperation())) continue;
    // Build replacement: ``hlfir.designate %alias (accessIdxs...)``.
    b.setInsertionPoint(accessDg);
    llvm::SmallVector<mlir::Value, 4> const idxs(accessDg.getIndices().begin(), accessDg.getIndices().end());
    auto newDg = b.create<hlfir::DesignateOp>(accessDg.getLoc(), accessDg.getResult().getType(),
                                              a->aliasDecl.getResult(0), mlir::ValueRange{idxs});
    accessDg.getResult().replaceAllUsesWith(newDg.getResult());
    accessDg.erase();
    changed = true;
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Phase 4  --  Cleanup
// ---------------------------------------------------------------------------

/// After rewrites, the rebind store / embox / inner-member designate /
/// elem-select / load chains have no remaining users for the lifted
/// member.  Erase the rebind stores and the runtime allocate /
/// deallocate calls so downstream passes don't choke.
void cleanup(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& rebinds) {
  // Erase rebind stores (their dest designates have no users now).
  for (auto& r : rebinds) {
    if (r.storeOp) r.storeOp.erase();
  }

  // Erase Fortran runtime allocate / deallocate calls touching the
  // member.  The first argument is a fir.convert of the member-
  // designate's result; check that the underlying designate matches.
  llvm::SmallVector<fir::CallOp, 4> deadCalls;
  func.walk([&](fir::CallOp call) {
    auto callee = call.getCallee();
    if (!callee) return;
    auto name = callee->getRootReference().getValue();
    if (name != "_FortranAAllocatableAllocate" && name != "_FortranAAllocatableDeallocate" &&
        name != "_FortranAAllocatableSetBounds")
      return;
    if (call.getNumOperands() == 0) return;
    mlir::Value arg = call.getOperand(0);
    for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && arg; ++hops) {
      auto* def = arg.getDefiningOp();
      if (!def) break;
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        arg = cv.getValue();
        continue;
      }
      if (auto memberDg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
        auto comp = memberDg.getComponentAttr();
        if (comp && comp.str() == target.memberName &&
            (memberDg.getMemref() == target.parent.getResult(0) ||
             memberDg.getMemref() == target.parent.getResult(1))) {
          deadCalls.push_back(call);
        }
      }
      break;
    }
  });
  for (auto c : deadCalls) c.erase();
}

// ---------------------------------------------------------------------------
// Pass driver
// ---------------------------------------------------------------------------

struct LiftAllocArrayOfRecordsPass
    : public mlir::PassWrapper<LiftAllocArrayOfRecordsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LiftAllocArrayOfRecordsPass)

  llvm::StringRef getArgument() const final { return "hlfir-lift-alloc-array-of-records"; }
  llvm::StringRef getDescription() const final {
    return "Lift `type(t), allocatable :: f(:)` (and pointer "
           "variants) struct members by tracing the user's pointer "
           "rebinds and rewriting every "
           "`<root>%<member>(<idx>)%<inner>(<...>)` access to the "
           "rebind target's storage directly.";
  }

  void runOnOperation() override {
    getOperation().walk([&](mlir::func::FuncOp func) {
      llvm::SmallVector<LiftTarget, 4> targets;
      discoverLiftTargets(func, targets);
      for (auto& t : targets) {
        llvm::SmallVector<RebindInfo, 4> rebinds;
        llvm::SmallVector<std::string, 4> unknown;
        collectRebinds(func, t, rebinds, unknown);
        if (!rebinds.empty()) {
          if (!checkRebinds(t, rebinds, unknown) || !rewriteAccesses(func, t, rebinds) ||
              !checkNoWholeUses(func, t, rebinds)) {
            signalPassFailure();
            return;
          }
          cleanup(func, t, rebinds);
          continue;
        }
        // No explicit rebind in scope  --  fall back to alias
        // redirection.  This handles the callee-inlining case
        // where Flang materialises an alias declare on the
        // loaded pointer-array; redirect direct-chain accesses
        // to that alias.
        llvm::SmallVector<AliasInfo, 4> aliases;
        collectAliases(func, t, aliases);
        if (!aliases.empty()) redirectAccessesToAliases(func, t, aliases);
      }
    });
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLiftAllocArrayOfRecordsPass() {
  return std::make_unique<LiftAllocArrayOfRecordsPass>();
}

}  // namespace hlfir_bridge
