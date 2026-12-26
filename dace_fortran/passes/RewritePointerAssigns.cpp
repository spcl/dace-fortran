// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces every access through a rebound Fortran POINTER by a designate on its TARGET parent.
// Assumes distinct names never alias, which Fortran does not guarantee.

#include <cstdint>
#include <optional>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// Static presence of an OPTIONAL dummy after ``hlfir-inline-all``: only the entry function's own optionals
/// stay genuinely runtime.
enum class OptPresence : std::uint8_t { Absent, Present, Unknown };

/// Classify a ``fir.is_present`` operand.  Only provable cases return Absent / Present.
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

/// Fold every ``fir.if (PRESENT(x))`` that is static after inlining.  ICON's ``_onBlock`` idiom rebinds a pointer
/// in both arms, which the View model cannot express.  Not done with ``canonicalize``: it does not fold
/// ``fir.is_present`` behind ``hlfir.declare`` and here would fold mutable-global loads too early.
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

/// The declare a rebind value comes from and the designates walked on the way, ``chain[0]`` being the one closest
/// to the rebind value.  ``parent`` is null when the trace does not end at an ``hlfir.declare``.
struct RebindChain {
  hlfir::DeclareOp parent;
  llvm::SmallVector<hlfir::DesignateOp, 2> chain;
};

/// The record behind any ref / ptr / heap / box wrappers, null for anything else (arrays of records included).
/// Record targets are read through component selects, which ``mergeIndices`` cannot compose.
fir::RecordType recordRefOf(mlir::Type t) { return mlir::dyn_cast<fir::RecordType>(unwrapFIRWrappers(t)); }

/// ``T`` for a component slot ``ref<box<ptr|heap<T>>>``, null otherwise.
mlir::Type memberSlotPointee(mlir::Type slotRefTy) {
  auto ref = mlir::dyn_cast<fir::ReferenceType>(slotRefTy);
  if (!ref) return {};
  auto box = mlir::dyn_cast<fir::BaseBoxType>(ref.getEleTy());
  if (!box) return {};
  mlir::Type const inner = box.getEleTy();
  if (auto p = mlir::dyn_cast<fir::PointerType>(inner)) return p.getEleTy();
  if (auto h = mlir::dyn_cast<fir::HeapType>(inner)) return h.getEleTy();
  return {};
}

bool isRecordPointerMemberSlot(mlir::Type slotRefTy) {
  return mlir::isa_and_nonnull<fir::RecordType>(memberSlotPointee(slotRefTy));
}

bool isArrayPointerMemberSlot(mlir::Type slotRefTy) {
  return mlir::isa_and_nonnull<fir::SequenceType>(memberSlotPointee(slotRefTy));
}

/// True when ``v`` roots at storage owned here (alloca, allocmem, module global), not a runtime dummy.  After
/// ``hlfir-inline-all`` an inlined dummy resolves to the caller's storage.
bool rootsAtOwnedStorage(mlir::Value v) {
  for (int i = 0; i < 128 && v; ++i) {
    if (mlir::isa<mlir::BlockArgument>(v)) return false;
    auto* def = v.getDefiningOp();
    if (!def) return false;
    if (mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp>(def)) return true;
    if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      v = d.getMemref();
      continue;
    }
    if (auto c = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = c.getValue();
      continue;
    }
    if (auto e = mlir::dyn_cast<fir::EmboxOp>(def)) {
      v = e.getMemref();
      continue;
    }
    if (auto b = mlir::dyn_cast<fir::BoxAddrOp>(def)) {
      v = b.getVal();
      continue;
    }
    if (auto r = mlir::dyn_cast<fir::ReboxOp>(def)) {
      v = r.getBox();
      continue;
    }
    return false;
  }
  return false;
}

/// Trace a rebind value back to its ``hlfir.declare``, recording each designate on the way.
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
    // ALLOCATABLE / POINTER parents are reached through a loaded box and its raw address.
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      v = ld.getMemref();
      continue;
    }
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(def)) {
      v = ba.getVal();
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      out.chain.push_back(dg);
      v = dg.getMemref();
      continue;
    }
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      out.parent = dc;
      return out;
    }
    return out;  // unsupported op: parent stays null
  }
  return out;
}

/// Compose the indices of an access through the pointer with the designate steps (innermost first) into one index
/// list over the parent.  Each triplet dim consumes one access index, shifted by ``lo - 1``; each scalar dim keeps
/// its own index.  Returns false when the counts do not reconcile.
bool mergeIndices(llvm::ArrayRef<hlfir::DesignateOp> steps, mlir::ValueRange access_indices, mlir::OpBuilder& b,
                  mlir::Location loc, llvm::SmallVectorImpl<mlir::Value>& out) {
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

  llvm::SmallVector<mlir::Value, 6> cur(access_indices.begin(), access_indices.end());
  for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
    hlfir::DesignateOp dg = *it;
    auto const indices = dg.getIndices();  // a triplet dim holds (lo, hi, step)
    llvm::SmallVector<mlir::Value, 6> next;
    unsigned cursor = 0;        // walks indices
    unsigned accessCursor = 0;  // walks cur
    for (bool const isTriplet : dg.getIsTriplet()) {
      if (isTriplet) {
        if (cursor + 2 >= indices.size() || accessCursor >= cur.size()) return false;
        next.push_back(rebase(cur[accessCursor], indices[cursor]));
        cursor += 3;
        ++accessCursor;
      } else {
        if (cursor >= indices.size()) return false;
        next.push_back(toIndexValue(b, loc, indices[cursor]));
        cursor += 1;
      }
    }
    if (accessCursor != cur.size()) return false;
    cur = std::move(next);
  }
  out.append(cur.begin(), cur.end());
  return true;
}

bool hasTriplet(hlfir::DesignateOp dg) { return llvm::is_contained(dg.getIsTriplet(), true); }

/// flang puts a shift on every rebox, so a lower bound of literal 1 or the source box's own ``fir.box_dims`` #0
/// is no remap.
bool isIdentityOrigin(mlir::Value lb, mlir::Value srcBox) {
  if (!lb) return false;
  if (auto c = lb.getDefiningOp<mlir::arith::ConstantOp>()) {
    auto a = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue());
    return a && a.getInt() == 1;
  }
  auto opRes = mlir::dyn_cast<mlir::OpResult>(lb);
  if (!srcBox || !opRes || opRes.getResultNumber() != 0) return false;
  auto bd = mlir::dyn_cast<fir::BoxDimsOp>(opRes.getOwner());
  return bd && bd.getVal() == srcBox;
}

/// True when ``shape`` moves some lower bound of ``srcBox`` (``ptr(0:) => src``).
bool isBoundsRemap(mlir::Value shape, mlir::Value srcBox) {
  auto lbs = shiftLowerBounds(shape);
  return lbs && !llvm::all_of(*lbs, [&](mlir::Value lb) { return isIdentityOrigin(lb, srcBox); });
}

/// Fill ``out`` with the shift's lower bounds.  False when one is not a compile-time constant.
bool constantLowerBounds(mlir::Value shape, llvm::SmallVectorImpl<int64_t>& out) {
  out.clear();
  auto const lbs = shiftLowerBounds(shape);
  for (mlir::Value const lb : *lbs) {
    // Newer flang materialises the lb as ``fir.convert(arith.constant : i64) -> index``.
    auto c = peelFirConverts(lb).getDefiningOp<mlir::arith::ConstantOp>();
    auto a = c ? mlir::dyn_cast<mlir::IntegerAttr>(c.getValue()) : mlir::IntegerAttr();
    if (!a) return false;
    out.push_back(a.getInt());
  }
  return true;
}

/// The source box of an ``embox(box_addr %srcBox)`` (whole-array rebind onto an allocatable / pointer member),
/// null for any other shape.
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

/// False for a bounds-remapped or sliced array rebind: re-rooting it as a whole-array View would silently shift
/// every read.
bool arrayMemberRebindShiftIsIdentity(mlir::Value value) {
  for (int i = 0; i < 64 && value; ++i) {
    auto* def = value.getDefiningOp();
    if (!def) return true;
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
      if (rb.getSlice() || isBoundsRemap(rb.getShape(), rb.getBox())) return false;
      value = rb.getBox();
      continue;
    }
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) return !isBoundsRemap(eb.getShape(), boxBehindEmboxedAddress(eb));
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      value = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      value = ld.getMemref();
      continue;
    }
    return true;
  }
  return true;
}

/// The initial ``embox(zero_bits)`` nullify store flang emits before a real
/// pointer rebind.
bool isNullifyStore(fir::StoreOp st) {
  auto embox = mlir::dyn_cast_or_null<fir::EmboxOp>(st.getValue().getDefiningOp());
  return embox && mlir::isa_and_nonnull<fir::ZeroOp>(embox.getMemref().getDefiningOp());
}

mlir::Value convertTo(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, mlir::Type want) {
  if (v.getType() == want) return v;
  return b.create<fir::ConvertOp>(loc, want, v).getResult();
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

/// Every designate of one (base, component) slot and what uses them.
struct SlotUses {
  llvm::SmallVector<hlfir::DesignateOp, 2> designates;
  llvm::SmallVector<fir::StoreOp, 4> stores;
  llvm::SmallVector<fir::StoreOp, 4> rebinds;  // the non-nullify ``stores``
  llvm::SmallVector<fir::LoadOp, 4> loads;
};

/// nullopt when a slot has a user other than load / store.  flang usually CSEs the designates, but duplicates are
/// tolerated so that no read is left on an unbound slot.
std::optional<SlotUses> collectSlotUses(hlfir::DesignateOp slot) {
  llvm::StringRef const comp = slot.getComponent()->getValue();
  SlotUses uses;
  for (auto* u : slot.getMemref().getUsers())
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
      auto c = dg.getComponent();
      if (c.has_value() && c->getValue() == comp) uses.designates.push_back(dg);
    }
  for (auto dg : uses.designates)
    for (auto* u : dg.getResult().getUsers()) {
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) {
        uses.loads.push_back(ld);
      } else if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) {
        uses.stores.push_back(st);
        if (!isNullifyStore(st)) uses.rebinds.push_back(st);
      } else {
        return std::nullopt;
      }
    }
  return uses;
}

/// The stored value of the ONLY rebind of an owned-local struct's pointer member, else null, so that a
/// ``comp%p => free%p`` chain can be followed without crossing into a runtime dummy or an ambiguous slot.
mlir::Value memberSlotRebindValue(hlfir::DesignateOp slotRead) {
  auto comp = slotRead.getComponent();
  if (!comp) return {};
  mlir::Value const base = slotRead.getMemref();
  auto baseDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(base.getDefiningOp());
  if (!baseDecl || !rootsAtOwnedStorage(baseDecl.getResult(0))) return {};
  fir::StoreOp found;
  for (auto* u : base.getUsers()) {
    auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u);
    if (!dg) continue;
    auto c = dg.getComponent();
    if (!c.has_value() || c->getValue() != comp->getValue()) continue;
    for (auto* du : dg.getResult().getUsers()) {
      auto st = mlir::dyn_cast<fir::StoreOp>(du);
      if (!st || st.getMemref() != dg.getResult() || isNullifyStore(st)) continue;
      if (found) return {};  // multiple rebinds -- ambiguous, don't follow
      found = st;
    }
  }
  if (!found) return {};
  return found.getValue();
}

/// Follow ``comp%p => free%p => target`` through owned-local whole-member rebinds.  Stops at a section, a non-owned
/// base or an ambiguous slot and returns the chain traced so far.
RebindChain resolveMemberSlotChain(mlir::Value v) {
  for (int depth = 0; depth < 16 && v; ++depth) {
    RebindChain chain = traceRebindChain(v);
    if (!chain.parent || chain.chain.empty()) return chain;
    hlfir::DesignateOp front = chain.chain.front();
    if (hasTriplet(front)) return chain;
    mlir::Value const next = memberSlotRebindValue(front);
    if (!next) return chain;
    v = next;
  }
  return traceRebindChain(v);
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
    // First, so that a pointer rebound in both arms of a PRESENT guard becomes one dominating rebind.
    getOperation().walk([](mlir::func::FuncOp f) { foldPresenceGuardedIfs(f); });

    // Collect candidates first; rewriting mutates the IR and would
    // invalidate a fused walk.
    llvm::SmallVector<hlfir::DeclareOp, 8> ptrDecls;
    getOperation().walk([&](hlfir::DeclareOp d) {
      if (isPointerDecl(d)) ptrDecls.push_back(d);
    });

    // A rewrite erases inlined-callee aliases that are in this snapshot too.  Comparing their addresses is safe:
    // the snapshot predates every erase, so no op at a recycled address is in it.
    for (auto ptrDecl : ptrDecls) {
      if (erasedDecls.contains(ptrDecl.getOperation())) continue;
      rewrite(ptrDecl);
    }

    // Second class: component-slot rebinds ``this%member => target`` on an owned local struct, which no other path
    // catches.  Record members re-root component reads.  Array members re-root data reads as a whole-array View,
    // without which the member leaks as a disconnected kernel argument (wrong result, out-of-bounds copy-in).
    llvm::SmallVector<fir::StoreOp, 8> memberSlotStores;
    llvm::SmallVector<fir::StoreOp, 8> arrayMemberSlotStores;
    getOperation().walk([&](fir::StoreOp st) {
      auto slot = mlir::dyn_cast_or_null<hlfir::DesignateOp>(st.getMemref().getDefiningOp());
      if (!slot || !slot.getComponent().has_value()) return;
      mlir::Type const slotTy = slot.getResult().getType();
      bool const isRecord = isRecordPointerMemberSlot(slotTy);
      bool const isArray = !isRecord && isArrayPointerMemberSlot(slotTy);
      if (!isRecord && !isArray) return;
      auto baseDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(slot.getMemref().getDefiningOp());
      if (!baseDecl || !rootsAtOwnedStorage(baseDecl.getResult(0))) return;
      // The initial nullify would process the slot twice.
      if (isNullifyStore(st)) return;
      if (isRecord)
        memberSlotStores.push_back(st);
      else
        arrayMemberSlotStores.push_back(st);
    });
    for (auto st : memberSlotStores) rewriteMemberSlotRebind(st);
    rewriteMemberSlotArrayRebinds(arrayMemberSlotStores);

    // Erase dead pointer declares.  Unsupported rebind shapes keep theirs: extract_vars peels the pointer
    // attribute only on use-empty ones, so they stay scalar passthroughs.
    getOperation().walk([&](hlfir::DeclareOp d) {
      if (isPointerDecl(d) && d.getResult(0).use_empty() && d.getResult(1).use_empty()) d.erase();
    });
  }

 private:
  /// Pointer declares already erased by a ``rewrite``, so the candidate snapshot never dereferences them.
  llvm::SmallPtrSet<mlir::Operation*, 16> erasedDecls;

  void rewrite(hlfir::DeclareOp ptrDecl) {
    // Rank-changing remap views are built by descriptors.py from the intact rebind; index rewriting cannot express
    // the reshape.
    if (ptrDecl->hasAttr("hlfir_bridge.bounds_remap_view")) return;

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
        undominated.emitError("hlfir-rewrite-pointer-assigns: pointer ``" + ptrDecl.getUniqName().str() +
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

    // Constant lower bounds of a bounds remap (``w(0:n-1) => src(1:n)``): a View can carry them as access offsets,
    // an index rewrite cannot.
    llvm::SmallVector<int64_t, 4> remapLbs;

    for (mlir::Value v = rebindStore.getValue(); v;) {
      auto* def = v.getDefiningOp();
      if (!def) break;
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
        if (isBoundsRemap(rb.getShape(), rb.getBox()) && !constantLowerBounds(rb.getShape(), remapLbs)) {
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
      // A literal-extent section remap arrives as an embox with a shape_shift.  The embox is the leaf.
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
        if (isBoundsRemap(eb.getShape(), boxBehindEmboxedAddress(eb)) &&
            !constantLowerBounds(eb.getShape(), remapLbs)) {
          rebindStore.emitError(
              "hlfir-rewrite-pointer-assigns: pointer "
              "rebind with non-constant bounds remap "
              "(``ptr(<lo>:..) => src(..)``) not supported.");
          signalPassFailure();
          return;
        }
        break;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        v = cv.getValue();
        continue;
      }
      break;
    }

    // An untraceable rebind keeps its pointer declare, which extract_vars treats as a scalar passthrough.
    RebindChain chain = traceRebindChain(rebindStore.getValue());
    if (!chain.parent) return;

    // Section, whole-array and scalar rebinds are only TAGGED: extract_vars emits a ``view_alias``, which gets
    // non-packed strides right.
    if (aliasDecls.empty()) {
      bool tagAsView = false;
      bool tagScalarView = false;
      if (chain.chain.size() == 1) {
        tagAsView = hasTriplet(chain.chain[0]);  // section: ``p => a(:, j)``
      } else if (chain.chain.empty()) {
        // Whole rebind (``p => a`` / ``p => s%w``).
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
          // ``tmp => x``: a length-1 View, which makes the target a length-1 Array (a View cannot alias a Scalar).
          tagScalarView = true;
        }
        // Whole-record rebinds stay untagged: the rewrite below re-roots each ``p%m`` onto the target.
      }
      // A View applies unconditionally, and so would the index rewrite: a conditional rebind (``IF (c) p => a``)
      // keeps its pointer and store.
      if (firstUndominatedLoad(dom, rebindStore.getOperation(), loads)) return;
      // A surviving dead store would write INTO the View, which DaCe rejects as ambiguous.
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
        // descriptors.py turns these into ``offset_<w>_d<d>``.
        if (!remapLbs.empty())
          ptrDecl->setAttr("hlfir_bridge.pointer_view_lb", mlir::DenseI64ArrayAttr::get(&getContext(), remapLbs));
        return;
      }
      if (tagScalarView) {
        ptrDecl->setAttr("hlfir_bridge.pointer_view_scalar", mlir::UnitAttr::get(&getContext()));
        return;
      }
    }

    // An index rewrite would silently shift every read by ``lb - 1``.
    if (!remapLbs.empty()) {
      rebindStore.emitError(
          "hlfir-rewrite-pointer-assigns: pointer rebind with bounds "
          "remap (``ptr(<lo>:..) => src(..)``) not supported for this "
          "rebind shape (only array section / whole-array rebinds lower "
          "as Views).");
      signalPassFailure();
      return;
    }

    ptrDecl.emitWarning() << "hlfir-rewrite-pointer-assigns: collapsing pointer "
                          << "rebind ``" << ptrDecl.getUniqName().str() << " => " << chain.parent.getUniqName().str()
                          << "(...chain...)`` under the strict-no-aliasing "
                          << "assumption.  Every access through the pointer is "
                          << "rewritten to a direct designate of the parent's "
                          << "storage; if your program relies on alias semantics "
                          << "this rewrite is unsafe.";

    // Rewrite the users of every load of the pointer and its aliases onto the parent.
    llvm::SmallVector<mlir::Operation*, 8> deadReaders;

    auto rewriteLoadUsers = [&](fir::LoadOp ld) {
      // Loads before the rebind read an unbound pointer.  Loads in other blocks count as after.
      if (ld->getBlock() == rebindStore->getBlock() && ld->isBeforeInBlock(rebindStore)) return;
      // A record target (``p => x%a%in_domain``, or ``params_oce => v_params`` with an empty chain) is read through
      // component selects, so reads re-root on the ref itself.
      mlir::Value recordTarget;
      if (!chain.chain.empty() && recordRefOf(chain.chain.front().getResult().getType()))
        recordTarget = chain.chain.front().getResult();
      else if (chain.chain.empty() && chain.parent && recordRefOf(ptrDecl.getResult(0).getType()))
        recordTarget = chain.parent.getResult(0);
      // Array members of a struct chain cannot go through ``chain.parent`` (the root struct), so reads re-root on the
      // member, the spelling the struct flatten path already lowers.  Whole member: its box slot.  Section
      // (``s%m(:,:,blk)``): the addressed member box, composed with the access indices.
      mlir::Value sectionMemberBox;  // section arm: loaded member box (s % m)
      mlir::Value wholeMemberSlot;   // whole  arm: member box slot (ref<box>)
      if (!recordTarget && !chain.chain.empty()) {
        hlfir::DesignateOp front = chain.chain.front();
        if (hasTriplet(front)) {
          sectionMemberBox = front.getMemref();
        } else if (auto ref = mlir::dyn_cast<fir::ReferenceType>(front.getResult().getType())) {
          // Array members only.  Scalar-member pointers keep the scalar / element path.
          if (auto box = mlir::dyn_cast<fir::BaseBoxType>(ref.getEleTy())) {
            mlir::Type inner = box.getEleTy();
            if (auto p = mlir::dyn_cast<fir::PointerType>(inner))
              inner = p.getElementType();
            else if (auto h = mlir::dyn_cast<fir::HeapType>(inner))
              inner = h.getElementType();
            if (mlir::isa<fir::SequenceType>(inner)) wholeMemberSlot = front.getResult();
          }
        }
      }
      // A fresh load rather than redirecting ``ld``: the member box may be ``heap`` where the pointer is ``ptr``.
      mlir::Value wholeMemberBox;
      if (wholeMemberSlot) {
        mlir::OpBuilder b(ld);
        wholeMemberBox = b.create<fir::LoadOp>(ld.getLoc(), wholeMemberSlot).getResult();
      }

      // Snapshot: the user list mutates during the rewrite.
      llvm::SmallVector<mlir::Operation*, 4> userOps;
      for (auto* uu : ld.getResult().getUsers()) userOps.push_back(uu);
      for (auto* uu : userOps) {
        if (auto userDg = mlir::dyn_cast<hlfir::DesignateOp>(uu)) {
          mlir::OpBuilder b(userDg);
          auto loc = userDg.getLoc();
          // Never index-merge a record target (it drops the component).  Clone only onto a matching memref type, the
          // usual box_addr read is handled below.
          if (recordTarget) {
            if (userDg.getMemref().getType() == recordTarget.getType()) {
              auto* cloned = b.clone(*userDg.getOperation());
              cloned->setOperand(0, recordTarget);
              userDg.getResult().replaceAllUsesWith(cloned->getResult(0));
              deadReaders.push_back(userDg);
            }
            continue;
          }
          if (wholeMemberBox) {
            auto wDg = b.create<hlfir::DesignateOp>(loc,
                                                    /*result_type=*/userDg.getResult().getType(),
                                                    /*memref=*/wholeMemberBox,
                                                    /*indices=*/userDg.getIndices());
            userDg.getResult().replaceAllUsesWith(wDg.getResult());
            deadReaders.push_back(userDg);
            continue;
          }
          if (sectionMemberBox) {
            llvm::SmallVector<mlir::Value, 6> secMerged;
            if (!mergeIndices(chain.chain.front(), userDg.getIndices(), b, loc, secMerged)) continue;
            auto secDg = b.create<hlfir::DesignateOp>(loc,
                                                      /*result_type=*/userDg.getResult().getType(),
                                                      /*memref=*/sectionMemberBox,
                                                      /*indices=*/mlir::ValueRange{secMerged});
            userDg.getResult().replaceAllUsesWith(secDg.getResult());
            deadReaders.push_back(userDg);
            continue;
          }
          llvm::SmallVector<mlir::Value, 6> merged;
          if (!mergeIndices(chain.chain, userDg.getIndices(), b, loc, merged)) continue;  // fails downstream
          auto newDg = b.create<hlfir::DesignateOp>(loc,
                                                    /*result_type=*/userDg.getResult().getType(),
                                                    /*memref=*/chain.parent.getResult(0),
                                                    /*indices=*/mlir::ValueRange{merged});
          userDg.getResult().replaceAllUsesWith(newDg.getResult());
          deadReaders.push_back(userDg);
          continue;
        }
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(uu)) {
          // A section target has no whole-array rewrite, and ``chain.parent`` is the root struct here.
          if (sectionMemberBox) continue;
          mlir::OpBuilder b(ba);
          auto loc = ba.getLoc();
          mlir::Value replacement;
          if (wholeMemberBox) {
            replacement = b.create<fir::BoxAddrOp>(loc, wholeMemberBox).getResult();
          } else if (recordTarget) {
            replacement = recordTarget;
          } else if (chain.chain.empty()) {
            replacement = chain.parent.getResult(0);
          } else {
            // Element rebind (``ptr => arr(i)``): designate the parent with the chain's own indices.
            llvm::SmallVector<mlir::Value, 6> merged;
            if (!mergeIndices(chain.chain, /*access_indices=*/{}, b, loc, merged)) continue;
            replacement = b.create<hlfir::DesignateOp>(loc, ba.getResult().getType(), chain.parent.getResult(0),
                                                       mlir::ValueRange{merged})
                              .getResult();
          }
          ba.getResult().replaceAllUsesWith(convertTo(b, loc, replacement, ba.getResult().getType()));
          deadReaders.push_back(ba);
          continue;
        }
        if (auto cin = mlir::dyn_cast<hlfir::CopyInOp>(uu)) {
          // flang wraps a whole contiguous target passed to a contiguous dummy (e.g. ``bind(c)``) in copy_in /
          // copy_out.  Drop the pair so the callee uses the target in place.  Sections keep their copy.
          llvm::SmallVector<mlir::Operation*, 2> const boxUsers(cin.getResult(0).getUsers().begin(),
                                                                cin.getResult(0).getUsers().end());
          // Every use of the copied box must be a box_addr, or it would dangle.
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
              // Result #1 is the raw memref (#0 may be a box, which does not convert to a ref).
              mlir::Value const replacement =
                  convertTo(b, ba.getLoc(), chain.parent.getResult(1), ba.getResult().getType());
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
        // Other users stay, and keep the load and declare alive.
      }
      // Queued unconditionally: use_empty is checked at sweep time, after the users are gone.
      deadReaders.push_back(ld);
    };

    for (auto ld : loads) rewriteLoadUsers(ld);
    for (auto alias : aliasDecls) {
      llvm::SmallVector<fir::LoadOp, 4> aliasLoads;
      for (auto* u : alias.getResult(0).getUsers())
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) aliasLoads.push_back(ld);
      for (auto ld : aliasLoads) rewriteLoadUsers(ld);
    }

    // Queue order puts users before their load.
    for (auto* op : deadReaders)
      if (op->use_empty()) op->erase();

    // Erase use-empty alias declares.
    for (auto alias : aliasDecls) {
      if (alias.getResult(0).use_empty() && alias.getResult(1).use_empty()) {
        erasedDecls.insert(alias.getOperation());
        alias.erase();
      }
    }

    // Erase the rebind, the initial nullify and the alloca behind the declare.
    rebindStore.erase();

    mlir::Value const ptrAlloca = ptrDecl.getMemref();
    llvm::SmallVector<mlir::Operation*, 4> deadInit;
    for (auto* u : ptrAlloca.getUsers()) {
      if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) deadInit.push_back(st);
    }
    for (auto* op : deadInit) op->erase();

    if (ptrDecl.getResult(0).use_empty() && ptrDecl.getResult(1).use_empty()) ptrDecl.erase();

    if (auto* def = ptrAlloca.getDefiningOp())
      if (def->use_empty()) def->erase();
  }

  /// Re-root reads of ``this%member => target`` (record pointer slot of a local struct) onto the target designate.
  /// The descriptor mint keys on the dummy-rooted spelling, so a local-rooted read would surface as a free symbol.
  /// Only a single, dominating, record-target rebind is handled.  Anything else is left as-is, never an error.
  static void rewriteMemberSlotRebind(fir::StoreOp store) {
    auto slot0 = mlir::dyn_cast_or_null<hlfir::DesignateOp>(store.getMemref().getDefiningOp());
    if (!slot0) return;
    if (!slot0.getComponent()) return;
    auto uses = collectSlotUses(slot0);
    // A second rebind would need the interleaved-read analysis of the pointer-declare path.
    if (!uses || uses->rebinds.size() != 1) return;
    auto& [slotDesignates, slotStores, rebinds, loads] = *uses;
    fir::StoreOp rebindStore = rebinds.front();

    mlir::DominanceInfo const dom;
    if (firstUndominatedLoad(dom, rebindStore.getOperation(), loads)) return;

    // Empty chains and array sections need the array / view path.
    RebindChain chain = traceRebindChain(rebindStore.getValue());
    if (!chain.parent || chain.chain.empty()) return;
    mlir::Value const recordTarget = chain.chain.front().getResult();
    if (!recordRefOf(recordTarget.getType())) return;

    // Validate every read before mutating anything.
    for (auto ld : loads)
      for (auto* uu : ld.getResult().getUsers()) {
        if (mlir::isa<fir::BoxAddrOp>(uu)) continue;
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(uu))
          if (dg.getMemref().getType() == recordTarget.getType()) continue;
        return;
      }

    llvm::SmallVector<mlir::Operation*, 8> deadReaders;
    for (auto ld : loads) {
      llvm::SmallVector<mlir::Operation*, 4> const userOps(ld.getResult().getUsers().begin(),
                                                           ld.getResult().getUsers().end());
      for (auto* uu : userOps) {
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(uu)) {
          mlir::OpBuilder b(ba);
          ba.getResult().replaceAllUsesWith(convertTo(b, ba.getLoc(), recordTarget, ba.getResult().getType()));
          deadReaders.push_back(ba);
        } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(uu)) {
          mlir::OpBuilder b(dg);
          auto* cloned = b.clone(*dg.getOperation());
          cloned->setOperand(0, recordTarget);
          dg.getResult().replaceAllUsesWith(cloned->getResult(0));
          deadReaders.push_back(dg);
        }
      }
      deadReaders.push_back(ld);
    }
    for (auto* op : deadReaders)
      if (op->use_empty()) op->erase();

    // ``recordTarget`` stays live: the re-rooted reads use it.
    for (auto st : slotStores) {
      mlir::Value const storedVal = st.getValue();
      st.erase();
      if (auto* def = storedVal.getDefiningOp())
        if (def->use_empty()) def->erase();
    }
    for (auto dg : slotDesignates)
      if (dg.getResult().use_empty()) dg.erase();
  }

  /// Re-root reads of array pointer member rebinds (``solver%b => state%rhs``) onto the target's box.  The member is
  /// unassociated at kernel entry, so otherwise it leaks as a kernel argument with a degenerate copy-in buffer
  /// (out-of-bounds, wrong data).  Handles a single dominating whole-array identity-shift rebind on a local base,
  /// ``comp%p => free%p`` chains included.  Anything else is left as-is, never an error.
  void rewriteMemberSlotArrayRebinds(llvm::ArrayRef<fir::StoreOp> stores) {
    if (stores.empty()) return;

    mlir::DominanceInfo const dom;
    llvm::SmallVector<mlir::Operation*, 32> deadReaders;
    llvm::SmallVector<fir::StoreOp, 16> deadStores;
    llvm::SmallVector<hlfir::DesignateOp, 16> deadSlotDesignates;

    for (auto store : stores) {
      auto slot0 = mlir::dyn_cast_or_null<hlfir::DesignateOp>(store.getMemref().getDefiningOp());
      if (!slot0 || !slot0.getComponent().has_value()) continue;
      auto uses = collectSlotUses(slot0);
      if (!uses || uses->rebinds.size() != 1) continue;
      auto& [slotDesignates, slotStores, rebinds, loads] = *uses;
      fir::StoreOp rebindStore = rebinds.front();

      if (!arrayMemberRebindShiftIsIdentity(rebindStore.getValue())) continue;
      if (firstUndominatedLoad(dom, rebindStore.getOperation(), loads)) continue;

      RebindChain chain = resolveMemberSlotChain(rebindStore.getValue());
      if (!chain.parent) continue;
      // The target box slot: the flattened declare itself (empty chain) or the whole member's designate.  Sections and
      // non-box targets would need the section-view path.
      mlir::Value wholeMemberSlot;
      if (chain.chain.empty()) {
        mlir::Value const cand = chain.parent.getResult(0);
        if (isArrayPointerMemberSlot(cand.getType())) wholeMemberSlot = cand;
      } else {
        hlfir::DesignateOp front = chain.chain.front();
        if (!hasTriplet(front) && isArrayPointerMemberSlot(front.getResult().getType()))
          wholeMemberSlot = front.getResult();
      }
      if (!wholeMemberSlot) continue;

      // The target box is loaded at each read, so its slot must dominate them.
      if (firstUndominatedLoad(dom, wholeMemberSlot.getDefiningOp(), loads)) continue;

      // The member box equals the target box, so every reader can take the target's load.  A differing box type would
      // need a rebox we do not model.
      mlir::Type const targetBoxTy =
          mlir::cast<fir::BaseBoxType>(mlir::cast<fir::ReferenceType>(wholeMemberSlot.getType()).getEleTy());
      if (llvm::any_of(loads, [&](fir::LoadOp ld) { return ld.getResult().getType() != targetBoxTy; })) continue;

      for (auto ld : loads) {
        mlir::OpBuilder b(ld);
        mlir::Value const targetBox = b.create<fir::LoadOp>(ld.getLoc(), wholeMemberSlot).getResult();
        ld.getResult().replaceAllUsesWith(targetBox);
        deadReaders.push_back(ld);
      }
      for (auto st : slotStores) deadStores.push_back(st);
      for (auto dg : slotDesignates) deadSlotDesignates.push_back(dg);
    }

    // Stores first, then a fixpoint over value chains, loads and slot designates.  ``erased`` frees each op once.
    llvm::SmallVector<mlir::Value, 16> deadValues;
    for (auto st : deadStores) deadValues.push_back(st.getValue());
    llvm::SmallPtrSet<mlir::Operation*, 32> erased;
    for (auto st : deadStores) {
      if (erased.insert(st.getOperation()).second) st.erase();
    }
    llvm::SmallVector<mlir::Operation*, 64> worklist;
    for (auto v : deadValues)
      if (auto* d = v.getDefiningOp()) worklist.push_back(d);
    for (auto* op : deadReaders) worklist.push_back(op);
    for (auto dg : deadSlotDesignates) worklist.push_back(dg.getOperation());
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t i = 0; i < worklist.size(); ++i) {
        auto* op = worklist[i];
        if (!op || erased.contains(op) || !op->use_empty()) continue;
        llvm::SmallVector<mlir::Operation*, 4> operandDefs;
        for (auto o : op->getOperands())
          if (auto* d = o.getDefiningOp()) operandDefs.push_back(d);
        erased.insert(op);
        op->erase();
        worklist[i] = nullptr;
        changed = true;
        for (auto* d : operandDefs) worklist.push_back(d);
      }
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewritePointerAssignsPass() { return std::make_unique<RewritePointerAssignsPass>(); }

}  // namespace hlfir_bridge
