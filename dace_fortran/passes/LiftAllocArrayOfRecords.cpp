// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Rewrites pointer members of allocatable arrays of records into direct accesses on the rebind target.

#include "bridge/trace_utils.h"  // limits::kAliasMemrefWalkDepth
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// A struct member holding an allocatable / pointer array of records: the slot being lifted away.
struct LiftTarget {
  hlfir::DeclareOp parent;
  std::string memberName;
};

/// One rebind ``parent%member(idx)%inner => storage_slice``.
struct RebindInfo {
  fir::StoreOp storeOp;
  mlir::Value elemIdx;
  std::string innerMemberName;
  hlfir::DeclareOp storageDecl;
  hlfir::DesignateOp sliceOp;  // null when the whole array is bound
  /// Set for a rebind in a ``fir.do_loop`` whose counter feeds ``elemIdx``: the counter's storage. Such a rebind is a
  /// template for any element index, substituted into the slice subscripts that read the counter.
  mlir::Value loopIterStorage;
};

// ---------------------------------------------------------------------------
// Phase 1  --  Discovery
// ---------------------------------------------------------------------------

/// Every distinct ``(parent declare, array-of-records member)`` pair in ``func``.
void discoverLiftTargets(mlir::func::FuncOp func, llvm::SmallVectorImpl<LiftTarget>& out) {
  func.walk([&](hlfir::DesignateOp dg) {
    auto compAttr = dg.getComponentAttr();
    if (!compAttr) return;
    std::string const memberName = compAttr.str();

    auto resTy = dg.getResult().getType();
    mlir::Type peeled = resTy;
    if (auto rt = mlir::dyn_cast<fir::ReferenceType>(peeled)) peeled = rt.getEleTy();
    if (!allocOrPtrArrayOfRecordsMember(peeled)) return;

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

    if (llvm::none_of(out, [&](const LiftTarget& t) { return t.parent == parentDecl && t.memberName == memberName; }))
      out.push_back({parentDecl, memberName});
  });
}

// ---------------------------------------------------------------------------
// Chain matching helpers
// ---------------------------------------------------------------------------

/// The element index and element designate of ``hlfir.designate (load (designate parent{member})) (idx)``, both null
/// on mismatch.
struct ElemMatch {
  mlir::Value elemIdx;
  hlfir::DesignateOp elemDg;
};

ElemMatch matchElementSelect(mlir::Value v, hlfir::DeclareOp parent, llvm::StringRef memberName) {
  ElemMatch r{};
  // Inlined callees put alias declares on element selections.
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
  if (elemDg.getComponentAttr()) return r;
  auto idxs = elemDg.getIndices();
  if (idxs.size() != 1) return r;

  mlir::Value mr = elemDg.getMemref();
  for (int hops = 0; hops < limits::kAliasMemrefWalkDepth && mr; ++hops) {
    auto* mdef = mr.getDefiningOp();
    if (!mdef) return r;
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(mdef)) {
      auto* ldef = ld.getMemref().getDefiningOp();
      if (auto memberDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(ldef)) {
        auto comp = memberDg.getComponentAttr();
        if (!comp || comp.str() != memberName.str()) return r;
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

/// The component designate defining ``v``, or null.
hlfir::DesignateOp matchInnerMember(mlir::Value v) {
  auto dg = v.getDefiningOp<hlfir::DesignateOp>();
  if (!dg || !dg.getComponentAttr()) return {};
  return dg;
}

/// An element access ``designate (load (designate elem{inner})) (idxs)`` on an element of the lifted member.
struct AccessMatch {
  mlir::Value elemIdx;
  std::string innerMemberName;
};

std::optional<AccessMatch> matchAccess(hlfir::DesignateOp accessDg, const LiftTarget& target) {
  if (accessDg.getComponentAttr() || accessDg.getIndices().empty()) return std::nullopt;
  auto ld = accessDg.getMemref().getDefiningOp<fir::LoadOp>();
  if (!ld) return std::nullopt;
  auto innerDg = matchInnerMember(ld.getMemref());
  if (!innerDg) return std::nullopt;
  auto em = matchElementSelect(innerDg.getMemref(), target.parent, target.memberName);
  if (!em.elemDg) return std::nullopt;
  return AccessMatch{em.elemIdx, innerDg.getComponentAttr().str()};
}

/// The (storage declare, slice designate or null) behind a rebound box, both null if unrecognised.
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

  // The embox operand is typically a ``fir.convert`` of the slice (static shape cast to the pointer's).
  mlir::Value src = embox.getMemref();
  for (int hops = 0; hops < limits::kConvertChainDepth && src; ++hops) {
    auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(src.getDefiningOp());
    if (!cv) break;
    src = cv.getValue();
  }
  auto* srcDef = src.getDefiningOp();
  if (!srcDef) return {{}, {}};

  if (auto sliceDg = mlir::dyn_cast<hlfir::DesignateOp>(srcDef)) {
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

/// The storage ``v`` is loaded from through converts (a loop counter), or null.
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

/// Every rebind store into an inner member of the target's elements.
void collectRebinds(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& out) {
  func.walk([&](fir::StoreOp store) {
    auto destDg = matchInnerMember(store.getMemref());
    if (!destDg) return;

    auto em = matchElementSelect(destDg.getMemref(), target.parent, target.memberName);
    if (!em.elemDg) return;

    auto [storageDecl, sliceDg] = parseEmboxSource(store.getValue());
    if (!storageDecl) return;

    RebindInfo info;
    info.storeOp = store;
    info.elemIdx = em.elemIdx;
    info.innerMemberName = destDg.getComponentAttr().str();
    info.storageDecl = storageDecl;
    info.sliceOp = sliceDg;

    if (store->getParentOfType<fir::DoLoopOp>()) info.loopIterStorage = traceToCounterAlloca(em.elemIdx);
    out.push_back(std::move(info));
  });
}

// ---------------------------------------------------------------------------
// Phase 3  --  Access rewrite
// ---------------------------------------------------------------------------

/// The value of an integer ``arith.constant``.
std::optional<int64_t> constantIndex(mlir::Value v) {
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>())
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return ia.getInt();
  return std::nullopt;
}

/// The first entry for ``innerMemberName`` whose element index is the same SSA value, else the same constant.
template <typename Info>
Info* findByElement(llvm::SmallVectorImpl<Info>& infos, mlir::Value elemIdx, llvm::StringRef innerMemberName) {
  for (auto& i : infos)
    if (i.innerMemberName == innerMemberName && i.elemIdx == elemIdx) return &i;
  if (auto needed = constantIndex(elemIdx))
    for (auto& i : infos)
      if (i.innerMemberName == innerMemberName && constantIndex(i.elemIdx) == needed) return &i;
  return nullptr;
}

/// ``findByElement``, falling back to a loop template rebind of that member.
RebindInfo* findRebind(llvm::SmallVectorImpl<RebindInfo>& rebinds, mlir::Value elemIdx,
                       llvm::StringRef innerMemberName) {
  if (auto* r = findByElement(rebinds, elemIdx, innerMemberName)) return r;
  for (auto& r : rebinds)
    if (r.loopIterStorage && r.innerMemberName == innerMemberName) return &r;
  return nullptr;
}

/// The access ``accessDg`` expressed on the rebind's storage, inserted before it, or null if unsupported. Slice
/// triplets consume the access indices in order and scalar slice subscripts pass through: ``storage(:, :, jg)``
/// accessed at ``(i, j)`` is ``storage(i, j, jg)``.
mlir::Value buildLiftedAccess(mlir::OpBuilder& b, hlfir::DesignateOp accessDg, RebindInfo& rebind,
                              mlir::Value accessElemIdx) {
  auto loc = accessDg.getLoc();
  b.setInsertionPoint(accessDg);

  auto accessIdxs = accessDg.getIndices();
  llvm::SmallVector<mlir::Value, 6> newIdxs;

  // In a loop template, a slice subscript reading the loop counter becomes the access's element index.
  auto substIfLoopIter = [&](mlir::Value sliceScalar) -> mlir::Value {
    if (!rebind.loopIterStorage) return sliceScalar;
    if (auto traced = traceToCounterAlloca(sliceScalar)) {
      if (traced == rebind.loopIterStorage) {
        if (accessElemIdx.getType() != sliceScalar.getType()) {
          return b.create<fir::ConvertOp>(loc, sliceScalar.getType(), accessElemIdx).getResult();
        }
        return accessElemIdx;
      }
    }
    return sliceScalar;
  };

  if (rebind.sliceOp) {
    auto sliceIdxs = rebind.sliceOp.getIndices();
    auto sliceTriplets = rebind.sliceOp.getIsTriplet();
    unsigned cursor = 0;
    unsigned accessCursor = 0;
    for (bool const sliceTriplet : sliceTriplets) {
      if (sliceTriplet) {
        // Only a unit lower bound passes the access index through. A known other one would need a rebase that is not
        // emitted: bail. A symbolic one is assumed to be 1.
        if (accessCursor >= accessIdxs.size()) return {};  // Shape mismatch: bail.
        auto tripLo = traceConstInt(sliceIdxs[cursor]);
        if (tripLo && *tripLo != 1) return {};  // non-unit slice lower bound: unsupported, fall back.
        newIdxs.push_back(accessIdxs[accessCursor++]);
        cursor += 3;
      } else {
        newIdxs.push_back(substIfLoopIter(sliceIdxs[cursor]));
        cursor += 1;
      }
    }
    if (accessCursor != accessIdxs.size()) return {};
  } else {
    for (auto idx : accessIdxs) newIdxs.push_back(idx);
  }

  auto declRef = rebind.storageDecl.getResult(0);
  auto newDg = b.create<hlfir::DesignateOp>(loc, accessDg.getResult().getType(), declRef, mlir::ValueRange{newIdxs});
  return newDg.getResult();
}

/// Rewrite every access through the lifted chain onto its rebind's storage.
void rewriteAccesses(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& rebinds) {
  mlir::OpBuilder b(func.getContext());

  struct Job {
    hlfir::DesignateOp accessDg;
    RebindInfo* rebind;
    mlir::Value accessElemIdx;
  };
  llvm::SmallVector<Job, 8> jobs;

  func.walk([&](hlfir::DesignateOp accessDg) {
    auto access = matchAccess(accessDg, target);
    if (!access) return;
    if (RebindInfo* r = findRebind(rebinds, access->elemIdx, access->innerMemberName))
      jobs.push_back({accessDg, r, access->elemIdx});
  });

  mlir::DominanceInfo const dom(func);
  for (auto& job : jobs) {
    // Matching is by element and member name only, so a member rebound at several points can match storage that does
    // not dominate the access. Leave that one to ``hlfir-rewrite-pointer-assigns``.
    if (!dom.dominates(job.rebind->storageDecl.getOperation(), job.accessDg.getOperation())) continue;
    auto newVal = buildLiftedAccess(b, job.accessDg, *job.rebind, job.accessElemIdx);
    if (!newVal) continue;
    job.accessDg.getResult().replaceAllUsesWith(newVal);
    job.accessDg.erase();
  }
}

// ---------------------------------------------------------------------------
// Phase 3b, no rebind in scope: redirect to inlined-callee aliases
// ---------------------------------------------------------------------------
//
// A callee taking the inner array as an assumed-shape dummy leaves, once inlined, an alias declare on the loaded box,
// which the bridge registers as a variable. The caller's own reads walk the bare designate chain, which traces to the
// outer struct's name, not a registered array, so they are rerouted to the alias.

struct AliasInfo {
  hlfir::DeclareOp aliasDecl;
  mlir::Value elemIdx;
  std::string innerMemberName;
};

/// Every alias declare over a box loaded from an inner member of the target's elements.
void collectAliases(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<AliasInfo>& out) {
  func.walk([&](hlfir::DeclareOp decl) {
    if (decl == target.parent) return;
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

/// Reroute direct-chain accesses that match an alias to the alias's result.
void redirectAccessesToAliases(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<AliasInfo>& aliases) {
  mlir::OpBuilder b(func.getContext());

  llvm::SmallVector<std::pair<hlfir::DesignateOp, AliasInfo*>, 8> jobs;
  func.walk([&](hlfir::DesignateOp accessDg) {
    auto access = matchAccess(accessDg, target);
    if (!access) return;
    if (AliasInfo* a = findByElement(aliases, access->elemIdx, access->innerMemberName)) jobs.push_back({accessDg, a});
  });

  mlir::DominanceInfo const dom(func);
  for (auto& [accessDg, a] : jobs) {
    // A per-iteration alias may not dominate an access it matches: keep that access's chain.
    if (!dom.dominates(a->aliasDecl.getOperation(), accessDg.getOperation())) continue;
    b.setInsertionPoint(accessDg);
    llvm::SmallVector<mlir::Value, 4> const idxs(accessDg.getIndices().begin(), accessDg.getIndices().end());
    auto newDg = b.create<hlfir::DesignateOp>(accessDg.getLoc(), accessDg.getResult().getType(),
                                              a->aliasDecl.getResult(0), mlir::ValueRange{idxs});
    accessDg.getResult().replaceAllUsesWith(newDg.getResult());
    accessDg.erase();
  }
}

// ---------------------------------------------------------------------------
// Phase 4  --  Cleanup
// ---------------------------------------------------------------------------

/// Erase the rebind stores and the member's runtime allocation calls so that later passes don't choke.
void cleanup(mlir::func::FuncOp func, LiftTarget& target, llvm::SmallVectorImpl<RebindInfo>& rebinds) {
  for (auto& r : rebinds) r.storeOp.erase();

  llvm::SmallVector<fir::CallOp, 4> deadCalls;
  func.walk([&](fir::CallOp call) {
    auto callee = call.getCallee();
    if (!callee) return;
    auto name = callee->getRootReference().getValue();
    // Exact entry points only: Source / Polymorphic variants are deliberately kept.
    if (name != "_FortranAAllocatableSetBounds" && name != "_FortranAAllocatableAllocate" &&
        name != "_FortranAAllocatableDeallocate")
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
        collectRebinds(func, t, rebinds);
        if (!rebinds.empty()) {
          rewriteAccesses(func, t, rebinds);
          cleanup(func, t, rebinds);
          continue;
        }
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
