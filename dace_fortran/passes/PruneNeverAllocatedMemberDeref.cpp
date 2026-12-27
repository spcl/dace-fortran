// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Erases fir.if guards whose body always dereferences a polymorphic record member that is never allocated and never
// escapes. A member of another type, or of an object a dummy argument passes in, is the caller's to allocate.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// True when the designate reads an ALLOCATABLE or POINTER member.
bool isAllocatableOrPointer(hlfir::DesignateOp dg) {
  auto attrs = dg.getFortranAttrs();
  if (!attrs) return false;
  return bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::allocatable) ||
         bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer);
}

/// Whether the object ``v`` belongs to comes in through a dummy argument.
bool rootsAtDummy(mlir::Value v) {
  while (v) {
    v = peelBoxReinterpret(v);
    auto* def = v.getDefiningOp();
    if (!def) return mlir::isa<mlir::BlockArgument>(v);
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def))
      v = dc.getMemref();
    else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def))
      v = dg.getMemref();
    else
      return false;
  }
  return false;
}

/// True unless every use of the descriptor ref, through converts and declares, is a plain ``fir.load``. A store, a
/// call (which could allocate the slot) and any unrecognised consumer all count as written or escaped.
bool slotWrittenOrEscaped(mlir::Value ref) {
  llvm::SmallVector<mlir::Value, 8> work{ref};
  llvm::SmallPtrSet<mlir::Value, 8> seen{ref};
  while (!work.empty()) {
    mlir::Value const v = work.pop_back_val();
    for (mlir::OpOperand const& use : v.getUses()) {
      mlir::Operation* op = use.getOwner();
      // A loaded box cannot re-allocate the slot.
      if (mlir::isa<fir::LoadOp>(op)) continue;
      // Address-preserving forwards: keep tracing the aliased ref.
      if (mlir::isa<fir::ConvertOp, hlfir::DeclareOp>(op)) {
        for (mlir::Value const r : op->getResults())
          if (seen.insert(r).second) work.push_back(r);
        continue;
      }
      return true;
    }
  }
  return false;
}

/// The result-less ``fir.if`` (no ``else``) that directly guards ``dg`` in its
/// entry block, or null when ``dg`` is not so guarded.
fir::IfOp enclosingUnconditionalGuard(hlfir::DesignateOp dg) {
  auto guard = mlir::dyn_cast_or_null<fir::IfOp>(dg->getParentOp());
  if (!guard) return {};
  if (guard.getNumResults() != 0) return {};
  if (!guard.getElseRegion().empty()) return {};
  if (guard.getThenRegion().empty()) return {};
  // Only the then-entry block runs whenever the branch is taken.
  if (dg->getBlock() != &guard.getThenRegion().front()) return {};
  return guard;
}

struct PruneNeverAllocatedMemberDerefPass
    : public mlir::PassWrapper<PruneNeverAllocatedMemberDerefPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PruneNeverAllocatedMemberDerefPass)

  llvm::StringRef getArgument() const final { return "hlfir-prune-never-allocated-member-deref"; }
  llvm::StringRef getDescription() const final {
    return "Erase a result-less fir.if guard whose entry block unconditionally "
           "dereferences a polymorphic allocatable/pointer member of a non-dummy "
           "object that the module never allocates and never lets escape.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    // Judge each (record type, member) slot module-wide. Candidates are polymorphic allocatable / pointer members,
    // which no caller can hand to the SDFG.
    llvm::StringMap<llvm::SmallVector<hlfir::DesignateOp, 2>> designatesBySlot;
    llvm::StringSet<> candidate;

    module.walk([&](hlfir::DesignateOp dg) {
      auto compAttr = dg.getComponentAttr();
      if (!compAttr) return;
      mlir::Type parentRec = unwrapFIRWrappers(dg.getMemref().getType());
      auto rec = mlir::dyn_cast<fir::RecordType>(parentRec);
      if (!rec) return;
      std::string const key = (rec.getName() + "::" + compAttr.getValue()).str();
      designatesBySlot[key].push_back(dg);
      if (isAllocatableOrPointer(dg) && mlir::isa<fir::ClassType>(fir::unwrapRefType(dg.getResult().getType())) &&
          mlir::isa<fir::RecordType>(unwrapFIRWrappers(dg.getResult().getType())))
        candidate.insert(key);
    });

    // Several designates can share one guard.
    llvm::SmallPtrSet<mlir::Operation*, 4> guardSet;
    llvm::SmallVector<fir::IfOp, 4> guards;

    for (auto& kv : designatesBySlot) {
      if (!candidate.contains(kv.getKey())) continue;
      if (llvm::any_of(kv.second, [](hlfir::DesignateOp dg) { return slotWrittenOrEscaped(dg.getResult()); })) continue;
      for (hlfir::DesignateOp dg : kv.second) {
        if (rootsAtDummy(dg.getMemref())) continue;
        if (fir::IfOp guard = enclosingUnconditionalGuard(dg))
          if (guardSet.insert(guard.getOperation()).second) guards.push_back(guard);
      }
    }

    // A guard nested in another queued one goes with the outer erase.
    for (fir::IfOp guard : guards) {
      bool nestedInOther = false;
      for (mlir::Operation* p = guard->getParentOp(); p; p = p->getParentOp())
        if (guardSet.contains(p)) {
          nestedInOther = true;
          break;
        }
      if (!nestedInOther) guard.erase();
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createPruneNeverAllocatedMemberDerefPass() {
  return std::make_unique<PruneNeverAllocatedMemberDerefPass>();
}

}  // namespace hlfir_bridge
