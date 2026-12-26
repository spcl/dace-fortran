// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Erases fir.if guards whose body always dereferences a record member that is never allocated and never escapes.

#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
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

/// Trace the descriptor ref forward.  Returns true if the slot could be
/// written (``fir.store`` into it) or could escape (its address reaches a
/// call / dispatch), or is consumed by any op we do not recognise as a pure
/// read.  A plain ``fir.load`` is a read snapshot and terminates the walk.
bool slotWrittenOrEscaped(mlir::Value ref) {
  llvm::SmallVector<mlir::Value, 8> work{ref};
  llvm::SmallPtrSet<mlir::Value, 8> seen{ref};
  while (!work.empty()) {
    mlir::Value const v = work.pop_back_val();
    for (mlir::OpOperand const& use : v.getUses()) {
      mlir::Operation* op = use.getOwner();
      // Read snapshot of the descriptor -- safe, and the loaded box carries no
      // capability to re-allocate the caller's slot.
      if (mlir::isa<fir::LoadOp>(op)) continue;
      // Any write anywhere near the descriptor ref: allocate / rebind / the
      // address itself leaking into storage.
      if (mlir::isa<fir::StoreOp>(op)) return true;
      // The descriptor ref (possibly converted to ``!fir.ref<!fir.box<none>>``)
      // reaching an opaque callee: the callee -- or an allocatable runtime
      // intrinsic -- could allocate it.
      if (mlir::isa<fir::CallOp, mlir::func::CallOp, fir::DispatchOp>(op)) return true;
      // Address-preserving forwards: keep tracing the aliased ref.
      if (mlir::isa<fir::ConvertOp, hlfir::DeclareOp>(op)) {
        for (mlir::Value const r : op->getResults())
          if (seen.insert(r).second) work.push_back(r);
        continue;
      }
      // Unrecognised consumer of the descriptor ref -- refuse conservatively.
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
  // Unconditional on entry: the designate must live in the block that runs
  // whenever the branch is taken (the then-region entry block).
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
           "dereferences an allocatable/pointer record member that the module "
           "never allocates and never lets escape (Fortran-standard UB under "
           "the well-defined-input assumption).";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    // Group every record-member designate by (parent RecordType, member name)
    // so allocation / escape is judged over the whole slot type, module-wide.
    // A member is a prune CANDIDATE only when it is an allocatable / pointer
    // record-typed slot; a member is only prunable when NO designate of that
    // slot type is written or escapes.
    llvm::StringMap<llvm::SmallVector<hlfir::DesignateOp, 2>> designatesBySlot;
    llvm::StringMap<bool> candidate;

    module.walk([&](hlfir::DesignateOp dg) {
      auto compAttr = dg.getComponentAttr();
      if (!compAttr) return;
      mlir::Type parentRec = unwrapFIRWrappers(dg.getMemref().getType());
      auto rec = mlir::dyn_cast<fir::RecordType>(parentRec);
      if (!rec) return;
      std::string const key = (rec.getName() + "::" + compAttr.getValue()).str();
      designatesBySlot[key].push_back(dg);
      // Candidate = allocatable/pointer member whose pointee is itself a record
      // (the "opaque object" shape); plain numeric allocatables are out of
      // scope for this prune.
      if (isAllocatableOrPointer(dg) && mlir::isa<fir::RecordType>(unwrapFIRWrappers(dg.getResult().getType())))
        candidate[key] = true;
    });

    // Guards to erase, deduplicated (act and trans of the same object both
    // resolve to the same enclosing fir.if).
    llvm::SmallPtrSet<mlir::Operation*, 4> guardSet;
    llvm::SmallVector<fir::IfOp, 4> guards;

    for (auto& kv : designatesBySlot) {
      if (!candidate.lookup(kv.getKey())) continue;
      bool unsafe = false;
      for (hlfir::DesignateOp dg : kv.second)
        if (slotWrittenOrEscaped(dg.getResult())) {
          unsafe = true;
          break;
        }
      if (unsafe) continue;
      for (hlfir::DesignateOp const dg : kv.second)
        if (fir::IfOp guard = enclosingUnconditionalGuard(dg))
          if (guardSet.insert(guard.getOperation()).second) guards.push_back(guard);
    }

    if (guards.empty()) return;

    // Erase outermost-first is unnecessary: skip any guard nested inside
    // another queued guard (the outer erase takes it), then erase the rest.
    // Each erase is atomic on a result-less op, so a refused shape never leaves
    // a half-mutated region.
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
