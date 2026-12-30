// Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ``hlfir-record-caller-deallocations``: the bindings free nothing of the caller's and leave its pointers as they are.
// A DEALLOCATE of storage the caller owns (module variable, dummy, component of either) that no ALLOCATE of the same
// storage accompanies would be lost, and so would the new target of a pointer of the caller.  Each one is listed on the
// module, for the bindings to refuse.  Runs after inlining, when a callee's dummy traces back to the storage it is
// bound to, and before any pass drops a deallocation.

#include <map>
#include <optional>
#include <string>

#include "bridge/trace_utils.h"  // kCallerDeallocationsAttr
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/Support/InternalNames.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The variable a descriptor reference reaches, with the components taken on the way.
struct Storage {
  std::string key;   ///< one per storage: the module symbol or the dummy, then ``%component``...
  std::string name;  ///< its Fortran spelling
  bool given;        ///< the kernel gets what is in it: no INTENT(OUT) dummy
};

/// The caller's storage ``ref`` reaches: a module variable, or a dummy without VALUE.
std::optional<Storage> callerStorage(mlir::Value ref) {
  std::string path;
  hlfir::DeclareOp declare;  // the last one on the way: the root variable's
  for (int i = 0; i < limits::kSsaBackWalkDepth && ref; ++i) {
    mlir::Operation* const d = ref.getDefiningOp();
    if (!d) break;
    if (auto x = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      declare = x;
      ref = x.getMemref();
    } else if (auto x = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      if (auto component = x.getComponentAttr()) path = "%" + component.getValue().str() + path;
      ref = x.getMemref();
    } else if (auto x = mlir::dyn_cast<fir::ConvertOp>(d)) {
      ref = x.getValue();
    } else if (auto x = mlir::dyn_cast<fir::LoadOp>(d)) {
      ref = x.getMemref();
    } else if (auto x = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      ref = x.getVal();
    } else if (auto x = mlir::dyn_cast<fir::EmboxOp>(d)) {
      ref = x.getMemref();
    } else if (auto x = mlir::dyn_cast<fir::ReboxOp>(d)) {
      ref = x.getBox();
    } else {
      break;
    }
  }
  if (!ref) return std::nullopt;
  if (auto global = mlir::dyn_cast_or_null<fir::AddrOfOp>(ref.getDefiningOp())) {
    llvm::StringRef const symbol = global.getSymbol().getRootReference().getValue();
    auto const parts = fir::NameUniquer::deconstruct(symbol).second;
    if (parts.modules.empty() || !parts.procs.empty()) return std::nullopt;  // a SAVE local
    return Storage{symbol.str() + path, parts.name + path, /*given=*/true};
  }
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(ref);
  if (!arg || !declare || !mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp())) return std::nullopt;
  auto const attrs = declare.getFortranAttrs();
  if (attrs && bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::value)) return std::nullopt;
  std::string const name = fir::NameUniquer::deconstruct(declare.getUniqName()).second.name;
  return Storage{"dummy " + std::to_string(arg.getArgNumber()) + path, name + path,
                 !attrs || !bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::intent_out)};
}

/// Whether ``box``, about to be stored into a descriptor, is that of newly allocated memory.
bool holdsNewMemory(mlir::Value box) {
  auto embox = box.getDefiningOp<fir::EmboxOp>();
  if (!embox) return false;
  mlir::Value memory = embox.getMemref();
  while (auto convert = memory.getDefiningOp<fir::ConvertOp>()) memory = convert.getValue();
  return mlir::isa_and_nonnull<fir::AllocMemOp>(memory.getDefiningOp());
}

/// Whether ``store`` writes the null descriptor an ``ALLOCATE`` of a pointer starts with.
bool opensAllocation(fir::StoreOp store) {
  for (mlir::Operation* op = store->getNextNode(); op && !mlir::isa<fir::StoreOp>(op); op = op->getNextNode()) {
    auto call = mlir::dyn_cast<fir::CallOp>(op);
    if (!call || !call.getCallee() || call.getArgs().empty()) continue;
    mlir::Value slot = call.getArgs()[0];
    while (auto convert = slot.getDefiningOp<fir::ConvertOp>()) slot = convert.getValue();
    llvm::StringRef const name = call.getCallee()->getRootReference().getValue();
    if (slot == store.getMemref())
      return name.starts_with("_FortranAPointerSetBounds") || name.starts_with("_FortranAPointerAllocate");
  }
  return false;
}

/// Whether ``store`` is a pointer assignment or a ``nullify``.
bool associates(fir::StoreOp store) {
  auto box = mlir::dyn_cast<fir::BaseBoxType>(fir::unwrapRefType(store.getMemref().getType()));
  return box && mlir::isa<fir::PointerType>(box.getEleTy()) && !opensAllocation(store);
}

/// What the kernel has done to one of the caller's storages on the paths that reach a point.
struct Status {
  bool untouched = true;      ///< some path has neither released nor allocated it
  bool mayOwn = false;        ///< some path allocated it while untouched: a release may free the kernel's own memory
  bool callerFreed = false;   ///< some path released the caller's and did not allocate it again
  bool reassociated = false;  ///< some path gave the pointer another target or none

  Status operator|(const Status& other) const {
    return {untouched || other.untouched, mayOwn || other.mayOwn, callerFreed || other.callerFreed,
            reassociated || other.reassociated};
  }
  bool operator==(const Status& other) const {
    return untouched == other.untouched && mayOwn == other.mayOwn && callerFreed == other.callerFreed &&
           reassociated == other.reassociated;
  }
};

/// Per storage key, a missing one is untouched.
using State = std::map<std::string, Status>;

State merge(State into, const State& other) {
  for (auto& [key, status] : into)
    if (!other.count(key)) status.untouched = true;
  for (auto const& [key, status] : other) {
    auto const [it, added] = into.try_emplace(key, status);
    it->second = it->second | (added ? Status{} : status);
  }
  return into;
}

/// Follows the releases, allocations and associations of the caller's storage along every path of a function.
class Releases {
 public:
  explicit Releases(mlir::func::FuncOp func) {
    func.walk([&](mlir::Operation* op) {
      auto event = eventOf(*op);
      if (!event.release && !event.acquire && !event.associate) return;
      events[op] = std::move(event);
      for (auto* p = op; p; p = p->getParentOp()) relevant.insert(p);
    });
  }

  /// The storages released and the pointers associated on the way, in the order they were first met.
  llvm::SmallVector<Storage, 4> released, associated;

  /// The state after ``region`` when entered with ``in``, nullopt when no path falls out of it.
  std::optional<State> run(mlir::Region& region, State in) {
    if (region.empty()) return in;
    llvm::DenseMap<mlir::Block*, State> entry{{&region.front(), std::move(in)}};
    llvm::DenseMap<mlir::Block*, std::optional<State>> left;  // the state each block was last left with
    llvm::SetVector<mlir::Block*> work;
    work.insert(&region.front());
    while (!work.empty()) {
      mlir::Block* const block = work.pop_back_val();
      auto const out = run(*block, entry[block]);
      left[block] = out;
      if (!out) continue;
      auto* const last = block->getTerminator();
      for (unsigned i = 0; i < last->getNumSuccessors(); ++i) {
        State next = *out;
        if (auto branch = mlir::dyn_cast<mlir::cf::CondBranchOp>(last)) refine(next, branch.getCondition(), i == 0);
        mlir::Block* const successor = last->getSuccessor(i);
        auto const it = entry.find(successor);
        if (it != entry.end()) next = merge(std::move(next), it->second);
        if (it != entry.end() && next == it->second) continue;
        entry[successor] = std::move(next);
        work.insert(successor);
      }
    }
    std::optional<State> exit;
    for (mlir::Block& block : region) {
      if (!entry.count(&block)) continue;
      auto* const last = block.getTerminator();
      // A STOP hands nothing back.
      if (last->getNumSuccessors() != 0 || mlir::isa<fir::UnreachableOp>(last)) continue;
      if (auto& out = left[&block]) exit = exit ? merge(std::move(*exit), *out) : std::move(*out);
    }
    return exit;
  }

 private:
  /// What one operation does to the caller's storage.
  struct Event {
    std::optional<Storage> release, acquire, associate;
    bool reallocates = false;
  };

  llvm::StringSet<> seen, seenPointers;
  llvm::DenseMap<mlir::Operation*, Event> events;
  /// The events and every operation around one. The rest leaves the state alone: following it as well takes time
  /// exponential in the loop depth (QE h_psi).
  llvm::DenseSet<mlir::Operation*> relevant;

  std::optional<State> run(mlir::Block& block, State state) {
    for (mlir::Operation& op : block) {
      if (!relevant.contains(&op)) continue;
      auto next = run(op, std::move(state));
      if (!next) return std::nullopt;
      state = std::move(*next);
    }
    return state;
  }

  std::optional<State> run(mlir::Operation& op, State state) {
    apply(op, state);
    if (op.getNumRegions() == 0) return state;
    bool const branch = mlir::isa<fir::IfOp, mlir::scf::IfOp>(op);
    if (branch || mlir::isa<mlir::scf::IndexSwitchOp>(op)) {
      std::optional<State> out;
      for (auto [i, region] : llvm::enumerate(op.getRegions())) {
        State in = state;
        if (branch) refine(in, op.getOperand(0), i == 0);
        if (auto arm = run(region, std::move(in))) out = out ? merge(std::move(*out), *arm) : std::move(*arm);
      }
      return out;
    }
    // A loop: its regions run any number of times.
    while (true) {
      State next = state;
      for (mlir::Region& region : op.getRegions())
        if (auto out = run(region, next)) next = merge(std::move(next), *out);
      if (next == state) return state;
      state = std::move(next);
    }
  }

  static Event eventOf(mlir::Operation& op) {
    mlir::Value release, acquire;
    Event event;
    if (auto f = mlir::dyn_cast<fir::FreeMemOp>(op)) {
      release = f.getHeapref();
    } else if (auto store = mlir::dyn_cast<fir::StoreOp>(op)) {
      if (holdsNewMemory(store.getValue()))
        acquire = store.getMemref();
      else if (associates(store))
        event.associate = callerStorage(store.getMemref());
    } else if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      // An assignment to a whole ALLOCATABLE leaves it allocated, and releases nothing the program could miss.
      if (assign.getRealloc()) acquire = assign.getLhs();
      event.reallocates = true;
    } else if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
      auto callee = call.getCallee();
      if (!callee || call.getArgs().empty()) return event;
      llvm::StringRef const name = callee->getRootReference().getValue();
      if (name.starts_with("_FortranAAllocatableDeallocate") || name.starts_with("_FortranAPointerDeallocate"))
        release = call.getArgs()[0];
      else if (name.starts_with("_FortranAAllocatableAllocate") || name.starts_with("_FortranAPointerAllocate") ||
               name == "_FortranAMoveAlloc")
        acquire = call.getArgs()[0];
      if (name == "_FortranAMoveAlloc" && call.getArgs().size() > 1) release = call.getArgs()[1];  // FROM
    }
    // What an INTENT(OUT) dummy had is gone at entry.
    if (release) event.release = callerStorage(release);
    if (acquire) event.acquire = callerStorage(acquire);
    if (event.release && !event.release->given) event.release.reset();
    return event;
  }

  void apply(mlir::Operation& op, State& state) {
    auto const it = events.find(&op);
    if (it == events.end()) return;
    Event const& event = it->second;
    if (auto const& storage = event.associate) {
      if (seenPointers.insert(storage->key).second) associated.push_back(*storage);
      state[storage->key].reassociated = true;
    }
    if (auto const& storage = event.release) {
      if (seen.insert(storage->key).second) released.push_back(*storage);
      Status& status = state[storage->key];
      status.callerFreed |= !status.mayOwn;
      status.untouched = false;
    }
    if (auto const& storage = event.acquire) {
      Status& status = state[storage->key];
      status.callerFreed = status.reassociated = false;
      if (!event.reallocates) {
        status.mayOwn |= status.untouched;
        status.untouched = false;
      }
    }
  }

  /// On the arm of a branch where ``cond`` shows a storage is ALLOCATED, no path has released it.
  static void refine(State& state, mlir::Value cond, bool holds) {
    auto* const def = cond.getDefiningOp();
    if (!def) return;
    if (auto negated = mlir::dyn_cast<mlir::arith::XOrIOp>(def)) {
      if (mlir::matchPattern(negated.getRhs(), mlir::m_One())) refine(state, negated.getLhs(), !holds);
    } else if (mlir::isa<mlir::arith::AndIOp, mlir::arith::OrIOp>(def)) {
      if (holds == mlir::isa<mlir::arith::AndIOp>(def))
        for (mlir::Value operand : def->getOperands()) refine(state, operand, holds);
    } else if (auto cmp = mlir::dyn_cast<mlir::arith::CmpIOp>(def)) {
      auto const predicate = cmp.getPredicate();
      if (predicate != mlir::arith::CmpIPredicate::ne && predicate != mlir::arith::CmpIPredicate::eq) return;
      if (!mlir::matchPattern(cmp.getRhs(), mlir::m_Zero())) return;
      mlir::Value address = cmp.getLhs();
      while (auto convert = address.getDefiningOp<fir::ConvertOp>()) address = convert.getValue();
      auto box = address.getDefiningOp<fir::BoxAddrOp>();
      if (!box || (predicate == mlir::arith::CmpIPredicate::ne) != holds) return;
      if (auto storage = callerStorage(box.getVal()))
        if (auto const it = state.find(storage->key); it != state.end()) it->second.callerFreed = false;
    }
  }
};

struct RecordCallerDeallocationsPass
    : public mlir::PassWrapper<RecordCallerDeallocationsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecordCallerDeallocationsPass)

  llvm::StringRef getArgument() const final { return "hlfir-record-caller-deallocations"; }
  llvm::StringRef getDescription() const final {
    return "List the DEALLOCATEs and pointer assignments of the caller's storage that the bindings could not hand "
           "back.";
  }

  void runOnOperation() override {
    auto module = getOperation();
    llvm::SmallVector<mlir::Attribute, 4> reasons;
    module.walk([&](mlir::func::FuncOp func) {
      Releases releases(func);
      auto const exit = releases.run(func.getBody(), State{});
      if (!exit) return;
      for (auto const& [key, name, given] : releases.released)
        if (auto const it = exit->find(key); it != exit->end() && it->second.callerFreed)
          reasons.push_back(mlir::StringAttr::get(
              module.getContext(),
              "DEALLOCATE of '" + name +
                  "' is not handed back: the caller owns it and the kernel does not ALLOCATE it again on every path, "
                  "so "
                  "the bindings would leave the caller's allocated, which is unsupported. Put the ALLOCATE after the "
                  "DEALLOCATE under the same IF, or leave the DEALLOCATE to the caller"));
      for (auto const& [key, name, given] : releases.associated) {
        auto const it = exit->find(key);
        if (it == exit->end() || !it->second.reassociated) continue;
        std::string const lost = "the pointer '" + name +
                                 "' is not handed back: the kernel associates or nullifies it, and the bindings would "
                                 "leave the caller's as it was";
        // ICON's ocean solver keeps its arguments in components of a module record, for its own use.
        if (llvm::StringRef(name).contains('%'))
          llvm::errs() << "warning: " << lost << ". Associate it again after the call if the caller reads it\n";
        else
          reasons.push_back(mlir::StringAttr::get(
              module.getContext(), lost + ", which is unsupported. Use a local pointer, associate it outside the "
                                          "kernel, or call the SDFG directly"));
      }
    });
    if (!reasons.empty()) module->setAttr(kCallerDeallocationsAttr, mlir::ArrayAttr::get(module.getContext(), reasons));
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRecordCallerDeallocationsPass() {
  return std::make_unique<RecordCallerDeallocationsPass>();
}

}  // namespace hlfir_bridge
