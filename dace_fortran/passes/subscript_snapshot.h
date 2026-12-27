// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Keeps the subscripts of an alias, and the bounds of a declared array, at the value they were taken with.

#pragma once

#include <optional>
#include <string>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "passes/PassUtils.h"

namespace hlfir_bridge {

/// A variable, or a member of one, that a load reads or a statement writes.
struct MemoryAccess {
  const void* root = nullptr;  ///< dummy, local or module variable, null when unknown
  llvm::SmallVector<mlir::Attribute, 2> members;
  mlir::Type element;
  bool throughPointer = false;
  bool target = false;

  static MemoryAccess of(mlir::Value v) {
    MemoryAccess out;
    out.element = unwrapFIRWrappers(v.getType());
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(out.element)) out.element = seq.getEleTy();
    while (v) {
      auto* const def = v.getDefiningOp();
      if (!def || mlir::isa<fir::AllocaOp, fir::AllocMemOp>(def)) {
        out.root = v.getAsOpaquePointer();
        break;
      }
      if (auto addr = mlir::dyn_cast<fir::AddrOfOp>(def)) {
        out.root = addr.getSymbol().getRootReference().getAsOpaquePointer();
        break;
      }
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
        auto const flags = decl.getFortranAttrs();
        if (flags && bitEnumContainsAny(*flags, fir::FortranVariableFlagsEnum::target)) out.target = true;
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
        if (auto member = dg.getComponentAttr()) out.members.insert(out.members.begin(), member);
      } else if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
        if (auto box = mlir::dyn_cast<fir::BaseBoxType>(ld.getType()))
          if (mlir::isa<fir::PointerType>(box.getEleTy())) out.throughPointer = true;
      } else if (!mlir::isa<fir::ConvertOp, fir::EmboxOp, fir::ReboxOp, fir::BoxAddrOp, hlfir::CopyInOp>(def)) {
        break;
      }
      v = def->getOperand(0);
    }
    return out;
  }

  bool mayOverlap(const MemoryAccess& other) const {
    // A POINTER reaches any TARGET of its own type.
    bool const viaPointer =
        (throughPointer && (other.target || other.throughPointer)) || (other.throughPointer && target);
    if (viaPointer && element == other.element) return true;
    if (!root || root != other.root) return false;
    for (auto [a, b] : llvm::zip(members, other.members))
      if (a != b) return false;
    return true;
  }
};

/// The bridge reads a scalar by name where its value is used, so a subscript of an alias (an inlined dummy, ASSOCIATE,
/// POINTER) is evaluated at each use of the alias, past any reassignment of the scalars in it.  ``keep`` copies such a
/// scalar into ``<name><tag><n>`` at the association, only where a write can happen before a use.
class SubscriptSnapshots {
 public:
  /// ``count`` numbers the snapshots, so that instances sharing it never repeat a name.
  SubscriptSnapshots(mlir::func::FuncOp func, llvm::StringRef tag, unsigned& count)
      : func(func), tag(tag.str()), count(count) {
    // A wait completes a receive posted anywhere in the function.
    llvm::SmallVector<mlir::Value, 4> received;
    func.walk([&](fir::CallOp call) {
      if (mpiRoutine(call) == "irecv" && call->getNumOperands() > 0) received.push_back(call->getOperand(0));
    });
    func.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* op) {
      order[op] = order.size();
      if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) add(op, st.getMemref());
      if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) add(op, as.getLhs());
      if (auto save = mlir::dyn_cast<fir::SaveResultOp>(op)) add(op, save.getMemref());
      if (auto out = mlir::dyn_cast<hlfir::CopyOutOp>(op))
        for (mlir::Value v : out->getOperands()) add(op, v);
      if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
        auto const outputs = integerOutputs(call);
        for (auto [i, v] : llvm::enumerate(call->getOperands()))
          if (mlir::isa<fir::ReferenceType, fir::BaseBoxType>(v.getType()) && !externalOnlyReads(call, i) &&
              (!outputs || llvm::is_contained(*outputs, i)))
            add(op, v);
        if (auto const name = mpiRoutine(call); name == "wait" || name == "waitall")
          for (mlir::Value buffer : received) add(op, buffer);
      }
      if (auto yield = mlir::dyn_cast<hlfir::YieldOp>(op))
        if (auto* const region = op->getParentRegion(); isDestination(region)) add(op, yield.getEntity());
    });
  }

  /// The ops that read or write through ``alias``, following the views made of it.  Of a loaded bound: the ops that
  /// use it, directly or through an array declared with it.
  static llvm::SmallVector<mlir::Operation*, 8> usesOf(mlir::Value alias) {
    llvm::SmallVector<mlir::Operation*, 8> out;
    llvm::SmallVector<mlir::Value, 8> work{alias};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value const v = work.pop_back_val();
      if (!seen.insert(v).second) continue;
      for (auto* user : v.getUsers()) {
        bool const view =
            mlir::isa<hlfir::DeclareOp, hlfir::DesignateOp, fir::ConvertOp, fir::EmboxOp, fir::ReboxOp, fir::BoxAddrOp,
                      hlfir::CopyInOp, fir::ShapeOp, fir::ShapeShiftOp, fir::ShiftOp, fir::AllocaOp>(user) ||
            user->getDialect()->getNamespace() == "arith" ||
            (mlir::isa<fir::LoadOp>(user) && mlir::isa<fir::BaseBoxType>(user->getResult(0).getType()));
        if (view)
          work.append(user->result_begin(), user->result_end());
        else
          out.push_back(user);
      }
    }
    return out;
  }

  /// Fix the subscripts and extents of ``dg`` for the ``uses`` of the alias built on it.
  void keep(hlfir::DesignateOp dg, llvm::ArrayRef<mlir::Operation*> uses) {
    llvm::SmallVector<mlir::Value, 8> roots(dg.getIndices().begin(), dg.getIndices().end());
    if (auto shape = dg.getShape()) roots.push_back(shape);
    llvm::SmallVector<fir::LoadOp, 4> loads;
    collectLoads(roots, loads);
    for (auto ld : loads)
      if (changesBefore(ld, uses)) snapshot(ld);
  }

  /// Fix the loads that the bounds of declared arrays are computed from.  Fortran takes them once, and the bridge would
  /// read the scalar again at each later use (``size(w)``, an index offset).  ``extents`` are those the body allocates
  /// with: DaCe places an array itself and refuses a size assigned while it lives, so any later write counts.  For the
  /// other ``declares`` only a write before a use does.  ``copied`` gets each declare that now reads a copy.
  void keepBounds(llvm::ArrayRef<mlir::Value> extents, llvm::ArrayRef<hlfir::DeclareOp> declares,
                  llvm::function_ref<void(hlfir::DeclareOp)> copied) {
    llvm::SetVector<mlir::Operation*> stale;
    llvm::SmallVector<fir::LoadOp, 4> loads;
    collectLoads(extents, loads);
    for (auto ld : loads)
      if (!isRuntimeElement(ld) && writtenAfter(ld)) stale.insert(ld);
    for (auto decl : declares) {
      loads.clear();
      collectLoads({decl.getShape()}, loads);
      for (auto ld : loads)
        if (!isRuntimeElement(ld) && changesBefore(ld, usesOf(ld.getResult()))) stale.insert(ld);
    }
    for (auto decl : declares) {
      loads.clear();
      collectLoads({decl.getShape()}, loads);
      if (llvm::any_of(loads, [&](fir::LoadOp ld) { return stale.contains(ld); })) copied(decl);
    }
    for (auto* ld : stale) snapshot(mlir::cast<fir::LoadOp>(ld));
  }

 private:
  struct Write {
    mlir::Operation* op;
    MemoryAccess access;
  };

  void add(mlir::Operation* op, mlir::Value v) { writes.push_back({op, MemoryAccess::of(v)}); }

  /// ``bcast`` of ``_QPmpi_bcast``, empty for a callee that is no MPI routine.
  static llvm::StringRef mpiRoutine(fir::CallOp call) {
    auto const callee = call.getCallee();
    if (!callee) return {};
    llvm::StringRef name = callee->getRootReference().getValue();
    return name.consume_front("_QPmpi_") ? name : llvm::StringRef();
  }

  /// The operands an integer can come back through from a BLAS or MPI routine, nullopt for any other callee.  BLAS
  /// writes none.  MPI writes its receive buffers, ``status``, ``request`` and ``ierr``, and leaves counts, types,
  /// ranks, tags and communicators alone.
  static std::optional<llvm::SmallVector<unsigned, 3>> integerOutputs(fir::CallOp call) {
    static llvm::StringMap<llvm::SmallVector<unsigned, 3>> const mpi{
        {"send", {6}},         {"recv", {0, 6, 7}}, {"isend", {6, 7}},      {"irecv", {0, 6, 7}}, {"allreduce", {1, 6}},
        {"reduce", {1, 7}},    {"bcast", {0, 5}},   {"alltoall", {3, 7}},   {"gather", {3, 8}},   {"gatherv", {3, 9}},
        {"allgather", {3, 7}}, {"wait", {0, 1, 2}}, {"waitall", {1, 2, 3}}, {"barrier", {1}}};
    if (auto const it = mpi.find(mpiRoutine(call)); it != mpi.end()) return it->second;
    auto const callee = call.getCallee();
    if (!callee) return std::nullopt;
    llvm::StringRef name = callee->getRootReference().getValue();
    if (!name.consume_front("_QP") || name.empty() || !llvm::StringRef("sdcz").contains(name.front()))
      return std::nullopt;
    if (llvm::is_contained({"gemm", "gemv", "axpy", "copy", "scal", "dot", "dotu", "dotc", "ger", "geru", "gerc",
                            "syrk", "herk", "trsm", "trmm", "symm", "hemm", "swap"},
                           name.drop_front()))
      return llvm::SmallVector<unsigned, 3>{};
    return std::nullopt;
  }

  /// True for the left-hand side region of a ``region_assign``, the ``elemental_addr`` of a vector subscript included.
  static bool isDestination(mlir::Region* region) {
    auto* parent = region->getParentOp();
    if (mlir::isa<hlfir::ElementalAddrOp>(parent)) {
      region = parent->getParentRegion();
      parent = region->getParentOp();
    }
    auto assign = mlir::dyn_cast<hlfir::RegionAssignOp>(parent);
    return assign && region == &assign.getLhsRegion();
  }

  /// The integer loads that ``values`` are computed from.
  static void collectLoads(llvm::ArrayRef<mlir::Value> values, llvm::SmallVectorImpl<fir::LoadOp>& out) {
    llvm::SmallVector<mlir::Value, 8> work(values.begin(), values.end());
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value const v = work.pop_back_val();
      auto* const def = v.getDefiningOp();
      if (!def || !seen.insert(v).second) continue;
      auto ld = mlir::dyn_cast<fir::LoadOp>(def);
      if (ld && v.getType().isIntOrIndex())
        out.push_back(ld);
      else if (!ld)
        work.append(def->operand_begin(), def->operand_end());
    }
  }

  /// Everything a load of ``ld`` reads: its variable and, for an element, the scalars in its own subscripts.
  static llvm::SmallVector<MemoryAccess, 2> readsOf(fir::LoadOp ld) {
    llvm::SmallVector<MemoryAccess, 2> out{MemoryAccess::of(ld.getMemref())};
    for (auto dg = ld.getMemref().getDefiningOp<hlfir::DesignateOp>(); dg;
         dg = dg.getMemref().getDefiningOp<hlfir::DesignateOp>()) {
      llvm::SmallVector<fir::LoadOp, 2> inner;
      llvm::SmallVector<mlir::Value, 4> const indices(dg.getIndices().begin(), dg.getIndices().end());
      collectLoads(indices, inner);
      for (auto i : inner) out.append(readsOf(i));
    }
    return out;
  }

  /// An element read with a runtime subscript (``w(sizes(sel))``).  The bridge names such a bound by a value symbol
  /// it seeds at entry.
  static bool isRuntimeElement(fir::LoadOp ld) {
    auto dg = ld.getMemref().getDefiningOp<hlfir::DesignateOp>();
    return dg && llvm::any_of(dg.getIndices(), [](mlir::Value i) { return !foldConstIntMinimal(i); });
  }

  static bool isLoop(mlir::Operation* op) {
    return mlir::isa<fir::DoLoopOp, fir::IterWhileOp, mlir::scf::ForOp, mlir::scf::WhileOp>(op);
  }

  /// True when a write of what ``ld`` reads can run after it.
  bool writtenAfter(fir::LoadOp ld) {
    auto const at = order.find(ld.getOperation());
    if (at == order.end()) return false;  // a load of an earlier snapshot
    auto const reads = readsOf(ld);
    return llvm::any_of(writes, [&](const Write& write) {
      if (llvm::none_of(reads, [&](const MemoryAccess& r) { return r.mayOverlap(write.access); })) return false;
      if (!func.getBody().hasOneBlock() || order.lookup(write.op) > at->second) return true;
      // An earlier write in a loop around both runs again in the next iteration.
      for (auto* p = ld->getParentOp(); p; p = p->getParentOp())
        if (isLoop(p) && p->isAncestor(write.op)) return true;
      return false;
    });
  }

  bool changesBefore(fir::LoadOp ld, llvm::ArrayRef<mlir::Operation*> uses) {
    auto const at = order.find(ld.getOperation());
    if (at == order.end()) return false;  // a load of an earlier snapshot
    auto const reads = readsOf(ld);
    // Unstructured control flow gives no order to compare.
    bool const unordered = !func.getBody().hasOneBlock();
    for (auto const& write : writes) {
      if (llvm::none_of(reads, [&](const MemoryAccess& r) { return r.mayOverlap(write.access); })) continue;
      if (unordered) return true;
      for (auto* use : uses) {
        if (order.lookup(write.op) > at->second && order.lookup(write.op) < order.lookup(use)) return true;
        // A later iteration of a loop entered after the association.
        for (auto* p = use->getParentOp(); p && !p->isAncestor(ld); p = p->getParentOp())
          if (isLoop(p) && p->isAncestor(write.op)) return true;
      }
    }
    return false;
  }

  void snapshot(fir::LoadOp ld) {
    auto decl = traceToRootDeclare(ld.getMemref());
    std::string name = "subscript";
    if (decl) {
      auto const uniq = decl.getUniqName().str();
      name = uniq.substr(uniq.rfind('E') + 1);  // npos + 1 == 0
    }
    std::string const uniq = "_QF" + enclosingScopeName(ld) + "E" + name + tag + std::to_string(count++);
    mlir::OpBuilder b(ld.getContext());
    b.setInsertionPointToStart(&func.getBody().front());
    auto alloca = b.create<fir::AllocaOp>(ld.getLoc(), ld.getType());
    auto copy = b.create<hlfir::DeclareOp>(ld.getLoc(), alloca.getResult(), uniq, /*shape=*/mlir::Value{});
    b.setInsertionPointAfter(ld);
    auto assign = b.create<hlfir::AssignOp>(ld.getLoc(), ld.getResult(), copy.getResult(0));
    auto reload = b.create<fir::LoadOp>(ld.getLoc(), copy.getResult(0));
    ld.getResult().replaceAllUsesExcept(reload.getResult(), assign);
  }

  mlir::func::FuncOp func;
  std::string tag;
  llvm::DenseMap<mlir::Operation*, size_t> order;
  llvm::SmallVector<Write, 16> writes;
  unsigned& count;
};

}  // namespace hlfir_bridge
