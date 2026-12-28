// Copyright 2026 ETH Zurich and the dace-fortran authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Block walker: ops to ASTNodes (calls, loops, branches, assigns) and the extractAST entry point.
#include <cctype>
#include <functional>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "bridge/ast/ast_helpers.h"
#include "bridge/ast/ast_internal.h"
#include "bridge/extract_vars.h"
#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace hlfir_bridge {

// An scf.index_switch (per-exit side effects of a loop EXIT / RETURN / GOTO) as chained conditionals.
static std::vector<ASTNode> buildIndexSwitchNodes(mlir::scf::IndexSwitchOp sw);

// flang's OPTIONAL present-select (``if %assoc {present} else {fir.absent}``): address marshalling only.
template <typename IfOpT>
static bool isOptionalPresentSelect(IfOpT op) {
  if (op.getNumResults() == 0) return false;
  mlir::Region& e = op.getElseRegion();
  if (e.empty()) return false;
  auto* term = e.back().getTerminator();
  if (!term || term->getNumOperands() != 1) return false;
  return mlir::isa_and_nonnull<fir::AbsentOp>(term->getOperand(0).getDefiningOp());
}

// An IF whose condition folded to a constant (``IF (dim2 == 2)`` with ``dim2 = SIZE(f_in(1, :))`` of a one-column
// section) contributes only its live branch: the dead one may index past the section, which DaCe rejects.
template <typename IfOpT>
static bool spliceConstantBranch(IfOpT op, std::vector<ASTNode>& nodes) {
  auto cst = op.getCondition().template getDefiningOp<mlir::arith::ConstantOp>();
  auto value = cst ? mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()) : nullptr;
  if (!value || op.getNumResults() != 0) return false;
  mlir::Region& live = value.getInt() != 0 ? op.getThenRegion() : op.getElseRegion();
  if (!live.empty())
    for (auto& n : buildAST(live.front())) nodes.push_back(std::move(n));
  return true;
}

/// The op of ``block`` right after the last op ``v`` takes its value from: a load, or an op whose regions compute a
/// result. Renderers read memory by name, so a snapshot placed here sees the writes before those loads and none after.
/// The block's first op when ``v`` has no such input in ``block``.
static mlir::Operation* firstOpAfterInputsOf(mlir::Value v, mlir::Block& block) {
  mlir::Operation* last = nullptr;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  llvm::SmallVector<mlir::Value, 16> worklist{v};
  while (!worklist.empty()) {
    auto* d = worklist.pop_back_val().getDefiningOp();
    if (!d || d->getBlock() != &block || !seen.insert(d).second) continue;
    if ((mlir::isa<fir::LoadOp>(d) || d->getNumRegions() > 0) && (!last || last->isBeforeInBlock(d))) last = d;
    worklist.append(d->operand_begin(), d->operand_end());
  }
  return last ? last->getNextNode() : &block.front();
}

/// True iff ``v`` is a result of an scf.if in ``block``, through the integer casts lift-cf-to-scf threads it with.
static bool isScfIfResultIn(mlir::Value v, mlir::Block& block) {
  while (auto* d = v.getDefiningOp()) {
    if (mlir::isa<mlir::scf::IfOp>(d)) return d->getBlock() == &block;
    if (!mlir::isa<mlir::arith::TruncIOp, mlir::arith::ExtUIOp, fir::ConvertOp>(d)) return false;
    v = d->getOperand(0);
  }
  return false;
}

/// The source location as text, for diagnostics.
static std::string locationText(mlir::Location loc) {
  std::string text;
  llvm::raw_string_ostream os(text);
  loc.print(os);
  return text;
}

/// The callee symbol of ``call`` as printed (``@name``), empty for an indirect call.
static std::string printedCallee(fir::CallOp call) {
  std::string text;
  if (auto ref = call.getCallee()) {
    llvm::raw_string_ostream os(text);
    ref->print(os);
  }
  return text;
}

/// Trace a ``fir.freemem`` operand to the raw Fortran name of its owning declare (or component designate).
static std::string traceFreememRawName(fir::FreeMemOp fm) {
  mlir::Value const ref = peelToDescriptorRef(fm.getHeapref());
  std::string const uniq = declareUniqName(ref);
  return uniq.empty() && ref ? traceToDecl(ref) : extractName(uniq);
}

/// Snapshot/restore the thread-local alloc-alias map across conditional arms so one arm's local ALLOCATE/DEALLOCATE
/// cannot clobber the other arm's live alias.
template <typename ThenFn, typename ElseFn>
static void walkConditionalAllocAliases(ThenFn&& runThen, ElseFn&& runElse) {
  auto before = snapshotAllocAliases();
  runThen();
  auto afterThen = snapshotAllocAliases();
  restoreAllocAliases(before);
  runElse();
  auto afterElse = snapshotAllocAliases();
  for (auto const& [raw, alias] : afterThen) afterElse.try_emplace(raw, alias);
  restoreAllocAliases(afterElse);
}

static ASTNode buildScfIfAsConditional(mlir::scf::IfOp ifOp) {
  ASTNode c;
  c.kind = "conditional";
  c.condition = buildBoolExpr(ifOp.getCondition(), 0);

  auto walkArm = [&](mlir::Region& region) -> std::vector<ASTNode> {
    if (region.empty()) return {};
    // scf.if yields values -> one scalar_assign per result, snapshotted where the arm computes the value.
    YieldSnapshots snapshots;
    auto* terminator = region.front().getTerminator();
    if (ifOp.getNumResults() > 0 && mlir::isa<mlir::scf::YieldOp>(terminator))
      for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
        mlir::Value const yielded = terminator->getOperand(i);
        snapshots[firstOpAfterInputsOf(yielded, region.front())].emplace_back(ifOp.getResult(i), yielded);
      }
    return walkSCFBeforeRegion(region.front(), snapshots);
  };

  walkConditionalAllocAliases([&] { c.children = walkArm(ifOp.getThenRegion()); },
                              [&] {
                                if (!ifOp.getElseRegion().empty()) c.else_children = walkArm(ifOp.getElseRegion());
                              });
  return c;
}

/// Rejects ``a(i) % p => target``: a POINTER component of an array ELEMENT rebound to new storage (e.g. QE buiol's
/// ``new(i) % data => old(i) % data``, a linked list of regrowable pointer records).  The flattened companion array has
/// no per-element descriptor to retarget, so lowering the store as a value assign would silently miscompile.
static void rejectElementPointerComponentRebind(fir::StoreOp st) {
  if (!mlir::isa<fir::BaseBoxType>(st.getValue().getType())) return;
  auto comp = mlir::dyn_cast_or_null<hlfir::DesignateOp>(st.getMemref().getDefiningOp());
  if (!comp || !comp.getComponentAttr()) return;
  auto elem = mlir::dyn_cast_or_null<hlfir::DesignateOp>(comp.getMemref().getDefiningOp());
  if (!elem || elem.getComponentAttr() || elem.getIndices().empty()) return;
  throw UnsupportedConstruct("pointer assignment to the component '" + comp.getComponentAttr().getValue().str() +
                             "' of an array element (``" + traceToDecl(elem.getMemref()) + "(i) % " +
                             comp.getComponentAttr().getValue().str() + " => ...``) at " + locationText(st.getLoc()) +
                             " is not supported: keep the enclosing procedure external with "
                             "dace_fortran.external.keep_external(<name>, c_name=<bind(c) shim>, libraries=(...,))");
}

static void materialiseCondReductions(mlir::Value condVal, std::vector<ASTNode>& nodes);

/// Appends ``<synth of result> = yielded``, after the Reduce nodes it needs.  Rendered by buildBoolExpr first so a
/// multi-element AND keeps its subscripts (a bare ``rsdnm < tolrsd`` compares pointers).
static void appendSynthAssign(std::vector<ASTNode>& out, mlir::Value result, mlir::Value yielded) {
  materialiseCondReductions(yielded, out);
  ASTNode a;
  a.kind = "assign";
  a.target = scfSynthName(result);
  a.expr = buildBoolExpr(yielded, 0);
  if (a.expr == "?") a.expr = buildExpr(yielded, 0);
  a.target_is_array = false;
  collectReadAccesses(yielded, a.accesses, 0);
  out.push_back(std::move(a));
}
// Defined in extract_vars.cpp: 0-based per-dim subset strings of a section, relative to ``sourceOffsets`` when given.
std::vector<std::string> renderDesignateSubsetStrings(hlfir::DesignateOp sec,
                                                      llvm::ArrayRef<std::string> sourceOffsets = {});
static void dispatchScfWhileCall(fir::CallOp call, std::vector<ASTNode>& out);
static ASTNode buildWhileNode(mlir::scf::WhileOp whileOp);

// Whether ``v`` loads an array element: traceToDecl would stop at the array's declare and drop the subscript.
static bool isArrayElementLoad(mlir::Value v) {
  for (int i = 0; i < 32 && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) return !isModuleRecordScalarMember(dg);
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
      v = ld.getMemref();
      continue;
    }
    break;
  }
  return false;
}

// Loop bounds of ``doLoop`` on ``n``: the traced name for a scalar, a subscripted form for an array-element bound.
static void setDoLoopBounds(ASTNode& n, fir::DoLoopOp doLoop) {
  // ``int(x)`` is a computed bound: only an integer chain may read as the name it traces to.
  auto peelsFloat = [](mlir::Value v) {
    for (auto cv = v.getDefiningOp<fir::ConvertOp>(); cv; cv = cv.getValue().getDefiningOp<fir::ConvertOp>())
      if (mlir::isa<mlir::FloatType>(cv.getValue().getType())) return true;
    return false;
  };
  bool const computed = peelsFloat(doLoop.getUpperBound());
  if (auto c = traceConstInt(doLoop.getUpperBound())) {
    n.loop_bound = std::to_string(*c);
  } else if (isArrayElementLoad(doLoop.getUpperBound())) {
    // Subscripted form below; ``buildExpr`` names an array bare, for the connector no bound has.
  } else if (computed) {
    n.loop_bound = buildExpr(doLoop.getUpperBound(), 0);
  } else {
    n.loop_bound = traceToDecl(doLoop.getUpperBound());
  }
  if (n.loop_bound.empty()) n.loop_bound = buildIndexExpr(doLoop.getUpperBound(), 0);
  // buildIndexExpr gives up on box_dims of a local allocatable; a scalar bound can use buildExpr.
  if (n.loop_bound == "?") n.loop_bound = buildExpr(doLoop.getUpperBound(), 0);
  n.loop_lower = traceLB(doLoop.getLowerBound());
  if (n.loop_lower < 0) {
    if (!isArrayElementLoad(doLoop.getLowerBound())) {
      auto sym = traceToDecl(doLoop.getLowerBound());
      if (!sym.empty()) n.loop_lower_expr = sym;
    }
    if (n.loop_lower_expr.empty()) n.loop_lower_expr = buildIndexExpr(doLoop.getLowerBound(), 0);
  }
}

// The nodes of a run of ops.  A ``scf.while`` region lowers its assigns through this, as a plain block does.
static std::vector<ASTNode> buildOps(llvm::iterator_range<mlir::Block::iterator> ops);

// Numbers the ``__brk_<n>`` / ``__brkc_<n>`` names, from zero in every build.
static thread_local int kBrkCounter = 0;

std::vector<ASTNode> walkSCFBeforeRegion(mlir::Block& block, const YieldSnapshots& snapshots) {
  std::vector<ASTNode> out;
  // The break value is snapshotted at body START: re-evaluated after an in-body scf.if it fires one iteration early.
  std::string brkSynthName;
  std::optional<ASTNode> deferredSnap;  // break snapshot waiting for the block's switch chain (see below)
  mlir::scf::ConditionOp pendingCondOp;
  for (auto& op : block) {
    if (auto condOp = mlir::dyn_cast<mlir::scf::ConditionOp>(op)) {
      pendingCondOp = condOp;
      break;
    }
  }
  if (pendingCondOp) {
    auto condVal = pendingCondOp.getCondition();
    // Without the Reduce node a runtime-extent ``DO WHILE (MAXVAL(a) > 0)`` renders as "?".
    materialiseCondReductions(condVal, out);
    size_t const scMapBefore = kScfValueMap.size();
    // A condition an scf.if in this block yields is snapshotted inside that arm: the guard reads its synth scalar.
    bool const armSnapshots = isScfIfResultIn(condVal, block);
    auto b = armSnapshots ? std::string{} : buildBoolExpr(condVal, 0);
    if (!b.empty() && b != "?") {
      std::vector<AccessInfo> condAccesses;
      collectReadAccesses(condVal, condAccesses, 0);
      int const brkId = kBrkCounter++;
      // Rendering may have registered an index_switch result whose chain the walk below emits: the snapshot then has to
      // wait, else it reads the synth before the switch assigns it.
      bool const deferSnap = kScfValueMap.size() != scMapBefore;
      ASTNode snap;
      snap.kind = "assign";
      snap.expr = b;  // bare names; emit_tasklet wires the subscripts
      snap.target_is_array = false;
      // Array-dependent breaks go into a ``__brkc_`` scalar through a tasklet, keeping reads off the interstate edge.
      brkSynthName = (condAccesses.empty() ? "__brk_" : "__brkc_") + std::to_string(brkId);
      snap.target = brkSynthName;
      snap.accesses = std::move(condAccesses);
      if (deferSnap)
        deferredSnap = std::move(snap);
      else
        out.push_back(std::move(snap));
    }
  }
  for (auto& op : block) {
    if (auto it = snapshots.find(&op); it != snapshots.end())
      for (auto const& [result, yielded] : it->second) appendSynthAssign(out, result, yielded);
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      if (isOptionalPresentSelect(ifOp)) continue;  // dead optional-present marshalling select
      out.push_back(buildScfIfAsConditional(ifOp));
      continue;
    }
    // lift-cf-to-scf leaves fir.if as-is; unhandled, its body would be silently dropped.
    if (auto firIfOp = mlir::dyn_cast<fir::IfOp>(op)) {
      if (isOptionalPresentSelect(firIfOp)) continue;  // dead optional-present marshalling select
      ASTNode n;
      n.kind = "conditional";
      n.condition = buildBoolExpr(firIfOp.getCondition(), 0);
      // Without the reads DaCe takes array names for bare symbols and emits a pointer compare.
      collectReadAccesses(firIfOp.getCondition(), n.accesses, 0);
      walkConditionalAllocAliases(
          [&] {
            if (!firIfOp.getThenRegion().empty()) n.children = buildAST(firIfOp.getThenRegion().front());
          },
          [&] {
            if (!firIfOp.getElseRegion().empty()) n.else_children = buildAST(firIfOp.getElseRegion().front());
          });
      out.push_back(std::move(n));
      continue;
    }
    if (auto condOp = mlir::dyn_cast<mlir::scf::ConditionOp>(op)) {
      // After the block's switch chains, before the guard that reads it.
      if (deferredSnap) {
        out.push_back(std::move(*deferredSnap));
        deferredSnap.reset();
      }
      // The post-loop index_switch reads the carried results (the exit reason).
      if (auto whileOp = condOp->getParentOfType<mlir::scf::WhileOp>()) {
        auto args = condOp.getArgs();
        for (unsigned i = 0; i < args.size() && i < whileOp.getNumResults(); ++i) {
          appendSynthAssign(out, whileOp.getResult(i), args[i]);
        }
      }
      ASTNode guard;
      guard.kind = "conditional";
      guard.condition = "not (" + (brkSynthName.empty() ? buildBoolExpr(condOp.getCondition(), 0) : brkSynthName) + ")";
      ASTNode brk;
      brk.kind = "break";
      guard.children.push_back(std::move(brk));
      out.push_back(std::move(guard));
      continue;
    }
    if (auto sw = mlir::dyn_cast<mlir::scf::IndexSwitchOp>(op)) {
      auto chain = buildIndexSwitchNodes(sw);
      for (auto& c : chain) out.push_back(std::move(c));
      continue;
    }
    if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      for (auto& n : buildOps({op.getIterator(), std::next(op.getIterator())})) out.push_back(std::move(n));
      continue;
    }
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      // Counter bumps of the lifted loop, for declared variables and bare-alloca scratch.
      rejectElementPointerComponentRebind(st);
      auto memref = st.getMemref();
      auto target = traceToDecl(memref);
      if (target.empty())
        if (auto* md = memref.getDefiningOp())
          if (mlir::isa<fir::AllocaOp>(md)) target = allocaSynthName(memref);
      if (target.empty()) continue;
      auto expr = buildExpr(st.getValue(), 0);
      // An unrenderable RHS is almost always the implicit IV writeback, which the do-loop emitter handles.
      if (expr == "?") continue;
      ASTNode a;
      a.kind = "assign";
      a.target = target;
      a.expr = expr;
      a.target_is_array = false;
      out.push_back(std::move(a));
      continue;
    }
    if (auto innerWhile = mlir::dyn_cast<mlir::scf::WhileOp>(op)) {
      out.push_back(buildWhileNode(innerWhile));
      continue;
    }
    // A do loop inside a loop with an early return.
    if (auto doLoop = mlir::dyn_cast<fir::DoLoopOp>(op)) {
      ASTNode n;
      n.kind = "loop";
      n.loop_iter = traceLoopIter(doLoop);
      setDoLoopBounds(n, doLoop);
      if (auto stepC = traceConstInt(doLoop.getStep())) n.loop_step = *stepC;
      static thread_local int kSCFDoLoopIterCounter = 0;
      auto& loopBlock = doLoop.getRegion().front();
      IndexBindings bindings;
      if (n.loop_iter.empty() && loopBlock.getNumArguments() > 0) {
        n.loop_iter = "_scfdoit_" + std::to_string(kSCFDoLoopIterCounter++);
        bindings.bind(loopBlock.getArgument(0), n.loop_iter);
      }
      n.children = buildAST(loopBlock);
      out.push_back(std::move(n));
      continue;
    }
    if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
      dispatchScfWhileCall(call, out);
      continue;
    }
    // Pure-value ops need no node.  A write effect (or unexplained regions) must not be dropped silently.
    auto opName = op.getName().getStringRef();
    static const llvm::StringSet<> kKnownBenign = {
        // Scope marker for dummy arguments -- pure metadata, no runtime effect.
        "fir.dummy_scope",
    };
    if (kKnownBenign.contains(opName)) continue;

    auto effects = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(op);
    bool hasWriteEffect = false;
    if (effects) {
      llvm::SmallVector<mlir::MemoryEffects::EffectInstance, 4> instances;
      effects.getEffects(instances);
      for (auto& e : instances)
        if (mlir::isa<mlir::MemoryEffects::Write>(e.getEffect())) {
          hasWriteEffect = true;
          break;
        }
    } else if (op.getNumRegions() > 0) {
      hasWriteEffect = true;  // regions without the effect interface may carry effects
    }
    if (hasWriteEffect) {
      throw std::runtime_error("walkSCFBeforeRegion: unhandled side-effecting op '" + opName.str() +
                               "' inside an scf.while body.  Its effects would be silently "
                               "dropped from the SDFG.  Add a handler in "
                               "bridge/ast/dispatch.cpp::walkSCFBeforeRegion (see the "
                               "fir::IfOp pattern at the top of the for-loop), or "
                               "allowlist via ``kKnownBenign`` if the op is a pure marker.");
    }
  }
  if (deferredSnap) out.push_back(std::move(*deferredSnap));  // safety net; normally pushed at the condition op
  return out;
}

static ASTNode buildWhileNode(mlir::scf::WhileOp whileOp) {
  ASTNode n;
  n.kind = "while";
  n.condition = "True";  // all break decisions live inside the body.

  if (!whileOp.getBefore().empty()) {
    auto before = walkSCFBeforeRegion(whileOp.getBefore().front());
    n.children.insert(n.children.end(), before.begin(), before.end());
  }
  // The AFTER region holds body statements too.
  if (!whileOp.getAfter().empty()) {
    auto after = walkSCFBeforeRegion(whileOp.getAfter().front());
    n.children.insert(n.children.end(), after.begin(), after.end());
  }
  return n;
}

/// Strip Fortran mangling decorations and lowercase.
static std::string normaliseCalleeName(const std::string& callee) {
  std::string s = callee;
  if (!s.empty() && s[0] == '@') s.erase(0, 1);
  if (s.rfind("_QP", 0) == 0) s.erase(0, 3);
  while (!s.empty() && s.back() == '_') s.pop_back();
  return llvm::StringRef(s).lower();
}

/// The supported mpif.h routines and their argument counts, ierr included.
static const std::map<std::string, size_t> kMpifArgCounts = {
    {"mpi_send", 7},      {"mpi_recv", 8},      {"mpi_isend", 8},      {"mpi_irecv", 8},     {"mpi_wait", 3},
    {"mpi_waitall", 4},   {"mpi_alltoall", 8},  {"mpi_barrier", 2},    {"mpi_allreduce", 7}, {"mpi_bcast", 6},
    {"mpi_comm_rank", 3}, {"mpi_comm_size", 3}, {"mpi_comm_split", 5}, {"mpi_abort", 3},     {"mpi_gatherv", 10},
    {"mpi_gather", 9},    {"mpi_reduce", 8},
};

/// The MPI routine name of a supported callee, else empty.
static std::string mpiCalleeTag(const std::string& callee) {
  std::string s = callee;
  if (!s.empty() && s[0] == '@') s.erase(0, 1);
  if (s.rfind("_QP", 0) == 0) s.erase(0, 3);  // external/global mangling
  std::string low = llvm::StringRef(s).lower();
  if (kMpifArgCounts.count(low)) return low;
  return std::string{};
}

// BLAS / LAPACK recognition by canonical name, onto dace.libraries.blas / lapack nodes.

/// Returns the canonical BLAS routine name (e.g. "dgemm") for a recognised callee, else empty. The D, S, Z and C
/// prefixes map onto the same dtype-dispatched lib node.
static std::string blasCalleeTag(const std::string& callee) {
  std::string low = normaliseCalleeName(callee);
  static const std::set<std::string> recognised = {
      // L1
      "daxpy",
      "saxpy",
      "dscal",
      "sscal",
      "ddot",
      "sdot",
      "dnrm2",
      "snrm2",
      "dasum",
      "sasum",
      "idamax",
      "isamax",
      "dcopy",
      "scopy",
      "dswap",
      "sswap",
      // L2
      "dgemv",
      "sgemv",
      "zgemv",
      "cgemv",
      "dger",
      "sger",
      "dsymv",
      "ssymv",
      // L3
      "dgemm",
      "sgemm",
      "zgemm",
      "cgemm",
      "dsymm",
      "ssymm",
      "dsyrk",
      "ssyrk",
  };
  if (recognised.count(low)) return low;
  return std::string{};
}

/// Returns the canonical LAPACK routine name (e.g. "dgetrf") for a recognised callee, else empty.
static std::string lapackCalleeTag(const std::string& callee) {
  std::string low = normaliseCalleeName(callee);
  static const std::set<std::string> recognised = {
      "dgetrf",
      "sgetrf",
      "dpotrf",
      "spotrf",
  };
  if (recognised.count(low)) return low;
  return std::string{};
}

// Library routines without a handler become "unsupported_libcall" (NotImplementedError), not a broken generic call.
static const std::set<std::string>& knownBlasNames() {
  static const std::set<std::string> names = {
      "drotg",  "srotg",  "drot",   "srot",   "drotmg", "srotmg", "drotm", "srotm", "scnrm2", "dznrm2",
      "scasum", "dzasum", "icamax", "izamax", "dsdot",  "dsbmv",  "ssbmv", "dtrmv", "strmv",  "dtrsv",
      "strsv",  "dgbmv",  "sgbmv",  "dsyr2k", "ssyr2k", "dtrmm",  "strmm", "dtrsm", "strsm",
  };
  return names;
}

static const std::set<std::string>& knownLapackNames() {
  static const std::set<std::string> names = {
      "dgetri", "sgetri", "dgetrs", "sgetrs", "dgesv",  "sgesv",  "dpotrs", "spotrs", "dpotri",
      "spotri", "dposv",  "sposv",  "dsyev",  "ssyev",  "dsyevd", "ssyevd", "dgeev",  "sgeev",
      "dgesvd", "sgesvd", "dgeqrf", "sgeqrf", "dorgqr", "sorgqr", "dormqr", "sormqr",
  };
  return names;
}

/// Lower-cased procedure name of a QE callee, without the ``_QM<mod>P`` / ``_QP`` mangling.
static std::string qeProcName(const std::string& callee) {
  llvm::StringRef name = callee;
  name.consume_front("@");
  // Flang lowercases Fortran names, so only the mangling's own scope letters are uppercase.
  if (name.starts_with("_QM")) name = name.substr(name.rfind('P') + 1);
  return normaliseCalleeName(name.str());
}

// QE's ``fwfft`` / ``invfft`` become one fftcall on the buffer; dfft dims and howmany are not modelled.

/// Returns "forward" for fwfft-family callees, "backward" for invfft-family, else empty. Accepts both generic and
/// specific (fwfft_y/invfft_y/fwfft_b/invfft_b) names.
static std::string qeFftCalleeTag(const std::string& callee) {
  std::string const low = qeProcName(callee);
  if (low == "fwfft" || low == "fwfft_y" || low == "fwfft_b") return "forward";
  if (low == "invfft" || low == "invfft_y" || low == "invfft_b") return "backward";
  return std::string{};
}

/// Returns "real"/"complex" for QE's fft_interpolate_real/fft_interpolate_complex specific subroutines, else empty.
static std::string qeFftInterpolateCalleeTag(const std::string& callee) {
  std::string const low = qeProcName(callee);
  if (low == "fft_interpolate_real") return "real";
  if (low == "fft_interpolate_complex") return "complex";
  return std::string{};
}

// QE's parallel 3-D FFT (cft_1z, scatter_yz, cft_1y, scatter_xy, cft_1x): per-axis FFT and Alltoall nodes.

/// Returns "axis=X" (X=0/1/2, Y=forward/backward) for a recognised cft_1z/cft_1y/cft_1x callee, else empty.
/// cft_1x->0, cft_1y->1, cft_1z->2 (row-major order).
static std::string qePencilCalleeTag(const std::string& callee) {
  std::string const low = qeProcName(callee);
  if (low == "cft_1x") return "axis=0";
  if (low == "cft_1y") return "axis=1";
  if (low == "cft_1z") return "axis=2";
  return std::string{};
}

/// Builds the fftcall ASTNode for a recognised QE pencil routine. Signature: cft_1z(c, nsl, nz, ldz, isign, cout) -- c
/// (arg 0) is input, cout (arg 5) is output; isign read literally when available, else defaults forward.
static ASTNode buildQePencilCallNode(fir::CallOp call, const std::string& axisTag) {
  ASTNode n;
  auto args = call.getArgOperands();
  if (args.size() < 6) return n;
  std::string const cin = traceToDecl(args[0]);
  std::string const cout = traceToDecl(args[5]);
  if (cin.empty() || cout.empty()) return n;
  // isign: positive = backward, negative = forward; unavailable literal conservatively picks forward.
  std::string direction = "forward";
  if (auto c = traceConstInt(args[4])) {
    direction = (*c > 0) ? "backward" : "forward";
  }
  n.kind = "fftcall";
  n.callee = "fft_execute";
  n.expr = direction;
  n.target = cout;
  // call_args[0]/[1] are the in/out buffer names; subsequent entries carry the axis tag for a future axis-aware
  // FFTW3/cuFFT expansion.
  n.call_args = {cin, cout, axisTag};
  return n;
}

/// Returns "xy" or "yz" for QE's fft_scatter_xy/fft_scatter_yz alltoall transposes, else empty.
static std::string qeScatterCalleeTag(const std::string& callee) {
  std::string const low = qeProcName(callee);
  if (low == "fft_scatter_xy") return "xy";
  if (low == "fft_scatter_yz") return "yz";
  return std::string{};
}

/// Builds the mpicall ASTNode for a recognised QE scatter routine. Signature: fft_scatter_xy(desc, f_in, f_aux, nxx_,
/// isgn[, comm]); maps onto the existing mpi_alltoall ASTNode (desc ignored, f_in=send, f_aux=recv).
static ASTNode buildQeScatterCallNode(fir::CallOp call, const std::string& plane) {
  ASTNode n;
  auto args = call.getArgOperands();
  if (args.size() < 5) return n;
  std::string const sendbuf = traceToDecl(args[1]);
  std::string const recvbuf = traceToDecl(args[2]);
  if (sendbuf.empty() || recvbuf.empty()) return n;
  n.kind = "mpicall";
  n.callee = "mpi_alltoall";
  n.call_args = {sendbuf, recvbuf};
  // Plane tag rides ``expr`` for a future descriptor sub-communicator wiring (desc%comm2 vs comm3); current emit_mpi
  // Alltoall path ignores it and defaults to MPI_COMM_WORLD.
  n.expr = plane;
  return n;
}

static hlfir::DesignateOp traceSectionDesignate(mlir::Value v);

/// Builds an fftcall ASTNode for a recognised QE FFT call. Buffer is the 2nd argument (after the fft_kind literal);
/// descriptor/howmany not inspected in this first cut. A section buffer (``temppsic_d(:, ii)``) carries its subset in
/// call_arg_subsets, so the transform covers that column and not the whole array.
static ASTNode buildQeFftCallNode(fir::CallOp call, const std::string& direction) {
  ASTNode n;
  auto args = call.getArgOperands();
  if (args.size() < 2) return n;
  std::string const buf = traceToDecl(args[1]);
  if (buf.empty()) return n;
  std::string subset;
  if (hlfir::DesignateOp sec = traceSectionDesignate(args[1])) {
    auto parts = renderDesignateSubsetStrings(sec);
    if (parts.empty()) throw std::runtime_error("QE FFT on a section of " + buf + " whose bounds do not render");
    subset = llvm::join(parts, ", ");
  }
  n.kind = "fftcall";
  n.callee = "fft_execute";
  n.expr = direction;
  n.target = buf;
  n.call_args = {buf, buf};  // in-place
  n.call_arg_subsets = {subset, subset};
  return n;
}

/// Returns "mpi"/"blas"/"lapack"/"fftw3" if the callee matches that library's call convention, else empty. Used by the
/// dispatch loop's near-miss detector.
static std::string libraryFamilyTag(const std::string& callee) {
  std::string const low = normaliseCalleeName(callee);
  if (low.rfind("mpi_", 0) == 0) return "mpi";
  if (low.rfind("fftw_", 0) == 0 || low.rfind("fftwf_", 0) == 0) return "fftw3";
  if (knownBlasNames().count(low)) return "blas";
  if (knownLapackNames().count(low)) return "lapack";
  return std::string{};
}

/// Resolves a fir.call operand to a decl name or literal int for the BLAS/LAPACK/MPI recognisers; empty means neither
/// -- the dispatch loop drops the recognition gracefully.
static std::string resolveCallArg(mlir::Value v) {
  std::string n = traceToDecl(v);
  if (!n.empty()) return n;
  if (auto c = traceConstInt(v)) return std::to_string(*c);
  return std::string{};
}

static std::string decodeCharLiteralSymbol(llvm::StringRef sym);
static std::string blasOperandArg(mlir::Value v);

/// A BLAS character flag (``'T'``) as its literal text, followed through an inlined wrapper's CHARACTER dummy (QE
/// ``mydgemv(trans, ...)`` forwarding its ``trans``) back to the literal; else empty, a flag known only at run time.
static std::string blasFlagArg(mlir::Value v) {
  for (mlir::Value w = v; w;) {
    auto* d = w.getDefiningOp();
    if (!d) break;
    if (auto ad = mlir::dyn_cast<fir::AddrOfOp>(d)) {
      if (auto text = decodeCharLiteralSymbol(ad.getSymbol().getRootReference().str()); !text.empty()) return text;
      break;
    }
    if (auto e = mlir::dyn_cast<fir::EmboxCharOp>(d))
      w = e.getMemref();
    else if (auto u = mlir::dyn_cast<fir::UnboxCharOp>(d))
      w = u.getBoxchar();
    else if (auto c = mlir::dyn_cast<fir::ConvertOp>(d))
      w = c.getValue();
    else if (auto hd = mlir::dyn_cast<hlfir::DeclareOp>(d))
      w = hd.getMemref();
    else if (auto a = mlir::dyn_cast<hlfir::AssociateOp>(d))
      w = a.getSource();
    else if (auto x = mlir::dyn_cast<hlfir::AsExprOp>(d))
      w = x.getVar();
    else
      break;
  }
  return {};
}

/// A BLAS scalar (``alpha``/``beta``) as its literal when it reaches the call through an inlined wrapper's dummy bound
/// to a temporary holding one constant (QE ``mydgemm(..., 2.0_dp, ...)``), an array element as ``name[i1, i2]`` (QE
/// ``zgemm(..., fact_hepsi(ik, pdir), ...)``); else the plain resolved argument.
static std::string blasScalarArg(mlir::Value v) {
  mlir::Value w = v;
  while (w) {
    auto* d = w.getDefiningOp();
    if (!d) break;
    if (auto c = mlir::dyn_cast<fir::ConvertOp>(d)) {
      w = c.getValue();
      continue;
    }
    auto hd = mlir::dyn_cast<hlfir::DeclareOp>(d);
    if (!hd) break;
    if (mlir::isa_and_nonnull<fir::AllocaOp>(hd.getMemref().getDefiningOp())) {
      mlir::Value stored;
      int writes = 0;
      for (mlir::Value const r : hd->getResults())
        for (auto* u : r.getUsers()) {
          if (auto st = mlir::dyn_cast<fir::StoreOp>(u); st && st.getMemref() == r) {
            stored = st.getValue();
            ++writes;
          } else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(u)) {
            if (as.getLhs() == r) stored = as.getRhs();
            ++writes;
          }
        }
      if (writes != 1 || !stored) break;
      // A complex literal is two ``fir.insert_value`` ops: real part, then imaginary part.
      if (auto im = stored.getDefiningOp<fir::InsertValueOp>())
        if (auto re = im.getAdt().getDefiningOp<fir::InsertValueOp>()) {
          auto part = [](mlir::Value x) -> std::optional<double> {
            auto c = x.getDefiningOp<mlir::arith::ConstantOp>();
            auto f = c ? mlir::dyn_cast<mlir::FloatAttr>(c.getValue()) : mlir::FloatAttr();
            return f ? std::optional<double>(f.getValueAsDouble()) : std::nullopt;
          };
          if (auto a = part(re.getVal()), b = part(im.getVal()); a && b) {
            std::ostringstream o;
            o << std::setprecision(17) << "complex(" << *a << ", " << *b << ")";
            return o.str();
          }
        }
      auto cst = stored.getDefiningOp<mlir::arith::ConstantOp>();
      if (!cst) break;
      std::ostringstream o;
      if (auto f = mlir::dyn_cast<mlir::FloatAttr>(cst.getValue()))
        o << std::setprecision(17) << f.getValueAsDouble();
      else if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
        o << i.getInt();
      else
        break;
      return o.str();
    }
    w = hd.getMemref();
  }
  if (w && w.getDefiningOp<hlfir::DesignateOp>()) return blasOperandArg(w);
  return resolveCallArg(v);
}

/// The 1-based position of the first element ``dg`` (an element, or a contiguous section passed without a copy)
/// addresses, per dimension of ``name``.  Empty for a section that starts at the array's first element.
static std::vector<std::string> blasStartIndices(hlfir::DesignateOp dg, const std::string& name) {
  std::vector<std::string> start;
  unsigned cursor = 0;
  unsigned dim = 0;
  bool section = false;
  for (bool const triplet : dg.getIsTriplet()) {
    mlir::Value const first = dg.getIndices()[cursor];
    cursor += triplet ? 3 : 1;
    section |= triplet;
    // The lower bound a full ``:`` of an ALLOCATABLE / assumed-shape array reads from its descriptor.
    auto box = first.getDefiningOp<fir::BoxDimsOp>();
    if (triplet && box && first == box.getResult(0)) {
      start.emplace_back("1");
      ++dim;
      continue;
    }
    std::string index = buildIndexExpr(first, 0);
    if (index.empty() || index == "?")
      throw std::runtime_error("BLAS/LAPACK operand " + name + ": cannot resolve the index it starts at");
    std::string const lower = rootLowerBound(dg.getMemref(), name, dim++);
    if (index == lower)
      index = "1";
    else if (lower != "1")
      index = "(" + index + ") - (" + lower + ") + 1";
    start.push_back(std::move(index));
  }
  if (section && llvm::all_of(start, [](const std::string& i) { return i == "1"; })) return {};
  return start;
}

/// A BLAS array operand as the array whose storage it addresses, with the 1-based element it starts at when the actual
/// is an element (``deeq(1, 1, na, spin)`` / ``ps(ofs + 1, 1)``) or a section (``a(:, 2)``): ``name`` or
/// ``name[i1, i2]``.  Follows an inlined
/// wrapper's dummies (QE ``mydgemm``'s ``a(lda, *)``) back to the caller's actual, so sequence association across a
/// type or rank change resolves to the real storage rather than the dummy.
static std::string blasOperandArg(mlir::Value v) {
  mlir::Value w = v;
  std::vector<std::string> start;
  for (int i = 0; i < limits::kSsaBackWalkDepth && w && start.empty(); ++i) {
    auto* d = w.getDefiningOp();
    if (!d) break;
    if (auto c = mlir::dyn_cast<fir::ConvertOp>(d)) {
      w = c.getValue();
    } else if (auto b = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      w = b.getVal();
    } else if (auto hd = mlir::dyn_cast<hlfir::DeclareOp>(d);
               hd && hd.getDummyScope() && hd.getMemref().getDefiningOp()) {  // an inlined callee's dummy
      w = hd.getMemref();
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d);
               dg && !dg.getComponentAttr() && !dg.getIndices().empty()) {
      start = blasStartIndices(dg, traceToDecl(dg.getMemref()));
      w = dg.getMemref();
    } else if (dg && dg.getComponentAttr() && !dg.getIndices().empty()) {
      // A struct member's array has no lower-bound symbol to rebase against: only its own start is taken.
      unsigned cursor = 0;
      for (bool const triplet : dg.getIsTriplet()) {
        mlir::Value const first = dg.getIndices()[cursor];
        cursor += triplet ? 3 : 1;
        auto box = first.getDefiningOp<fir::BoxDimsOp>();
        if (!(triplet && box && first == box.getResult(0)) && traceConstInt(first) != 1)
          throw std::runtime_error("BLAS/LAPACK operand " + traceToDecl(dg.getResult()) +
                                   ": a struct member passed from an element or section other than its first is not "
                                   "supported");
      }
      break;
    } else {
      break;
    }
  }
  std::string base = traceToDecl(w);
  if (base.empty()) return resolveCallArg(v);
  if (start.empty()) return base;
  std::string out = base + "[";
  for (size_t i = 0; i < start.size(); ++i) out += (i ? ", " : "") + start[i];
  return out + "]";
}

/// Builds the ASTNode for a recognised BLAS call. call_args carry resolved decl/constant names in positional order
/// (N/leading-dim args dropped, derived from memlets later). Char-arg routines (DGEMM, DGEMV) capture TRANS in
/// ASTNode.expr.
static ASTNode buildBlasCallNode(fir::CallOp call, const std::string& routine) {
  ASTNode n;
  n.kind = "blascall";
  n.callee = routine;
  auto args = call.getArgOperands();

  auto push = [&](mlir::Value v) { n.call_args.push_back(resolveCallArg(v)); };
  auto pushSize = [&](mlir::Value v) { n.call_args.push_back(blasScalarArg(v)); };

  if (routine == "daxpy" || routine == "saxpy") {
    // axpy(n, alpha, x, incx, y, incy) -- in-place y := alpha*x + y
    if (args.size() < 6) return {};
    n.call_args.push_back(blasScalarArg(args[1]));            // alpha
    n.call_args.push_back(blasOperandArg(args[2]));           // x
    n.call_args.push_back(blasOperandArg(args[4]));           // y (inout)
    for (unsigned const i : {0U, 3U, 5U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dscal" || routine == "sscal") {
    // scal(n, alpha, x, incx) -- in-place x := alpha*x
    if (args.size() < 4) return {};
    n.call_args.push_back(blasScalarArg(args[1]));        // alpha
    n.call_args.push_back(blasOperandArg(args[2]));       // x
    for (unsigned const i : {0U, 3U}) pushSize(args[i]);  // n, incx
    return n;
  }
  if (routine == "dgemv" || routine == "sgemv" || routine == "zgemv" || routine == "cgemv") {
    // gemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy)
    if (args.size() < 11) return {};
    n.expr = blasFlagArg(args[0]);                   // trans char (literal)
    n.call_args.push_back(blasScalarArg(args[3]));   // alpha
    n.call_args.push_back(blasOperandArg(args[4]));  // A
    n.call_args.push_back(blasOperandArg(args[6]));  // x
    n.call_args.push_back(blasScalarArg(args[8]));   // beta
    n.call_args.push_back(blasOperandArg(args[9]));  // y (inout)
    // Sizes, leading dimension and increments, for operands passed by sequence association.
    for (unsigned const i : {1U, 2U, 5U, 7U, 10U}) pushSize(args[i]);  // m, n, lda, incx, incy
    return n;
  }
  if (routine == "dgemm" || routine == "sgemm" || routine == "zgemm" || routine == "cgemm") {
    // gemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
    if (args.size() < 13) return {};
    n.expr = blasFlagArg(args[0]) + "," + blasFlagArg(args[1]);            // transA,transB
    n.call_args.push_back(blasScalarArg(args[5]));                         // alpha
    n.call_args.push_back(blasOperandArg(args[6]));                        // A
    n.call_args.push_back(blasOperandArg(args[8]));                        // B
    n.call_args.push_back(blasScalarArg(args[10]));                        // beta
    n.call_args.push_back(blasOperandArg(args[11]));                       // C (inout)
    for (unsigned const i : {2U, 3U, 4U, 7U, 9U, 12U}) pushSize(args[i]);  // m, n, k, lda, ldb, ldc
    return n;
  }
  if (routine == "dcopy" || routine == "scopy") {
    // copy(n, x, incx, y, incy) -- y := x
    if (args.size() < 5) return {};
    n.call_args.push_back(blasOperandArg(args[1]));           // x
    n.call_args.push_back(blasOperandArg(args[3]));           // y (out)
    for (unsigned const i : {0U, 2U, 4U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dswap" || routine == "sswap") {
    // swap(n, x, incx, y, incy) -- x, y := y, x
    if (args.size() < 5) return {};
    n.call_args.push_back(blasOperandArg(args[1]));           // x (inout)
    n.call_args.push_back(blasOperandArg(args[3]));           // y (inout)
    for (unsigned const i : {0U, 2U, 4U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dger" || routine == "sger") {
    // ger(m, n, alpha, x, incx, y, incy, A, lda) -- A := alpha*x*y' + A
    if (args.size() < 9) return {};
    n.call_args.push_back(blasScalarArg(args[2]));                // alpha
    n.call_args.push_back(blasOperandArg(args[3]));               // x
    n.call_args.push_back(blasOperandArg(args[5]));               // y
    n.call_args.push_back(blasOperandArg(args[7]));               // A (inout)
    for (unsigned const i : {0U, 1U, 4U, 6U, 8U}) push(args[i]);  // m, n, incx, incy, lda
    return n;
  }
  if (routine == "dsymv" || routine == "ssymv") {
    // symv(uplo, n, alpha, A, lda, x, incx, beta, y, incy)
    if (args.size() < 10) return {};
    n.expr = blasFlagArg(args[0]);                                // uplo
    n.call_args.push_back(blasScalarArg(args[2]));                // alpha
    n.call_args.push_back(blasOperandArg(args[3]));               // A
    n.call_args.push_back(blasOperandArg(args[5]));               // x
    n.call_args.push_back(blasScalarArg(args[7]));                // beta
    n.call_args.push_back(blasOperandArg(args[8]));               // y (inout)
    for (unsigned const i : {1U, 4U, 6U, 9U}) pushSize(args[i]);  // n, lda, incx, incy
    return n;
  }
  if (routine == "dsymm" || routine == "ssymm") {
    // symm(side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc)
    if (args.size() < 12) return {};
    n.expr = blasFlagArg(args[0]) + "," + blasFlagArg(args[1]);
    n.call_args.push_back(blasScalarArg(args[4]));                     // alpha
    n.call_args.push_back(blasOperandArg(args[5]));                    // A
    n.call_args.push_back(blasOperandArg(args[7]));                    // B
    n.call_args.push_back(blasScalarArg(args[9]));                     // beta
    n.call_args.push_back(blasOperandArg(args[10]));                   // C (inout)
    for (unsigned const i : {2U, 3U, 6U, 8U, 11U}) pushSize(args[i]);  // m, n, lda, ldb, ldc
    return n;
  }
  if (routine == "dsyrk" || routine == "ssyrk") {
    // syrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc)
    if (args.size() < 10) return {};
    n.expr = blasFlagArg(args[0]) + "," + blasFlagArg(args[1]);
    n.call_args.push_back(blasScalarArg(args[4]));                // alpha
    n.call_args.push_back(blasOperandArg(args[5]));               // A
    n.call_args.push_back(blasScalarArg(args[7]));                // beta
    n.call_args.push_back(blasOperandArg(args[8]));               // C (inout)
    for (unsigned const i : {2U, 3U, 6U, 9U}) pushSize(args[i]);  // n, k, lda, ldc
    return n;
  }
  // The scalar functions (dot, nrm2, asum, amax) build no node, see dropsNoResult.
  return {};
}

/// Build the ``ASTNode`` for a recognised LAPACK call.
static ASTNode buildLapackCallNode(fir::CallOp call, const std::string& routine) {
  ASTNode n;
  n.kind = "lapackcall";
  n.callee = routine;
  auto args = call.getArgOperands();

  if (routine == "dgetrf" || routine == "sgetrf") {
    // getrf(m, n, A, lda, ipiv, info) -- LU factorisation
    if (args.size() < 6) return {};
    n.call_args.push_back(blasOperandArg(args[2]));                                       // A (inout: factor in place)
    n.call_args.push_back(blasOperandArg(args[4]));                                       // ipiv (out)
    n.call_args.push_back(blasOperandArg(args[5]));                                       // info (out)
    for (unsigned const i : {0U, 1U, 3U}) n.call_args.push_back(blasScalarArg(args[i]));  // m, n, lda
    return n;
  }
  if (routine == "dpotrf" || routine == "spotrf") {
    // potrf(uplo, n, A, lda, info) -- Cholesky factorisation
    if (args.size() < 5) return {};
    n.expr = blasFlagArg(args[0]);                                                    // 'U' or 'L'
    n.call_args.push_back(blasOperandArg(args[2]));                                   // A (inout)
    n.call_args.push_back(blasOperandArg(args[4]));                                   // info (out)
    for (unsigned const i : {1U, 3U}) n.call_args.push_back(blasScalarArg(args[i]));  // n, lda
    return n;
  }
  return {};
}

static std::string mpiScalarElementSubset(mlir::Value v);

/// First slot (1-based in the source indexing frame) of an MPI request argument, rebased with the root array's actual
/// lower bound. "1" is the first storage element for scalars and whole request arrays.
static std::string mpiRequestSlot(mlir::Value reqVal) {
  auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(reqVal.getDefiningOp());
  if (!dg || dg.getIndices().empty()) return "1";
  auto const triplets = dg.getIsTriplet();
  auto const idxs = dg.getIndices();
  if (triplets.size() != 1) throw std::runtime_error("MPI request: multi-index request element/section is unsupported");
  if (!triplets[0]) {
    if (idxs.size() != 1) throw std::runtime_error("MPI request: malformed scalar request element");
    std::string const element = mpiScalarElementSubset(reqVal);
    if (element.empty()) throw std::runtime_error("MPI request: cannot resolve request-element subscript");
    return "(" + element + ") + 1";
  }
  if (idxs.size() != 3 || traceConstInt(idxs[2]) != 1)
    throw std::runtime_error("MPI request: only unit-stride one-dimensional request sections are supported");
  std::string const first = buildIndexExpr(idxs[0], 0);
  std::string const name = traceToDecl(reqVal);
  if (first.empty() || first == "?" || name.empty())
    throw std::runtime_error("MPI request: cannot resolve request-section lower bound");
  std::string const offset = rootLowerBound(dg.getMemref(), name, 0);
  return "((" + first + ") - (" + offset + ")) + 1";
}

/// Builds an mpicall ASTNode for MPI point-to-point. call_args: send/recv=[buffer,partner,tag],
/// isend/irecv=[buffer,partner,tag,request], wait=[request], +trailing comm if non-default (opaque(MPI_Comm) _comm
/// connector). ABI: send(buf,count,dt,dest,tag,comm,ierr), recv(buf,count,dt,src,tag,comm,status,ierr), isend/irecv add
/// request before ierr, wait(request,status,ierr). datatype/status/ierr not modelled (derived from the buffer /
/// MPI_STATUS_IGNORE); count is the buffer memlet, or options mpi_buf_start + mpi_count for an element actual.

static mlir::Value ioStoredValue(mlir::Value ref);

/// Traces a collective-buffer operand back to its Fortran array SECTION designate (``buf(k:)``) through
/// fir.box_addr/fir.convert/fir.rebox shims; returns null for a whole-array buffer.
static hlfir::DesignateOp traceSectionDesignate(mlir::Value v) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    if (auto dg = asSectionDesignate(v)) return dg;
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      v = ba.getVal();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
      v = rb.getBox();
      continue;
    }
    break;
  }
  return {};
}

/// Reads the i32 initializer literal of a fir.global constant a by-ref operand address_of's (a folded Fortran
/// parameter); peels declare/convert/load shims to fir.address_of, then reads the arith.constant feeding fir.has_value.
/// nullopt when not a global constant.
static std::optional<int64_t> traceGlobalConstInt(mlir::Value v) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      v = dc.getMemref();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
      v = ld.getMemref();
      continue;
    }
    if (auto ao = mlir::dyn_cast<fir::AddrOfOp>(d)) {
      auto mod = ao->getParentOfType<mlir::ModuleOp>();
      if (!mod) return std::nullopt;
      auto glob = mod.lookupSymbol<fir::GlobalOp>(ao.getSymbol().getRootReference());
      if (!glob || !glob.getConstant() || glob.getRegion().empty()) return std::nullopt;
      for (auto& op : glob.getRegion().front())
        if (auto hv = mlir::dyn_cast<fir::HasValueOp>(op)) return traceConstInt(hv.getResval());
      return std::nullopt;
    }
    break;
  }
  return std::nullopt;
}

/// Resolves a by-reference scalar MPI count operand to its integer expression: a folded/computed value is a
/// single-store __assoc_scalar_N (recover the stored value), a folded parameter is a fir.global constant. Empty when
/// unrecoverable; MPI callers reject rather than silently using a whole-array count.
static std::string traceMpiCountExpr(mlir::Value ref) {
  mlir::Value val = ref;
  // Pre-pipeline: an ``hlfir.associate %v`` by-value temp -> its source value.
  if (auto* d = ref.getDefiningOp())
    if (auto assoc = mlir::dyn_cast<hlfir::AssociateOp>(d)) val = assoc.getSource();
  if (auto c = traceConstInt(val)) return std::to_string(*c);
  // Post-pipeline: the by-value temp is a materialised __assoc_scalar_N written once -- render the stored value's
  // expression.
  if (mlir::Value const stored = ioStoredValue(ref)) {
    if (auto c = traceConstInt(stored)) return std::to_string(*c);
    auto e = buildIndexExpr(stored, 0);
    if (!e.empty() && e != "?" && e.find("assoc_scalar") == std::string::npos) return e;
  }
  // A folded ``parameter`` count is a ``fir.global constant``.
  if (auto gc = traceGlobalConstInt(ref)) return std::to_string(*gc);
  return std::string{};
}

/// A runtime MPI count (Waitall's count, an element actual's count): a literal, else the named variable it reads, else
/// its stored expression. The literal goes first: its by-value temp would otherwise name a compiler temporary.
static std::string mpiCountName(mlir::Value ref) {
  std::string const expr = traceMpiCountExpr(ref);
  if (!expr.empty() && llvm::all_of(expr, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }))
    return expr;
  std::string const decl = traceToDecl(ref);
  if (!decl.empty() && !llvm::StringRef(decl).starts_with("__")) return decl;
  return expr;
}

static std::vector<std::string> mpiSourceOffsets(hlfir::DesignateOp sec, const std::string& name) {
  std::vector<std::string> offsets;
  for (unsigned dim = 0; dim < sec.getIsTriplet().size(); ++dim) {
    std::string const offset = rootLowerBound(sec.getMemref(), name, dim);
    offsets.push_back(offset == "1" ? std::string{} : offset);
  }
  return offsets;
}

/// DaCe-0-based subset string for a collective-buffer operand. A section preserves the starting address and actual
/// source lower bounds; the emitter reconciles its extent with the separately preserved explicit count.
static std::string collectiveBufferSubset(mlir::Value bufOp) {
  if (hlfir::DesignateOp sec = traceSectionDesignate(bufOp)) {
    std::string const name = traceToDecl(bufOp);
    if (name.empty()) throw std::runtime_error("MPI: cannot resolve the source array of a buffer section");
    auto parts = renderDesignateSubsetStrings(sec, mpiSourceOffsets(sec, name));
    if (std::string const joined = llvm::join(parts, ", "); !joined.empty()) return joined;
    throw std::runtime_error("MPI: cannot render the bounds of a section of '" + name + "'");
  }
  // A scalar-element actual is the beginning of a sequence-associated buffer, not an alias of the array's first
  // element. Preserve its coordinates; the emitter knows the descriptor shape and expands them with the explicit count.
  if (std::string const element = mpiScalarElementSubset(bufOp); !element.empty()) return element;
  // A whole-array actual stays subset-free. explicit counts are already preserved in options; the emitter's
  // descriptor-aware path applies a one-dimensional prefix or validates the total multidimensional extent.
  return std::string{};
}

/// DaCe-0-based subset of a SCALAR-ELEMENT point-to-point operand (``neighbors(i)`` -> ``(i) - 1``) so the
/// dest/src/tag/root memlet reads one element, not the whole array. Empty for a whole-scalar operand, a section, or an
/// un-renderable index -> emitter marshals the whole array.
static std::string mpiScalarElementSubset(mlir::Value v) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      auto idxs = dg.getIndices();
      if (idxs.empty()) return std::string{};  // component / whole-array designate
      for (bool const t : dg.getIsTriplet())
        if (t) return std::string{};  // an array section, not a single element
      std::string const name = traceToDecl(v);
      if (name.empty()) return std::string{};
      std::string const element = subscriptedElement(dg, name);
      std::string const prefix = name + "[";
      if (!llvm::StringRef(element).starts_with(prefix) || element.size() < prefix.size() + 2)
        throw std::runtime_error("MPI: cannot render a scalar element's source subset");
      return element.substr(prefix.size(), element.size() - prefix.size() - 1);
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      v = ba.getVal();
      continue;
    }
    break;
  }
  return std::string{};
}

/// An MPI integer operand (partner rank, tag, root) that may be a folded literal: a real variable name wins; a folded
/// compiler temporary (``__assoc_scalar_*``) holding an integer constant stashes the value (so a folded
/// ``parameter`` such as ``mpi_any_source`` lowers to its value, mapped to the C constant by the emitter) while a
/// temporary holding a symbolic expression keeps its name -- the temp is a real symbol bound by its setter tasklet.
/// The value is stashed in ``n.options[litKey]`` and "" is returned as the literal marker.
/// Throws instead of returning an unlowered name.
static std::string mpiIntOperand(mlir::Value v, const char* what, ASTNode& n, const char* litKey) {
  auto isIntLit = [](const std::string& s) {
    if (s.empty()) return false;
    size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (i >= s.size()) return false;
    for (; i < s.size(); ++i)
      if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    return true;
  };
  std::string const nm = traceToDecl(v);
  bool const temp = nm.empty() || nm.rfind("__", 0) == 0 || nm.find("assoc_scalar") != std::string::npos;
  if (temp) {
    if (std::string const lit = traceMpiCountExpr(v); isIntLit(lit)) {
      n.options[litKey] = lit;
      return std::string{};
    }
    if (!nm.empty()) return nm;
  } else {
    return nm;
  }
  throw std::runtime_error(std::string("MPI: cannot resolve the ") + what + " argument to a name or literal");
}

/// Returns a runtime communicator name, or empty only for a nameless constant that proves MPI_COMM_WORLD's extraction
/// value. Named WORLD constants keep their Fortran handle; arbitrary names containing "mpi_comm_world" and symbolic
/// compiler temporaries remain user handles instead of being silently reclassified.
static std::string mpiCommArg(mlir::Value v, ASTNode& n) {
  std::string const name = traceToDecl(v);
  if (name.empty()) {
    if (traceMpiCountExpr(v) == "0") return std::string{};
    throw std::runtime_error("MPI: cannot resolve communicator operand; refusing to assume MPI_COMM_WORLD");
  }
  std::string const subset = mpiScalarElementSubset(v);
  if (!subset.empty()) n.options["mpi_comm_subset"] = subset;
  return name;
}

static ASTNode buildMpiCallNode(fir::CallOp call, const std::string& mpiOp) {
  ASTNode n;
  n.kind = "mpicall";
  n.callee = mpiOp;
  auto args = call.getArgOperands();
  auto const expected = kMpifArgCounts.find(mpiOp);
  if (expected == kMpifArgCounts.end() || args.size() != expected->second)
    throw std::runtime_error("MPI " + mpiOp + ": only the standard mpif.h call with all arguments, including ierr, " +
                             "is supported (got " + std::to_string(args.size()) + " arguments)");
  auto resolve = [&](mlir::Value v, const char* what) -> std::string {
    auto nm = traceToDecl(v);
    if (nm.empty())
      throw std::runtime_error("MPI " + mpiOp + ": cannot resolve the " + std::string(what) + " argument to a name");
    return nm;
  };
  if (!args.empty()) {
    n.options["mpi_ierr"] = resolve(args.back(), "ierr");
    if (std::string const subset = mpiScalarElementSubset(args.back()); !subset.empty())
      n.options["mpi_ierr_subset"] = subset;
  }
  auto preserveCount = [&](mlir::Value v, const char* key) {
    std::string const count = mpiCountName(v);
    if (count.empty()) throw std::runtime_error("MPI " + mpiOp + ": cannot resolve explicit buffer count");
    n.options[key] = count;
    if (std::string const subset = mpiScalarElementSubset(v); !subset.empty())
      n.options[std::string(key) + "_subset"] = subset;
  };
  auto preserveDatatype = [&](mlir::Value v, const char* key) {
    std::string name = resolve(v, "datatype");
    // The extraction ABI uses the OpenMPI Fortran values for these two byte-count types. Other predefined handles stay
    // runtime values and are compared with MPI_Type_f2c; guessing their element type from a folded integer is unsafe.
    if ((name.empty() || name.rfind("__", 0) == 0 || name.find("assoc_scalar") != std::string::npos)) {
      std::string const folded = traceMpiCountExpr(v);
      if (folded == "1") name = "mpi_byte";
      if (folded == "2") name = "mpi_packed";
    }
    n.options[key] = name;
  };
  auto preserveStatus = [&](mlir::Value v) {
    // MPI_STATUS(S)_IGNORE is a folded scalar sentinel in the extraction ABI (-1 in small mpif.h stubs, 1 in ICON's
    // MPI module). A real status actual always resolves to an integer array, never to either folded scalar.
    std::string const sentinel = traceMpiCountExpr(v);
    if (sentinel == "-1" || sentinel == "1") return;
    std::string const name = resolve(v, "status");
    std::string const low = llvm::StringRef(name).lower();
    if (low == "mpi_status_ignore" || low == "mpi_statuses_ignore") return;
    n.options["mpi_status"] = name;
    if (std::string const element = mpiScalarElementSubset(v); !element.empty()) {
      n.options["mpi_status_element"] = element;
    } else if (std::string const subset = collectiveBufferSubset(v); !subset.empty()) {
      n.options["mpi_status_subset"] = subset;
    }
  };
  auto ordinarySendBuffer = [&](mlir::Value v) {
    std::string const name = traceToDecl(v);
    std::string const low = llvm::StringRef(name).lower();
    if (low == "mpi_in_place")
      throw std::runtime_error("MPI " + mpiOp +
                               ": MPI_IN_PLACE is unsupported; refusing to use the sentinel as a buffer");
    return resolve(v, "send buffer");
  };

  if (mpiOp == "mpi_wait") {
    if (args.empty()) throw std::runtime_error("MPI mpi_wait: no request argument");
    n.call_args = {resolve(args[0], "request")};
    n.options["mpi_req_slot"] = mpiRequestSlot(args[0]);
    if (args.size() > 1) preserveStatus(args[1]);
    return n;
  }

  if (mpiOp == "mpi_waitall") {
    // MPI_Waitall(count, array_of_requests, array_of_statuses, ierr): the requests are the Fortran INTEGER handles the
    // isend/irecv producers wrote; a non-ignored status array is copied back to the caller.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_waitall: expected (count, requests, ...)");
    n.call_args = {resolve(args[1], "requests")};
    // Waits on ``count`` (args[0]) requests, including a selected scalar-element count.
    preserveCount(args[0], "mpi_req_count");
    n.options["mpi_req_first"] = "(" + mpiRequestSlot(args[1]) + ") - 1";
    if (args.size() > 2) preserveStatus(args[2]);
    return n;
  }

  if (mpiOp == "mpi_alltoall") {
    // MPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm, ierr)
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_alltoall: unexpected argument count " + std::to_string(args.size()));
    std::string const sendbuf = ordinarySendBuffer(args[0]);
    std::string const recvbuf = resolve(args[3], "recvbuf");
    n.call_args = {sendbuf, recvbuf};
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), collectiveBufferSubset(args[3])};
    preserveCount(args[1], "mpi_sendcount");
    preserveCount(args[4], "mpi_recvcount");
    preserveDatatype(args[2], "mpi_sendtype");
    preserveDatatype(args[5], "mpi_recvtype");
    std::string const commName = mpiCommArg(args[6], n);
    if (!commName.empty()) n.call_args.push_back(commName);
    return n;
  }

  // Appends a non-default communicator to call_args.
  auto appendComm = [&](mlir::Value v) {
    if (std::string const c = mpiCommArg(v, n); !c.empty()) n.call_args.push_back(c);
  };

  if (mpiOp == "mpi_barrier") {
    // MPI_Barrier(comm, ierr) -- pure synchronisation, no data.
    if (args.empty()) throw std::runtime_error("MPI mpi_barrier: no communicator argument");
    n.call_args = {};
    appendComm(args[0]);
    return n;
  }

  if (mpiOp == "mpi_allreduce") {
    // MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm, ierr)
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_allreduce: unexpected argument count " + std::to_string(args.size()));
    std::string const sendbuf = ordinarySendBuffer(args[0]);
    std::string const recvbuf = resolve(args[1], "recvbuf");
    std::string const op = traceToDecl(args[4]);  // MPI_MAX / MPI_MIN / MPI_SUM / ...
    n.call_args = {sendbuf, recvbuf, op};
    // Section offset + Fortran count -> 0-based buffer subsets (op arg carries no subset); empty => whole-array
    // fallback.
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), collectiveBufferSubset(args[1]), ""};
    preserveCount(args[2], "mpi_count");
    preserveDatatype(args[3], "mpi_datatype");
    appendComm(args[5]);
    return n;
  }

  if (mpiOp == "mpi_bcast") {
    // MPI_Bcast(buffer, count, datatype, root, comm, ierr)
    if (args.size() < 6)
      throw std::runtime_error("MPI mpi_bcast: unexpected argument count " + std::to_string(args.size()));
    std::string const buffer = resolve(args[0], "buffer");
    std::string const root = mpiIntOperand(args[3], "root", n, "mpi_root_lit");
    n.call_args = {buffer, root};
    // Section offset + Fortran count -> 0-based buffer subset (root arg carries no subset); empty => whole-array
    // fallback.
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), mpiScalarElementSubset(args[3])};
    preserveCount(args[1], "mpi_count");
    preserveDatatype(args[2], "mpi_datatype");
    appendComm(args[4]);
    return n;
  }

  if (mpiOp == "mpi_comm_rank") {
    // MPI_Comm_rank(comm, rank, ierr) -- query this process's rank into ``rank``.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_comm_rank: expected (comm, rank, ...)");
    n.call_args = {resolve(args[1], "rank")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1])};
    appendComm(args[0]);
    return n;
  }

  if (mpiOp == "mpi_comm_size") {
    // MPI_Comm_size(comm, size, ierr) -- query the communicator's rank count.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_comm_size: expected (comm, size, ...)");
    n.call_args = {resolve(args[1], "size")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1])};
    appendComm(args[0]);
    return n;
  }

  if (mpiOp == "mpi_comm_split") {
    // MPI_Comm_split(comm, color, key, newcomm, ierr) -- split into sub-comms.
    if (args.size() < 4) throw std::runtime_error("MPI mpi_comm_split: expected (comm, color, key, newcomm, ...)");
    n.call_args = {resolve(args[1], "color"), resolve(args[2], "key"), resolve(args[3], "newcomm")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1]), mpiScalarElementSubset(args[2]),
                          mpiScalarElementSubset(args[3])};
    appendComm(args[0]);
    return n;
  }

  if (mpiOp == "mpi_abort") {
    // MPI_Abort(comm, errorcode, ierr): errorcode is often a by-value literal with no traceable name -- recover its
    // value for the _errorcode connector; a variable errorcode rides call_args.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_abort: expected (comm, errorcode, ...)");
    n.call_args = {mpiIntOperand(args[1], "errorcode", n, "mpi_errorcode")};
    appendComm(args[0]);
    return n;
  }

  if (mpiOp == "mpi_gatherv") {
    // MPI_Gatherv(sbuf, scount, stype, rbuf, rcounts, displs, rtype, root, comm, ierr).
    if (args.size() < 9)
      throw std::runtime_error("MPI mpi_gatherv: unexpected argument count " + std::to_string(args.size()));
    n.call_args = {ordinarySendBuffer(args[0]), resolve(args[3], "recvbuf"), resolve(args[4], "recvcounts"),
                   resolve(args[5], "displs"), mpiIntOperand(args[7], "root", n, "mpi_root_lit")};
    // Send/recv buffers keep any section offset; per-rank counts live in recvcounts/displs so no whole-buffer count
    // folding. Root may be an array element (rare) -> element subset.
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), collectiveBufferSubset(args[3]), "", "",
                          mpiScalarElementSubset(args[7])};
    appendComm(args[8]);
    return n;
  }

  if (mpiOp == "mpi_gather") {
    // MPI_Gather(sbuf, scount, stype, rbuf, rcount, rtype, root, comm, ierr).
    if (args.size() < 8)
      throw std::runtime_error("MPI mpi_gather: unexpected argument count " + std::to_string(args.size()));
    n.call_args = {ordinarySendBuffer(args[0]), resolve(args[3], "recvbuf"),
                   mpiIntOperand(args[6], "root", n, "mpi_root_lit")};
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), collectiveBufferSubset(args[3]),
                          mpiScalarElementSubset(args[6])};
    preserveCount(args[1], "mpi_sendcount");
    preserveCount(args[4], "mpi_recvcount");
    preserveDatatype(args[2], "mpi_sendtype");
    preserveDatatype(args[5], "mpi_recvtype");
    appendComm(args[7]);
    return n;
  }

  if (mpiOp == "mpi_reduce") {
    // MPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm, ierr).
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_reduce: unexpected argument count " + std::to_string(args.size()));
    std::string const op = traceToDecl(args[4]);  // MPI_SUM / MPI_MAX / ... handle name
    n.call_args = {ordinarySendBuffer(args[0]), resolve(args[1], "recvbuf"), op,
                   mpiIntOperand(args[5], "root", n, "mpi_root_lit")};
    n.call_arg_subsets = {collectiveBufferSubset(args[0]), collectiveBufferSubset(args[1]), "",
                          mpiScalarElementSubset(args[5])};
    preserveCount(args[2], "mpi_count");
    preserveDatatype(args[3], "mpi_datatype");
    appendComm(args[6]);
    return n;
  }

  if (args.size() < 6)
    throw std::runtime_error("MPI " + mpiOp + ": unexpected argument count " + std::to_string(args.size()));
  bool const isSendLike = (mpiOp == "mpi_send" || mpiOp == "mpi_isend");
  std::string const buf = resolve(args[0], "buffer");
  std::string const partner = mpiIntOperand(args[3], isSendLike ? "dest" : "src", n, "mpi_partner_lit");
  std::string const tag = mpiIntOperand(args[4], "tag", n, "mpi_tag_lit");

  std::string const commName = mpiCommArg(args[5], n);
  preserveCount(args[1], "mpi_count");
  preserveDatatype(args[2], "mpi_datatype");
  if (mpiOp == "mpi_recv" && args.size() > 6) preserveStatus(args[6]);

  n.call_args = {buf, partner, tag};
  // Renders an indexed scalar dest/src/tag (``neighbors(i)``) as an element subset so the memlet reads element [i-1],
  // not the whole array. Parallel to the first three call_args; the request/comm tail carries no subset.
  n.call_arg_subsets = {collectiveBufferSubset(args[0]), mpiScalarElementSubset(args[3]),
                        mpiScalarElementSubset(args[4])};
  // An element actual (ICON ``p_irecv(recv_buf(1, irs), ..., p_count=icount)``) starts the message at that element
  // and spans ``count`` elements by sequence association: hand the emitter the 0-based start and the count, which
  // it turns into the buffer subset (both may be runtime values, so they cannot be folded into a subset here).
  // A literal count gives a flat count subset that drops the element's start, so the element actual replaces it.
  if (std::string const elem = mpiScalarElementSubset(args[0]); !elem.empty()) {
    std::string const count = mpiCountName(args[1]);
    if (count.empty())
      throw std::runtime_error("MPI " + mpiOp + ": cannot resolve the count of an element-actual buffer");
    n.call_arg_subsets[0].clear();
    n.options["mpi_buf_start"] = elem;
    n.options["mpi_count"] = count;
  }
  if (mpiOp == "mpi_isend" || mpiOp == "mpi_irecv") {
    if (args.size() < 7) throw std::runtime_error("MPI " + mpiOp + ": expected a request argument");
    n.call_args.push_back(resolve(args[6], "request"));
    // The request slot reqs(k): this isend/irecv writes its handle to reqs[k-1], not slot 0.
    n.options["mpi_req_slot"] = mpiRequestSlot(args[6]);
  }
  if (!commName.empty()) n.call_args.push_back(commName);
  return n;
}

// Fortran I/O recognition: flang lowers I/O to fir.call @_FortranAio* runtime calls; an open/read/write/close region
// folds into one "iocall" ASTNode -> dace_fortran.libraries.fortran_io. Filename must be a compile-time literal
// (@_QQclX<hex>) baked into ``target`` (DaCe can't pass a runtime string); a non-literal filename or no associated file
// (stdout) is dropped.

/// Decodes a flang character-literal global symbol ``_QQclX<hex>`` to its text (hex digits are the literal's bytes);
/// empty if not that form.
static std::string decodeCharLiteralSymbol(llvm::StringRef sym) {
  if (!sym.consume_front("_QQclX")) return {};
  auto hexVal = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  for (size_t i = 0; i < sym.size(); i += 2) {
    int const hi = hexVal(sym[i]);
    int const lo = hexVal(sym[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.push_back(static_cast<char>((hi * 16) + lo));
  }
  // Namelist group/member name literals carry a trailing NUL that filename/status literals don't; drop it for a clean
  // token.
  while (!out.empty() && out.back() == '\0') out.pop_back();
  return out;
}

/// Resolves a SetFile operand to the string literal it addresses, tracing through
/// fir.convert/fir.coordinate_of/hlfir.declare shims to fir.address_of. Empty if not a literal (a runtime filename
/// can't be baked in).
static std::string ioLiteralString(mlir::Value v) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto co = mlir::dyn_cast<fir::CoordinateOp>(d)) {
      v = co.getRef();
      continue;
    }
    if (auto hd = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      v = hd.getMemref();
      continue;
    }
    if (auto fd = mlir::dyn_cast<fir::DeclareOp>(d)) {
      v = fd.getMemref();
      continue;
    }
    if (auto ad = mlir::dyn_cast<fir::AddrOfOp>(d))
      return decodeCharLiteralSymbol(ad.getSymbol().getRootReference().str());
    break;
  }
  return {};
}

/// The value stored into alloca ``ref`` (the fir.store whose memref is ref), or null; recovers the namelist
/// descriptor/member array Flang builds on the stack.
static mlir::Value ioStoredValue(mlir::Value ref) {
  for (auto* user : ref.getUsers())
    if (auto st = mlir::dyn_cast<fir::StoreOp>(user))
      if (st.getMemref() == ref) return st.getValue();
  return {};
}

/// Walks the fir.insert_value chain defining ``agg``, returns the value inserted at index ``idx`` (null if absent).
static mlir::Value ioInsertedAt(mlir::Value agg, int64_t idx) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && agg; ++i) {
    auto iv = mlir::dyn_cast_or_null<fir::InsertValueOp>(agg.getDefiningOp());
    if (!iv) break;
    auto coor = iv.getCoor();
    if (coor.size() == 1)
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(coor[0]))
        if (ia.getInt() == idx) return iv.getVal();
    agg = iv.getAdt();
  }
  return {};
}

/// Extracts a namelist group's name and member names from the InputNamelist descriptor (stack tuple
/// {groupName,count,members,defIoTable}; members is a {name,box} array via a second insert-value chain). A member's
/// name doubles as its SDFG array name.
static void extractNamelist(mlir::Value descRef, std::string& group, std::vector<std::string>& members) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && descRef; ++i) {
    auto* d = descRef.getDefiningOp();
    if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(d)) {
      descRef = cv.getValue();
      continue;
    }
    break;
  }
  mlir::Value const top = ioStoredValue(descRef);
  if (!top) return;
  group = ioLiteralString(ioInsertedAt(top, 0));
  mlir::Value memberArr = ioStoredValue(ioInsertedAt(top, 2));
  if (!memberArr) return;
  // Member-array insert chain: [i, 0] is member i's name literal, built bottom-up -- collect (index, name) and sort
  // ascending.
  std::vector<std::pair<int64_t, std::string>> byIndex;
  for (int i = 0; i < limits::kSsaBackWalkDepth && memberArr; ++i) {
    auto iv = mlir::dyn_cast_or_null<fir::InsertValueOp>(memberArr.getDefiningOp());
    if (!iv) break;
    auto coor = iv.getCoor();
    if (coor.size() == 2)
      if (auto slot = mlir::dyn_cast<mlir::IntegerAttr>(coor[1]))
        if (slot.getInt() == 0)
          if (auto mi = mlir::dyn_cast<mlir::IntegerAttr>(coor[0])) {
            std::string const nm = ioLiteralString(iv.getVal());
            if (!nm.empty()) byIndex.emplace_back(mi.getInt(), nm);
          }
    memberArr = iv.getAdt();
  }
  std::sort(byIndex.begin(), byIndex.end());
  for (auto& [idx, nm] : byIndex) members.push_back(nm);
}

/// State threaded across consecutive _FortranAio* calls of one open/read/write/close region. open_file holds the
/// filename from the most recent open until its close; op/stmt_file/items accumulate the in-flight transfer between
/// Begin*/EndIoStatement.
struct IoState {
  std::string open_file;
  std::string op;
  std::string stmt_file;
  std::string group;  // namelist group name (op == "namelist_read")
  std::vector<std::string> items;
};

// FFTW3: the opaque plan cannot be modelled, so plan-create records (rank, dims, direction) under the variable it is
// stored into, execute_dft emits one fftcall, and create / destroy are dropped.
struct FftPlanInfo {
  int rank;                       // 2 or 3
  std::vector<std::string> dims;  // dimension expressions / literals
  std::string direction;          // "forward" or "backward"
};

/// Returns the normalised tag for a recognised FFTW3 callee, else empty. Accepts both fftw_* (double) and fftwf_*
/// (single).
static std::string fftw3CalleeTag(const std::string& callee) {
  std::string const low = normaliseCalleeName(callee);
  if (low == "fftw_plan_dft_2d" || low == "fftwf_plan_dft_2d") return "fft_plan_2d";
  if (low == "fftw_plan_dft_3d" || low == "fftwf_plan_dft_3d") return "fft_plan_3d";
  if (low == "fftw_execute_dft" || low == "fftwf_execute_dft") return "fft_execute";
  if (low == "fftw_destroy_plan" || low == "fftwf_destroy_plan") return "fft_destroy";
  return std::string{};
}

/// The plan of a ``fftw_plan_dft_{2,3}d(n0, n1[, n2], in, out, sign, flags)`` call.
static FftPlanInfo fftPlanInfo(fir::CallOp call, int rank) {
  auto args = call.getArgOperands();
  FftPlanInfo info;
  info.rank = rank;
  for (int i = 0; i < rank; ++i) {
    auto c = traceConstInt(args[i]);
    info.dims.push_back(c ? std::to_string(*c) : traceToDecl(args[i]));
  }
  // FFTW_FORWARD = -1, FFTW_BACKWARD = +1.
  auto const sign = traceConstInt(args[rank + 2]);
  info.direction = sign && static_cast<int>(*sign) == -1 ? "forward" : "backward";
  return info;
}

/// Builds the ASTNode for a recognised FFTW3 call; empty kind="" means "consumed, emit nothing". ``plans`` threads
/// across the block so execute can look up (rank,dims,direction) recorded at plan-create by dest variable name.
static ASTNode buildFftw3CallNode(fir::CallOp call, const std::string& fftOp,
                                  std::map<std::string, FftPlanInfo>& plans) {
  ASTNode n;
  auto args = call.getArgOperands();

  if (fftOp == "fft_plan_2d" || fftOp == "fft_plan_3d") {
    int const rank = (fftOp == "fft_plan_2d") ? 2 : 3;
    if (static_cast<int>(args.size()) < rank + 4) return n;  // safety -- malformed call
    FftPlanInfo const info = fftPlanInfo(call, rank);
    // The plan-create call returns the plan; track which user variable it's stored into so the matching execute can
    // look it up.
    std::string planVar;
    for (auto u : call.getResult(0).getUsers()) {
      if (auto store = mlir::dyn_cast<fir::StoreOp>(u)) {
        planVar = traceToDecl(store.getMemref());
        if (!planVar.empty()) break;
      }
    }
    if (!planVar.empty()) plans[planVar] = info;
    return n;  // consumed -- emit nothing
  }

  if (fftOp == "fft_execute") {
    // Signature: fftw_execute_dft(plan, in, out)
    if (args.size() < 3) return n;
    std::string const planVar = traceToDecl(args[0]);
    std::string const inArr = traceToDecl(args[1]);
    std::string const outArr = traceToDecl(args[2]);
    if (planVar.empty() || inArr.empty()) return n;
    auto it = plans.find(planVar);
    // Plans live per block: an execute in a nested block would otherwise vanish
    if (it == plans.end()) throw std::runtime_error("fftw_execute_dft: no plan \"" + planVar + "\" in this block");
    n.kind = "fftcall";
    n.callee = "fft_execute";
    n.target = outArr.empty() ? inArr : outArr;
    n.expr = it->second.direction;  // "forward" or "backward"
    n.call_args.push_back(inArr);
    n.call_args.push_back(outArr.empty() ? inArr : outArr);
    for (auto& d : it->second.dims) n.call_args.push_back(d);
    return n;
  }

  // fft_destroy: drop -- plan lifecycle is owned by the lib node expansion.
  return n;
}

/// Advances the I/O state machine by one _FortranAio* call, pushing an iocall ASTNode on a completed read/write. Every
/// such call is consumed by the caller (none leak out as a generic call node). Only statements with a literal file and
/// >=1 data item are emitted.
static void recognizeIoCall(fir::CallOp call, llvm::StringRef c, IoState& s, std::vector<ASTNode>& nodes) {
  auto args = call.getArgOperands();
  if (c.contains("SetFile")) {
    if (args.size() >= 2) s.open_file = ioLiteralString(args[1]);
  } else if (c.contains("BeginExternalListInput") || c.contains("BeginExternalFormattedInput")) {
    s.op = "read";
    s.stmt_file = s.open_file;
    s.items.clear();
  } else if (c.contains("BeginExternalListOutput") || c.contains("BeginExternalFormattedOutput")) {
    s.op = "write";
    s.stmt_file = s.open_file;
    s.items.clear();
  } else if (c.contains("InputNamelist") || c.contains("OutputNamelist")) {
    // read(u, nml=grp) / write(u, nml=grp): the descriptor (operand 1) yields the group name + member (=variable=array)
    // names.
    s.op = c.contains("Input") ? "namelist_read" : "namelist_write";
    s.group.clear();
    s.items.clear();
    if (args.size() >= 2) extractNamelist(args[1], s.group, s.items);
  } else if ((c.contains("Input") || c.contains("Output")) && !c.contains("Begin") && !c.contains("Ascii")) {
    // A transfer item: Input/OutputDescriptor(box) or scalar Input/OutputReal*/Integer*(ref); operand 1 is the data.
    if (!s.op.empty() && args.size() >= 2) {
      std::string const nm = traceToDecl(args[1]);
      if (!nm.empty()) s.items.push_back(nm);
    }
  } else if (c.contains("BeginClose")) {
    s.open_file.clear();
  } else if (c.contains("EndIoStatement") && !s.op.empty()) {
    if (!s.stmt_file.empty() && !s.items.empty()) {
      // Fuses with an immediately-preceding transfer of the same op+file so sequential reads advance the file position
      // instead of re-opening; only when adjacent (intervening computation forces a separate open). Namelist transfers
      // never fuse.
      bool fused = false;
      if ((s.op == "read" || s.op == "write") && s.group.empty() && !nodes.empty() && nodes.back().kind == "iocall" &&
          nodes.back().callee == s.op && nodes.back().target == s.stmt_file && nodes.back().expr.empty()) {
        for (auto& it : s.items) nodes.back().call_args.push_back(it);
        fused = true;
      }
      if (!fused) {
        ASTNode io;
        io.kind = "iocall";
        io.callee = s.op;
        io.target = s.stmt_file;
        io.expr = s.group;  // namelist group name (empty for list-directed)
        io.call_args = s.items;
        nodes.push_back(std::move(io));
      }
    }
    s.op.clear();
    s.stmt_file.clear();
    s.group.clear();
    s.items.clear();
  }
}

// Block walker.

/// A bare ALL / ANY condition as a boolean scalar filled by a reduce node (inlining it gives a malformed multi-dim
/// memlet).  Returns the scalar's name, empty when the condition is not one.
static std::string tryMaterialiseAllAnyCond(mlir::Value condVal, std::vector<ASTNode>& nodes) {
  mlir::Value v = condVal;
  for (int i = 0; i < 8 && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (d->getName().getStringRef() == "hlfir.no_reassoc" && d->getNumOperands() == 1) {
      v = d->getOperand(0);
      continue;
    }
    break;
  }
  auto* def = v.getDefiningOp();
  if (!def) return "";
  bool const isAll = mlir::isa<hlfir::AllOp>(def);
  bool const isAny = mlir::isa<hlfir::AnyOp>(def);
  if ((!isAll && !isAny) || def->getNumOperands() == 0) return "";
  mlir::Value const maskVal = def->getOperand(0);
  std::string maskName = traceToDecl(maskVal);
  // A section mask reduces a view of its parent, not the whole array.
  std::string maskSubset;
  if (auto dg = maskVal.getDefiningOp<hlfir::DesignateOp>())
    if (auto parts = renderDesignateSubsetStrings(dg); !parts.empty()) maskSubset = llvm::join(parts, ", ");
  // An inline elemental mask (``ANY(a /= b)``) has no name: materialise it first.
  if (maskName.empty())
    if (auto* md = maskVal.getDefiningOp())
      if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(md)) {
        auto [tr, prelude] = materialiseElementalForLibcall(elem);
        if (!tr.empty()) {
          for (auto& pn : prelude) nodes.push_back(std::move(pn));
          maskName = tr;
        }
      }
  if (maskName.empty()) return "";

  std::string tr = "__allany_cond_" + std::to_string(kSynthTransientCounter++);

  nodes.push_back(declareTransient(tr, "bool", {"1"}));

  ASTNode red;
  red.kind = "reduce";
  red.target = tr;
  red.target_is_array = true;
  red.reduce_src = maskName;
  red.reduce_wcr = isAll ? "lambda a, b: a and b" : "lambda a, b: a or b";
  red.reduce_identity = isAll ? "True" : "False";
  if (!maskSubset.empty()) red.options["src_subset"] = maskSubset;
  nodes.push_back(std::move(red));
  return tr;
}

/// ``baseIdent`` for ``elemTy``: an integer MINVAL / MAXVAL needs INT_MAX / INT_MIN (inf cast to int is UB).
static std::string reductionIdentityForType(llvm::StringRef baseIdent, mlir::Type elemTy) {
  if (baseIdent == "0" || baseIdent == "1" || baseIdent == "True" || baseIdent == "False") return baseIdent.str();
  bool const isInf = (baseIdent == "inf");
  bool const isNegInf = (baseIdent == "-inf");
  if (!isInf && !isNegInf) return baseIdent.str();
  if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(elemTy)) {
    unsigned const w = intTy.getWidth();
    if (w > 64) return baseIdent.str();
    int64_t const maxVal = (w == 64) ? std::numeric_limits<int64_t>::max() : ((static_cast<int64_t>(1) << (w - 1)) - 1);
    int64_t const minVal = (w == 64) ? std::numeric_limits<int64_t>::min() : (-(static_cast<int64_t>(1) << (w - 1)));
    return std::to_string(isInf ? maxVal : minVal);
  }
  // Fortran's empty MAXVAL / MINVAL is -HUGE / HUGE of the kind.
  if (elemTy.isF64()) return isInf ? "1.7976931348623157e+308" : "-1.7976931348623157e+308";
  if (elemTy.isF32()) return isInf ? "3.4028234663852886e+38" : "-3.4028234663852886e+38";
  return baseIdent.str();
}

/// Materialises SUM / PRODUCT / MINVAL / MAXVAL sub-terms of a condition into scalars through reduce nodes, recorded in
/// kCondReductionScalars so the renderers substitute the name.  Unhandled sources stay for inline unrolling.
static void materialiseCondReductions(mlir::Value condVal, std::vector<ASTNode>& nodes) {
  llvm::SmallVector<mlir::Operation*, 8> worklist;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  if (auto* d = condVal.getDefiningOp()) {
    worklist.push_back(d);
    seen.insert(d);
  }
  while (!worklist.empty()) {
    auto* op = worklist.pop_back_val();
    auto nm = op->getName().getStringRef();
    const ReductionSpec* spec = reductionSpec(nm);
    if (spec && !spec->logical && op->getNumOperands() >= 1 &&
        kCondReductionScalars.find(op) == kCondReductionScalars.end()) {
      mlir::Value const src = op->getOperand(0);
      auto* srcDef = src.getDefiningOp();
      std::string srcName;
      std::string srcSubset;  // non-empty -> reduce a VIEW of this parent section
      if (srcDef)
        if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(srcDef)) {
          auto [tr, prelude] = materialiseElementalForLibcall(elem);
          if (!tr.empty()) {
            for (auto& pn : prelude) nodes.push_back(std::move(pn));
            srcName = tr;
          }
        }
      // A section source reduces a VIEW of its parent (traceToDecl would name the whole array).
      if (srcName.empty())
        if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(srcDef)) {
          auto parts = renderDesignateSubsetStrings(dg);
          std::string const parent = traceToDecl(dg.getMemref());
          if (!parts.empty() && !parent.empty()) {
            srcName = parent;
            srcSubset = llvm::join(parts, ", ");
          }
        }
      // Whole named array (declare / load, not a designate).
      if (srcName.empty() && !(srcDef && mlir::isa<hlfir::DesignateOp>(srcDef))) srcName = traceToDecl(src);
      if (!srcName.empty()) {
        mlir::Type const elemTy = op->getResult(0).getType();
        std::string const dtype = exprDtypeString(elemTy);
        std::string const ident = reductionIdentityForType(spec->identity, elemTy);
        std::string const sc = "__reduce_cond_" + std::to_string(kSynthTransientCounter++);
        nodes.push_back(declareTransient(sc, dtype, {"1"}));

        ASTNode red;
        red.kind = "reduce";
        red.target = sc;
        red.target_is_array = true;
        red.reduce_src = srcName;
        red.reduce_wcr = spec->wcr.str();
        red.reduce_identity = ident;
        if (!srcSubset.empty()) red.options["src_subset"] = srcSubset;
        nodes.push_back(std::move(red));

        kCondReductionScalars[op] = sc;
        continue;  // the reduce node owns the operands
      }
    }
    for (auto operand : op->getOperands())
      if (auto* od = operand.getDefiningOp())
        if (seen.insert(od).second) worklist.push_back(od);
  }
}

/// ``SUM(a(lo:hi, :), DIM=d)`` with an array result: the section is copied to a transient, which a Reduce node takes
/// along ``d``.
static std::vector<ASTNode> buildSectionDimReduce(hlfir::AssignOp assign, hlfir::DesignateOp src, mlir::Operation* sd,
                                                  std::string_view wcr, std::string_view identity) {
  // The operands after the source are DIM (an integer) and MASK.
  // hlfir-lift-reduction-operands folded any MASK= into the source, so the other operand is DIM.
  if (!traceConstInt(sd->getOperand(1)))
    throw std::runtime_error("reduction of an array section: a non-constant DIM= is not lowered");
  std::vector<DesignateDim> dims;
  std::string const srcName = traceToDecl(src.getMemref());
  if (srcName.empty() || !parseDesignateDims(src, dims))
    throw std::runtime_error("DIM= reduction of an array section: cannot resolve the section of " + srcName);
  unsigned rank = 0;
  for (auto const& dim : dims) rank += dim.isTriplet ? 1 : 0;
  std::vector<std::string> const extents = elementalExtents(src.getShape(), rank);
  if (llvm::is_contained(extents, "?"))
    throw std::runtime_error("DIM= reduction of an array section: cannot resolve the section's extents of " + srcName);

  std::string const trName = "_redsec_" + std::to_string(kSynthTransientCounter++);
  std::vector<std::string> iters;
  for (unsigned i = 0; i < rank; ++i) iters.push_back(trName + "_i" + std::to_string(i));
  ASTNode copy = elementAssign(trName, iters);
  copy.expr = srcName;
  AccessInfo read;
  read.array_name = srcName;
  read.is_read = true;
  unsigned next = 0;
  for (auto const& dim : dims) {
    std::string index = dim.scalarIdx;
    if (dim.isTriplet) {
      std::string const step = dim.strideExpr.empty() ? std::to_string(dim.strideConst) : dim.strideExpr;
      index = "((" + dim.lo + ") + (" + iters[next++] + " - 1) * (" + step + "))";
    }
    read.index_vars.push_back(index);
    read.index_exprs.push_back(index);
  }
  copy.accesses.push_back(std::move(read));

  ASTNode red = buildReduceNode(assign, sd, wcr, identity);
  red.reduce_src = trName;

  std::vector<ASTNode> nodes;
  nodes.push_back(declareTransient(trName, exprDtypeString(sd->getResult(0).getType()), extents));
  nodes.push_back(wrapInUnitLoops(std::move(copy), iters, extents));
  nodes.push_back(std::move(red));
  return nodes;
}

std::vector<ASTNode> buildReductionAssignNodes(hlfir::AssignOp assign, mlir::Operation* sd, bool& matched) {
  std::vector<ASTNode> nodes;
  matched = false;
  if (!sd) return nodes;

  const ReductionSpec* const spec = reductionSpec(sd->getName().getStringRef());
  // hlfir.count is not in the table: it lowers to a library node.
  if (!spec) return nodes;
  const ReductionSpec& e = *spec;
  mlir::Type redElemTy;
  if (sd->getNumResults() > 0) redElemTy = sd->getResult(0).getType();
  // The Reduce node takes whole arrays only: a section source becomes an accumulating loop.
  bool emitted = false;
  if (sd->getNumOperands() > 0) {
    auto srcVal = sd->getOperand(0);
    // Converts on an array are shape bookkeeping only.
    while (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(srcVal.getDefiningOp())) {
      srcVal = cv.getValue();
    }
    if (auto* srcOp = srcVal.getDefiningOp()) {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(srcOp)) {
        if (llvm::is_contained(dg.getIsTriplet(), true)) {
          // Only DIM= on a section of rank above one has an array result.
          auto const ident = reductionIdentityForType(e.identity, redElemTy);
          auto built = mlir::isa<hlfir::ExprType>(redElemTy) ? buildSectionDimReduce(assign, dg, sd, e.wcr, ident)
                                                             : buildSectionReduceAssign(assign, dg, e.pyOp, ident);
          if (!built.empty()) {
            for (auto& bn : built) nodes.push_back(std::move(bn));
            emitted = true;
          }
        }
      }
    }
  }
  // An elemental source (``SUM(q**2)``) is materialised first; buildElementalAnyAllReduce is op-agnostic.
  if (!emitted && sd->getNumOperands() > 0) {
    auto srcVal = sd->getOperand(0);
    if (auto* srcOp = srcVal.getDefiningOp())
      if (auto elem_src = mlir::dyn_cast<hlfir::ElementalOp>(srcOp)) {
        auto built = buildElementalAnyAllReduce(assign, elem_src, e.wcr,
                                                reductionIdentityForType(e.identity, redElemTy), e.pyOp);
        if (!built.empty()) {
          if (sd->getNumOperands() > 1) {
            auto dim = traceConstInt(sd->getOperand(1));
            if (!dim || built.back().kind != "reduce")
              throw std::runtime_error("DIM= on this reduction of an array expression is not lowered");
            built.back().reduce_axes.push_back(*dim - 1);
          }
          for (auto& bn : built) nodes.push_back(std::move(bn));
          emitted = true;
        }
      }
  }
  if (!emitted) nodes.push_back(buildReduceNode(assign, sd, e.wcr, reductionIdentityForType(e.identity, redElemTy)));
  matched = true;
  return nodes;
}

/// Whether leaving out a BLAS call that builds no node loses nothing: a function acts only through its value, so one
/// nobody reads, or a ddot / sdot assigned as is, which buildAST lowers from the assignment.
static bool dropsNoResult(fir::CallOp call, const std::string& blasOp) {
  if (call.getNumResults() == 0) return false;
  bool const dot = (blasOp == "ddot" || blasOp == "sdot") && call.getArgOperands().size() >= 5;
  return llvm::all_of(call.getResult(0).getUsers(), [&](mlir::Operation* user) {
    auto assign = mlir::dyn_cast<hlfir::AssignOp>(user);
    return dot && assign && assign.getRhs() == call.getResult(0);
  });
}

// A fir.call as ASTNodes, shared by buildAST and the scf.while walker.  io_state / fft_plans carry the multi-call I/O
// and FFTW3 state of one block.
static void dispatchCallOp(fir::CallOp call, std::vector<ASTNode>& nodes, IoState& io_state,
                           std::map<std::string, FftPlanInfo>& fft_plans) {
  ASTNode n;
  n.kind = "call";
  n.callee = printedCallee(call);
  std::string const mpiOp = mpiCalleeTag(n.callee);
  if (!mpiOp.empty()) {
    nodes.push_back(buildMpiCallNode(call, mpiOp));
    return;
  }
  std::string const fftOp = fftw3CalleeTag(n.callee);
  if (!fftOp.empty()) {
    auto fn = buildFftw3CallNode(call, fftOp, fft_plans);
    if (!fn.kind.empty()) nodes.push_back(std::move(fn));
    return;
  }
  std::string const qeDir = qeFftCalleeTag(n.callee);
  if (!qeDir.empty()) {
    auto qn = buildQeFftCallNode(call, qeDir);
    if (!qn.kind.empty()) nodes.push_back(std::move(qn));
    return;
  }
  // QE Fourier interpolation (fft_interpolate_real/_complex). ABI: fft_interpolate(dfft_in, v_in, dfft_out, v_out) --
  // operand 1 is input, operand 3 is output.
  std::string const qeIntr = qeFftInterpolateCalleeTag(n.callee);
  if (!qeIntr.empty()) {
    auto args = call.getArgOperands();
    if (args.size() >= 4) {
      std::string const vin = traceToDecl(args[1]);
      std::string const vout = traceToDecl(args[3]);
      if (!vin.empty() && !vout.empty()) {
        ASTNode in;
        in.kind = "fft_interpolate";
        in.callee = qeIntr;  // "real" or "complex"
        in.target = vout;
        in.call_args = {vin, vout};
        nodes.push_back(std::move(in));
        return;
      }
    }
  }
  // QE per-axis pencil FFT (cft_1z / cft_1y / cft_1x).
  std::string const qePencil = qePencilCalleeTag(n.callee);
  if (!qePencil.empty()) {
    auto pn = buildQePencilCallNode(call, qePencil);
    if (!pn.kind.empty()) nodes.push_back(std::move(pn));
    return;
  }
  // QE pencil-pipeline scatter routines (fft_scatter_xy / fft_scatter_yz).
  std::string const qeScatter = qeScatterCalleeTag(n.callee);
  if (!qeScatter.empty()) {
    auto sn = buildQeScatterCallNode(call, qeScatter);
    if (!sn.kind.empty()) nodes.push_back(std::move(sn));
    return;
  }
  std::string const blasOp = blasCalleeTag(n.callee);
  std::string const lapOp = lapackCalleeTag(n.callee);  // DGETRF / DPOTRF / ...
  if (!blasOp.empty() || !lapOp.empty()) {
    auto node = blasOp.empty() ? buildLapackCallNode(call, lapOp) : buildBlasCallNode(call, blasOp);
    if (node.kind.empty()) {
      if (dropsNoResult(call, blasOp)) return;
      node.kind = "unsupported_libcall";
      node.callee = blasOp.empty() ? lapOp : blasOp;
      node.expr = blasOp.empty() ? "lapack" : "blas";
    }
    nodes.push_back(std::move(node));
    return;
  }
  // Every supported routine returned above.
  std::string const libFam = libraryFamilyTag(n.callee);
  if (!libFam.empty()) {
    ASTNode un;
    un.kind = "unsupported_libcall";
    un.callee = normaliseCalleeName(n.callee);
    un.expr = libFam;  // "mpi" / "fftw3" / "blas" / "lapack"
    nodes.push_back(std::move(un));
    return;
  }
  // hlfir-lower-allocate-source erases every call it can model: dropping a remaining one would lose the source values.
  if (n.callee.compare(0, 10, "@_FortranA") == 0 && n.callee.find("AllocateSource") != std::string::npos)
    throw std::runtime_error("ALLOCATE(..., SOURCE=...) left as the runtime call " + n.callee.substr(1) +
                             ": not supported (a polymorphic allocatable, a pointer, or a lower bound no literal "
                             "names -- its source copy has no model here and dropping it would lose the values)");
  if (n.callee.find("_FortranAio") != std::string::npos) {
    recognizeIoCall(call, n.callee, io_state, nodes);
    return;
  }
  // These return an array through the descriptor in their first operand, and the assignment that reads it lowers them.
  if (n.callee == "@_FortranASpread" || n.callee.rfind("@_FortranAEoshift", 0) == 0) return;
  // Operand names (or integer literals) for a registered external call.
  for (auto v : call.getArgOperands()) {
    std::string nm = traceToDecl(v);
    if (nm.empty())
      if (auto c = traceConstInt(v)) nm = std::to_string(*c);
    n.call_args.push_back(nm);
  }
  // The marshal pass's AoS grouping, for emit_call to re-pack the flat member args.
  if (auto ref = call.getCallee())
    if (auto mod = call->getParentOfType<mlir::ModuleOp>())
      if (auto fn = mod.lookupSymbol<mlir::func::FuncOp>(ref->getLeafReference()))
        if (auto g = fn->getAttrOfType<mlir::DenseI64ArrayAttr>("hlfir.aos_marshal_groups"))
          n.aos_marshal_groups.assign(g.asArrayRef().begin(), g.asArrayRef().end());
  // A call yielding a value renders inside the expression that reads it; this node then has nothing left to do.
  if (call.getNumResults() > 0) n.options["renders_inline"] = "true";
  nodes.push_back(std::move(n));
}

// Fresh I/O / FFT state per call: a loop body never folds a multi-call I/O region.
static void dispatchScfWhileCall(fir::CallOp call, std::vector<ASTNode>& out) {
  IoState io_state;
  std::map<std::string, FftPlanInfo> fft_plans;
  dispatchCallOp(call, out, io_state, fft_plans);
}

// The element ``v`` passes to a BLAS routine (``a(1, k)``), or a null op.
static hlfir::DesignateOp elementOperand(mlir::Value v) {
  while (auto cv = v.getDefiningOp<fir::ConvertOp>()) v = cv.getValue();
  if (auto ba = v.getDefiningOp<fir::BoxAddrOp>()) v = ba.getVal();
  auto dg = v.getDefiningOp<hlfir::DesignateOp>();
  if (!dg || dg.getComponentAttr() || dg.getIndices().empty() || llvm::is_contained(dg.getIsTriplet(), true)) return {};
  return dg;
}

// The position of the element a ``ddot`` operand starts at, as a memlet subset of ``name``.
static std::string elementSubset(hlfir::DesignateOp element, const std::string& name) {
  std::string sub;
  unsigned dim = 0;
  for (mlir::Value const idx : element.getIndices()) {
    std::string const lower = sectionLowerBound(element, name, dim);
    sub += (dim ? ", " : "") + zeroBasedIndex(buildDesignateIndexExpr(element, dim, idx, 0), lower);
    ++dim;
  }
  return sub;
}

// ddot over a slice with data-dependent bounds (``a(box_s(ia):box_e(ia), ih)``), which a Dot memlet cannot express, as
// ``tgt = 0 ; do k = 1, n ; tgt = tgt + x(lo+k-1) * y(k)``.  Empty for other operand shapes (the libcall then fails).
static std::vector<ASTNode> buildDdotDynamicSliceNodes(const std::string& tgt, mlir::Value nVal, mlir::Value xVal,
                                                       const std::string& xName, mlir::Value yVal,
                                                       const std::string& yName) {
  auto peelBoxAddr = [](mlir::Value v) -> mlir::Value {
    if (auto ba = mlir::dyn_cast_or_null<fir::BoxAddrOp>(v.getDefiningOp())) return ba.getVal();
    return v;
  };
  std::string const nExpr = buildExpr(nVal, 0);
  if (nExpr.empty() || nExpr == "?") return {};
  const std::string K = "__ddot_k";  // UniqueLoopIterators renames it globally-unique downstream

  // Element read of one vector operand at iteration K: a single-triplet designate indexes that dim as
  // ``(lo) + K - 1`` (scalar dims stay fixed); anything else is treated as a whole 1-D vector indexed K.
  auto elemAccess = [&](mlir::Value v, const std::string& name, AccessInfo& acc) -> bool {
    acc.array_name = name;
    acc.is_read = true;
    if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(peelBoxAddr(v).getDefiningOp())) {
      if (dg.getComponentAttr()) return false;  // AoS-companion shape: leave it to the libcall path
      auto triplets = dg.getIsTriplet();
      if (!triplets.empty()) {
        if (llvm::count(triplets, true) != 1) return false;  // not a vector slice
        auto idxs = dg.getIndices();
        unsigned flat = 0;
        for (unsigned di = 0; di < triplets.size(); ++di) {
          if (triplets[di]) {
            std::string const lo = buildIndexExpr(idxs[flat], 0);
            if (lo.empty() || lo == "?") return false;
            acc.index_vars.push_back(K);
            acc.index_exprs.push_back("(" + lo + ") + " + K + " - 1");
            flat += 3;
          } else {
            auto nm = resolveIndex(idxs[flat]);
            acc.index_vars.push_back(nm.empty() ? "?" : nm);
            acc.index_exprs.push_back(buildDesignateIndexExpr(dg, di, idxs[flat], 0));
            flat += 1;
          }
        }
        return true;
      }
    }
    if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(peelBoxAddr(v).getDefiningOp());
        dg && !dg.getComponentAttr() && !dg.getIndices().empty()) {
      unsigned di = 0;
      for (mlir::Value const idx : dg.getIndices()) {
        std::string const at = buildDesignateIndexExpr(dg, di, idx, 0);
        acc.index_vars.push_back(di == 0 ? K : at);
        acc.index_exprs.push_back(di == 0 ? "(" + at + ") + " + K + " - 1" : at);
        ++di;
      }
      return true;
    }
    acc.index_vars.push_back(K);
    acc.index_exprs.push_back(K);
    return true;
  };

  AccessInfo xAcc;
  AccessInfo yAcc;
  if (!elemAccess(xVal, xName, xAcc) || !elemAccess(yVal, yName, yAcc)) return {};

  ASTNode z;
  z.kind = "assign";
  z.target = tgt;
  z.expr = "0.0";
  z.target_is_array = false;

  // Bare array names in the expr, per-occurrence index detail in accesses -- the shape emit_tasklet wires
  // (mirrors the hand-written ``r = r + a(k,2) * b(k)`` loop body).
  ASTNode body;
  body.kind = "assign";
  body.target = tgt;
  body.target_is_array = false;
  body.expr = "(" + tgt + " + (" + xName + " * " + yName + "))";
  body.accesses = {std::move(xAcc), std::move(yAcc)};

  ASTNode lp;
  lp.kind = "loop";
  lp.loop_iter = K;
  lp.loop_bound = nExpr;
  lp.children.push_back(std::move(body));

  ASTNode wb;  // mirrors the fir.do_loop loop-variable final-value writeback shape
  wb.kind = "assign";
  wb.target = K;
  wb.expr = K;
  wb.target_is_array = false;

  return {z, lp, wb};
}

/// A fir.if / scf.if as a conditional node, preceded by the reduce nodes its condition reads.
template <typename IfOpT>
static void appendConditional(IfOpT ifOp, std::vector<ASTNode>& nodes) {
  ASTNode n;
  n.kind = "conditional";
  materialiseCondReductions(ifOp.getCondition(), nodes);
  n.condition = tryMaterialiseAllAnyCond(ifOp.getCondition(), nodes);
  if (n.condition.empty()) {
    n.condition = buildBoolExpr(ifOp.getCondition(), 0);
    // Array-element reads are lifted into a tasklet by the emitter.
    collectReadAccesses(ifOp.getCondition(), n.accesses, 0);
  }
  walkConditionalAllocAliases(
      [&] {
        if (!ifOp.getThenRegion().empty()) n.children = buildAST(ifOp.getThenRegion().front());
      },
      [&] {
        if (!ifOp.getElseRegion().empty()) n.else_children = buildAST(ifOp.getElseRegion().front());
      });
  nodes.push_back(std::move(n));
}

std::vector<ASTNode> buildAST(mlir::Block& block) { return buildOps({block.begin(), block.end()}); }

static std::vector<ASTNode> buildOps(llvm::iterator_range<mlir::Block::iterator> ops) {
  std::vector<ASTNode> nodes;

  // An ALLOCATE's descriptor store: binds the alloc alias to the site's buffer class and its extent symbols.  Returns
  // the allocatable's raw name, empty when ``op`` is not one.
  auto bindAllocSite = [&](mlir::Operation* op) -> std::string {
    auto store = mlir::dyn_cast<fir::StoreOp>(op);
    if (!store) return {};
    auto valDef = store.getValue().getDefiningOp();
    if (!valDef) return {};
    auto embox = mlir::dyn_cast<fir::EmboxOp>(valDef);
    if (!embox) return {};
    auto allocmem = mlir::dyn_cast_or_null<fir::AllocMemOp>(embox.getMemref().getDefiningOp());
    if (!allocmem) return {};
    auto un = allocmem.getUniqName();  // only user-visible allocations
    if (!un || !un->ends_with(".alloc")) return {};
    auto memDef = store.getMemref().getDefiningOp();
    if (!memDef) return {};
    std::string raw;
    std::string bufName;
    std::string callerUniq;
    bool callerOwned = false;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(memDef)) {
      raw = extractName(decl.getUniqName().str());
      if (raw.empty()) return {};
      callerUniq = decl.getUniqName().str();
      callerOwned = isCallerOwnedAllocatable(callerUniq);
      // One DaCe transient per class: a sequential re-ALLOCATE gets its own, conditional sites share one.
      auto mod = decl->getParentOfType<mlir::ModuleOp>();
      auto classes = mod ? groupAllocSites(decl.getUniqName().str(), mod, &kAllocSitesIndex)
                         : std::vector<std::vector<fir::AllocMemOp>>{};
      unsigned cls = 0;
      for (unsigned ci = 0; ci < classes.size(); ++ci)
        for (auto site : classes[ci])
          if (site.getOperation() == allocmem.getOperation()) cls = ci;
      // A caller-owned buffer keeps its name: an alias would be unallocated on the path that skips the ALLOCATE.
      bufName = callerOwned ? raw : allocAliasName(raw, cls);
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(memDef); dg && dg.getComponentAttr()) {
      // ``ALLOCATE(dfft%nl(...))``: the component uniq_name is shared by every instance of the type, so use the
      // instance-qualified name and one buffer per instance.  ``ALLOCATE(a(i) % w(n))`` cannot be modelled: the
      // flattened ``a_w`` has one extent per member dimension for all elements.
      if (auto elem = mlir::dyn_cast_or_null<hlfir::DesignateOp>(dg.getMemref().getDefiningOp());
          elem && !elem.getComponentAttr() && !elem.getIndices().empty()) {
        throw UnsupportedConstruct("ALLOCATE of the component '" + dg.getComponentAttr().getValue().str() +
                                   "' of an array element (``" + traceToDecl(elem.getMemref()) + "(i) % " +
                                   dg.getComponentAttr().getValue().str() + "``) at " + locationText(store.getLoc()) +
                                   " is not supported: allocate it before the kernel, or keep the enclosing procedure "
                                   "external with dace_fortran.external.keep_external(<name>, c_name=<bind(c) shim>, "
                                   "libraries=(...,))");
      }
      raw = traceToDecl(store.getMemref());
      if (raw.empty()) return {};
      bufName = raw;
      // Set by extract_vars for a member of a module record, under its flat name.
      callerOwned = isCallerOwnedAllocatable(raw);
    } else {
      return {};
    }
    setAllocAlias(raw, bufName);
    // An extent or lower bound a caller-owned array is checked against, with the reads the builder has to stage for
    // it.  A position symbol (``__sym_ngk_1``) holds the element's value at entry, so such a value is read here again.
    auto callerValue = [&](mlir::Value v, unsigned d, ASTNode& g) {
      std::string value = traceExtentExpr(v);
      if (!value.empty() && !llvm::StringRef(value).contains("__sym_")) return value;
      value = buildExpr(v, 0);
      if (value.empty() || llvm::StringRef(value).contains('?'))
        throw UnsupportedConstruct("ALLOCATE of the caller-owned array '" + raw + "' (dimension " + std::to_string(d) +
                                   ") at " + locationText(store.getLoc()) +
                                   " is not supported: its bounds cannot be checked against the caller buffer");
      collectReadAccesses(v, g.accesses, 0);
      return value;
    };
    // Binding <buf>_d<i> from the ALLOCATE's operand keeps it off the program signature.
    {
      // The shape operands are the RUNTIME extents only, in order of the type's unknown ones (``fir.allocmem
      // !fir.array<4x?xf64>, %n`` sizes dimension 1).
      llvm::SmallVector<unsigned, 4> dynamicDims;
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(allocmem.getInType())) {
        for (auto [dim, extent] : llvm::enumerate(seq.getShape()))
          if (extent == fir::SequenceType::getUnknownExtent()) dynamicDims.push_back(static_cast<unsigned>(dim));
      }
      unsigned operand = 0;
      for (auto sz : allocmem.getShape()) {
        unsigned const d = operand < dynamicDims.size() ? dynamicDims[operand] : operand;
        ++operand;
        // A caller-owned extent is ABI at EVERY allocate site: guard against it instead of rebinding.
        if (callerOwned) {
          ASTNode g;
          g.kind = "guard";
          g.condition = bufName + "_d" + std::to_string(d) + " < " + callerValue(sz, d, g);
          g.expr = "dace-fortran: in-kernel ALLOCATE of caller-owned allocatable '" + raw + "' (dimension " +
                   std::to_string(d) +
                   ") needs more storage than the caller provided; aborting instead of overflowing the caller buffer "
                   "(spcl/dace-fortran#26)";
          nodes.push_back(std::move(g));
          continue;
        }
        std::string const ext = traceExtentExpr(sz);
        ASTNode an;
        an.kind = "assign";
        an.target = bufName + "_d" + std::to_string(d);
        an.target_is_array = false;
        // A constant-indexed element (``ngk(1)``) traces to its entry-seeded position symbol: read it here instead.
        if (!ext.empty() && !llvm::StringRef(ext).starts_with("__sym_")) {
          an.expr = ext;
          nodes.push_back(std::move(an));
        } else {
          // Runtime array-element extent (``ALLOCATE(tmp(sz(i)))``): unbound, DaCe hoists the allocation out of the
          // loop with one size.  Peel flang's max(ext, 0) clamp to the load and keep the name bare so the assign path
          // applies the 0-based offset.
          mlir::Value ev = sz;
          for (int k = 0; k < limits::kConvertChainDepth && ev; ++k) {
            auto* od = ev.getDefiningOp();
            if (!od) break;
            if (auto cv = mlir::dyn_cast<fir::ConvertOp>(od)) {
              ev = cv.getValue();
              continue;
            }
            if (auto se = mlir::dyn_cast<mlir::arith::SelectOp>(od)) {
              if (auto c = traceConstInt(se.getFalseValue()); c && *c == 0) {
                ev = se.getTrueValue();
                continue;
              }
              if (auto c = traceConstInt(se.getTrueValue()); c && *c == 0) {
                ev = se.getFalseValue();
                continue;
              }
            }
            break;
          }
          an.expr = buildExpr(ev, 0);
          collectReadAccesses(ev, an.accesses, 0);
          // Else leave the symbol to the synthetic per-dim fallback.
          if (!an.expr.empty() && an.expr != "?" && !an.accesses.empty()) nodes.push_back(std::move(an));
        }
      }
    }
    // The buffer and offset of a caller-owned array stay the caller's, so an ALLOCATE has to give the same lower
    // bound.
    if (callerOwned) {
      auto const shift =
          mlir::dyn_cast_or_null<fir::ShapeShiftOp>(embox.getShape() ? embox.getShape().getDefiningOp() : nullptr);
      auto const seq = mlir::dyn_cast<fir::SequenceType>(allocmem.getInType());
      for (unsigned d = 0; seq && d < seq.getShape().size(); ++d) {
        ASTNode g;
        g.kind = "lbound_guard";
        g.condition = "1";
        if (shift) {
          mlir::Value const v = shift->getOperand(2 * d);
          auto const c = traceConstInt(v);
          g.condition = c ? std::to_string(*c) : callerValue(v, d, g);
        }
        g.target = "offset_" + raw + "_d" + std::to_string(d);
        g.expr = "dace-fortran: in-kernel ALLOCATE of '" + raw + "', a caller-owned array (dimension " +
                 std::to_string(d) + ") ";
        nodes.push_back(std::move(g));
      }
    }
    // An element used only in an extent still needs its symbol_init.
    for (auto sz : allocmem.getShape())
      forEachConstIndexedElement(
          sz, [](const std::string& arr, const std::vector<int64_t>& idxs) { internPosSymbol(arr, idxs); });
    return raw;
  };
  auto emitAllocStateChange = [&](const std::string& name, int value) {
    ASTNode n;
    n.kind = "assign";
    n.target = name + "_allocated";
    n.target_is_array = false;
    n.expr = std::to_string(value);
    nodes.push_back(std::move(n));
  };
  IoState io_state;  // threaded across this block's ``_FortranAio*`` calls
  // FFT plan info keyed by plan variable name (see ``fftw3CalleeTag``).
  std::map<std::string, FftPlanInfo> fft_plans;
  for (auto& op : ops) {
    if (auto allocName = bindAllocSite(&op); !allocName.empty()) {
      emitAllocStateChange(allocName, 1);
      continue;
    }

    // A top-level DEALLOCATE clears <name>_allocated under the declare's raw name, not the current alias.
    if (auto fm = mlir::dyn_cast<fir::FreeMemOp>(&op)) {
      mlir::Value const cur = peelToDescriptorRef(fm.getHeapref());
      std::string name;
      std::string freedUniq;
      if (cur)
        if (auto* cd = cur.getDefiningOp())
          if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(cd)) {
            freedUniq = decl.getUniqName().str();
            name = extractName(freedUniq);
          }
      // A component DEALLOCATE ends at a designate: use the instance-qualified name, as on ALLOCATE.
      if (name.empty() && cur) name = traceToDecl(cur);
      if (!name.empty()) {
        clearAllocAlias(name);
        emitAllocStateChange(name, 0);
      }
      // The next ALLOCATE of a freed caller-owned buffer is guarded (bindAllocSite).
      if (!freedUniq.empty() && isCallerOwnedAllocatable(freedUniq)) kFreedCallerAllocatables.insert(freedUniq);
      continue;
    }

    // fir.iterate_while (flang: LEN_TRIM's scan): a loop with a break on the carried flag, carried values as synth
    // scalars, and the results registered in kScfValueMap.
    if (auto iw = mlir::dyn_cast<fir::IterWhileOp>(op)) {
      auto& body = *iw.getBody();
      auto iterOps = iw.getIterOperands();  // [flag-init, iter-arg-inits...]
      unsigned const nCarried = std::min<unsigned>(static_cast<unsigned>(iterOps.size()), iw.getNumResults());
      // One synth per result (0 = flag, 1.. = iter_args), initialised before the loop.
      std::vector<std::string> synth(nCarried);
      for (unsigned i = 0; i < nCarried; ++i) {
        synth[i] = scfSynthName(iw.getResult(i));
        ASTNode a;
        a.kind = "assign";
        a.target = synth[i];
        a.target_is_array = false;
        a.expr = (i == 0) ? buildBoolExpr(iterOps[0], 0) : buildExpr(iterOps[i], 0);
        nodes.push_back(std::move(a));
        kScfValueMap[body.getArgument(i + 1)] = synth[i];
      }
      static thread_local int kIterWhileCounter = 0;
      ASTNode n;
      n.kind = "loop";
      n.loop_iter = "_iwit_" + std::to_string(kIterWhileCounter++);
      if (auto c = traceConstInt(iw.getUpperBound())) {
        n.loop_bound = std::to_string(*c);
      } else {
        n.loop_bound = traceToDecl(iw.getUpperBound());
        if (n.loop_bound.empty()) n.loop_bound = buildIndexExpr(iw.getUpperBound(), 0);
        if (n.loop_bound.empty() || n.loop_bound == "?") n.loop_bound = buildExpr(iw.getUpperBound(), 0);
      }
      n.loop_lower = traceLB(iw.getLowerBound());
      if (n.loop_lower < 0) {
        n.loop_lower_expr = traceToDecl(iw.getLowerBound());
        if (n.loop_lower_expr.empty()) n.loop_lower_expr = buildIndexExpr(iw.getLowerBound(), 0);
      }
      if (auto s = traceConstInt(iw.getStep())) {
        n.loop_step = *s;
      } else {
        n.loop_step_expr = traceToDecl(iw.getStep());
        if (n.loop_step_expr.empty()) n.loop_step_expr = buildIndexExpr(iw.getStep(), 0);
        if (n.loop_step_expr.empty() || n.loop_step_expr == "?") {
          throw std::runtime_error("fir.iterate_while with unrenderable symbolic step at " + locationText(iw.getLoc()));
        }
      }
      {
        IndexBindings bindings;
        bindings.bind(iw.getInductionVar(), n.loop_iter);
        // While semantics: the flag is checked first.
        {
          ASTNode g;
          g.kind = "conditional";
          g.condition = "not (" + synth[0] + ")";
          ASTNode br;
          br.kind = "break";
          g.children.push_back(std::move(br));
          n.children.push_back(std::move(g));
        }
        for (auto& c : buildAST(body)) n.children.push_back(std::move(c));
        // Carried updates from the fir.result terminator (operand 0 = next flag, 1.. = next iter_args).
        auto* term = body.getTerminator();
        for (unsigned i = 0; i < nCarried && i < term->getNumOperands(); ++i) {
          ASTNode a;
          a.kind = "assign";
          a.target = synth[i];
          a.target_is_array = false;
          a.expr = (i == 0) ? buildBoolExpr(term->getOperand(0), 0) : buildExpr(term->getOperand(i), 0);
          n.children.push_back(std::move(a));
        }
      }
      for (unsigned i = 0; i < nCarried; ++i) kScfValueMap.erase(body.getArgument(i + 1));
      nodes.push_back(std::move(n));
      continue;
    }

    if (auto doLoop = mlir::dyn_cast<fir::DoLoopOp>(op)) {
      ASTNode n;
      n.kind = "loop";
      n.loop_iter = traceLoopIter(doLoop);
      setDoLoopBounds(n, doLoop);
      if (auto stepC = traceConstInt(doLoop.getStep())) {
        n.loop_step = *stepC;
      } else {
        // Symbolic step: threaded through to emit_loop, never defaulted to 1 (wrong direction if negative).
        if (!isArrayElementLoad(doLoop.getStep())) {
          auto sym = traceToDecl(doLoop.getStep());
          if (!sym.empty()) n.loop_step_expr = sym;
        }
        if (n.loop_step_expr.empty()) n.loop_step_expr = buildIndexExpr(doLoop.getStep(), 0);
        if (n.loop_step_expr.empty() || n.loop_step_expr == "?") {
          throw std::runtime_error("fir.do_loop with unrenderable symbolic step at " + locationText(doLoop.getLoc()) +
                                   "  --  step expression couldn't be lifted to a "
                                   "Fortran-style scalar.  Open an issue if you need this "
                                   "shape (typically a step computed from a function call "
                                   "or struct member).");
        }
      }
      // Inlined bodies may use the block arg directly, so bind it even when the loop has a named iterator.
      static thread_local int kDoLoopIterCounter = 0;
      auto& loopBlock = doLoop.getRegion().front();
      IndexBindings bindings;
      if (loopBlock.getNumArguments() > 0) {
        if (n.loop_iter.empty()) n.loop_iter = "_doit_" + std::to_string(kDoLoopIterCounter++);
        bindings.bind(loopBlock.getArgument(0), n.loop_iter);
      }
      n.children = buildAST(loopBlock);
      nodes.push_back(std::move(n));
      continue;
    }
    if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      auto src = assign.getOperand(0);
      auto dst = assign.getOperand(1);

      // A complex part is written one element at a time: the other forms below would replace the whole element.
      if (auto part = dst.getDefiningOp<hlfir::DesignateOp>(); part && part.getComplexPart()) {
        if (isArrayRef(dst.getType()) || isArrayRef(src.getType()))
          throw std::runtime_error("assigning the real or imaginary part of the whole array or section " +
                                   traceToDecl(dst) + " is not supported: write it in a loop");
        nodes.push_back(buildAssignNode(assign));
        continue;
      }

      // Runtime intrinsics return a scalar (Norm2) or a heap array through a descriptor passed as arg 0 (Spread,
      // Eoshift).
      auto canonicalCallee = [](fir::CallOp call) -> std::string {
        std::string callee = printedCallee(call);
        if (!callee.empty() && callee.front() == '@') callee.erase(0, 1);
        if (callee.size() >= 2 && callee.front() == '"' && callee.back() == '"')
          callee = callee.substr(1, callee.size() - 2);
        return callee;
      };

      if (auto* sop = src.getDefiningOp()) {
        if (auto call = mlir::dyn_cast<fir::CallOp>(sop)) {
          std::string const callee = canonicalCallee(call);
          // ``_FortranANorm2_<bits>`` -> ``Norm2`` lib node.
          if (callee.rfind("_FortranANorm2_", 0) == 0) {
            ASTNode n;
            n.kind = "libcall";
            n.callee = "norm2";
            n.target = targetName(dst);
            n.target_is_array = false;
            auto args = call.getArgOperands();
            if (!args.empty()) {
              auto [srcName, srcSub] = resolveDesignateSliceSubset(args[0], "norm2", 0);
              if (srcName.empty()) throw std::runtime_error("_FortranANorm2: cannot resolve source array name");
              n.call_args.push_back(srcName);
              n.call_arg_subsets.push_back(srcSub);
            }
            if (args.size() >= 4) {
              if (auto c = traceConstInt(args[3])) {
                if (*c > 0) n.reduce_axes.push_back(*c - 1);
              }
            }
            nodes.push_back(std::move(n));
            continue;
          }
          // ``r = ddot(...)`` reuses the dot_product libcall, which also handles slice subsets.
          std::string const scalarBlasOp = blasCalleeTag(callee);
          if ((scalarBlasOp == "ddot" || scalarBlasOp == "sdot") && call.getArgOperands().size() >= 5) {
            auto args = call.getArgOperands();
            auto peelBoxAddr = [](mlir::Value v) -> mlir::Value {
              if (auto ba = mlir::dyn_cast_or_null<fir::BoxAddrOp>(v.getDefiningOp())) return ba.getVal();
              return v;
            };
            auto [xName, xSub] = resolveDesignateSliceSubset(peelBoxAddr(args[1]), "ddot", 0);
            auto [yName, ySub] = resolveDesignateSliceSubset(peelBoxAddr(args[3]), "ddot", 1);
            std::string const tgt = targetName(dst);
            if (auto element = elementOperand(args[1])) xSub = elementSubset(element, xName);
            if (auto element = elementOperand(args[3])) ySub = elementSubset(element, yName);
            // emit_library cuts each operand to ``n`` elements, ``inc`` apart, from where it starts.
            std::string const count = blasScalarArg(args[0]);
            std::string const incX = blasScalarArg(args[2]);
            std::string const incY = blasScalarArg(args[4]);
            if (!tgt.empty() && !xName.empty() && !yName.empty()) {
              // An array element or position symbol in a bound makes the extent data-dependent, which the libcall
              // cannot size-check: lower as a loop.
              auto const dataDependent = [](const std::string& sub) {
                return sub.find('[') != std::string::npos || sub.find("__sym_") != std::string::npos;
              };
              if (dataDependent(xSub) || dataDependent(ySub) || dataDependent(count)) {
                if (incX != "1" || incY != "1")
                  throw std::runtime_error(
                      "ddot with a data-dependent start or length and an increment other than 1 "
                      "is not lowered");
                if (auto dyn = buildDdotDynamicSliceNodes(tgt, args[0], args[1], xName, args[3], yName); !dyn.empty()) {
                  for (auto& nd : dyn) nodes.push_back(std::move(nd));
                  continue;
                }
              }
              ASTNode n;
              n.kind = "libcall";
              n.callee = "dot_product";
              n.target = tgt;
              n.target_is_array = false;
              n.call_args = {xName, yName};
              n.call_arg_subsets = {xSub, ySub};
              n.options = {{"blas_n", count}, {"blas_incx", incX}, {"blas_incy", incY}};
              nodes.push_back(std::move(n));
              continue;
            }
          }
        }
        // Heap result: the runtime call that filled the descriptor alloca.
        if (auto as_expr = mlir::dyn_cast<hlfir::AsExprOp>(sop)) {
          mlir::Value v = as_expr.getVar();
          mlir::Operation* allocaOp = nullptr;
          for (int hop = 0; hop < 8 && v; ++hop) {
            auto* d = v.getDefiningOp();
            if (!d) break;
            if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
              v = decl.getMemref();
              continue;
            }
            if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
              v = ba.getVal();
              continue;
            }
            if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
              v = ld.getMemref();
              continue;
            }
            if (auto al = mlir::dyn_cast<fir::AllocaOp>(d)) {
              allocaOp = al.getOperation();
              break;
            }
            break;
          }
          if (allocaOp) {
            // The runtime takes ``!fir.ref<!fir.box<none>>``, so look through converts.
            std::vector<mlir::Operation*> queue;
            for (auto* u : allocaOp->getResult(0).getUsers()) queue.push_back(u);
            for (size_t qi = 0; qi < queue.size(); ++qi) {
              auto* user = queue[qi];
              if (auto cv = mlir::dyn_cast<fir::ConvertOp>(user)) {
                for (auto* uu : cv.getResult().getUsers()) queue.push_back(uu);
                continue;
              }
              auto rtcall = mlir::dyn_cast<fir::CallOp>(user);
              if (!rtcall) continue;
              std::string const callee = canonicalCallee(rtcall);
              auto rtargs = rtcall.getArgOperands();
              // The lib node writes straight into dst, whose shape matches the heap result.
              std::string const dstName = targetName(dst);
              if (callee == "_FortranASpread" && rtargs.size() >= 4) {
                auto [srcName, srcSub] = resolveDesignateSliceSubset(rtargs[1], "broadcast", 0);
                if (srcName.empty()) throw std::runtime_error("_FortranASpread: cannot resolve source array name");
                ASTNode n;
                n.kind = "libcall";
                n.callee = "broadcast";
                n.target = dstName;
                n.target_is_array = true;
                n.call_args.push_back(srcName);
                n.call_arg_subsets.push_back(srcSub);
                auto const dim = traceConstInt(rtargs[2]);
                if (!dim)
                  throw std::runtime_error("SPREAD into '" + dstName +
                                           "': a DIM known only at run time is not lowered");
                n.reduce_axes.push_back(*dim - 1);
                nodes.push_back(std::move(n));
                goto runtime_call_handled;
              }
              if ((callee == "_FortranAEoshiftVector" || callee.rfind("_FortranAEoshift", 0) == 0) &&
                  rtargs.size() >= 3) {
                auto [srcName, srcSub] = resolveDesignateSliceSubset(rtargs[1], "eoshift", 0);
                if (srcName.empty()) throw std::runtime_error("_FortranAEoshift: cannot resolve source array name");
                ASTNode n;
                n.kind = "libcall";
                n.callee = "eoshift";
                n.target = dstName;
                n.target_is_array = true;
                n.call_args.push_back(srcName);
                n.call_arg_subsets.push_back(srcSub);
                if (auto c = traceConstInt(rtargs[2])) {
                  n.options["shift"] = std::to_string(*c);
                } else {
                  auto sExpr = buildIndexExpr(rtargs[2], 0);
                  if (!sExpr.empty() && sExpr != "?") n.options["shift"] = sExpr;
                }
                if (rtargs.size() >= 4) {
                  if (auto c = traceConstInt(rtargs[3])) n.options["boundary"] = std::to_string(*c);
                }
                nodes.push_back(std::move(n));
                goto runtime_call_handled;
              }
            }
          }
        }
      }
      goto runtime_call_not_handled;
    runtime_call_handled:
      continue;
    runtime_call_not_handled:;

      // ``plan = fftw_plan_dft_*(...)`` (via a .result temp): record the plan and drop the assign.
      {
        bool is_fft_plan_assign = false;
        if (auto* sop = src.getDefiningOp()) {
          if (auto as_expr = mlir::dyn_cast<hlfir::AsExprOp>(sop)) {
            if (auto* dop = as_expr.getVar().getDefiningOp()) {
              if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dop)) {
                // LLVM 22 saves the result to the alloca, LLVM 23 to the declare.
                llvm::SmallVector<mlir::Operation*, 4> users(decl.getMemref().getUsers());
                users.append(decl.getBase().getUsers().begin(), decl.getBase().getUsers().end());
                for (auto* u : users) {
                  auto sr = mlir::dyn_cast<fir::SaveResultOp>(u);
                  if (!sr) continue;
                  auto* srdef = sr.getValue().getDefiningOp();
                  auto call = srdef ? mlir::dyn_cast<fir::CallOp>(srdef) : fir::CallOp{};
                  if (!call) continue;
                  if (!call.getCallee()) continue;
                  std::string const tag = fftw3CalleeTag(printedCallee(call));
                  if (tag != "fft_plan_2d" && tag != "fft_plan_3d") continue;
                  is_fft_plan_assign = true;
                  std::string const planVar = traceToDecl(dst);
                  if (!planVar.empty()) fft_plans[planVar] = fftPlanInfo(call, tag == "fft_plan_2d" ? 2 : 3);
                  break;
                }
              }
            }
          }
        }
        if (is_fft_plan_assign) continue;
      }

      // Stores into a .tmp.arrayctor buffer are dropped: the final assign retargets them to dst.
      if (auto* dd = dst.getDefiningOp()) {
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(dd)) {
          if (auto* md = dg.getMemref().getDefiningOp()) {
            if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(md)) {
              if (decl.getUniqName().str().find(".tmp.") != std::string::npos) {
                continue;
              }
            }
          }
        }
      }
      bool const dst_is_array = isArrayRef(dst.getType());
      bool const src_is_array = isArrayRef(src.getType());

      // hlfir.expr sources are array-typed without storage: they go to the elemental / libcall handlers.
      bool src_is_hlfir_expr = false;
      if (auto srcOp = src.getDefiningOp()) {
        if (mlir::isa<hlfir::ExprType>(peelWrappers(srcOp->getResult(0).getType()))) src_is_hlfir_expr = true;
      }

      // A whole-array copy would ignore a section's scalar dims and offsets.
      if (dst_is_array && src_is_array && !src_is_hlfir_expr) {
        bool const dstIsSection = (bool)asSectionDesignate(dst);
        bool const srcIsSection = (bool)asSectionDesignate(src);
        // One section side is enough: the builder treats a bare declare as the whole array.
        if (dstIsSection || srcIsSection) {
          auto built = buildSectionToSectionAssign(assign, dst);
          if (!built.empty()) {
            for (auto& n : built) nodes.push_back(std::move(n));
            continue;
          }
        }
      }
      if (dst_is_array && src_is_array && !src_is_hlfir_expr) {
        nodes.push_back(buildCopyNode(assign));
        continue;
      }
      // Zero-fill of a whole array only: a memset would clobber the rest of a section's array.
      if (dst_is_array && !src_is_array && isConstantZero(src) && !asSectionDesignate(dst)) {
        nodes.push_back(buildMemsetNode(assign));
        continue;
      }

      if (!src_is_array) {
        if (auto sec = asSectionDesignate(dst)) {
          auto built = buildSectionScalarAssign(assign, sec);
          if (!built.empty()) {
            for (auto& built_n : built) nodes.push_back(std::move(built_n));
            continue;
          }
        }
        // res = <non-zero scalar> broadcasts across the whole array (zero already handled by memset above).
        if (dst_is_array) {
          auto built = buildWholeArrayScalarBroadcast(assign);
          if (!built.empty()) {
            for (auto& built_n : built) nodes.push_back(std::move(built_n));
            continue;
          }
        }
      }

      // Peel an implicit conversion so the dispatch sees the producer.
      mlir::Value srcPeeled = src;
      while (auto* pdef = srcPeeled.getDefiningOp()) {
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(pdef)) {
          srcPeeled = cv.getValue();
          continue;
        }
        break;
      }
      // Array constructors (``out = SHAPE(a)``) fill a .tmp.arrayctor element by element: emit those values straight
      // into dst.  RESHAPE(<constructor>, <static shape>) places element k column-major.
      mlir::Value ctorSrc = srcPeeled;
      llvm::SmallVector<int64_t> reshape_extents;
      if (auto rs = mlir::dyn_cast_or_null<hlfir::ReshapeOp>(srcPeeled.getDefiningOp())) {
        auto const shape = mlir::cast<hlfir::ExprType>(rs.getType()).getShape();
        if (rs->getNumOperands() == 2 && !llvm::is_contained(shape, hlfir::ExprType::getUnknownExtent())) {
          ctorSrc = rs.getArray();
          reshape_extents.assign(shape.begin(), shape.end());
        }
      }
      if (auto asExpr = mlir::dyn_cast_or_null<hlfir::AsExprOp>(ctorSrc.getDefiningOp())) {
        hlfir::DeclareOp tmpDecl;
        if (auto* vd = asExpr.getVar().getDefiningOp()) tmpDecl = mlir::dyn_cast<hlfir::DeclareOp>(vd);
        bool is_arrayctor = false;
        if (tmpDecl) {
          auto un = tmpDecl.getUniqName().str();
          is_arrayctor = (un.find(".tmp.arrayctor") != std::string::npos);
        }
        if (is_arrayctor) {
          std::string dst_name = targetName(dst);
          // A section destination (``mill(:, ng) = (/i, j, k/)``) places element ``k`` at its position along the one
          // triplet dim; its scalar dims keep their subscripts. Any other section shape takes the general path.
          std::vector<DesignateDim> dst_dims;
          if (auto* dd = dst.getDefiningOp())
            if (auto dst_dg = mlir::dyn_cast<hlfir::DesignateOp>(dd)) {
              bool const one_triplet =
                  !dst_dg.getComponentAttr() && parseDesignateDims(dst_dg, dst_dims) &&
                  llvm::count_if(dst_dims, [](const DesignateDim& dim) { return dim.isTriplet; }) == 1;
              if (!one_triplet || !reshape_extents.empty()) dst_name.clear();
            }
          auto dst_index = [&](int64_t k) {
            std::vector<std::string> idx;
            for (const auto& dim : dst_dims) {
              if (!dim.isTriplet) {
                idx.push_back(dim.scalarIdx);
                continue;
              }
              std::string const stride =
                  dim.strideExpr.empty() ? std::to_string(dim.strideConst) : "(" + dim.strideExpr + ")";
              idx.push_back(k == 1 ? dim.lo : "(" + dim.lo + " + " + std::to_string(k - 1) + " * " + stride + ")");
            }
            // A whole destination counts its elements from its declared lower bounds.
            auto whole = [&](int64_t position) {
              auto const lower = declaredLowerBound(dst, dst_name, static_cast<unsigned>(idx.size()));
              idx.push_back(positionToIndex(std::to_string(position), lower));
            };
            if (dst_dims.empty() && reshape_extents.empty()) whole(k);
            int64_t flat = k - 1;
            for (int64_t const extent : reshape_extents) {
              whole(flat % extent + 1);
              flat /= extent;
            }
            return idx;
          };
          if (!dst_name.empty()) {
            std::vector<ASTNode> elem_assigns;
            bool every_idx_const = true;
            for (auto& op2 : *assign->getBlock()) {
              auto inner = mlir::dyn_cast<hlfir::AssignOp>(&op2);
              if (!inner) continue;
              if (inner == assign) break;  // stop at the final assign
              auto inner_dst = inner.getOperand(1);
              auto* iddef = inner_dst.getDefiningOp();
              if (!iddef) continue;
              auto inner_dg = mlir::dyn_cast<hlfir::DesignateOp>(iddef);
              if (!inner_dg) continue;
              // Designate's memref must trace back to the temp arrayctor.
              if (traceToDecl(inner_dg.getMemref()) != extractName(tmpDecl.getUniqName().str())) continue;
              auto idxOps = inner_dg.getIndices();
              if (idxOps.size() != 1) {
                every_idx_const = false;
                continue;
              }
              auto cidx = traceConstInt(idxOps[0]);
              if (!cidx) {
                every_idx_const = false;
                continue;
              }
              std::string const val_expr = buildExpr(inner.getOperand(0), 0);
              if (val_expr.empty() || val_expr == "?") {
                every_idx_const = false;
                continue;
              }
              ASTNode a;
              a.kind = "assign";
              a.target = dst_name;
              a.target_is_array = true;
              a.expr = val_expr;
              collectReadAccesses(inner.getOperand(0), a.accesses, 0);
              AccessInfo wa;
              wa.array_name = dst_name;
              wa.is_write = true;
              for (auto& idx : dst_index(*cidx)) {
                wa.index_exprs.push_back(std::move(idx));
                wa.index_vars.emplace_back("?");
              }
              a.accesses.push_back(std::move(wa));
              elem_assigns.push_back(std::move(a));
            }
            if (every_idx_const && !elem_assigns.empty()) {
              for (auto& n : elem_assigns) nodes.push_back(std::move(n));
              continue;
            }
          }
        }
      }

      if (auto* sd = srcPeeled.getDefiningOp()) {
        // RESHAPE is a flat copy (equal element counts).
        if (auto reshape = mlir::dyn_cast<hlfir::ReshapeOp>(sd)) {
          if (sd->getNumOperands() > 2) {
            throw std::runtime_error("hlfir.reshape: pad= / order= variants are not yet supported");
          }
          ASTNode n;
          n.kind = "copy";
          n.target = targetName(dst);
          n.target_is_array = true;
          n.reduce_src = traceToDecl(reshape.getOperand(0));
          if (n.reduce_src.empty()) throw std::runtime_error("hlfir.reshape: cannot resolve source array name");
          nodes.push_back(std::move(n));
          continue;
        }
        if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(sd)) {
          auto merge_built = buildMergeLibcall(assign, elem);
          if (!merge_built.empty()) {
            for (auto& n : merge_built) nodes.push_back(std::move(n));
            continue;
          }
          for (auto& n : buildElementalAssign(assign, elem)) nodes.push_back(std::move(n));
          continue;
        }
        // Ops with a dedicated DaCe library node.
        if (const char* const callee = libcallNameForExprOp(sd)) {
          std::string_view const libName = callee;
          // COUNT of an elemental mask: materialise the mask, then count it.
          if (libName == "count" && sd->getNumOperands() > 0) {
            if (auto* ms = sd->getOperand(0).getDefiningOp()) {
              if (auto elem_src = mlir::dyn_cast<hlfir::ElementalOp>(ms)) {
                auto built = buildElementalCountLibcall(assign, elem_src,
                                                        sd->getNumOperands() > 1 ? sd->getOperand(1) : mlir::Value());
                if (!built.empty()) {
                  for (auto& n : built) nodes.push_back(std::move(n));
                  continue;
                }
              }
            }
          }
          // An inline elemental or transpose operand has no array name: materialise it into a transient first.
          std::vector<std::string> elemSubst(sd->getNumOperands());
          bool needSubst = false;
          for (unsigned i = 0; i < sd->getNumOperands(); ++i) {
            auto opnd = sd->getOperand(i);
            auto* od = opnd.getDefiningOp();
            if (!od) continue;
            if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(od)) {
              auto [trName, prelude] = materialiseElementalForLibcall(elem);
              if (trName.empty()) continue;
              for (auto& n : prelude) nodes.push_back(std::move(n));
              elemSubst[i] = std::move(trName);
              needSubst = true;
              continue;
            }
            auto tp = mlir::dyn_cast<hlfir::TransposeOp>(od);
            if (!tp) continue;
            // matmul folds these into BLAS transA / transB (see buildLibCallNode).
            if ((libName == "matmul" && i < 2) || (libName == "matmul_transpose" && i == 1)) continue;
            auto [srcName, srcSub] = resolveDesignateSliceSubset(tp.getOperand(), "transpose", 0);
            if (srcName.empty()) continue;
            std::string trName = "_libsrc_t_" + std::to_string(kSynthTransientCounter++);
            // Dims reversed, from the source's own extents (flang's type says "?" for assumed shape). A section has
            // its own extents, which only the result type knows.
            std::vector<std::string> trShape = {srcName + "_d1", srcName + "_d0"};
            if (!srcSub.empty()) {
              trShape = exprResultShape(tp.getType(), tp.getOperation());
              if (llvm::is_contained(trShape, "?"))
                throw std::runtime_error("TRANSPOSE of a section of " + srcName + " with unknown extents");
            }
            nodes.push_back(declareTransient(trName, exprDtypeString(tp.getType()), trShape));
            ASTNode tcall;
            tcall.kind = "libcall";
            tcall.callee = "transpose";
            tcall.target = trName;
            tcall.target_is_array = true;
            tcall.call_args.push_back(srcName);
            tcall.call_arg_subsets.push_back(srcSub);
            nodes.push_back(std::move(tcall));
            elemSubst[i] = std::move(trName);
            needSubst = true;
          }
          auto lib = buildLibCallNode(assign, sd, libName);
          if (needSubst) {
            // call_args carries the array operands only: DIM and BACK take no slot.
            unsigned slot = 0;
            for (unsigned i = 0; i < elemSubst.size() && slot < lib.call_args.size(); ++i) {
              if (!isArrayRef(sd->getOperand(i).getType())) continue;
              if (!elemSubst[i].empty()) lib.call_args[slot] = elemSubst[i];
              ++slot;
            }
          }
          nodes.push_back(std::move(lib));
          continue;
        }

        {
          bool redMatched = false;
          auto redNodes = buildReductionAssignNodes(assign, sd, redMatched);
          for (auto& n : redNodes) nodes.push_back(std::move(n));
          if (redMatched) continue;
        }
      }
      nodes.push_back(buildAssignNode(assign));
      continue;
    }
    if (auto ifOp = mlir::dyn_cast<fir::IfOp>(op)) {
      if (isOptionalPresentSelect(ifOp)) continue;  // dead optional-present marshalling select
      if (spliceConstantBranch(ifOp, nodes)) continue;
      // Allocatable deallocate-guard (``if (allocated) {freemem; reset box}``): no effect in the SDFG.
      auto isAllocCleanup = [](mlir::Region& region) {
        if (region.empty()) return false;
        bool hasFreemem = false;
        for (auto& op : region.front()) {
          auto nm = op.getName().getStringRef();
          if (nm == "fir.freemem") {
            hasFreemem = true;
            continue;
          }
          if (nm == "fir.box_addr" || nm == "fir.zero_bits" || nm == "fir.embox" || nm == "fir.shape" ||
              nm == "fir.store" || nm == "fir.load" || nm == "fir.if" || nm == "fir.result" || nm == "arith.constant")
            continue;
          return false;
        }
        return hasFreemem;
      };
      if (isAllocCleanup(ifOp.getThenRegion()) &&
          (ifOp.getElseRegion().empty() || isAllocCleanup(ifOp.getElseRegion()))) {
        ifOp.walk([](fir::FreeMemOp fm) {
          if (std::string const name = traceFreememRawName(fm); !name.empty()) clearAllocAlias(name);
        });
        continue;
      }
      appendConditional(ifOp, nodes);
      continue;
    }
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      if (isOptionalPresentSelect(ifOp)) continue;  // dead optional-present marshalling select
      if (spliceConstantBranch(ifOp, nodes)) continue;
      appendConditional(ifOp, nodes);
      continue;
    }
    if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
      dispatchCallOp(call, nodes, io_state, fft_plans);
      continue;
    }
    if (auto whileOp = mlir::dyn_cast<mlir::scf::WhileOp>(op)) {
      nodes.push_back(buildWhileNode(whileOp));
      continue;
    }
    if (auto sw = mlir::dyn_cast<mlir::scf::IndexSwitchOp>(op)) {
      auto chain = buildIndexSwitchNodes(sw);
      for (auto& c : chain) nodes.push_back(std::move(c));
      continue;
    }
    if (auto sel = mlir::dyn_cast<fir::SelectCaseOp>(op)) {
      nodes.push_back(buildSelectCaseChain(sel));
      continue;
    }
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      // Lifted loop init and scratch counters.
      rejectElementPointerComponentRebind(st);
      auto memref = st.getMemref();
      auto target = traceToDecl(memref);
      if (target.empty())
        if (auto* md = memref.getDefiningOp())
          if (mlir::isa<fir::AllocaOp>(md)) target = allocaSynthName(memref);
      if (target.empty()) continue;
      // A stored FFTW3 plan is consumed by the execute_dft recognition.
      if (auto* def = st.getValue().getDefiningOp())
        if (auto src_call = mlir::dyn_cast<fir::CallOp>(def))
          if (src_call.getCallee() && !fftw3CalleeTag(printedCallee(src_call)).empty()) continue;
      auto expr = buildExpr(st.getValue(), 0);
      if (expr == "?") continue;  // as in walkSCFBeforeRegion
      ASTNode a;
      a.kind = "assign";
      a.target = target;
      a.expr = expr;
      a.target_is_array = false;
      // buildExpr renders an element read as the bare array name: the pass-made ``__assoc_scalar`` stores need the
      // reads (others, e.g. pointer rebinds, must not get them).
      if (target.find("assoc_scalar") != std::string::npos) collectReadAccesses(st.getValue(), a.accesses, 0);
      nodes.push_back(std::move(a));
      continue;
    }
    // hlfir.where / forall / region_assign hold assignments this walker never visits: throw instead of dropping them.
    auto reductionMask = [](mlir::Operation* red) -> mlir::Value {
      if (auto r = mlir::dyn_cast<hlfir::SumOp>(red)) return r.getMask();
      if (auto r = mlir::dyn_cast<hlfir::ProductOp>(red)) return r.getMask();
      if (auto r = mlir::dyn_cast<hlfir::MinvalOp>(red)) return r.getMask();
      if (auto r = mlir::dyn_cast<hlfir::MaxvalOp>(red)) return r.getMask();
      return {};
    };
    // hlfir-lift-reduction-operands folds MASK= away; a pipeline without it reaches here.
    if (reductionMask(&op)) throw std::runtime_error("MASK= needs hlfir-lift-reduction-operands in the pipeline");
    if (mlir::isa<hlfir::WhereOp, hlfir::ForallOp, hlfir::RegionAssignOp>(&op)) {
      std::string const locStr = locationText(op.getLoc());
      throw std::runtime_error("buildAST: unhandled compute statement '" + op.getName().getStringRef().str() +
                               "' (hlfir.where / hlfir.forall / masked region_assign not lowered) at " +
                               (locStr.empty() ? "<unknown loc>" : locStr) +
                               "  --  this would silently drop the assignment and miscompile the kernel.");
    }
  }
  return nodes;
}

// Entry point.

std::vector<ASTNode> extractAST(mlir::ModuleOp module, const std::string& entry_symbol) {
  // Per-module state; a previous extraction that threw mid-walk may have left any of it behind.
  kScfValueCounter = 0;
  kScfValueMap.clear();
  kUnrenderableOps.clear();
  kPendingSwitchResults.clear();
  kAllocaCounter = 0;
  kBrkCounter = 0;
  kAllocaMap.clear();
  kHlfirExprToTransient.clear();
  kCondReductionScalars.clear();
  kLibTmpCounter = 0;
  kPosSymbolRegistry.clear();
  kSynthTransientCounter = 0;
  kFreedCallerAllocatables.clear();
  kBoolExprNoSubscripts = false;
  kForceSubscripts = false;
  indexStack().clear();

  // Without this a standalone call sees the entry scope of the last extractVariables.
  prepareExtractionState(module, entry_symbol);
  kAllocSitesIndex = buildAllocSitesIndex(module);

  std::vector<ASTNode> result;
  module.walk([&](mlir::func::FuncOp func) {
    if (!result.empty()) return;  // first PUBLIC func only
    // set-entry makes every other function private.
    if (func.isPrivate()) return;
    if (!func.getBody().empty()) result = buildAST(func.getBody().front());
  });

  // Prepended below: <arr>_allocated = 0 per allocatable, then one symbol_init per position symbol.
  {
    std::vector<std::string> allocNames;
    // Per-declare lookups below go through these, not a module walk each (quadratic in a fully inlined entry).
    const AllocSitesIndex& allocIdx = kAllocSitesIndex;
    const std::set<std::string> readerNames = buildAllocatedReaderNames(module);
    module.walk([&](hlfir::DeclareOp op) {
      auto attrs = op.getFortranAttrs();
      if (!attrs) return;
      if (!bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::allocatable)) return;
      std::string raw = extractName(op.getUniqName().str());
      if (raw.empty()) return;
      if (!needsAllocatedTracker(op.getUniqName().str(), module, &allocIdx, &readerNames)) return;
      // A module global never allocated in-kernel takes its state from the caller: leave it a free symbol.
      {
        llvm::StringRef u = op.getUniqName();
        bool moduleScope = u.consume_front("_QM");
        if (moduleScope) {
          moduleScope = false;
          for (char const ch : u)
            if (std::isupper(static_cast<unsigned char>(ch))) {
              moduleScope = (ch == 'E');
              break;
            }
        }
        if (moduleScope && collectAllocSites(op.getUniqName().str(), module, &allocIdx).empty()) return;
      }
      allocNames.push_back(std::move(raw));
    });
    std::sort(allocNames.begin(), allocNames.end());
    allocNames.erase(std::unique(allocNames.begin(), allocNames.end()), allocNames.end());
    if (!allocNames.empty()) {
      std::vector<ASTNode> initNodes;
      initNodes.reserve(allocNames.size());
      for (const auto& n : allocNames) {
        ASTNode init;
        init.kind = "assign";
        init.target = n + "_allocated";
        init.target_is_array = false;
        init.expr = "0";
        initNodes.push_back(std::move(init));
      }
      initNodes.insert(initNodes.end(), result.begin(), result.end());
      result = std::move(initNodes);
    }
  }

  if (!kPosSymbolRegistry.empty()) {
    // (symbol name, source array, per-dim 1-based indices).
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>>> entries;
    entries.reserve(kPosSymbolRegistry.size());
    for (auto& kv : kPosSymbolRegistry) entries.emplace_back(kv.second, kv.first.first, kv.first.second);
    std::sort(entries.begin(), entries.end());
    std::vector<ASTNode> initNodes;
    initNodes.reserve(entries.size());
    for (auto& e : entries) {
      ASTNode init;
      init.kind = "symbol_init";
      init.target = std::get<0>(e);       // symbol name
      init.expr = std::get<1>(e);         // source array name
      init.pos_indices = std::get<2>(e);  // per-dim 1-based indices
      initNodes.push_back(std::move(init));
    }
    initNodes.insert(initNodes.end(), result.begin(), result.end());
    result = std::move(initNodes);
  }
  // A pending entry is a synth that is read but never assigned.
  if (!kPendingSwitchResults.empty()) {
    std::string msg = "extractAST: " + std::to_string(kPendingSwitchResults.size()) +
                      " side-effecting scf.index_switch op(s) had results read in expressions but were never "
                      "statement-walked -- the __sc_<id> synth they read would be unassigned:";
    for (auto* op : kPendingSwitchResults) {
      msg += "\n  " + locationText(op->getLoc());
    }
    throw std::runtime_error(msg);
  }
  return result;
}

// The expression for an scf.index_switch selector, traced through casts.
std::string scfSwitchValueName(mlir::Value v) {
  for (int i = 0; i < limits::kTraceToDeclMax && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cc = mlir::dyn_cast<mlir::arith::IndexCastUIOp>(d)) {
      v = cc.getIn();
      continue;
    }
    if (auto cc = mlir::dyn_cast<mlir::arith::IndexCastOp>(d)) {
      v = cc.getIn();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    break;
  }
  // A while-carried exit reason lives in its synth; a SELECT CASE selector renders its host expression, since nothing
  // would assign a __sc_N for it.
  if (kScfValueMap.contains(v)) return scfSynthName(v);
  std::string e = buildExpr(v, 0);
  if (!e.empty() && e != "?") return e;
  return scfSynthName(v);  // last-resort: preserves the prior unbacked-synth behaviour
}

static std::vector<ASTNode> buildIndexSwitchNodes(mlir::scf::IndexSwitchOp sw) {
  kPendingSwitchResults.erase(sw.getOperation());  // materialised: any lazily-registered result reads now have defs
  std::string const val = scfSwitchValueName(sw.getArg());
  auto cases = sw.getCases();  // ArrayRef<int64_t>: one selector value per case

  // A value-producing switch also assigns its results' synths, like buildScfIfAsConditional.
  auto appendResultAssigns = [&](mlir::Region& region, std::vector<ASTNode>& body) {
    if (region.empty() || sw.getNumResults() == 0) return;
    mlir::scf::YieldOp yieldOp;
    for (auto& op : region.front())
      if (auto y = mlir::dyn_cast<mlir::scf::YieldOp>(op)) {
        yieldOp = y;
        break;
      }
    if (!yieldOp) return;
    for (unsigned i = 0; i < sw.getNumResults(); ++i) appendSynthAssign(body, sw.getResult(i), yieldOp.getOperand(i));
  };

  std::vector<ASTNode> chain;
  if (!sw.getDefaultRegion().empty()) {
    chain = buildAST(sw.getDefaultRegion().front());
    appendResultAssigns(sw.getDefaultRegion(), chain);
  }
  // Last case first, each wrapping the chain so far as its else.
  auto caseRegions = sw.getCaseRegions();
  for (int i = static_cast<int>(cases.size()) - 1; i >= 0; --i) {
    ASTNode c;
    c.kind = "conditional";
    c.condition = val + " == " + std::to_string(cases[i]);
    if (!caseRegions[i].empty()) {
      c.children = buildAST(caseRegions[i].front());
      appendResultAssigns(caseRegions[i], c.children);
    }
    c.else_children = std::move(chain);
    chain.clear();
    chain.push_back(std::move(c));
  }
  return chain;
}

}  // namespace hlfir_bridge
