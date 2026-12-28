// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ast_helpers.h carries cross-TU API + thread-local state shared by ast/*.cpp.
#include <cctype>
#include <functional>
#include <iomanip>
#include <map>
#include <optional>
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

// Per-op dispatcher: buildScfIfAsConditional / walkSCFBeforeRegion / buildWhileNode / traceLoopIter / buildAST(Block&)
// / extractAST(ModuleOp). Included verbatim from extract_ast.cpp via #include; NOT in the build's compile list
// (CMakeLists.txt omits it).

// Lowers an scf.index_switch (per-exit side-effect dispatch from a loop EXIT/RETURN/GOTO) into chained conditional
// ASTNodes; forward-declared here, defined after buildAST.
static std::vector<ASTNode> buildIndexSwitchNodes(mlir::scf::IndexSwitchOp sw);

// True for flang's OPTIONAL-arg present-select (``if %assoc -> T {present} else {fir.absent}``) -- pure address
// marshalling, no side effect, safe to skip; keyed on IR shape only. Templated for fir::IfOp and scf::IfOp.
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

// Forward decl for walkSCFBeforeRegion's fir.do_loop dispatch (defined further down).
// traceLB/traceConstInt/buildIndexExpr come from ast_helpers.h.
static std::string traceLoopIter(fir::DoLoopOp loop);

/// Rejects ``a(i) % p => target``: a POINTER component of an array ELEMENT rebound to new storage (e.g. QE buiol's
/// ``new(i) % data => old(i) % data``, a linked list of regrowable pointer records).  The flattened companion array has
/// no per-element descriptor to retarget, so lowering the store as a value assign would silently miscompile.
static void rejectElementPointerComponentRebind(fir::StoreOp st) {
  if (!mlir::isa<fir::BaseBoxType>(st.getValue().getType())) return;
  auto comp = mlir::dyn_cast_or_null<hlfir::DesignateOp>(st.getMemref().getDefiningOp());
  if (!comp || !comp.getComponentAttr()) return;
  auto elem = mlir::dyn_cast_or_null<hlfir::DesignateOp>(comp.getMemref().getDefiningOp());
  if (!elem || elem.getComponentAttr() || elem.getIndices().empty()) return;
  std::string loc;
  llvm::raw_string_ostream os(loc);
  st.getLoc().print(os);
  throw UnsupportedConstruct("pointer assignment to the component '" + comp.getComponentAttr().getValue().str() +
                             "' of an array element (``" + traceToDecl(elem.getMemref()) + "(i) % " +
                             comp.getComponentAttr().getValue().str() + " => ...``) at " + loc +
                             " is not supported: keep the enclosing procedure external with "
                             "dace_fortran.external.keep_external(<name>, c_name=<bind(c) shim>, libraries=(...,))");
}

// Materialises SUM/MINVAL/MAXVAL/PRODUCT reduction sub-terms of a condition into Reduce lib-nodes before the branch;
// forward-declared for use above its definition.
static void materialiseCondReductions(mlir::Value condVal, std::vector<ASTNode>& nodes);

/// Appends the assign storing ``yielded`` into the synthetic scalar of ``result``, after the Reduce nodes for any
/// reduction it reads. Renders through buildBoolExpr first: a multi-element AND convergence check must keep its
/// subscripts, else `rsdnm < tolrsd` compares two double* POINTERS (see tests/lu_two_call_convergence_repro_test.py).
/// The read accesses route an array element (h_psi's ``SUM(g(:, ng) ** 2) > q2x``) through tasklet connectors.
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
// 0-based per-dim DaCe subset strings for a section designate (defined in extract_vars.cpp); feeds a
// section-reduction's VIEW source.  ``sourceOffsets`` (optional) is one offset term per source dim: when
// given, the subset is rendered relative to the source's 0-based buffer (``(lo)-off:(hi)-off+1``).
std::vector<std::string> renderDesignateSubsetStrings(hlfir::DesignateOp sec,
                                                      llvm::ArrayRef<std::string> sourceOffsets = {},
                                                      bool signedEnds = false);
// Lowers a fir.call parked in an scf.while BEFORE region; without this the pure-value guard would silently drop it
// (fir.call carries no MemoryEffectOpInterface). Defined after the call builders + IoState/FftPlanInfo.
static void dispatchScfWhileCall(fir::CallOp call, std::vector<ASTNode>& out);
// Forward decl: walkSCFBeforeRegion dispatches a NESTED scf.while through the same builder as a top-level one.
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

// Upper and lower bound of ``doLoop`` on ``n``: traceToDecl is a shortcut for the scalar case (DO i = 1, n), an
// array-element bound (DO j = row_ptr(i), ...) goes through buildIndexExpr for its subscripted form.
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
  // buildIndexExpr suppresses fir.box_dims on a local allocatable (keeps the whole-array-section copy fallback for
  // arr(:) reads); a loop bound is a scalar, not a subset, so fall back to buildExpr like a scalar sz = size(a)
  // assignment would.
  if (n.loop_bound == "?") n.loop_bound = buildExpr(doLoop.getUpperBound(), 0);
  n.loop_lower = traceLB(doLoop.getLowerBound());
  if (n.loop_lower < 0) {
    // Non-constant lower bound: capture the symbolic form so emit_loop can thread it through instead of silently
    // defaulting to 1.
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
  // Snapshot scf.condition's break value at body START, before an in-body scf.if mutates it, into __brk_<N>; without it
  // the break re-evaluates post-mutation values and fires one iteration early (NPB LU ssor convergence check).
  std::string brkSynthName;
  ASTNode deferredSnap;  // break-condition snapshot deferred past the block's switch chain (see below)
  bool haveDeferredSnap = false;
  mlir::scf::ConditionOp pendingCondOp;
  for (auto& op : block) {
    if (auto condOp = mlir::dyn_cast<mlir::scf::ConditionOp>(op)) {
      pendingCondOp = condOp;
      break;
    }
  }
  if (pendingCondOp) {
    auto condVal = pendingCondOp.getCondition();
    // Materialises SUM/MINVAL/MAXVAL/PRODUCT in the loop condition into a Reduce lib-node scalar before the
    // break-check; without it a runtime-extent DO WHILE (MAXVAL(a) > 0) falls to inline-unroll which bails to "?".
    materialiseCondReductions(condVal, out);
    size_t const scMapBefore = kScfValueMap.size();
    // A condition an scf.if in this block yields is snapshotted inside that arm: the guard reads its synth scalar.
    bool const armSnapshots = isScfIfResultIn(condVal, block);
    auto b = armSnapshots ? std::string{} : buildBoolExpr(condVal, 0);
    if (!b.empty() && b != "?") {
      // An array-element break condition (e.g. rsdnm(i) < tolrsd(i)) can't ride an interstate-edge assignment -- DaCe
      // strips the subscript to a bare pointer compare (see tests/lu_two_call_convergence_repro_test.py).
      std::vector<AccessInfo> condAccesses;
      collectReadAccesses(condVal, condAccesses, 0);
      int const brkId = kBrkCounter++;
      // Rendering the condition LAZILY registered a side-effecting index_switch result (kScfValueMap grew): the
      // switch's materialising chain is emitted by the block walk BELOW, so the snapshot must be deferred to just
      // before the guard -- pushed here it would read the synth BEFORE the switch assigned it (hpsort GOTO loops).
      bool const deferSnap = kScfValueMap.size() != scMapBefore;
      if (condAccesses.empty()) {
        // Pure scalar/counter condition -- symbol snapshot is exact (no array reads to keep off the interstate edge).
        brkSynthName = "__brk_" + std::to_string(brkId);
        ASTNode snap;
        snap.kind = "assign";
        snap.target = brkSynthName;
        snap.expr = b;
        snap.target_is_array = false;
        if (deferSnap) {
          deferredSnap = std::move(snap);
          haveDeferredSnap = true;
        } else {
          out.push_back(std::move(snap));
        }
      } else {
        // Array-dependent break: compute into scalar transient __brkc_<N> via tasklet (array reads keep per-occurrence
        // connectors/memlets); guard reads the bare scalar name. Scalars-over-len1 rule -- no length-1 array promotion.
        brkSynthName = "__brkc_" + std::to_string(brkId);
        ASTNode comp;
        comp.kind = "assign";
        comp.target = brkSynthName;
        comp.expr = b;  // bare names; emit_tasklet wires the subscripts
        comp.accesses = std::move(condAccesses);
        comp.target_is_array = false;
        if (deferSnap) {
          deferredSnap = std::move(comp);
          haveDeferredSnap = true;
        } else {
          out.push_back(std::move(comp));
        }
      }
    }
  }
  for (auto& op : block) {
    if (auto it = snapshots.find(&op); it != snapshots.end())
      for (auto const& [result, yielded] : it->second) {
        appendSynthAssign(out, result, yielded);
      }
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      if (isOptionalPresentSelect(ifOp)) continue;  // dead optional-present marshalling select
      out.push_back(buildScfIfAsConditional(ifOp));
      continue;
    }
    // fir.if parked inside an scf.while BEFORE region (lift-cf-to-scf leaves fir.if as-is). Without this dispatch the
    // op falls through as pure-value and the IF body is silently dropped (see
    // tests/if_then_return_in_loop_elision_test.py). Mirrors the toplevel fir.if handler.
    if (auto firIfOp = mlir::dyn_cast<fir::IfOp>(op)) {
      if (isOptionalPresentSelect(firIfOp)) continue;  // dead optional-present marshalling select
      ASTNode n;
      n.kind = "conditional";
      n.condition = buildBoolExpr(firIfOp.getCondition(), 0);
      // Collects array-element reads in the condition so emit_cond can lift it into a tasklet; otherwise DaCe treats
      // array names as bare interstate symbols and codegen emits a pointer where a scalar is expected.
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
      // A deferred break-condition snapshot lands HERE -- after the block's ops (incl. the materialising switch
      // chain for any lazily-registered index_switch result the snapshot reads), before the guard that reads it.
      if (haveDeferredSnap) {
        out.push_back(std::move(deferredSnap));
        haveDeferredSnap = false;
      }
      // Captures the scf.while's carried results into synth scalars each iteration; a post-loop scf.index_switch reads
      // these to run the fired EXIT's side effect -- without this the exit reason is lost.
      if (auto whileOp = condOp->getParentOfType<mlir::scf::WhileOp>()) {
        auto args = condOp.getArgs();
        for (unsigned i = 0; i < args.size() && i < whileOp.getNumResults(); ++i) {
          appendSynthAssign(out, whileOp.getResult(i), args[i]);
        }
      }
      // scf.condition(%c): break when %c is false. Uses the pre-body snapshot __brk_<N> (if created) so the check sees
      // start-of-iteration values, not post-mutation ones.
      ASTNode guard;
      guard.kind = "conditional";
      if (!brkSynthName.empty()) {
        guard.condition = "not (" + brkSynthName + ")";
      } else {
        auto b = buildBoolExpr(condOp.getCondition(), 0);
        guard.condition = "not (" + b + ")";
      }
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
      // IV/counter bump stores Flang emits inside the lifted scf.while body; handled uniformly for declared vars and
      // bare-alloca scratch counters.
      rejectElementPointerComponentRebind(st);
      auto memref = st.getMemref();
      auto target = traceToDecl(memref);
      if (target.empty())
        if (auto* md = memref.getDefiningOp())
          if (mlir::isa<fir::AllocaOp>(md)) target = allocaSynthName(memref);
      if (target.empty()) continue;
      auto expr = buildExpr(st.getValue(), 0);
      // Drops stores with unresolvable RHS -- almost always Flang's implicit IV writeback at a fir.do_loop end, already
      // handled by the do-loop emitter's initialize_expr/update_expr.
      if (expr == "?") continue;
      ASTNode a;
      a.kind = "assign";
      a.target = target;
      a.expr = expr;
      a.target_is_array = false;
      out.push_back(std::move(a));
      continue;
    }
    // Nested scf.while parked inside this scf.while's BEFORE region (a Fortran DO WHILE / labelled loop nested in
    // another; lift-cf-to-scf leaves the inner while as-is). Without this the inner op carries regions but no
    // MemoryEffectOpInterface, so the guard below would throw. Recurse through the same builder as a top-level while.
    if (auto innerWhile = mlir::dyn_cast<mlir::scf::WhileOp>(op)) {
      out.push_back(buildWhileNode(innerWhile));
      continue;
    }
    // fir.do_loop parked inside an scf.while BEFORE region (lift-cf-to-scf shape from a Fortran do whose containing
    // loop has an early return). Without this every assign in the loop body is silently dropped; emit_loop fallbacks
    // recover bounds/iter from the SSA chain when absent.
    if (auto doLoop = mlir::dyn_cast<fir::DoLoopOp>(op)) {
      ASTNode n;
      n.kind = "loop";
      n.loop_iter = traceLoopIter(doLoop);
      setDoLoopBounds(n, doLoop);
      if (auto stepC = traceConstInt(doLoop.getStep())) n.loop_step = *stepC;
      static thread_local int kSCFDoLoopIterCounter = 0;
      bool pushedBlockArg = false;
      auto& loopBlock = doLoop.getRegion().front();
      if (n.loop_iter.empty() && loopBlock.getNumArguments() > 0) {
        n.loop_iter = "_scfdoit_" + std::to_string(kSCFDoLoopIterCounter++);
        indexStack().emplace_back(loopBlock.getArgument(0), n.loop_iter);
        pushedBlockArg = true;
      }
      n.children = buildAST(loopBlock);
      if (pushedBlockArg) indexStack().pop_back();
      out.push_back(std::move(n));
      continue;
    }
    // fir.call parked in the scf.while BEFORE region; carries no MemoryEffectOpInterface so the pure-value guard below
    // would silently drop it. Routed through the same dispatch structured buildAST uses.
    if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
      dispatchScfWhileCall(call, out);
      continue;
    }
    // Pure-value ops need no AST node (values flow inline via SSA). Guard: any op reaching here with an observable
    // write effect throws immediately (missing dispatch handler) rather than silently dropping the effect; kKnownBenign
    // below allowlists ops with regions but no real effect.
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
      // No MemoryEffectOpInterface but has nested regions -- treat as side-effecting (regions may carry effects);
      // allowlist via kKnownBenign for legitimate markers.
      hasWriteEffect = true;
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
  if (haveDeferredSnap) out.push_back(std::move(deferredSnap));  // safety net; normally pushed at the condition op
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
  // scf.while's AFTER region is the loop body (the BEFORE region is only the
  // condition).  Without walking it, the body statements are silently dropped.
  if (!whileOp.getAfter().empty()) {
    auto after = walkSCFBeforeRegion(whileOp.getAfter().front());
    n.children.insert(n.children.end(), after.begin(), after.end());
  }
  return n;
}

static std::string traceLoopIter(fir::DoLoopOp loop) {
  for (auto& op : loop.getRegion().front())
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      auto n = traceToDecl(st.getMemref());
      if (!n.empty()) return n;
    }
  return "";
}

// MPI point-to-point recognition: flang lowers "call MPI_Send(...)" to fir.call @_QPmpi_send(...) (case-insensitive,
// lowercased); pattern-matched by callee name -> dace.libraries.comm. ABI:
// mpi_send(buf,count,datatype,dest,tag,comm,ierr), mpi_recv(buf,count,datatype,src,tag,comm,status,ierr).

/// Returns the normalised MPI op tag (mpi_send/mpi_recv/mpi_isend/mpi_irecv/mpi_wait) for a recognised callee, else
/// empty.
static std::string mpiCalleeTag(const std::string& callee) {
  std::string s = callee;
  if (!s.empty() && s[0] == '@') s.erase(0, 1);
  if (s.rfind("_QP", 0) == 0) s.erase(0, 3);  // external/global mangling
  std::string low = llvm::StringRef(s).lower();
  if (low == "mpi_send" || low == "mpi_recv" || low == "mpi_isend" || low == "mpi_irecv" || low == "mpi_wait" ||
      low == "mpi_waitall" || low == "mpi_alltoall" || low == "mpi_barrier" || low == "mpi_allreduce" ||
      low == "mpi_bcast" || low == "mpi_comm_rank" || low == "mpi_comm_size" || low == "mpi_comm_split" ||
      low == "mpi_abort" || low == "mpi_gatherv" || low == "mpi_gather" || low == "mpi_reduce")
    return low;
  return std::string{};
}

// BLAS/LAPACK recognition: matches fir.call @dgemm_/@_QPdgemm-style callees by canonical name ->
// dace.libraries.blas/lapack nodes. First wave: BLAS L1 DAXPY/DSCAL/DDOT, L2 DGEMV, L3 DGEMM, LAPACK DGETRF/DPOTRF;
// S-prefix (real32) accepted, complex (C/Z) out of scope.

/// Strip Fortran mangling decorations and lowercase.
static std::string normaliseBlasName(const std::string& callee) {
  std::string s = callee;
  if (!s.empty() && s[0] == '@') s.erase(0, 1);
  if (s.rfind("_QP", 0) == 0) s.erase(0, 3);
  while (!s.empty() && s.back() == '_') s.pop_back();
  return llvm::StringRef(s).lower();
}

/// Returns the canonical BLAS routine name (e.g. "dgemm") for a recognised callee, else empty. The D, S, Z and C
/// prefixes map onto the same dtype-dispatched lib node.
static std::string blasCalleeTag(const std::string& callee) {
  std::string low = normaliseBlasName(callee);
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
  std::string low = normaliseBlasName(callee);
  static const std::set<std::string> recognised = {
      "dgetrf",
      "sgetrf",
      "dpotrf",
      "spotrf",
  };
  if (recognised.count(low)) return low;
  return std::string{};
}

// Library-prefix "near-miss" detection: a call matching a recognised library's prefix (MPI/FFTW3/BLAS/LAPACK) but
// outside the supported subset emits "unsupported_libcall" (-> NotImplementedError) instead of a broken generic call
// ("_out = ?").

static const std::set<std::string>& knownBlasNames() {
  static const std::set<std::string> names = {
      // Real BLAS routines we *would* recognise once their handlers ship.
      "drotg",
      "srotg",
      "drot",
      "srot",
      "drotmg",
      "srotmg",
      "drotm",
      "srotm",
      "dnrm2",
      "snrm2",
      "scnrm2",
      "dznrm2",
      "dasum",
      "sasum",
      "scasum",
      "dzasum",
      "idamax",
      "isamax",
      "icamax",
      "izamax",
      "dswap",
      "sswap",
      "dcopy",
      "scopy",
      "dsdot",
      // Already recognised in blasCalleeTag -- listed so the detector routes them as BLAS too.
      "daxpy",
      "saxpy",
      "dscal",
      "sscal",
      "ddot",
      "sdot",
      "dgemv",
      "sgemv",
      "dgemm",
      "sgemm",
      // BLAS L2 / L3 routines whose handlers are pending:
      "dger",
      "sger",
      "dsymv",
      "ssymv",
      "dsbmv",
      "ssbmv",
      "dtrmv",
      "strmv",
      "dtrsv",
      "strsv",
      "dgbmv",
      "sgbmv",
      "dsymm",
      "ssymm",
      "dsyrk",
      "ssyrk",
      "dsyr2k",
      "ssyr2k",
      "dtrmm",
      "strmm",
      "dtrsm",
      "strsm",
  };
  return names;
}

static const std::set<std::string>& knownLapackNames() {
  static const std::set<std::string> names = {
      "dgetrf", "sgetrf", "dgetri", "sgetri", "dgetrs", "sgetrs", "dgesv",  "sgesv",  "dpotrf", "spotrf",
      "dpotrs", "spotrs", "dpotri", "spotri", "dposv",  "sposv",  "dsyev",  "ssyev",  "dsyevd", "ssyevd",
      "dgeev",  "sgeev",  "dgesvd", "sgesvd", "dgeqrf", "sgeqrf", "dorgqr", "sorgqr", "dormqr", "sormqr",
  };
  return names;
}

// QE FFT-interfaces recognition: QE's generic ``CALL fwfft(fft_kind, f, dfft [, howmany])`` / ``invfft``
// (FFTXlib/src/fft_interfaces.f90) resolves to fwfft_y/invfft_y (standard grid) or invfft_b (box grid). First cut
// ignores dfft (3-D dims) and howmany; emits a single fftcall ASTNode on the buffer with direction from the routine
// name -- multi-D FFT semantics is a follow-up gap.

/// Lower-cased procedure name of a QE callee, without the ``_QM<mod>P`` / ``_QP`` mangling.
static std::string qeProcName(const std::string& callee) {
  llvm::StringRef name = callee;
  name.consume_front("@");
  // Flang lowercases Fortran names, so only the mangling's own scope letters are uppercase.
  if (name.starts_with("_QM")) name = name.substr(name.rfind('P') + 1);
  return normaliseBlasName(name.str());
}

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

// QE parallel pencil-pipeline recognition: QE's 3-D FFT (FFTXlib/src/fft_parallel.f90) pipelines cft_1z ->
// fft_scatter_yz -> cft_1y -> fft_scatter_xy -> cft_1x. Bridge recognises the per-axis FFTs (-> tagged FFT lib node)
// and scatter routines (-> Alltoall lib node); buffer-to-3-D-grid reinterpretation is a follow-up gap.

/// Returns "axis=X,dir=Y" (X=0/1/2, Y=forward/backward) for a recognised cft_1z/cft_1y/cft_1x callee, else empty.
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
  std::string const low = normaliseBlasName(callee);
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
    std::string const lower = sectionLowerBound(dg, name, dim++);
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
    if (args.size() < 6) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasScalarArg(args[1]));            // alpha
    n.call_args.push_back(blasOperandArg(args[2]));           // x
    n.call_args.push_back(blasOperandArg(args[4]));           // y (inout)
    for (unsigned const i : {0U, 3U, 5U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dscal" || routine == "sscal") {
    // scal(n, alpha, x, incx) -- in-place x := alpha*x
    if (args.size() < 4) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasScalarArg(args[1]));        // alpha
    n.call_args.push_back(blasOperandArg(args[2]));       // x
    for (unsigned const i : {0U, 3U}) pushSize(args[i]);  // n, incx
    return n;
  }
  if (routine == "ddot" || routine == "sdot") {
    // ddot(n, x, incx, y, incy) -- returns scalar; assigned by the user as
    // ``r = ddot(...)``.  The dot result is handled at the hlfir.assign
    // for the result variable; here we only emit nothing for the call
    // itself.  The result-name path is handled in the assign recogniser
    // (parallel to the FFTW3 plan-create case).
    n.kind.clear();
    return n;
  }
  if (routine == "dgemv" || routine == "sgemv" || routine == "zgemv" || routine == "cgemv") {
    // gemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy)
    if (args.size() < 11) {
      n.kind.clear();
      return n;
    }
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
    if (args.size() < 13) {
      n.kind.clear();
      return n;
    }
    n.expr = blasFlagArg(args[0]) + "," + blasFlagArg(args[1]);            // transA,transB
    n.call_args.push_back(blasScalarArg(args[5]));                         // alpha
    n.call_args.push_back(blasOperandArg(args[6]));                        // A
    n.call_args.push_back(blasOperandArg(args[8]));                        // B
    n.call_args.push_back(blasScalarArg(args[10]));                        // beta
    n.call_args.push_back(blasOperandArg(args[11]));                       // C (inout)
    for (unsigned const i : {2U, 3U, 4U, 7U, 9U, 12U}) pushSize(args[i]);  // m, n, k, lda, ldb, ldc
    return n;
  }
  if (routine == "dnrm2" || routine == "snrm2" || routine == "dasum" || routine == "sasum" || routine == "idamax" ||
      routine == "isamax") {
    // ?nrm2(n, x, incx) / ?asum(n, x, incx) / i?amax(n, x, incx) -- scalar
    // result; the assign-side handler picks up the result variable.
    n.kind.clear();
    return n;
  }
  if (routine == "dcopy" || routine == "scopy") {
    // copy(n, x, incx, y, incy) -- y := x
    if (args.size() < 5) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasOperandArg(args[1]));           // x
    n.call_args.push_back(blasOperandArg(args[3]));           // y (out)
    for (unsigned const i : {0U, 2U, 4U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dswap" || routine == "sswap") {
    // swap(n, x, incx, y, incy) -- x, y := y, x
    if (args.size() < 5) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasOperandArg(args[1]));           // x (inout)
    n.call_args.push_back(blasOperandArg(args[3]));           // y (inout)
    for (unsigned const i : {0U, 2U, 4U}) pushSize(args[i]);  // n, incx, incy
    return n;
  }
  if (routine == "dger" || routine == "sger") {
    // ger(m, n, alpha, x, incx, y, incy, A, lda) -- A := alpha*x*y' + A
    if (args.size() < 9) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasScalarArg(args[2]));                // alpha
    n.call_args.push_back(blasOperandArg(args[3]));               // x
    n.call_args.push_back(blasOperandArg(args[5]));               // y
    n.call_args.push_back(blasOperandArg(args[7]));               // A (inout)
    for (unsigned const i : {0U, 1U, 4U, 6U, 8U}) push(args[i]);  // m, n, incx, incy, lda
    return n;
  }
  if (routine == "dsymv" || routine == "ssymv") {
    // symv(uplo, n, alpha, A, lda, x, incx, beta, y, incy)
    if (args.size() < 10) {
      n.kind.clear();
      return n;
    }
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
    if (args.size() < 12) {
      n.kind.clear();
      return n;
    }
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
    if (args.size() < 10) {
      n.kind.clear();
      return n;
    }
    n.expr = blasFlagArg(args[0]) + "," + blasFlagArg(args[1]);
    n.call_args.push_back(blasScalarArg(args[4]));                // alpha
    n.call_args.push_back(blasOperandArg(args[5]));               // A
    n.call_args.push_back(blasScalarArg(args[7]));                // beta
    n.call_args.push_back(blasOperandArg(args[8]));               // C (inout)
    for (unsigned const i : {2U, 3U, 6U, 9U}) pushSize(args[i]);  // n, k, lda, ldc
    return n;
  }
  n.kind.clear();
  return n;
}

/// Build the ``ASTNode`` for a recognised LAPACK call.
static ASTNode buildLapackCallNode(fir::CallOp call, const std::string& routine) {
  ASTNode n;
  n.kind = "lapackcall";
  n.callee = routine;
  auto args = call.getArgOperands();

  if (routine == "dgetrf" || routine == "sgetrf") {
    // getrf(m, n, A, lda, ipiv, info) -- LU factorisation
    if (args.size() < 6) {
      n.kind.clear();
      return n;
    }
    n.call_args.push_back(blasOperandArg(args[2]));                                       // A (inout: factor in place)
    n.call_args.push_back(blasOperandArg(args[4]));                                       // ipiv (out)
    n.call_args.push_back(blasOperandArg(args[5]));                                       // info (out)
    for (unsigned const i : {0U, 1U, 3U}) n.call_args.push_back(blasScalarArg(args[i]));  // m, n, lda
    return n;
  }
  if (routine == "dpotrf" || routine == "spotrf") {
    // potrf(uplo, n, A, lda, info) -- Cholesky factorisation
    if (args.size() < 5) {
      n.kind.clear();
      return n;
    }
    n.expr = blasFlagArg(args[0]);                                                    // 'U' or 'L'
    n.call_args.push_back(blasOperandArg(args[2]));                                   // A (inout)
    n.call_args.push_back(blasOperandArg(args[4]));                                   // info (out)
    for (unsigned const i : {1U, 3U}) n.call_args.push_back(blasScalarArg(args[i]));  // n, lda
    return n;
  }
  n.kind.clear();
  return n;
}

static std::string mpiScalarElementSubset(mlir::Value v);

/// Slot index (1-based) of an MPI request argument ``reqs(k)`` so the emitter writes the request handle into
/// ``reqs[k-1]``; "1" for a scalar request.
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
/// MPI_STATUS_IGNORE). The builder cuts each buffer to options mpi_count / mpi_count1, starting at mpi_buf_start /
/// mpi_buf_start1 for an element actual.

// The value stored into alloca ``ref`` (definition further down); recovers the value written into a materialised
// by-value scalar.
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
/// unrecoverable -> emitter falls back to the whole array.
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

/// DaCe-0-based subset string for a buffer operand that is a Fortran array SECTION, counted from the source's lower
/// bounds; empty => whole array.
static std::string collectiveBufferSubset(mlir::Value bufOp) {
  hlfir::DesignateOp sec = traceSectionDesignate(bufOp);
  if (!sec) return std::string{};
  std::string const name = traceToDecl(bufOp);
  if (name.empty()) throw std::runtime_error("MPI: cannot resolve the source array of a buffer section");
  std::vector<std::string> offsets;
  for (unsigned dim = 0; dim < sec.getIsTriplet().size(); ++dim) {
    std::string const offset = rootLowerBound(sec.getMemref(), name, dim);
    offsets.push_back(offset == "1" ? std::string{} : offset);
  }
  std::string subset = llvm::join(renderDesignateSubsetStrings(sec, offsets, /*signedEnds=*/true), ", ");
  if (subset.empty()) throw std::runtime_error("MPI: cannot render the bounds of a section of '" + name + "'");
  return subset;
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

static ASTNode decodeMpiOperands(fir::CallOp call, const std::string& mpiOp) {
  ASTNode n;
  n.kind = "mpicall";
  n.callee = mpiOp;
  auto args = call.getArgOperands();
  auto resolve = [&](mlir::Value v, const char* what) -> std::string {
    auto nm = traceToDecl(v);
    if (nm.empty())
      throw std::runtime_error("MPI " + mpiOp + ": cannot resolve the " + std::string(what) + " argument to a name");
    return nm;
  };

  if (mpiOp == "mpi_wait") {
    if (args.empty()) throw std::runtime_error("MPI mpi_wait: no request argument");
    n.call_args = {resolve(args[0], "request")};
    n.options["mpi_req_slot"] = mpiRequestSlot(args[0]);
    return n;
  }

  if (mpiOp == "mpi_waitall") {
    // MPI_Waitall(count, array_of_requests, array_of_statuses, ierr): the requests are the Fortran INTEGER handles the
    // isend/irecv producers wrote; statuses are ignored.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_waitall: expected (count, requests, ...)");
    n.call_args = {resolve(args[1], "requests")};
    // Waits on ``count`` (args[0]) requests: a named count (ICON's p_irequest) or a folded literal.
    std::string reqCount = mpiCountName(args[0]);
    if (reqCount.empty()) throw std::runtime_error("MPI mpi_waitall: cannot resolve the request count");
    if (std::string const element = mpiScalarElementSubset(args[0]); !element.empty()) reqCount += "[" + element + "]";
    n.options["mpi_req_count"] = reqCount;
    n.options["mpi_req_first"] = "(" + mpiRequestSlot(args[1]) + ") - 1";
    return n;
  }

  // Subset of buffer operand ``k`` (0 or 1) and, in options, the count that limits it. An element actual
  // (``recv_buf(1, irs)``) has no subset: it passes ``count`` elements from that element on by sequence association.
  auto bufferArg = [&](unsigned k, mlir::Value buf, mlir::Value countRef) -> std::string {
    std::string const suffix = k == 0 ? "" : std::to_string(k);
    std::string count = mpiCountName(countRef);
    if (count.empty())
      throw std::runtime_error("MPI " + mpiOp + ": cannot resolve the count of buffer " + resolve(buf, "buffer"));
    n.options["mpi_count" + suffix] = count;
    if (std::string const element = mpiScalarElementSubset(countRef); !element.empty())
      n.options["mpi_count_subset" + suffix] = element;
    std::string const element = mpiScalarElementSubset(buf);
    if (element.empty()) return collectiveBufferSubset(buf);
    n.options["mpi_buf_start" + suffix] = element;
    return std::string{};
  };

  if (mpiOp == "mpi_alltoall") {
    // MPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm, ierr)
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_alltoall: unexpected argument count " + std::to_string(args.size()));
    std::string const sendbuf = resolve(args[0], "sendbuf");
    std::string const recvbuf = resolve(args[3], "recvbuf");
    n.call_args = {sendbuf, recvbuf};
    // Both counts are per rank: the builder multiplies them by the communicator size.
    n.call_arg_subsets = {bufferArg(0, args[0], args[1]), bufferArg(1, args[3], args[4])};
    // comm decoding -- same rule as send/recv.  Append on a runtime/user comm.
    std::string const commName = traceToDecl(args[6]);
    std::string const low = llvm::StringRef(commName).lower();
    bool const isDefault =
        commName.empty() || low.rfind("__", 0) == 0 || low.find("mpi_comm_world") != std::string::npos;
    if (!isDefault) {
      n.call_args.push_back(commName);
      if (std::string const subset = mpiScalarElementSubset(args[6]); !subset.empty())
        n.options["mpi_comm_subset"] = subset;
    }
    return n;
  }

  // Decodes a (possibly default-WORLD) communicator operand: returns the name to append to call_args (empty -> default
  // MPI_COMM_WORLD, append nothing).
  auto commArg = [&](mlir::Value v) -> std::string {
    std::string const name = traceToDecl(v);
    std::string const low = llvm::StringRef(name).lower();
    bool const isDefault = name.empty() || low.rfind("__", 0) == 0 || low.find("mpi_comm_world") != std::string::npos;
    if (isDefault) return std::string{};
    // ``comms(k)``: the handle is that element.
    if (std::string const subset = mpiScalarElementSubset(v); !subset.empty()) n.options["mpi_comm_subset"] = subset;
    return name;
  };

  if (mpiOp == "mpi_barrier") {
    // MPI_Barrier(comm, ierr) -- pure synchronisation, no data.
    if (args.empty()) throw std::runtime_error("MPI mpi_barrier: no communicator argument");
    n.call_args = {};
    std::string const c = commArg(args[0]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_allreduce") {
    // MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm, ierr)
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_allreduce: unexpected argument count " + std::to_string(args.size()));
    std::string const sendbuf = resolve(args[0], "sendbuf");
    std::string const recvbuf = resolve(args[1], "recvbuf");
    std::string const op = traceToDecl(args[4]);  // MPI_MAX / MPI_MIN / MPI_SUM / ...
    n.call_args = {sendbuf, recvbuf, op};
    n.call_arg_subsets = {bufferArg(0, args[0], args[2]), bufferArg(1, args[1], args[2]), ""};
    std::string const c = commArg(args[5]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_bcast") {
    // MPI_Bcast(buffer, count, datatype, root, comm, ierr)
    if (args.size() < 6)
      throw std::runtime_error("MPI mpi_bcast: unexpected argument count " + std::to_string(args.size()));
    std::string const buffer = resolve(args[0], "buffer");
    std::string const root = resolve(args[3], "root");
    n.call_args = {buffer, root};
    n.call_arg_subsets = {bufferArg(0, args[0], args[1]), mpiScalarElementSubset(args[3])};
    std::string const c = commArg(args[4]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_comm_rank") {
    // MPI_Comm_rank(comm, rank, ierr) -- query this process's rank into ``rank``.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_comm_rank: expected (comm, rank, ...)");
    n.call_args = {resolve(args[1], "rank")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1])};
    std::string const c = commArg(args[0]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_comm_size") {
    // MPI_Comm_size(comm, size, ierr) -- query the communicator's rank count.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_comm_size: expected (comm, size, ...)");
    n.call_args = {resolve(args[1], "size")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1])};
    std::string const c = commArg(args[0]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_comm_split") {
    // MPI_Comm_split(comm, color, key, newcomm, ierr) -- split into sub-comms.
    if (args.size() < 4) throw std::runtime_error("MPI mpi_comm_split: expected (comm, color, key, newcomm, ...)");
    n.call_args = {resolve(args[1], "color"), resolve(args[2], "key"), resolve(args[3], "newcomm")};
    n.call_arg_subsets = {mpiScalarElementSubset(args[1]), mpiScalarElementSubset(args[2]),
                          mpiScalarElementSubset(args[3])};
    std::string const c = commArg(args[0]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_abort") {
    // MPI_Abort(comm, errorcode, ierr): errorcode is often a by-value literal with no traceable name -- recover its
    // value for the _errorcode connector; a variable errorcode rides call_args.
    if (args.size() < 2) throw std::runtime_error("MPI mpi_abort: expected (comm, errorcode, ...)");
    std::string const errorcode = traceToDecl(args[1]);
    n.call_args = {errorcode};  // "" when the errorcode is a literal
    n.call_arg_subsets = {mpiScalarElementSubset(args[1])};
    if (errorcode.empty()) {
      std::string const lit = traceMpiCountExpr(args[1]);
      n.options["mpi_errorcode"] = lit.empty() ? "1" : lit;
    }
    std::string const c = commArg(args[0]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_gatherv") {
    // MPI_Gatherv(sbuf, scount, stype, rbuf, rcounts, displs, rtype, root, comm, ierr).
    if (args.size() < 9)
      throw std::runtime_error("MPI mpi_gatherv: unexpected argument count " + std::to_string(args.size()));
    n.call_args = {resolve(args[0], "sendbuf"), resolve(args[3], "recvbuf"), resolve(args[4], "recvcounts"),
                   resolve(args[5], "displs"), resolve(args[7], "root")};
    // The receive counts are recvcounts/displs, so only the send buffer has a count of its own. Root may be an
    // array element (rare) -> element subset.
    n.call_arg_subsets = {bufferArg(0, args[0], args[1]), collectiveBufferSubset(args[3]), "", "",
                          mpiScalarElementSubset(args[7])};
    std::string const c = commArg(args[8]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_gather") {
    // MPI_Gather(sbuf, scount, stype, rbuf, rcount, rtype, root, comm, ierr).
    if (args.size() < 8)
      throw std::runtime_error("MPI mpi_gather: unexpected argument count " + std::to_string(args.size()));
    n.call_args = {resolve(args[0], "sendbuf"), resolve(args[3], "recvbuf"), resolve(args[6], "root")};
    // Both counts are per rank: the builder multiplies the receive count by the communicator size.
    n.call_arg_subsets = {bufferArg(0, args[0], args[1]), bufferArg(1, args[3], args[4]),
                          mpiScalarElementSubset(args[6])};
    std::string const c = commArg(args[7]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (mpiOp == "mpi_reduce") {
    // MPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm, ierr).
    if (args.size() < 7)
      throw std::runtime_error("MPI mpi_reduce: unexpected argument count " + std::to_string(args.size()));
    std::string const op = traceToDecl(args[4]);  // MPI_SUM / MPI_MAX / ... handle name
    n.call_args = {resolve(args[0], "sendbuf"), resolve(args[1], "recvbuf"), op, resolve(args[5], "root")};
    n.call_arg_subsets = {bufferArg(0, args[0], args[2]), bufferArg(1, args[1], args[2]), "",
                          mpiScalarElementSubset(args[5])};
    std::string const c = commArg(args[6]);
    if (!c.empty()) n.call_args.push_back(c);
    return n;
  }

  if (args.size() < 6)
    throw std::runtime_error("MPI " + mpiOp + ": unexpected argument count " + std::to_string(args.size()));
  bool const isSendLike = (mpiOp == "mpi_send" || mpiOp == "mpi_isend");
  std::string const buf = resolve(args[0], "buffer");
  std::string const partner = resolve(args[3], isSendLike ? "dest" : "src");
  std::string const tag = resolve(args[4], "tag");

  // comm (arg 5): a folded/literal MPI_COMM_WORLD shows up as __assoc_scalar_*, "mpi_comm_world", or an un-nameable
  // constant -- all three are default WORLD (append nothing). A real named variable is a runtime/user comm: append it
  // as an opaque(MPI_Comm) _comm connector.
  std::string const commName = traceToDecl(args[5]);
  std::string const low = llvm::StringRef(commName).lower();
  bool const isDefault = commName.empty() || low.rfind("__", 0) == 0 || low.find("mpi_comm_world") != std::string::npos;

  n.call_args = {buf, partner, tag};
  // Renders an indexed scalar dest/src/tag (``neighbors(i)``) as an element subset so the memlet reads element [i-1],
  // not the whole array. Parallel to the first three call_args; the request/comm tail carries no subset.
  n.call_arg_subsets = {bufferArg(0, args[0], args[1]), mpiScalarElementSubset(args[3]),
                        mpiScalarElementSubset(args[4])};
  if (mpiOp == "mpi_isend" || mpiOp == "mpi_irecv") {
    if (args.size() < 7) throw std::runtime_error("MPI " + mpiOp + ": expected a request argument");
    n.call_args.push_back(resolve(args[6], "request"));
    // The request slot reqs(k): this isend/irecv writes its handle to reqs[k-1], not slot 0.
    n.options["mpi_req_slot"] = mpiRequestSlot(args[6]);
  }
  if (!isDefault) {
    n.call_args.push_back(commName);
    if (std::string const subset = mpiScalarElementSubset(args[5]); !subset.empty())
      n.options["mpi_comm_subset"] = subset;
  }
  return n;
}

static bool mayReadThrough(mlir::Value ref);
static mlir::Value storageRoot(mlir::Value ref);

/// The ``ierr = MPI_SUCCESS`` that follows a call, or nullopt. The DaCe nodes return no error code, and MPI aborts on
/// an error by default, so a call that returns has succeeded. A local nothing reads gets no store.
static std::optional<ASTNode> mpiSuccessStore(fir::CallOp call, const std::string& mpiOp) {
  static const std::map<std::string, unsigned> operands = {
      {"mpi_send", 7},     {"mpi_recv", 8},      {"mpi_isend", 8},     {"mpi_irecv", 8},
      {"mpi_wait", 3},     {"mpi_waitall", 4},   {"mpi_barrier", 2},   {"mpi_bcast", 6},
      {"mpi_reduce", 8},   {"mpi_allreduce", 7}, {"mpi_alltoall", 8},  {"mpi_gather", 9},
      {"mpi_gatherv", 10}, {"mpi_comm_rank", 3}, {"mpi_comm_size", 3}, {"mpi_comm_split", 5}};
  auto args = call.getArgOperands();
  auto const full = operands.find(mpiOp);
  // ``mpi_abort`` does not return. A call without ``ierr`` is one operand short; test stubs also omit the status of
  // ``mpi_wait``.
  if (full == operands.end() || (args.size() != full->second && !(mpiOp == "mpi_wait" && args.size() == 2)))
    return std::nullopt;
  mlir::Value ierr = args.back();
  while (auto convert = ierr.getDefiningOp<fir::ConvertOp>()) ierr = convert.getValue();
  if (ierr.getDefiningOp<fir::AbsentOp>()) return std::nullopt;
  mlir::Value const root = storageRoot(ierr);
  if (!mlir::isa<mlir::BlockArgument>(root) && !root.getDefiningOp<fir::AddrOfOp>() && !mayReadThrough(root))
    return std::nullopt;
  ASTNode n;
  n.kind = "assign";
  captureElementDesignateWrite(ierr, n);
  if (n.target.empty()) throw std::runtime_error("MPI " + mpiOp + ": cannot resolve the ierr argument to a name");
  n.expr = "0";
  return n;
}

/// Whether the program reads the storage behind ``ref`` outside its MPI calls. The caller of the entry reads a dummy.
static bool mayReadThrough(mlir::Value ref) {
  for (auto* user : ref.getUsers()) {
    if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(user)) {
      if (assign.getRhs() == ref) return true;
    } else if (auto call = mlir::dyn_cast<fir::CallOp>(user)) {
      auto callee = call.getCallee();
      if (!callee || !callee->getRootReference().getValue().contains_insensitive("mpi_")) return true;
    } else if (mlir::isa<fir::LoadOp, hlfir::DesignateOp, hlfir::DeclareOp, fir::DeclareOp, fir::ConvertOp,
                         fir::BoxAddrOp, fir::EmboxOp, fir::ReboxOp>(user)) {
      for (mlir::Value const result : user->getResults()) {
        bool const address = fir::isa_ref_type(result.getType()) || mlir::isa<fir::BaseBoxType>(result.getType());
        if (address ? mayReadThrough(result) : !result.use_empty()) return true;
      }
    } else if (!mlir::isa<fir::BoxDimsOp>(user)) {
      return true;
    }
  }
  return false;
}

/// The storage ``ref`` points into: a block argument, a module global's address or a local.
static mlir::Value storageRoot(mlir::Value ref) {
  while (auto* def = ref.getDefiningOp()) {
    if (!mlir::isa<fir::LoadOp, hlfir::DesignateOp, hlfir::DeclareOp, fir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp,
                   fir::EmboxOp, fir::ReboxOp, hlfir::CopyInOp>(def))
      break;
    ref = def->getOperand(0);
  }
  return ref;
}

static bool statusIsRead(mlir::Value ref) {
  ref = storageRoot(ref);
  if (auto address = ref.getDefiningOp<fir::AddrOfOp>()) {
    bool read = false;
    address->getParentOfType<mlir::func::FuncOp>().walk([&](fir::AddrOfOp other) {
      if (other.getSymbol() == address.getSymbol()) read |= mayReadThrough(other.getResult());
    });
    return read;
  }
  return mlir::isa<mlir::BlockArgument>(ref) || mayReadThrough(ref);
}

/// The operands of the call, plus the two this version cannot lower: a byte-count datatype (counts are elements of the
/// buffer) and a status the program reads (no status is set). The builder refuses both.
static ASTNode buildMpiCallNode(fir::CallOp call, const std::string& mpiOp) {
  ASTNode n = decodeMpiOperands(call, mpiOp);
  auto args = call.getArgOperands();

  llvm::SmallVector<unsigned, 2> datatypes;
  if (mpiOp == "mpi_send" || mpiOp == "mpi_isend" || mpiOp == "mpi_recv" || mpiOp == "mpi_irecv" ||
      mpiOp == "mpi_bcast")
    datatypes = {2};
  else if (mpiOp == "mpi_allreduce" || mpiOp == "mpi_reduce")
    datatypes = {3};
  else if (mpiOp == "mpi_alltoall" || mpiOp == "mpi_gather")
    datatypes = {2, 5};
  else if (mpiOp == "mpi_gatherv")
    datatypes = {2, 6};
  for (unsigned const k : datatypes) {
    if (k >= args.size()) continue;
    std::string name = llvm::StringRef(traceToDecl(args[k])).lower();
    // A folded parameter has no name: the values are Open MPI's for the two byte-count types.
    if (name.empty() || llvm::StringRef(name).starts_with("__") || name.find("assoc_scalar") != std::string::npos) {
      std::string const folded = traceMpiCountExpr(args[k]);
      name = folded == "1" ? "mpi_byte" : folded == "2" ? "mpi_packed" : "";
    }
    if (name == "mpi_byte" || name == "mpi_packed") n.options["mpi_datatype"] = name;
  }

  unsigned const status = mpiOp == "mpi_wait" ? 1 : mpiOp == "mpi_waitall" ? 2 : mpiOp == "mpi_recv" ? 6 : 0;
  // ``ierr`` is the last operand: a call without a status argument has it at that position.
  if (status != 0 && status + 1 < args.size()) {
    std::string const sentinel = traceMpiCountExpr(args[status]);
    std::string const name = llvm::StringRef(traceToDecl(args[status])).lower();
    bool const ignored =
        sentinel == "-1" || sentinel == "1" || name == "mpi_status_ignore" || name == "mpi_statuses_ignore";
    if (!ignored && statusIsRead(args[status])) n.options["mpi_status"] = name;
  }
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
  for (size_t i = 0; i + 1 < sym.size() + 1 && i + 1 <= sym.size(); i += 2) {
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

// FFTW3 plan recognition: standard FFTW3 C ABI via iso_c_binding (also FFTW-compat cuFFT/MKL) --
// plan=fftw_plan_dft_2d(...); fftw_execute_dft(plan,in,out); fftw_destroy_plan(plan). The opaque TYPE(C_PTR) plan can't
// be modelled in DaCe: recognise the three calls by name, stash (rank,dims,direction) at plan-create under the dest var
// name, and on execute_dft emit one fftcall ASTNode; plan-create/destroy are dropped (FFT lib node owns the plan
// lifecycle).
struct FftPlanInfo {
  int rank;                       // 2 or 3
  std::vector<std::string> dims;  // dimension expressions / literals
  std::string direction;          // "forward" or "backward"
};

/// Returns the normalised tag for a recognised FFTW3 callee, else empty. Accepts both fftw_* (double) and fftwf_*
/// (single).
static std::string fftw3CalleeTag(const std::string& callee) {
  std::string s = callee;
  if (!s.empty() && s[0] == '@') s.erase(0, 1);
  if (s.rfind("_QP", 0) == 0) s.erase(0, 3);  // external/global mangling
  // Strip optional trailing underscore (older Fortran external mangling).
  while (!s.empty() && s.back() == '_') s.pop_back();
  std::string const low = llvm::StringRef(s).lower();
  if (low == "fftw_plan_dft_2d" || low == "fftwf_plan_dft_2d") return "fft_plan_2d";
  if (low == "fftw_plan_dft_3d" || low == "fftwf_plan_dft_3d") return "fft_plan_3d";
  if (low == "fftw_execute_dft" || low == "fftwf_execute_dft") return "fft_execute";
  if (low == "fftw_destroy_plan" || low == "fftwf_destroy_plan") return "fft_destroy";
  return std::string{};
}

/// Builds the ASTNode for a recognised FFTW3 call; empty kind="" means "consumed, emit nothing". ``plans`` threads
/// across the block so execute can look up (rank,dims,direction) recorded at plan-create by dest variable name.
static ASTNode buildFftw3CallNode(fir::CallOp call, const std::string& fftOp,
                                  std::map<std::string, FftPlanInfo>& plans) {
  ASTNode n;
  auto args = call.getArgOperands();

  if (fftOp == "fft_plan_2d" || fftOp == "fft_plan_3d") {
    // Signature: fftw_plan_dft_{2,3}d(n0, n1[, n2], in, out, sign, flags)
    int const rank = (fftOp == "fft_plan_2d") ? 2 : 3;
    if (static_cast<int>(args.size()) < rank + 4) return n;  // safety -- malformed call
    FftPlanInfo info;
    info.rank = rank;
    for (int i = 0; i < rank; ++i) {
      std::string dim;
      if (auto c = traceConstInt(args[i]))
        dim = std::to_string(*c);
      else
        dim = traceToDecl(args[i]);
      info.dims.push_back(dim);
    }
    // Sign: FFTW_FORWARD = -1, FFTW_BACKWARD = +1.
    int sign = 0;
    if (auto c = traceConstInt(args[rank + 2])) sign = static_cast<int>(*c);
    info.direction = (sign == -1) ? "forward" : "backward";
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

/// An ALL/ANY reduction used directly as an IF condition is materialised into a boolean-scalar transient via
/// AllNode/AnyNode (a reduce ASTNode) so the branch reads a scalar instead of a malformed multi-dim memlet from
/// inlining the section. Pushes declare_transient+reduce, returns the scalar's name; empty for non-bare ALL/ANY (e.g.
/// .NOT. ALL(...)).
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
  // An INLINE elemental mask (e.g. ``IF (ANY(sectionA /= sectionB))``) has no declared name, so traceToDecl
  // returns "". Materialise it into a transient array via the same path materialiseCondReductions already uses
  // for SUM/MINVAL/MAXVAL/PRODUCT elemental sources, then reduce that transient.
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

  ASTNode decl;
  decl.kind = "declare_transient";
  decl.target = tr;
  decl.expr = "bool";
  AccessInfo shp;
  shp.array_name = tr;
  shp.index_exprs.emplace_back("1");
  decl.accesses.push_back(std::move(shp));
  nodes.push_back(std::move(decl));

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

/// Type-correct reduction identity for a base identity token + element type. SUM/PRODUCT/ALL/ANY pass through;
/// MINVAL/MAXVAL on FLOAT keep inf/-inf, on INTEGER become width-correct INT_MAX/INT_MIN (inf cast to int is UB, breaks
/// at -O0). Shared by identityForType and the condition-reduction materialiser.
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

/// Materialises reduction sub-terms (hlfir.sum/minval/maxval/product) of an IF/loop condition into scalar transients
/// via Reduce lib-nodes emitted before the branch, replacing the old inline-unroll (dropped per-element subscripts,
/// constant-extent only). Registers each in kCondReductionScalars so
/// buildExpr/buildExprWithSubscripts/collectReadAccesses substitute the bare scalar. Walks the whole condition tree;
/// sources materialiseElementalForLibcall can't handle fall back to inline-unroll.
static void materialiseCondReductions(mlir::Value condVal, std::vector<ASTNode>& nodes) {
  struct RedSpec {
    llvm::StringRef op, wcr, identity;
  };
  static const RedSpec kTbl[] = {
      {"hlfir.sum", "lambda a, b: a + b", "0"},
      {"hlfir.product", "lambda a, b: a * b", "1"},
      {"hlfir.minval", "lambda a, b: min(a, b)", "inf"},
      {"hlfir.maxval", "lambda a, b: max(a, b)", "-inf"},
  };
  llvm::SmallVector<mlir::Operation*, 8> worklist;
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  if (auto* d = condVal.getDefiningOp()) {
    worklist.push_back(d);
    seen.insert(d);
  }
  while (!worklist.empty()) {
    auto* op = worklist.pop_back_val();
    auto nm = op->getName().getStringRef();
    const RedSpec* spec = nullptr;
    for (auto& e : kTbl)
      if (nm == e.op) {
        spec = &e;
        break;
      }
    if (spec && op->getNumOperands() >= 1 && kCondReductionScalars.find(op) == kCondReductionScalars.end()) {
      // Resolves the reduction source: elemental -> materialise via for-loops; whole array -> use directly. A section
      // source (MINVAL(kmin(iv,:))) must reduce the section, not the whole array -- traceToDecl would get that wrong,
      // so hlfir.designate sources fall to the const-extent inline-unroll (a proper section materialiser is a
      // follow-up).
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
      // A section source (row or column) reduces the section, not the whole array: render its 0-based per-dim subset
      // and reduce a VIEW of it -- emit_reduce synthesises the View from the parent + subset (traceToDecl on the
      // designate names the parent).
      if (srcName.empty())
        if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(srcDef)) {
          auto parts = renderDesignateSubsetStrings(dg);
          std::string const parent = traceToDecl(dg.getMemref());
          if (!parts.empty() && !parent.empty()) {
            srcName = parent;
            for (size_t i = 0; i < parts.size(); ++i) srcSubset += (i ? ", " : "") + parts[i];
          }
        }
      // Whole named array (declare / load, not a designate).
      if (srcName.empty() && !(srcDef && mlir::isa<hlfir::DesignateOp>(srcDef))) srcName = traceToDecl(src);
      if (!srcName.empty()) {
        mlir::Type const elemTy = op->getResult(0).getType();
        std::string const dtype = exprDtypeString(elemTy);
        std::string const ident = reductionIdentityForType(spec->identity, elemTy);
        std::string const sc = "__reduce_cond_" + std::to_string(kSynthTransientCounter++);
        ASTNode decl;
        decl.kind = "declare_transient";
        decl.target = sc;
        decl.expr = dtype;
        AccessInfo shp;
        shp.array_name = sc;
        shp.index_exprs.emplace_back("1");
        decl.accesses.push_back(std::move(shp));
        nodes.push_back(std::move(decl));

        ASTNode red;
        red.kind = "reduce";
        red.target = sc;
        red.target_is_array = true;
        red.reduce_src = srcName;
        red.reduce_wcr = spec->wcr.str();
        red.reduce_identity = ident;
        // A section source -> emit_reduce builds a VIEW of reduce_src over this 0-based subset and reduces it.
        if (!srcSubset.empty()) red.options["src_subset"] = srcSubset;
        nodes.push_back(std::move(red));

        kCondReductionScalars[op] = sc;
        // The reduce node now owns the reduction -- do NOT recurse into its operands (elemental already materialised).
        continue;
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
  std::vector<std::string> extents;
  for (unsigned i = 0; i < rank; ++i) extents.push_back(resolveExtent(src.getShape(), i));
  if (llvm::is_contained(extents, "?"))
    throw std::runtime_error("DIM= reduction of an array section: cannot resolve the section's extents of " + srcName);

  std::string const trName = "_redsec_" + std::to_string(kSynthTransientCounter++);
  std::vector<std::string> iters;
  for (unsigned i = 0; i < rank; ++i) iters.push_back(trName + "_i" + std::to_string(i));
  ASTNode copy;
  copy.kind = "assign";
  copy.target = trName;
  copy.target_is_array = true;
  copy.expr = srcName;
  AccessInfo write;
  write.array_name = trName;
  write.is_write = true;
  write.index_vars = iters;
  write.index_exprs = iters;
  copy.accesses.push_back(std::move(write));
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
  ASTNode decl;
  decl.kind = "declare_transient";
  decl.target = trName;
  decl.expr = exprDtypeString(sd->getResult(0).getType());
  decl.target_is_array = true;
  AccessInfo shape;
  shape.array_name = trName;
  shape.index_exprs = extents;
  decl.accesses.push_back(std::move(shape));
  nodes.push_back(std::move(decl));
  for (unsigned i = rank; i-- > 0;) {
    ASTNode loop;
    loop.kind = "loop";
    loop.loop_iter = iters[i];
    loop.loop_lower = 1;
    loop.loop_bound = extents[i];
    loop.children.push_back(std::move(copy));
    copy = std::move(loop);
  }
  nodes.push_back(std::move(copy));
  nodes.push_back(std::move(red));
  return nodes;
}

std::vector<ASTNode> buildReductionAssignNodes(hlfir::AssignOp assign, mlir::Operation* sd, bool& matched) {
  std::vector<ASTNode> nodes;
  matched = false;
  if (!sd) return nodes;

  // Scalar reductions land as their own dedicated op; pattern-match each and hand the shared reduce-lowering helper the
  // right wcr+identity.
  auto opName = sd->getName().getStringRef();
  struct RedEntry {
    llvm::StringRef op;
    llvm::StringRef wcr;       // DaCe wcr lambda string
    llvm::StringRef identity;  // initial accumulator value (float-typed)
    llvm::StringRef py_op;     // Python binary op for
                               // section-reduce loop body; empty -> fall back to buildReduceNode (whole-array).
  };
  // Identity strings here are FLOAT-TYPED defaults; identityForType specialises per element type since inf/-inf cast to
  // integer is UB (breaks integer MINVAL at -O0, e.g. NPB LU class-S). Uses the bare ``inf`` token (not math.inf) so
  // DaCe's cppunparse (_py2c_reserved) emits a valid C++ literal; the whole-array Reduce path's eval() namespace is
  // patched with inf=math.inf for the same string.
  static const RedEntry kRedTable[] = {
      {"hlfir.sum", "lambda a, b: a + b", "0", "+"},
      {"hlfir.product", "lambda a, b: a * b", "1", "*"},
      {"hlfir.minval", "lambda a, b: min(a, b)", "inf", "min"},
      {"hlfir.maxval", "lambda a, b: max(a, b)", "-inf", "max"},
      // Logical reductions -- ANY/ALL on fir.logical arrays (ICON's levelmask/maskflag patterns).
      {"hlfir.any", "lambda a, b: a or b", "False", "or"},
      {"hlfir.all", "lambda a, b: a and b", "True", "and"},
      // hlfir.count is intentionally absent -- handled in kLibTable above as a CountLibraryNode libcall (covers COUNT's
      // int-cast semantics and the optional dim argument).
  };
  // Picks the type-correct identity literal: MINVAL/MAXVAL on integer arrays must initialise with INT_MAX/INT_MIN
  // (inf/-inf to int is UB, breaks at -O0; see tests/integer_reduction_identity_test.py).
  auto identityForType = [&](const RedEntry& entry, mlir::Type elemTy) -> std::string {
    // Shared with the condition-reduction materialiser: SUM/PRODUCT/ALL/ANY pass through; MINVAL/MAXVAL pick the
    // type-correct sentinel (float inf -> INFINITY, integer -> INT_MAX/INT_MIN since inf cast to int is UB at -O0).
    return reductionIdentityForType(entry.identity, elemTy);
  };
  // Computes the reduction's element type once; sd's result type is the per-element scalar type for these "reduce to
  // scalar" ops.
  mlir::Type redElemTy;
  if (sd->getNumResults() > 0) redElemTy = sd->getResult(0).getType();
  for (auto& e : kRedTable) {
    if (opName == e.op) {
      // A section-designate reduction source (mask(lo:hi, jk)) can't use DaCe's Reduce node directly (whole-arrays
      // only) -- fall back to a loop-accumulator lowering when a Python op is available.
      bool emitted = false;
      if (!e.py_op.empty() && sd->getNumOperands() > 0) {
        auto srcVal = sd->getOperand(0);
        // Peels fir.convert chains so a section designate hidden behind a box rebox (post
        // hlfir-rewrite-sequence-association shape canonicalisation) still matches; safe since these converts are
        // shape-bookkeeping only, never value-altering (which only appear at scalar sites).
        while (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(srcVal.getDefiningOp())) {
          srcVal = cv.getValue();
        }
        if (auto* srcOp = srcVal.getDefiningOp()) {
          if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(srcOp)) {
            bool hasTrip = false;
            for (bool const t : dg.getIsTriplet())
              if (t) {
                hasTrip = true;
                break;
              }
            if (hasTrip) {
              // Only DIM= on a section of rank above one has an array result.
              auto const ident = identityForType(e, redElemTy);
              auto built = mlir::isa<hlfir::ExprType>(redElemTy)
                               ? buildSectionDimReduce(assign, dg, sd, e.wcr, ident)
                               : buildSectionReduceAssign(assign, dg, e.py_op.str(), ident);
              if (!built.empty()) {
                for (auto& bn : built) nodes.push_back(std::move(bn));
                emitted = true;
              }
            }
          }
        }
      }
      // Any reduction op whose source is an hlfir.elemental (e.g. SUM(q**2)): traceToDecl returns "" for an elemental
      // result, so the plain Reduce path would explode. Materialise the elemental into a transient via a per-element
      // loop and route Reduce over it; buildElementalAnyAllReduce is op-agnostic despite its name, so this covers
      // SUM/PRODUCT/MINVAL/MAXVAL too.
      if (!emitted && sd->getNumOperands() > 0) {
        auto srcVal = sd->getOperand(0);
        if (auto* srcOp = srcVal.getDefiningOp())
          if (auto elem_src = mlir::dyn_cast<hlfir::ElementalOp>(srcOp)) {
            auto built =
                buildElementalAnyAllReduce(assign, elem_src, e.wcr.str(), identityForType(e, redElemTy), e.py_op.str());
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
      if (!emitted) {
        nodes.push_back(buildReduceNode(assign, sd, e.wcr.str(), identityForType(e, redElemTy)));
      }
      matched = true;
      break;
    }
  }
  return nodes;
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

// Lowers a fir.call into its ASTNode(s). Shared by structured buildAST and the scf.while BEFORE-region walker (via
// dispatchScfWhileCall) so every call shape (MPI/FFTW3/QE FFT/BLAS/LAPACK/unsupported-libcall/Fortran I/O/generic) is
// recognised identically in both. io_state/fft_plans thread the I/O and FFTW3 plan state machines across calls in one
// block.
static void dispatchCallOp(fir::CallOp call, std::vector<ASTNode>& nodes, IoState& io_state,
                           std::map<std::string, FftPlanInfo>& fft_plans) {
  ASTNode n;
  n.kind = "call";
  if (auto ref = call.getCallee()) {
    std::string s;
    llvm::raw_string_ostream os(s);
    ref->print(os);
    n.callee = s;
  }
  std::string const mpiOp = mpiCalleeTag(n.callee);
  if (!mpiOp.empty()) {
    nodes.push_back(buildMpiCallNode(call, mpiOp));
    if (auto store = mpiSuccessStore(call, mpiOp)) nodes.push_back(std::move(*store));
    return;
  }
  // FFTW3 plan-create/execute/destroy triple: only execute emits an fftcall ASTNode (create/destroy absorbed -- the FFT
  // lib node's expansion owns the plan lifecycle).
  std::string const fftOp = fftw3CalleeTag(n.callee);
  if (!fftOp.empty()) {
    auto fn = buildFftw3CallNode(call, fftOp, fft_plans);
    if (!fn.kind.empty()) nodes.push_back(std::move(fn));
    return;
  }
  // QE generic FFT (fwfft/invfft) and its specific subroutines map to the same fftcall ASTNode the FFTW3 execute emits
  // so emit_fft handles both uniformly.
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
  // BLAS routine call site: emits a blascall ASTNode -> dace.libraries.blas. ddot is special-cased -- the
  // result-carrying assign handler picks it up at the matching hlfir.assign site instead.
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
  // Library-prefix near-miss: callee matches a recognised library's convention but isn't in the supported subset --
  // emit unsupported_libcall (-> clear NotImplementedError) instead of silently degrading to a generic call node with
  // "_out = ?" placeholders.
  std::string const libFam = libraryFamilyTag(n.callee);
  if (!libFam.empty()) {
    // Recognised + supported routines are caught above; reaching here means the callee is in the library-prefix
    // universe but not the supported set.
    bool const isSupported = !mpiCalleeTag(n.callee).empty() || !fftw3CalleeTag(n.callee).empty() ||
                             !blasCalleeTag(n.callee).empty() || !lapackCalleeTag(n.callee).empty();
    if (!isSupported) {
      ASTNode un;
      un.kind = "unsupported_libcall";
      un.callee = normaliseBlasName(n.callee);
      un.expr = libFam;  // "mpi" / "fftw3" / "blas" / "lapack"
      nodes.push_back(std::move(un));
      return;
    }
  }
  // An ALLOCATE(..., SOURCE=...) that hlfir-lower-allocate-source left as a runtime call has no model here, and
  // dropping it would lose the source's values: a POINTER (never lowered), a scalar or polymorphic allocatable, a
  // lower bound other than 1, a CUDA ``Sync`` variant. n.callee is the printed symbol reference (``@_FortranA...``).
  if (n.callee.compare(0, 10, "@_FortranA") == 0 && n.callee.find("AllocateSource") != std::string::npos)
    throw std::runtime_error(
        "ALLOCATE(..., SOURCE=...) of a scalar or polymorphic allocatable, of a pointer or from "
        "a lower bound other than 1 is not supported: left as the runtime call " +
        n.callee.substr(1));
  // Fortran I/O runtime call: advances the open/read/write/close state machine (see recognizeIoCall); consumed here
  // either way.
  if (n.callee.find("_FortranAio") != std::string::npos) {
    recognizeIoCall(call, n.callee, io_state, nodes);
    return;
  }
  // These return an array through the descriptor in their first operand, and the assignment that reads it lowers them.
  if (n.callee == "@_FortranASpread" || n.callee.rfind("@_FortranAEoshift", 0) == 0) return;
  // Resolves each operand to a decl name so the builder can lower a registered external (bind(c)) call to a tasklet
  // (harmless for unregistered callees). A by-value integer-constant operand has no decl -- emit its literal value
  // instead of an empty term.
  for (auto v : call.getArgOperands()) {
    std::string nm = traceToDecl(v);
    if (nm.empty())
      if (auto c = traceConstInt(v)) nm = std::to_string(*c);
    n.call_args.push_back(nm);
  }
  // Carries the AoS-marshalling grouping the marshal pass tagged on the callee so emit_call can re-pack the SoA-flat
  // member args into a local AoS buffer.
  if (auto ref = call.getCallee())
    if (auto mod = call->getParentOfType<mlir::ModuleOp>())
      if (auto fn = mod.lookupSymbol<mlir::func::FuncOp>(ref->getLeafReference()))
        if (auto g = fn->getAttrOfType<mlir::DenseI64ArrayAttr>("hlfir.aos_marshal_groups"))
          n.aos_marshal_groups.assign(g.asArrayRef().begin(), g.asArrayRef().end());
  // A call yielding a value renders inside the expression that reads it; this node then has nothing left to do.
  if (call.getNumResults() > 0) n.options["renders_inline"] = "true";
  nodes.push_back(std::move(n));
}

// scf.while BEFORE-region fir.call handler (DO-WHILE body call or a call hoisted into the loop condition); fresh
// per-call I/O/FFT state is exact since a loop body never folds a multi-call Fortran-I/O region.
static void dispatchScfWhileCall(fir::CallOp call, std::vector<ASTNode>& out) {
  IoState io_state;
  std::map<std::string, FftPlanInfo> fft_plans;
  dispatchCallOp(call, out, io_state, fft_plans);
}

// ddot/sdot over a slice whose bounds are DATA-DEPENDENT (e.g. QE calbec_rs_gamma's
// ``ddot(mbia, betasave(box_s(ia):box_e(ia), ih), 1, wr, 1)``).  A blas.Dot libcall needs static or symbolic memlet
// subsets; a bound that reads an array element renders with a subscript (``box_s[ia]``), which DaCe's memlet parser
// cannot express.  Lower the dot as the equivalent explicit reduction loop --
//   tgt = 0.0 ; do K = 1, n ; tgt = tgt + x(lo+K-1, ...) * y(K) ; end do
// -- riding the standard loop/assign emit machinery (bound hoisting, indirect-access wiring) instead of inventing a
// dynamic-extent libcall ABI.  Returns {} when an operand's shape is outside the handled set (multi-triplet slice,
// component designate, unrenderable n); the caller then emits the libcall node as before (loud emit failure).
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
        unsigned nTrips = 0;
        for (bool const t : triplets)
          if (t) ++nTrips;
        if (nTrips != 1) return false;  // not a vector slice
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

std::vector<ASTNode> buildAST(mlir::Block& block) { return buildOps({block.begin(), block.end()}); }

static std::vector<ASTNode> buildOps(llvm::iterator_range<mlir::Block::iterator> ops) {
  std::vector<ASTNode> nodes;

  // Binds/advances the alloc-alias for an ALLOCATE-bound store into an allocatable's box descriptor; targets the site's
  // CLASS buffer (see groupAllocSites), not a per-store counter, so branches and re-allocation route correctly. Returns
  // the allocatable's raw name on match (caller emits <name>_allocated = 1), else empty.
  auto bindAllocSite = [&](mlir::Operation* op) -> std::string {
    auto store = mlir::dyn_cast<fir::StoreOp>(op);
    if (!store) return {};
    auto valDef = store.getValue().getDefiningOp();
    if (!valDef) return {};
    auto embox = mlir::dyn_cast<fir::EmboxOp>(valDef);
    if (!embox) return {};
    auto allocmem = mlir::dyn_cast_or_null<fir::AllocMemOp>(embox.getMemref().getDefiningOp());
    if (!allocmem) return {};
    // Only user-visible allocs are modelled -- skip embox-of-zero_bits (the empty-init store already filtered out
    // elsewhere).
    auto un = allocmem.getUniqName();
    if (!un || !un->ends_with(".alloc")) return {};
    auto memDef = store.getMemref().getDefiningOp();
    if (!memDef) return {};
    std::string raw;
    std::string bufName;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(memDef)) {
      raw = extractName(decl.getUniqName().str());
      if (raw.empty()) return {};
      // Routes this ALLOCATE to its buffer CLASS (one DaCe transient per class): sequential re-allocation -> singleton
      // class per epoch (a, a_alloc1, ...); conditional ALLOCATE -> multi-site class sharing one buffer, each branch
      // assigning its extent symbol, merging at the IF join.
      auto mod = decl->getParentOfType<mlir::ModuleOp>();
      auto classes = mod ? groupAllocSites(decl.getUniqName().str(), mod, &kAllocSitesIndex)
                         : std::vector<std::vector<fir::AllocMemOp>>{};
      unsigned cls = 0;
      for (unsigned ci = 0; ci < classes.size(); ++ci)
        for (auto site : classes[ci])
          if (site.getOperation() == allocmem.getOperation()) cls = ci;
      // A caller's buffer keeps its name: an alias would be unallocated on the path that skips the ALLOCATE.
      bufName = keepsCallerBuffer(decl) ? raw : allocAliasName(raw, cls);
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(memDef); dg && dg.getComponentAttr()) {
      // Derived-type-component ALLOCATE (``ALLOCATE(dfft%nl(...))``): the allocatable's box lives in a
      // designate{"field"}, not a declare, so the declare path above misses it and the statement was being silently
      // dropped. The component uniq_name (``_QMfft_typesEnl.alloc``) is SHARED across every instance of the type
      // (dfftp/dffts/...), so grouping by it module-wide would merge distinct instances' arrays -- a silent miscompile.
      // Resolve the INSTANCE-qualified name via traceToDecl (``dfftp_nl``, matching what reads resolve to) and use one
      // buffer per instance (cls 0): a component array is allocated once per instance; a conditional/sequential
      // re-alloc of the same instance-field rebinds the same symbolic-shape buffer, which is correct. Per-instance
      // versioning (the declare path's groupAllocSites) is deferred -- no current frontend needs it.
      // ``ALLOCATE(a(i) % w(n_i))`` sizes ONE element's member: the flattened companion ``a_w`` has one extent per
      // member dimension for all elements, so binding it here would resize every element to this one's extents.
      if (auto elem = mlir::dyn_cast_or_null<hlfir::DesignateOp>(dg.getMemref().getDefiningOp());
          elem && !elem.getComponentAttr() && !elem.getIndices().empty()) {
        std::string loc;
        llvm::raw_string_ostream os(loc);
        store.getLoc().print(os);
        throw UnsupportedConstruct("ALLOCATE of the component '" + dg.getComponentAttr().getValue().str() +
                                   "' of an array element (``" + traceToDecl(elem.getMemref()) + "(i) % " +
                                   dg.getComponentAttr().getValue().str() + "``) at " + loc +
                                   " is not supported: allocate it before the kernel, or keep the enclosing procedure "
                                   "external with dace_fortran.external.keep_external(<name>, c_name=<bind(c) shim>, "
                                   "libraries=(...,))");
      }
      raw = traceToDecl(store.getMemref());
      if (raw.empty()) return {};
      bufName = raw;
    } else {
      return {};
    }
    setAllocAlias(raw, bufName);
    // Binds the buffer's per-dim extent symbol <buf>_d<i> here from the ALLOCATE's own shape operand (always known),
    // keeping it off the program signature as a free symbol and letting size(a)/LBOUND/UBOUND (-> fir.box_dims ->
    // <buf>_d<i>) resolve for base buffers, branches, and re-allocations alike.
    {
      // The shape operands give the RUNTIME extents only: dimension ``d`` of each is the next unknown extent of the
      // allocated type (``fir.allocmem !fir.array<4x?xf64>, %n`` sizes dimension 1).
      llvm::SmallVector<unsigned, 4> dynamicDims;
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(allocmem.getInType())) {
        for (auto [dim, extent] : llvm::enumerate(seq.getShape()))
          if (extent == fir::SequenceType::getUnknownExtent()) dynamicDims.push_back(static_cast<unsigned>(dim));
      }
      unsigned operand = 0;
      for (auto sz : allocmem.getShape()) {
        unsigned const d = operand < dynamicDims.size() ? dynamicDims[operand] : operand;
        ++operand;
        std::string const ext = traceExtentExpr(sz);
        // A constant-indexed element (``ngk(1)``) traces to its entry-seeded position symbol: read it here instead.
        if (!ext.empty() && !llvm::StringRef(ext).starts_with("__sym_")) {
          ASTNode an;
          an.kind = "assign";
          an.target = bufName + "_d" + std::to_string(d);
          an.target_is_array = false;
          an.expr = ext;
          nodes.push_back(std::move(an));
        } else {
          // Runtime array-element extent (ALLOCATE(tmp(sz(i)))): traceExtentExpr resolves only const-indexed / scalar /
          // arith extents, so <buf>_d<i> would otherwise stay a FREE program argument and DaCe hoists the allocation
          // above the loop with one fixed size (heap overflow when sz(i) varies). Peel Flang's max(ext,0) clamp + kind
          // converts to the element load, then emit a BARE-name expr + read accesses so the assign path's
          // array_read_to_dace_expr applies the Fortran->0-based offset (a pre-subscripted string would be left
          // un-offset -> off-by-one). Binding <buf>_d<i> per-iteration keeps it non-free -> DaCe Scope-allocates in the
          // loop, sized per iteration.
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
          ASTNode an;
          an.kind = "assign";
          an.target = bufName + "_d" + std::to_string(d);
          an.target_is_array = false;
          an.expr = buildExpr(ev, 0);
          collectReadAccesses(ev, an.accesses, 0);
          // Only when it really is an element read (accesses populated) and rendered cleanly; else leave the shape
          // symbol to the per-dim synthetic fallback rather than emit a bare array name.
          if (!an.expr.empty() && an.expr != "?" && !an.accesses.empty()) nodes.push_back(std::move(an));
        }
      }
    }
    // Mints a position symbol for every constant-indexed element in the allocation's shape so each gets a symbol_init
    // -- otherwise an element used only in the extent (no loop bound/index) leaves the shape symbol an unbound program
    // argument.
    for (auto sz : allocmem.getShape())
      forEachConstIndexedElement(
          sz, [](const std::string& arr, const std::vector<int64_t>& idxs) { internPosSymbol(arr, idxs); });
    // The buffer and offset of an array the caller owns stay the caller's, so an ALLOCATE of it has to give the same
    // lower bound. A declared array keeps that buffer only if the kernel frees it. Whether a component is the caller's
    // the builder knows from its flattened array.
    auto const decl = mlir::dyn_cast<hlfir::DeclareOp>(memDef);
    if (!decl || keepsCallerBuffer(decl)) {
      auto const shift =
          mlir::dyn_cast_or_null<fir::ShapeShiftOp>(embox.getShape() ? embox.getShape().getDefiningOp() : nullptr);
      auto const seq = mlir::dyn_cast<fir::SequenceType>(allocmem.getInType());
      for (unsigned d = 0; seq && d < seq.getShape().size(); ++d) {
        ASTNode g;
        g.kind = "lbound_guard";
        g.condition = "1";
        if (shift) {
          mlir::Value const v = shift->getOperand(2 * d);
          if (auto const c = traceConstInt(v)) {
            g.condition = std::to_string(*c);
          } else {
            g.condition = traceExtentExpr(v);
            if (g.condition.empty() || llvm::StringRef(g.condition).contains("__sym_")) {
              g.condition = buildExpr(v, 0);
              collectReadAccesses(v, g.accesses, 0);
            }
            // Refused by the builder where the array is the caller's.
            if (g.condition.empty()) g.condition = "?";
          }
        }
        g.target = "offset_" + raw + "_d" + std::to_string(d);
        g.expr = "dace-fortran: in-kernel ALLOCATE of '" + raw + "', a caller-owned array (dimension " +
                 std::to_string(d) + ") ";
        nodes.push_back(std::move(g));
      }
    }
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
    // Binds/advances the alloc-alias for this allocatable, then emits <name>_allocated = 1 so downstream ALLOCATED(arr)
    // reads see the right value; allocatables are otherwise treated as live for the whole scope.
    if (auto allocName = bindAllocSite(&op); !allocName.empty()) {
      emitAllocStateChange(allocName, 1);
      continue;
    }

    // Standalone fir.freemem -- Flang's top-level DEALLOCATE expansion (the trailing fir.if(alloc_status != 0){...} is
    // the implicit end-of-scope cleanup, handled separately as isAllocCleanup). Traces to the underlying hlfir.declare
    // and emits <rawname>_allocated = 0 against the declare's RAW name (not the current alloc-alias) so multi-site
    // allocatables funnel through the original symbol.
    if (auto fm = mlir::dyn_cast<fir::FreeMemOp>(&op)) {
      std::string const name = traceFreememRawName(fm);
      if (!name.empty()) {
        clearAllocAlias(name);
        emitAllocStateChange(name, 0);
      }
      continue;
    }

    // fir.iterate_while = a DO index loop (induction = block arg 0) fused with a WHILE flag (block arg 1, i1) and
    // loop-carried iter_args (block args 2..). Lowered as a "loop" over the index range with a carried-flag break-guard
    // at body top (while semantics) and carried-value synth scalars updated from the fir.result terminator; the op's
    // results (final flag, final iter_args) register into kScfValueMap so downstream buildExpr reads resolve. Sole
    // frontend shape is LEN_TRIM's trailing-blank scan (DO i = len, 0, -1 while char(i)==' ').
    if (auto iw = mlir::dyn_cast<fir::IterWhileOp>(op)) {
      auto& body = *iw.getBody();
      auto iterOps = iw.getIterOperands();  // [flag-init, iter-arg-inits...]
      unsigned const nCarried = std::min<unsigned>(static_cast<unsigned>(iterOps.size()), iw.getNumResults());
      // Carried synths (one per result: 0 = flag, 1.. = iter_args). Init them BEFORE the loop and map each block arg to
      // its synth so body reads resolve.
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
      // Bounds: const shortcut, else scalar decl, else index expr (LEN_TRIM bounds are counters, not array-element
      // loads).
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
          std::string locStr;
          llvm::raw_string_ostream locOS(locStr);
          iw.getLoc().print(locOS);
          throw std::runtime_error("fir.iterate_while with unrenderable symbolic step at " + locStr);
        }
      }
      indexStack().emplace_back(iw.getInductionVar(), n.loop_iter);
      // Break-guard on the carried flag (result 0) FIRST -- while-condition checked at start of each iteration.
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
      indexStack().pop_back();
      for (unsigned i = 0; i < nCarried; ++i) kScfValueMap.erase(body.getArgument(i + 1));
      nodes.push_back(std::move(n));
      continue;
    }

    if (auto doLoop = mlir::dyn_cast<fir::DoLoopOp>(op)) {
      ASTNode n;
      n.kind = "loop";
      n.loop_iter = traceLoopIter(doLoop);
      setDoLoopBounds(n, doLoop);
      // Step: reverse-direction DO i = N, 1, -1 carries step -1 (needed to flip init/cond/update in emit_loop).
      // Constant steps only -- a symbolic step would silently default to 1 and iterate the wrong direction if actually
      // negative, so throw when non-constant and non-trivial (not the default %c1).
      if (auto stepC = traceConstInt(doLoop.getStep())) {
        n.loop_step = *stepC;
      } else {
        // Symbolic step (e.g. a runtime config integer): capture the symbolic form so emit_loop threads it through;
        // defaults forward, a runtime-negative symbol falls out as zero-or-one iterations under "uid <= bound" (matches
        // Fortran trip-count semantics). traceToDecl lifts the scalar name; empty (inline arithmetic like 2*chunk)
        // falls back to buildIndexExpr. loop_step stays 1; the emitter consults loop_step_expr first.
        if (!isArrayElementLoad(doLoop.getStep())) {
          auto sym = traceToDecl(doLoop.getStep());
          if (!sym.empty()) n.loop_step_expr = sym;
        }
        if (n.loop_step_expr.empty()) n.loop_step_expr = buildIndexExpr(doLoop.getStep(), 0);
        if (n.loop_step_expr.empty() || n.loop_step_expr == "?") {
          // Fallback failed -- emit a location-rich diagnostic so the user can find the offending DO.
          std::string locStr;
          llvm::raw_string_ostream locOS(locStr);
          doLoop.getLoc().print(locOS);
          throw std::runtime_error("fir.do_loop with unrenderable symbolic step at " + locStr +
                                   "  --  step expression couldn't be lifted to a "
                                   "Fortran-style scalar.  Open an issue if you need this "
                                   "shape (typically a step computed from a function call "
                                   "or struct member).");
        }
      }
      // Elemental-inlined bodies use the fir.do_loop block arg directly as the hlfir.designate index (no
      // store->alloca->load). traceLoopIter returns "" for that shape; push the block arg onto indexStack() with a
      // synthetic name so resolveIndex() can recover it.
      static thread_local int kDoLoopIterCounter = 0;
      bool pushedBlockArg = false;
      auto& loopBlock = doLoop.getRegion().front();
      if (n.loop_iter.empty() && loopBlock.getNumArguments() > 0) {
        n.loop_iter = "_doit_" + std::to_string(kDoLoopIterCounter++);
        indexStack().emplace_back(loopBlock.getArgument(0), n.loop_iter);
        pushedBlockArg = true;
      }
      n.children = buildAST(loopBlock);
      if (pushedBlockArg) indexStack().pop_back();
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

      // Fortran-runtime transformational intrinsics return a scalar (_FortranANorm2_*, detected directly) or a heap
      // array whose descriptor lives in an alloca passed as arg0 (_FortranASpread/_FortranAEoshiftVector/etc, reached
      // via as_expr -> declare -> box_addr -> load %alloca, then scanning %alloca's users for the runtime call).
      auto canonicalCallee = [](fir::CallOp call) -> std::string {
        auto cref = call.getCallee();
        if (!cref) return "";
        std::string cs;
        llvm::raw_string_ostream os(cs);
        cref->print(os);
        std::string callee = cs;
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
            if (auto* dd = dst.getDefiningOp())
              if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dd))
                n.target = allocAliasFor(extractName(decl.getUniqName().str()));
            if (n.target.empty()) n.target = traceToDecl(dst);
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
          // Scalar-returning BLAS function in expression position: ``r = ddot(n,x,incx,y,incy)``. Reuses the wired
          // dot_product -> blas.Dot libcall pipeline (same scalar-target / two-1-D-vector shape) rather than a bespoke
          // blascall path, and gets slice-subset handling for free. args (0-based): (n, x, incx, y, incy).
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
              // A subset containing ``[`` reads an array element in a bound (``s(ia):e(ia)``) -- not expressible as a
              // libcall memlet.  When the element is promoted to a value symbol (``__sym_s_2``) the subset parses, but
              // the slice extent is still data-dependent: the libcall would size-check it against the other operand,
              // which ``ddot`` only reads ``n`` elements of.  Lower both forms as an explicit reduction loop.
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
        // Heap-result form: traces through as_expr/declare to the alloca whose store-from-runtime-call seeded it.
        if (auto as_expr = mlir::dyn_cast<hlfir::AsExprOp>(sop)) {
          mlir::Value v = as_expr.getVar();
          // declare -> box_addr -> load -> alloca chain.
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
            // Looks for _FortranASpread/_FortranAEoshiftVector among the alloca's users, peeling through fir.convert
            // (the runtime call takes !fir.ref<!fir.box<none>>, so the typed alloca result is first reboxed).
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
              // SPREAD/EOSHIFT lower directly to the lib node writing into the user's destination (src -> lib node ->
              // dst, no intermediate transient) -- Fortran's assignment semantics guarantees the heap-result shape
              // matches dst's, so the runtime allocation is just ceremony around a copy from a shape-transformed
              // source.
              std::string dstName;
              if (auto* dd = dst.getDefiningOp())
                if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dd))
                  dstName = allocAliasFor(extractName(decl.getUniqName().str()));
              if (dstName.empty()) dstName = traceToDecl(dst);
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

      // Recognises + suppresses the "plan = fftw_plan_dft_*(...)" statement, lowered by Flang via a .result temp (call
      // -> save_result -> declare -> as_expr -> assign). Walks back through that chain to confirm a recognised FFTW3
      // plan-create call, records (rank,dims,direction) under fft_plans for the matching execute_dft, and skips the
      // assign (the opaque TYPE(C_PTR) has no SDFG representation).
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
                  auto ref = call.getCallee();
                  if (!ref) continue;
                  std::string cs;
                  llvm::raw_string_ostream os(cs);
                  ref->print(os);
                  std::string const tag = fftw3CalleeTag(cs);
                  if (tag != "fft_plan_2d" && tag != "fft_plan_3d") continue;
                  // Confirmed: this assign is the user's "plan = fftw_plan_dft_*".
                  is_fft_plan_assign = true;
                  std::string const planVar = traceToDecl(dst);
                  if (!planVar.empty()) {
                    FftPlanInfo info;
                    info.rank = (tag == "fft_plan_2d") ? 2 : 3;
                    auto args = call.getArgOperands();
                    for (int i = 0; i < info.rank; ++i) {
                      std::string dim;
                      if (auto c = traceConstInt(args[i]))
                        dim = std::to_string(*c);
                      else
                        dim = traceToDecl(args[i]);
                      info.dims.push_back(dim);
                    }
                    int sign = 0;
                    if (auto c = traceConstInt(args[info.rank + 2])) sign = static_cast<int>(*c);
                    info.direction = (sign == -1) ? "forward" : "backward";
                    fft_plans[planVar] = info;
                  }
                  break;
                }
              }
            }
          }
        }
        if (is_fft_plan_assign) continue;
      }

      // Suppresses per-element stores into a Flang-synthesised .tmp.arrayctor heap buffer; the final assign site below
      // walks the parent block and emits per-element assigns retargeted to %dst -- letting these through would surface
      // orphan assigns into .tmp.arrayctor and break memlet parsing.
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

      // hlfir.expr-valued sources (elemental/matmul/transpose/dot_product/count/sum/...) are array-typed but NOT array
      // refs -- no memory backing. buildCopyNode would traceToDecl them to an empty name; route to the
      // elemental/libcall handlers instead (makes res(:)=a(:)-b(:) and res=COUNT(mask,dim=1) work without a degenerate
      // copy).
      bool src_is_hlfir_expr = false;
      if (auto srcOp = src.getDefiningOp()) {
        if (mlir::isa<hlfir::ExprType>(peelWrappers(srcOp->getResult(0).getType()))) src_is_hlfir_expr = true;
      }

      // Section-to-section assign (both sides non-trivial hlfir.designates with >=1 triplet dim): walk the structure
      // explicitly, since buildCopyNode would treat it as a whole-array copy and silently ignore scalar dims/slice
      // offsets.
      if (dst_is_array && src_is_array && !src_is_hlfir_expr) {
        bool const dstIsSection = (bool)asSectionDesignate(dst);
        bool const srcIsSection = (bool)asSectionDesignate(src);
        // Either side carrying section info is enough -- the helper handles bare-decl on whichever side is plain
        // whole-array. Without this a dst-bare-decl form (Phase 2 nested-DT flattening of an AoS-element whole-struct
        // copy) would fall through to buildCopyNode and copy the entire 3D companion.
        if (dstIsSection || srcIsSection) {
          auto built = buildSectionToSectionAssign(assign, dst);
          if (!built.empty()) {
            for (auto& n : built) nodes.push_back(std::move(n));
            continue;
          }
        }
      }
      // Whole-array copy: both sides are array boxes/refs (and not an hlfir.expr-producer to walk into).
      if (dst_is_array && src_is_array && !src_is_hlfir_expr) {
        nodes.push_back(buildCopyNode(assign));
        continue;
      }
      // Scalar-zero -> array fill: MemsetLibraryNode, but only for a whole array; a section zero-fill falls through to
      // the section-scalar loop below (a whole-array memset would clobber out-of-section elements, ICON rot_vec_v
      // case).
      if (dst_is_array && !src_is_array && isConstantZero(src) && !asSectionDesignate(dst)) {
        nodes.push_back(buildMemsetNode(assign));
        continue;
      }

      // Array-section res(a:b) = <scalar>: detect the LHS triplet designate and synthesise a nested loop over the
      // section bounds; handled before the elemental dispatch since Flang emits a plain scalar RHS here.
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

      // b = <elementwise-expression>: Flang wraps the RHS in composed hlfir.elemental ops; synthesise a nested loop
      // over the shape rather than a scalar assign. Special-case b = MERGE(t,f,mask) -> MergeLibraryNode directly
      // (keeps the select inside the lib node's expansion); anything else falls to buildElementalAssign's per-element
      // tasklet path. Peels an implicit-conversion fir.convert (e.g. logical res from integer COUNT) so the dispatch
      // below matches the real producer.
      mlir::Value srcPeeled = src;
      while (auto* pdef = srcPeeled.getDefiningOp()) {
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(pdef)) {
          srcPeeled = cv.getValue();
          continue;
        }
        break;
      }
      // Fortran out = SHAPE(arr) (and similar array-constructor shapes) lowers via a heap-allocated .tmp.arrayctor:
      // allocmem+declare, per-element assigns into %tmpD[c_i], then as_expr+assign to %dst. The bridge can't model
      // .tmp.arrayctor, but doesn't need to -- each per-element value is already known (SHAPE's extents are tracked
      // VarInfo shape symbols); walk the parent block for each per-element assign into %tmpD and emit it directly into
      // %dst.
      // RESHAPE(<constructor>, <static shape>) unrolls the same way: element ``k`` lands at the column-major position
      // ``k - 1`` of the reshaped whole-array destination.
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
          // Resolve the destination's Fortran name once.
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
              // Build the per-element assign: dst(<cidx>) = buildExpr(<val>).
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
        // hlfir.reshape %src %shape -> flat copy via CopyLibraryNode (1-D walker handles the rank/extent mismatch;
        // Fortran RESHAPE guarantees equal total element count). Optional pad/order operands are not supported in this
        // first cut -- throw a clear NotImplemented instead of a silent miscopy.
        if (auto reshape = mlir::dyn_cast<hlfir::ReshapeOp>(sd)) {
          if (sd->getNumOperands() > 2) {
            throw std::runtime_error("hlfir.reshape: pad= / order= variants are not yet supported");
          }
          ASTNode n;
          n.kind = "copy";
          if (auto* dd = dst.getDefiningOp())
            if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dd))
              n.target = allocAliasFor(extractName(decl.getUniqName().str()));
          if (n.target.empty()) n.target = traceToDecl(dst);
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
        // Linear-algebra ops are first-class in HLFIR; each lowers to a dedicated DaCe library node. MatMul's
        // SpecializeMatMul handles matrix-matrix/vector via operand rank, so no disambiguation needed here.
        auto srcOpName = sd->getName().getStringRef();
        struct LibEntry {
          llvm::StringRef op;
          llvm::StringRef callee;
        };
        static const LibEntry kLibTable[] = {
            {"hlfir.matmul", "matmul"},
            // MATMUL(TRANSPOSE(A), B) lowers (under hlfir-optimized-bufferization) as a single hlfir.matmul_transpose;
            // the Python emitter expands it to a Transpose+MatMul libcall pair rather than a dedicated lib node --
            // future cuBLAS/MKL acceleration can swap in a fused expansion.
            {"hlfir.matmul_transpose", "matmul_transpose"},
            {"hlfir.transpose", "transpose"},
            {"hlfir.dot_product", "dot_product"},
            // Fortran COUNT(mask [, dim]) routes through CountLibraryNode (cast -> Reduce expansion handles the
            // int-cast + per-target reduction); buildLibCallNode threads the optional dim operand through for
            // emit_libcall.
            {"hlfir.count", "count"},
            // Fortran MINLOC/MAXLOC route through ArgMin/ArgMax (pure WCR expansion mirroring numpy.argmin/argmax);
            // buildLibCallNode threads the optional dim (1-based) and back flag through for emit_libcall.
            {"hlfir.minloc", "argmin"},
            {"hlfir.maxloc", "argmax"},
            // Fortran CSHIFT(array, shift [, dim]) routes through CShift (pure expansion = Map of mod-indexed reads
            // along the chosen axis, default dim 1).
            {"hlfir.cshift", "cshift"},
        };
        bool libMatched = false;
        for (auto& e : kLibTable) {
          if (srcOpName == e.op) {
            // hlfir.count whose first operand is an hlfir.elemental (comparison-as-mask): synthesise a transient int32
            // mask via a per-element loop, then route through CountLibraryNode.
            if (e.op == "hlfir.count" && sd->getNumOperands() > 0) {
              auto mask_src = sd->getOperand(0);
              if (auto* ms = mask_src.getDefiningOp()) {
                if (auto elem_src = mlir::dyn_cast<hlfir::ElementalOp>(ms)) {
                  auto built = buildElementalCountLibcall(assign, elem_src,
                                                          sd->getNumOperands() > 1 ? sd->getOperand(1) : mlir::Value());
                  if (!built.empty()) {
                    for (auto& n : built) nodes.push_back(std::move(n));
                    libMatched = true;
                    break;
                  }
                }
              }
            }
            // Libcall-over-elemental fix-up: when a libcall operand is an inline hlfir.elemental (e.g. transpose(1.0 -
            // d)), the source-name resolver returns empty and the Python emitter fails at ctx.sdfg.arrays[''].
            // Pre-materialise each elemental operand into a synthetic _libsrc_<n> transient via a fill loop, then patch
            // call_args to point at it. Excluded: hlfir.count, handled above with its own transient.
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
              // Inline hlfir.transpose %A operand: materialise a transpose libcall into a fresh _libsrc_<n> transient,
              // covering MATMUL(A,TRANSPOSE(B)) etc. in the default (unfused) HLFIR pipeline. SKIP when the outer
              // libcall is matmul/matmul_transpose -- the BLAS transA/transB flag handles the transpose in-place
              // (CblasTrans/CUBLAS_OP_T); buildLibCallNode (assigns.cpp) sets options[transA/transB] for the same
              // shape. matmul: args 0 and 1 qualify; matmul_transpose: only arg 1 (LHS transpose is already in the op).
              bool const isMatmulFamily = (e.callee == "matmul" || e.callee == "matmul_transpose");
              bool const foldsViaBlas = (e.callee == "matmul" && i < 2) || (e.callee == "matmul_transpose" && i == 1);
              if (auto tp = mlir::dyn_cast<hlfir::TransposeOp>(od); tp && isMatmulFamily && foldsViaBlas) {
                // Defers to buildLibCallNode -- it will see the hlfir.transpose operand, set the BLAS flag, and re-bind
                // to the un-transposed source.
                continue;
              }
              if (auto tp = mlir::dyn_cast<hlfir::TransposeOp>(od)) {
                auto srcVal = tp.getOperand();
                auto [srcName, srcSub] = resolveDesignateSliceSubset(srcVal, "transpose", 0);
                if (srcName.empty()) continue;
                std::string trName = "_libsrc_t_" + std::to_string(kSynthTransientCounter++);
                ASTNode decl;
                decl.kind = "declare_transient";
                decl.target = trName;
                decl.expr = exprDtypeString(tp.getType());
                AccessInfo shape_info;
                shape_info.array_name = trName;
                // hlfir.transpose result is rank-2 with dims reversed; derive each extent from the source's box_dims so
                // the transient gets a symbolic shape instead of Flang's "?" placeholder for assumed-shape sources.
                // A section has its own extents, which only the result type knows.
                if (srcSub.empty()) {
                  shape_info.index_exprs.push_back(srcName + "_d1");
                  shape_info.index_exprs.push_back(srcName + "_d0");
                } else {
                  shape_info.index_exprs = exprResultShape(tp.getType(), tp.getOperation());
                  if (llvm::is_contained(shape_info.index_exprs, "?"))
                    throw std::runtime_error("TRANSPOSE of a section of " + srcName + " with unknown extents");
                }
                decl.accesses.push_back(std::move(shape_info));
                nodes.push_back(std::move(decl));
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
                continue;
              }
            }
            auto lib = buildLibCallNode(assign, sd, e.callee.str());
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
            libMatched = true;
            break;
          }
        }
        if (libMatched) continue;

        // Scalar reductions land as their own dedicated op; routing (section/elemental/whole-array source) lives in the
        // shared buildReductionAssignNodes helper so the scf.while body walker reaches it identically inside a do-while
        // body.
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
      // Allocatable deallocate-guard (fir.if(alloc_status != 0){freemem; reset box}): no observable side effect in the
      // SDFG model (allocatables are single-allocation transients) -- skip the whole construct.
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
      ASTNode n;
      n.kind = "conditional";
      // IF (ALL(mask))/IF (ANY(mask)) materialise into a boolean scalar (AllNode/AnyNode) instead of inlining the
      // section into the condition tasklet. SUM/MINVAL/MAXVAL/PRODUCT sub-terms materialise into scalar transients via
      // Reduce lib-nodes before the branch; the condition then reads the scalars instead of inline-unrolling.
      materialiseCondReductions(ifOp.getCondition(), nodes);
      std::string const allanyScalar = tryMaterialiseAllAnyCond(ifOp.getCondition(), nodes);
      if (!allanyScalar.empty()) {
        // __allany_cond_N is a boolean scalar; referenced in a code block (if/loop/interstate condition) it's the bare
        // name -- only a memlet subset needs the [0]/(0,0,1) index (handled by the reduce node's output memlet via
        // Memlet.from_array).
        n.condition = allanyScalar;
      } else {
        n.condition = buildBoolExpr(ifOp.getCondition(), 0);
        // Walks the condition's IR for array-element reads -- same as the fir.if handler above and the scf.if handler
        // below; without this the emitter has no per-occurrence access info to lift array-read conditions through the
        // tasklet path.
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
      continue;
    }
    if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      if (isOptionalPresentSelect(ifOp)) continue;  // dead optional-present marshalling select
      if (spliceConstantBranch(ifOp, nodes)) continue;
      ASTNode n;
      n.kind = "conditional";
      // Materialises SUM/MINVAL/MAXVAL/PRODUCT sub-terms of the condition into scalar transients via Reduce lib-nodes
      // before the branch; the condition then reads the scalars instead of inline-unrolling.
      materialiseCondReductions(ifOp.getCondition(), nodes);
      std::string const allanyScalar = tryMaterialiseAllAnyCond(ifOp.getCondition(), nodes);
      if (!allanyScalar.empty()) {
        // Bare boolean scalar -- see the ``fir.if`` branch above.
        n.condition = allanyScalar;
      } else {
        n.condition = buildBoolExpr(ifOp.getCondition(), 0);
        // Same array-read collection as the ``fir.if`` branch above.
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
      // Top-level fir.store is Flang's lowering for lifted DO/DO-WHILE init and internal scratch counters; emitted as a
      // plain scalar assign. Regular fir.do_loop IV stores never reach here (handled by the do-loop handler via
      // init_expr/update_expr).
      rejectElementPointerComponentRebind(st);
      auto memref = st.getMemref();
      auto target = traceToDecl(memref);
      if (target.empty())
        if (auto* md = memref.getDefiningOp())
          if (mlir::isa<fir::AllocaOp>(md)) target = allocaSynthName(memref);
      if (target.empty()) continue;
      // Drops stores whose RHS is a recognised FFTW3 fftw_plan_dft_* call -- the opaque TYPE(C_PTR) plan is consumed by
      // the matching execute_dft recognition, so the statement has no observable side effect in the SDFG.
      if (auto* def = st.getValue().getDefiningOp())
        if (auto src_call = mlir::dyn_cast<fir::CallOp>(def))
          if (auto ref = src_call.getCallee()) {
            std::string s;
            llvm::raw_string_ostream os(s);
            ref->print(os);
            if (!fftw3CalleeTag(s).empty()) continue;
          }
      auto expr = buildExpr(st.getValue(), 0);
      // Drops stores with unresolvable RHS -- see note in walkSCFBeforeRegion's fir.store handler.
      if (expr == "?") continue;
      ASTNode a;
      a.kind = "assign";
      a.target = target;
      a.expr = expr;
      a.target_is_array = false;
      // Collects the stored value's array-element reads for a value-by-reference associate store
      // (RewriteSequenceAssociation/ExpandVectorSubscriptGather synthesise a __assoc_scalar alloca + fir.store reaching
      // here). buildExpr renders an array-ELEMENT read as the bare parent name by design; without these reads the
      // element leaks as a bare pointer (QE paw_newdxx Gate H). Scoped to __assoc_scalar targets so it doesn't perturb
      // other stores (e.g. prhoc_d's pointer-rebind).
      if (target.find("assoc_scalar") != std::string::npos) collectReadAccesses(st.getValue(), a.accesses, 0);
      nodes.push_back(std::move(a));
      continue;
    }
    // hlfir.where/hlfir.forall carry assignments in nested regions this walker never recurses into; a bare
    // hlfir.region_assign is the masked/forall element assign itself (the vector-subscript SCATTER form is rewritten to
    // an explicit DO loop before AST extraction, so reaching here is genuinely unhandled). Falling through would
    // silently drop the assignment and miscompile with no error (verified: WHERE builds a zero-tasklet SDFG) -- throw
    // instead. Deliberately narrow: other unhandled ops (pure-value, declares, destroy, terminators, already-consumed)
    // keep falling through silently.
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
      std::string locStr;
      llvm::raw_string_ostream locOS(locStr);
      op.getLoc().print(locOS);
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
  // Fresh synthetic-name counters/maps per module so two consecutive extractAST calls don't interleave __sc_5/__al_2
  // across unrelated SDFGs.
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
  // Defensive: kBoolExprNoSubscripts / kForceSubscripts / indexStack() should be clean at module-walk start; a
  // previous extractAST aborted mid-walk (exception) could leave stale entries across tests in the same worker.
  kBoolExprNoSubscripts = false;
  kForceSubscripts = false;
  indexStack().clear();

  // Reseeds per-thread extraction state; without this, calling extractAST standalone or on a different module than the
  // prior extractVariables would leak stale kEntryScope/kShortNameCollisions. Shares the same helper extractVariables
  // uses so the two paths can't drift.
  prepareExtractionState(module, entry_symbol);
  kAllocSitesIndex = buildAllocSitesIndex(module);

  std::vector<ASTNode> result;
  module.walk([&](mlir::func::FuncOp func) {
    if (!result.empty()) return;  // first PUBLIC func only
    // Skips private siblings: set-entry mangles every other function private, and after fir-polymorphic-op resolves a
    // dispatch the callee survives as private -- walking its body would shadow the real entry's AST if it appears
    // earlier in module order.
    if (func.isPrivate()) return;
    if (!func.getBody().empty()) result = buildAST(func.getBody().front());
  });

  // Prepends one symbol_init node per registered position symbol (interstate-edge load <symbol>=<array>[idx-1] ahead of
  // the body; sorted by name for determinism), and one <arr>_allocated=0 init per allocatable so ALLOCATED(arr) reads
  // before the first ALLOCATE return 0 instead of DaCe's uninitialised value.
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
      // Skips allocatables with neither ALLOCATE writes nor ALLOCATED(...) reads -- the tracker would be dead weight
      // (Phase H); needsAllocatedTracker keys on the declare's full uniq_name.
      if (!needsAllocatedTracker(op.getUniqName().str(), module, &allocIdx, &readerNames)) return;
      // A module-global allocatable read via ALLOCATED(...) but never allocated in-kernel gets its state from the
      // caller -- forcing 0 here would fold the kernel's branch regardless of host state, so leave it a free input
      // symbol (see _build_symbol_assigns). A global the kernel DOES allocate itself has an ALLOCATE site and keeps the
      // 0 init below.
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
      // Back-compat scalar mirror for any reader still keying on it.
      init.loop_lower = init.pos_indices.empty() ? 0 : init.pos_indices.front();
      initNodes.push_back(std::move(init));
    }
    initNodes.insert(initNodes.end(), result.begin(), result.end());
    result = std::move(initNodes);
  }
  // Every lazily-registered side-effecting index_switch result read must have been materialised by the statement
  // walk. A leftover means a read synth with NO defining assignment -- fail loudly instead of emitting a read of an
  // uninitialised synthetic scalar.
  if (!kPendingSwitchResults.empty()) {
    std::string msg = "extractAST: " + std::to_string(kPendingSwitchResults.size()) +
                      " side-effecting scf.index_switch op(s) had results read in expressions but were never "
                      "statement-walked -- the __sc_<id> synth they read would be unassigned:";
    for (auto* op : kPendingSwitchResults) {
      std::string loc;
      llvm::raw_string_ostream os(loc);
      op->getLoc().print(os);
      msg += "\n  " + loc;
    }
    throw std::runtime_error(msg);
  }
  return result;
}

// Name of the synth scalar carrying an scf.index_switch's selector value; traces (through index_cast/convert) back to
// the scf.while result scf.condition carried out (the loop's exit reason), whose synth scalar the scf.condition handler
// assigns each iteration.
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
  // A while-carried exit reason is already stored into its synth by the scf.condition capture (lives in kScfValueMap)
  // -- keep rendering it as that synth scalar. A plain SELECT CASE selector (not captured) renders its real host-bound
  // expression instead, so case conditions don't read an unbacked __sc_N that nothing ever assigns.
  if (kScfValueMap.contains(v)) return scfSynthName(v);
  std::string e = buildExpr(v, 0);
  if (!e.empty() && e != "?") return e;
  return scfSynthName(v);  // last-resort: preserves the prior unbacked-synth behaviour
}

static std::vector<ASTNode> buildIndexSwitchNodes(mlir::scf::IndexSwitchOp sw) {
  kPendingSwitchResults.erase(sw.getOperation());  // materialised: any lazily-registered result reads now have defs
  std::string const val = scfSwitchValueName(sw.getArg());
  auto cases = sw.getCases();  // ArrayRef<int64_t>: one selector value per case

  // A value-producing index_switch (the CFG structurizer's representation of a merge with >1 diverging live-out) yields
  // per case/default. Mirror buildScfIfAsConditional: append one scalar_assign per result from the region's scf.yield
  // into the __sc_<id> synth space, so downstream reads of a switch result resolve via buildExpr's kScfValueMap lookup
  // instead of falling to the unhandled-op "?".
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

  // Innermost else == the default region's body.
  std::vector<ASTNode> chain;
  if (!sw.getDefaultRegion().empty()) {
    chain = buildAST(sw.getDefaultRegion().front());
    appendResultAssigns(sw.getDefaultRegion(), chain);
  }
  // Wraps each case (last first) as if (selector == case_i) {body} else {chain-so-far} so the per-exit side-effects
  // run.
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
