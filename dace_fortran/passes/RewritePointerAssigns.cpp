// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces every access through a rebound Fortran POINTER by a designate on its TARGET parent.
// Assumes distinct names never alias, which Fortran does not guarantee.

#include <cstdint>
#include <optional>

#include "bridge/trace_utils.h"  // kCallerDeallocationsAttr
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"
#include "passes/subscript_snapshot.h"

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

/// ``value`` for an op built by ``b``.  A subscript computed under the IF of the pointer assignment does not reach an
/// access under the same condition written separately: the ops behind it are cloned there.
mlir::Value reaching(mlir::OpBuilder& b, mlir::Value value) {
  mlir::Operation* const def = value.getDefiningOp();
  if (!def || mlir::DominanceInfo().properlyDominates(def, &*b.getInsertionPoint())) return value;
  mlir::IRMapping map;
  for (mlir::Value const operand : def->getOperands()) map.map(operand, reaching(b, operand));
  return b.clone(*def, map)->getResult(mlir::cast<mlir::OpResult>(value).getResultNumber());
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
        next.push_back(rebase(cur[accessCursor], reaching(b, indices[cursor])));
        cursor += 3;
        ++accessCursor;
      } else {
        if (cursor >= indices.size()) return false;
        next.push_back(toIndexValue(b, loc, reaching(b, indices[cursor])));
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

// ``IF (c) p => a``: a pointer assignment that not every later access runs through.

/// True when some call of the function skips ``op``.
bool runsOnSomePathsOnly(mlir::Operation* op) {
  mlir::Operation* top = op;
  for (auto* up = op->getParentOp(); !mlir::isa<mlir::func::FuncOp>(up); top = up, up = up->getParentOp())
    if (mlir::isa<fir::IfOp, fir::DoLoopOp, fir::IterWhileOp>(up)) return true;
  auto func = mlir::cast<mlir::func::FuncOp>(top->getParentOp());
  mlir::PostDominanceInfo const post(func);
  return !post.postDominates(top->getBlock(), &func.getBody().front());
}

/// True when ``access`` can run after ``rebind``: later in the same block, in a block reachable from it, or in a loop
/// around both.  The other arm of an IF cannot.
bool mayRunAfter(mlir::Operation* access, mlir::Operation* rebind) {
  for (mlir::Operation* from = rebind; !mlir::isa<mlir::func::FuncOp>(from); from = from->getParentOp()) {
    if (mlir::Operation* to = from->getParentRegion()->findAncestorOpInRegion(*access)) {
      llvm::SmallPtrSet<mlir::Block*, 8> reached;
      llvm::SmallVector<mlir::Block*, 8> todo(from->getBlock()->getSuccessors());
      while (!todo.empty()) {
        mlir::Block* const block = todo.pop_back_val();
        if (reached.insert(block).second) llvm::append_range(todo, block->getSuccessors());
      }
      if (reached.contains(to->getBlock())) return true;
      if (to != from && to->getBlock() == from->getBlock() && from->isBeforeInBlock(to)) return true;
    }
    mlir::Operation* const parent = from->getParentOp();
    if (mlir::isa<fir::DoLoopOp, fir::IterWhileOp>(parent) && parent->isAncestor(access)) return true;
  }
  return false;
}

// ``comp%p => target``: the association of a pointer component lives in its struct.  The reads are found through every
// declare of the struct's storage, inlined dummies included.  The slot then becomes a local pointer variable, which the
// declare path lowers.  An assignment disappears only when every read is accounted for.

/// A variable and the steps from it: ``%name`` a component, ``*`` a descriptor load, ``()`` an array element.
struct SlotPath {
  mlir::Value root;        // alloca, allocmem or entry argument, null for a module variable
  llvm::StringRef global;  // the module variable
  llvm::SmallVector<std::string, 4> steps;
};

std::optional<SlotPath> slotPath(mlir::Value v) {
  SlotPath path;
  for (int depth = 0; depth < 128 && v; ++depth) {
    mlir::Operation* const def = v.getDefiningOp();
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(v)) {
      if (!mlir::isa<mlir::func::FuncOp>(argument.getOwner()->getParentOp())) return std::nullopt;
      path.root = v;
    } else if (auto address = mlir::dyn_cast<fir::AddrOfOp>(def)) {
      path.global = address.getSymbol().getRootReference().getValue();
    } else if (mlir::isa<fir::AllocaOp, fir::AllocMemOp>(def)) {
      path.root = v;
    } else {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
        if (!dg.getIndices().empty()) path.steps.emplace_back("()");
        if (auto component = dg.getComponent()) path.steps.push_back("%" + component->getValue().str());
      } else if (mlir::isa<fir::LoadOp>(def)) {
        path.steps.emplace_back("*");
      } else if (!mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::ReboxOp, fir::EmboxOp>(def)) {
        return std::nullopt;
      }
      v = def->getOperand(0);
      continue;
    }
    std::reverse(path.steps.begin(), path.steps.end());
    return path;
  }
  return std::nullopt;
}

/// The path of ``ref`` when it is a POINTER component of one variable, with no array element on the way.
std::optional<SlotPath> componentSlotPath(mlir::Value ref) {
  auto box = mlir::dyn_cast_or_null<fir::BaseBoxType>(fir::dyn_cast_ptrEleTy(ref.getType()));
  if (!box || !mlir::isa<fir::PointerType>(box.getEleTy())) return std::nullopt;
  auto path = slotPath(ref);
  if (!path || path->steps.empty() || path->steps.back()[0] != '%' || llvm::is_contained(path->steps, "()"))
    return std::nullopt;
  return path;
}

/// Every use of the storage at a path.  ``unseen`` are the operands through which it is reached in a way the walk
/// cannot follow: a call, a whole-struct assignment, its address kept in a pointer.
struct StorageUses {
  llvm::SmallVector<fir::LoadOp, 8> reads;
  llvm::SmallVector<fir::StoreOp, 4> rebinds, nullifies;
  llvm::SmallVector<mlir::OpOperand*, 4> unseen;
};

StorageUses storageUses(mlir::func::FuncOp func, const SlotPath& path) {
  llvm::SmallVector<std::pair<mlir::Value, unsigned>, 32> todo;
  if (path.root)
    todo.emplace_back(path.root, 0);
  else
    func.walk([&](fir::AddrOfOp address) {
      if (address.getSymbol().getRootReference().getValue() == path.global) todo.emplace_back(address.getResult(), 0);
    });
  StorageUses uses;
  while (!todo.empty()) {
    auto const [value, at] = todo.pop_back_val();
    llvm::StringRef const step = at < path.steps.size() ? llvm::StringRef(path.steps[at]) : llvm::StringRef();
    for (mlir::OpOperand& use : value.getUses()) {
      mlir::Operation* const user = use.getOwner();
      auto const follow = [&, user](unsigned next) {
        for (mlir::Value const result : user->getResults()) todo.emplace_back(result, next);
      };
      auto store = mlir::dyn_cast<fir::StoreOp>(user);
      auto call = mlir::dyn_cast<fir::CallOp>(user);
      if (mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::ReboxOp, fir::EmboxOp>(user) &&
          use.getOperandNumber() == 0) {
        follow(at);
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user); dg && use.getOperandNumber() == 0) {
        auto component = dg.getComponent();
        if (!component)
          follow(at);
        else if (!step.empty() && step.drop_front() == component->getValue() && step.front() == '%') {
          if (dg.getIndices().empty())
            follow(at + 1);
          else
            uses.unseen.push_back(&use);
        }
      } else if (auto load = mlir::dyn_cast<fir::LoadOp>(user)) {
        if (step.empty())
          uses.reads.push_back(load);
        else if (step == "*")
          follow(at + 1);
        else
          uses.unseen.push_back(&use);
      } else if (store && use.getOperandNumber() == 1) {
        // A write into an enclosing variable reads nothing.
        if (step.empty()) (isNullifyStore(store) ? uses.nullifies : uses.rebinds).push_back(store);
      } else if (!mlir::isa<fir::BoxDimsOp>(user) &&
                 !(call && call.getCallee() &&
                   (call.getCallee()->getRootReference().getValue().starts_with("_FortranAInitialize") ||
                    call.getCallee()->getRootReference().getValue().starts_with("_FortranADestroy")))) {
        uses.unseen.push_back(&use);
      }
    }
  }
  return uses;
}

/// True when ``later``, evaluated before ``at``, has the value of ``earlier``: the same SSA value, or computed the same
/// way from variables that nothing writes in between.
bool sameCondition(mlir::Value earlier, mlir::Value later, mlir::Operation* at) {
  if (earlier == later) return true;
  mlir::Operation* const a = earlier.getDefiningOp();
  mlir::Operation* const b = later.getDefiningOp();
  if (!a || !b || a->getName() != b->getName()) return false;
  if (auto load = mlir::dyn_cast<fir::LoadOp>(a)) {
    auto x = slotPath(load.getMemref());
    auto y = slotPath(mlir::cast<fir::LoadOp>(b).getMemref());
    if (!x || !y || !x->steps.empty() || !y->steps.empty() || x->root != y->root || x->global != y->global)
      return false;
    StorageUses const uses = storageUses(a->getParentOfType<mlir::func::FuncOp>(), *x);
    auto const between = [&](mlir::Operation* write) { return mayRunAfter(write, a) && mayRunAfter(at, write); };
    return llvm::none_of(uses.rebinds, between) && llvm::none_of(uses.nullifies, between) &&
           llvm::none_of(uses.unseen, [&](mlir::OpOperand* use) {
             bool const onlyRead = mlir::isa<hlfir::AssignOp>(use->getOwner()) && use->getOperandNumber() == 0;
             return !onlyRead && between(use->getOwner());
           });
  }
  if (!mlir::isMemoryEffectFree(a) || a->getNumOperands() != b->getNumOperands() ||
      a->getResultTypes() != b->getResultTypes() || a->getAttrDictionary() != b->getAttrDictionary() ||
      a->getPropertiesAsAttribute() != b->getPropertiesAsAttribute())
    return false;
  for (auto [x, y] : llvm::zip_equal(a->getOperands(), b->getOperands()))
    if (!sameCondition(x, y, at)) return false;
  return true;
}

/// True when ``write`` has run whenever ``read`` runs.  Either it dominates the read, or each IF around ``write`` alone
/// has a counterpart around ``read``: same condition, same arm.
bool runsBefore(const mlir::DominanceInfo& dom, mlir::Operation* write, mlir::Operation* read) {
  if (dom.dominates(write, read)) return true;
  mlir::Operation* outer = write;
  for (mlir::Operation* up = write->getParentOp(); !mlir::isa<mlir::func::FuncOp>(up) && !up->isAncestor(read);
       up = up->getParentOp()) {
    auto branch = mlir::dyn_cast<fir::IfOp>(up);
    if (!branch) return false;
    bool const thenArm = branch.getThenRegion().isAncestor(outer->getParentRegion());
    bool matched = false;
    for (auto other = read->getParentOfType<fir::IfOp>(); other && !matched;
         other = other->getParentOfType<fir::IfOp>())
      matched = (thenArm ? other.getThenRegion() : other.getElseRegion()).findAncestorOpInRegion(*read) &&
                sameCondition(branch.getCondition(), other.getCondition(), read);
    if (!matched) return false;
    outer = up;
  }
  return outer != write && dom.dominates(outer, read);
}

/// The line of ``op`` in the HLFIR, the callee's for inlined code.
unsigned sourceLine(mlir::Operation* op) {
  mlir::Location loc = op->getLoc();
  while (auto call = mlir::dyn_cast<mlir::CallSiteLoc>(loc)) loc = call.getCallee();
  auto file = mlir::dyn_cast<mlir::FileLineColLoc>(loc);
  return file ? file.getLine() : 0;
}

/// Erase ``op`` and the values only it used.  Variables stay.
void eraseWithDeadValues(mlir::Operation* op) {
  llvm::SmallVector<mlir::Value, 4> const operands(op->getOperands());
  op->erase();
  llvm::SmallPtrSet<mlir::Operation*, 4> seen;
  llvm::SmallVector<mlir::Operation*, 4> defs;
  for (mlir::Value const operand : operands)
    if (mlir::Operation* const def = operand.getDefiningOp(); def && seen.insert(def).second) defs.push_back(def);
  for (mlir::Operation* const def : defs)
    if (def->use_empty() && !mlir::isa<hlfir::DeclareOp, fir::AllocaOp, fir::AllocMemOp>(def)) eraseWithDeadValues(def);
}

/// Point ``operand`` at ``address``, dropping the old address if nothing else uses it.
void redirect(mlir::OpOperand& operand, mlir::Value address) {
  mlir::Operation* const old = operand.get().getDefiningOp<hlfir::DesignateOp>();
  operand.set(address);
  if (old && old->use_empty()) eraseWithDeadValues(old);
}

/// True for ``r(2)`` of a dummy array of records that was not split into its members: flattening splits it only when
/// the kernel also names a member directly (``r(1)%w``), and a rewritten ``q%w`` has no array to read otherwise.
bool isElementOfUnsplitRecordArray(hlfir::DesignateOp element, hlfir::DeclareOp array) {
  if (element.getComponent() || element.getIndices().empty() || llvm::is_contained(element.getIsTriplet(), true) ||
      !mlir::isa<mlir::BlockArgument>(array.getMemref()) || !recordRefOf(element.getResult().getType()))
    return false;
  std::string const members = array.getUniqName().str() + "_";
  return !array->getParentOfType<mlir::func::FuncOp>()
              .walk([&](hlfir::DeclareOp other) {
                return other.getUniqName().getValue().starts_with(members) ? mlir::WalkResult::interrupt()
                                                                           : mlir::WalkResult::advance();
              })
              .wasInterrupted();
}

/// Read: of one element (of the target, for a scalar pointer). Write: through the pointer. Status: ``associated(p)``.
/// Other: the pointer's value passed on, as a whole, a section or its bounds.
enum class AccessKind { Read, Write, Status, Other };

struct PointerAccess {
  AccessKind kind;
  mlir::Operation* address = nullptr;  // Read: the element ``hlfir.designate``, or the scalar's ``fir.box_addr``
  mlir::OpOperand* use = nullptr;      // Read: the operand that reads it
};

bool isPlainElementAddress(mlir::Operation* op, mlir::Value box) {
  mlir::Type type;
  if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op)) {
    if (dg.getMemref() != box || dg.getComponent() || dg.getIndices().empty() ||
        llvm::is_contained(dg.getIsTriplet(), true))
      return false;
    type = dg.getResult().getType();
  } else if (auto address = mlir::dyn_cast<fir::BoxAddrOp>(op)) {
    type = address.getType();
  } else {
    return false;
  }
  mlir::Type const element = fir::dyn_cast_ptrEleTy(type);
  return element && fir::isa_trivial(element) && !mlir::isa<fir::CharacterType>(element);
}

/// ``associated(p)`` on the value ``load`` read from a pointer.
bool isStatusQuery(fir::LoadOp load) {
  return llvm::any_of(load->getUsers(), [](mlir::Operation* user) {
    return mlir::isa<fir::BoxAddrOp>(user) && llvm::any_of(user->getResult(0).getUsers(), [](mlir::Operation* by) {
             return mlir::isa<fir::ConvertOp>(by) && llvm::all_of(by->getUsers(), llvm::IsaPred<mlir::arith::CmpIOp>);
           });
  });
}

/// The pointer whose association ``st`` takes (``p => q``, ``p => s%w``), null for any other target.  Lowered as it
/// stands the store copies the data.
mlir::Value copiedSlot(fir::StoreOp st) {
  mlir::Value value = st.getValue();
  while (auto rebox = value.getDefiningOp<fir::ReboxOp>()) {
    if (rebox.getShape() || rebox.getSlice()) return {};
    value = rebox.getBox();
  }
  auto load = value.getDefiningOp<fir::LoadOp>();
  if (!load || load.getMemref().getType() != st.getMemref().getType()) return {};
  mlir::Value const slot = load.getMemref();
  if (auto decl = slot.getDefiningOp<hlfir::DeclareOp>()) return isPointerDecl(decl) ? slot : mlir::Value{};
  auto member = slot.getDefiningOp<hlfir::DesignateOp>();
  return member && member.getComponent() ? slot : mlir::Value{};
}

/// Point ``loads`` at ``slot``, the pointer whose association ``copy`` takes, so that writes reach its target.  False,
/// with nothing changed, when that pointer may not hold the association at one of them.
bool redirectToSlot(fir::StoreOp copy, mlir::Value slot, llvm::ArrayRef<fir::LoadOp> loads) {
  auto const path = slotPath(slot);
  auto const own = slotPath(copy.getMemref());
  if (!path || !own) return false;
  // ``p => p%next``: the right-hand side is reached through ``p`` itself.
  if (own->steps.empty() && own->root == path->root && own->global == path->global) return false;
  StorageUses const uses = storageUses(copy->getParentOfType<mlir::func::FuncOp>(), *path);
  auto const spoils = [&](mlir::Operation* change) {
    // A change earlier in the copy's block is followed by the copy on every way to a read.
    if (change->getBlock() == copy->getBlock() && change->isBeforeInBlock(copy)) return false;
    return mayRunAfter(change, copy) && llvm::any_of(loads, [&](fir::LoadOp ld) { return mayRunAfter(ld, change); });
  };
  // A procedure given the enclosing struct, and not the pointer itself, is taken to leave its members associated:
  // QE passes ``dfftt`` to the FFT and reads ``dfftt%nl_d`` through a pointer afterwards.
  auto const unseen = [&](mlir::OpOperand* use) {
    mlir::Value value = use->get();
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return (!mlir::isa<fir::CallOp>(use->getOwner()) || value.getType() == slot.getType()) && spoils(use->getOwner());
  };
  if (llvm::any_of(uses.rebinds, spoils) || llvm::any_of(uses.nullifies, spoils) || llvm::any_of(uses.unseen, unseen))
    return false;

  mlir::DominanceInfo const dom;
  auto member = slot.getDefiningOp<hlfir::DesignateOp>();
  auto const reaches = [&](fir::LoadOp ld) {
    return ld.getMemref().getType() == slot.getType() &&
           (dom.dominates(slot, ld.getOperation()) ||
            (member &&
             llvm::all_of(member->getOperands(), [&](mlir::Value v) { return dom.dominates(v, ld.getOperation()); })));
  };
  if (!llvm::all_of(loads, reaches)) return false;
  for (fir::LoadOp ld : loads) {
    mlir::Value const at =
        dom.dominates(slot, ld.getOperation()) ? slot : mlir::OpBuilder(ld).clone(*member.getOperation())->getResult(0);
    redirect(ld->getOpOperand(0), at);
  }
  return true;
}

/// ``p => q`` on a pointer variable that is not an inlined callee's dummy.
bool copiesAnAssociation(hlfir::DeclareOp decl) {
  mlir::Value storage = decl.getMemref();
  while (auto convert = storage.getDefiningOp<fir::ConvertOp>()) storage = convert.getValue();
  if (auto base = storage.getDefiningOp<hlfir::DeclareOp>(); base && isPointerDecl(base)) return false;
  return llvm::any_of(decl.getResult(0).getUsers(), [](mlir::Operation* user) {
    auto st = mlir::dyn_cast<fir::StoreOp>(user);
    return st && copiedSlot(st);
  });
}

/// Sort what uses the value ``load`` read from a pointer.
void classifyAccesses(fir::LoadOp load, llvm::SmallVectorImpl<PointerAccess>& out) {
  auto const assignedTo = [](mlir::OpOperand& use) {
    return mlir::isa<hlfir::AssignOp, fir::StoreOp>(use.getOwner()) && use.getOperandNumber() == 1;
  };
  mlir::Value const box = load.getResult();
  for (mlir::OpOperand& use : box.getUses()) {
    mlir::Operation* const user = use.getOwner();
    if (!isPlainElementAddress(user, box)) {
      // ``p = x`` and ``p(:) = x``
      bool written = assignedTo(use);
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user))
        written = llvm::any_of(dg.getResult().getUses(), assignedTo);
      out.push_back({written ? AccessKind::Write : AccessKind::Other});
      continue;
    }
    for (mlir::OpOperand& at : user->getResult(0).getUses()) {
      mlir::Operation* const by = at.getOwner();
      auto const convert = mlir::dyn_cast<fir::ConvertOp>(by);
      if (mlir::isa<fir::LoadOp>(by) || (mlir::isa<hlfir::AssignOp>(by) && at.getOperandNumber() == 0))
        out.push_back({AccessKind::Read, user, &at});
      else if (assignedTo(at))
        out.push_back({AccessKind::Write});
      else if (convert && mlir::isa<fir::BoxAddrOp>(user) &&
               llvm::all_of(convert->getUsers(), [](mlir::Operation* u) { return mlir::isa<mlir::arith::CmpIOp>(u); }))
        out.push_back({AccessKind::Status});
      else
        out.push_back({AccessKind::Other});
    }
  }
}

/// Set on a local pointer that stands for a pointer component, or for a pointer variable from its assignment on:
/// its name for the messages.  Every access through it is proved to run after the assignment.
constexpr llvm::StringLiteral kSourceNameAttr = "hlfir_bridge.source_name";

/// The Fortran name in a uniq name.  A flattened member has no ``E`` scope in its name.
llvm::StringRef shortName(llvm::StringRef uniq) { return uniq.contains('E') ? uniq.rsplit('E').second : uniq; }

llvm::StringRef variableName(hlfir::DeclareOp decl) {
  if (auto component = decl->getAttrOfType<mlir::StringAttr>(kSourceNameAttr)) return component.getValue();
  return shortName(decl.getUniqName().getValue());
}

/// The mangled name of a variable, the source name of a component.
std::string messageName(hlfir::DeclareOp decl) {
  if (auto component = decl->getAttrOfType<mlir::StringAttr>(kSourceNameAttr)) return component.getValue().str();
  return decl.getUniqName().str();
}

/// True when the caller sees the pointer's association: a dummy of the kernel, or a module variable.
bool callerSeesAssociation(hlfir::DeclareOp decl) {
  mlir::Value const storage = decl.getMemref();
  if (mlir::isa<mlir::BlockArgument>(storage)) return true;
  auto address = storage.getDefiningOp<fir::AddrOfOp>();
  // ``_QM<module>E<name>``; a procedure's saved variable has an ``F`` scope before the ``E``.
  return address && !address.getSymbol().getRootReference().getValue().rsplit('E').first.contains('F');
}

/// True when the pointer can have a target the rebind under the condition does not replace: what the caller or the
/// module associated, or what a callee did.
bool hasOtherTarget(hlfir::DeclareOp decl) {
  if (!mlir::isa_and_nonnull<fir::AllocaOp>(decl.getMemref().getDefiningOp())) return callerSeesAssociation(decl);
  return llvm::any_of(decl->getResults(), [](mlir::Value result) {
    return llvm::any_of(result.getUsers(), [](mlir::Operation* u) { return !mlir::isa<fir::LoadOp, fir::StoreOp>(u); });
  });
}

/// A new variable of ``func`` named ``stem``, or ``stem`` and a number.
hlfir::DeclareOp localVariable(mlir::func::FuncOp func, llvm::StringRef stem, mlir::Location loc, mlir::Type type,
                               fir::FortranVariableFlagsAttr flags = {}) {
  llvm::StringSet<> taken;
  func.walk([&](hlfir::DeclareOp other) { taken.insert(shortName(other.getUniqName())); });
  std::string name = stem.str();
  for (unsigned n = 1; taken.contains(llvm::StringRef(name).rsplit('E').second); ++n)
    name = stem.str() + std::to_string(n);
  mlir::OpBuilder b(func.getContext());
  b.setInsertionPointToStart(&func.getBody().front());
  auto alloca = b.create<fir::AllocaOp>(loc, type);
  return hlfir_bridge::createDeclare(b, loc, alloca.getType(), alloca.getType(), alloca, {}, {}, b.getStringAttr(name),
                                     flags);
}

/// Add to the reasons for which the bindings refuse the kernel.  A direct ``sdfg()`` call is not affected.
void refuseBinding(mlir::ModuleOp module, llvm::StringRef reason) {
  llvm::SmallVector<mlir::Attribute, 4> reasons;
  if (auto old = module->getAttrOfType<mlir::ArrayAttr>(hlfir_bridge::kCallerDeallocationsAttr))
    llvm::append_range(reasons, old);
  reasons.push_back(mlir::StringAttr::get(module.getContext(), reason));
  module->setAttr(hlfir_bridge::kCallerDeallocationsAttr, mlir::ArrayAttr::get(module.getContext(), reasons));
}

// ``associated(p)``: the bridge renders it as ``<p>_allocated``, which only ALLOCATE and DEALLOCATE set.  The queries
// of a pointer the kernel assigns or nullifies are answered here.

/// What ``associated`` answers at one place: a constant, the status of ``ask`` (a pointer or allocatable the kernel
/// does not assign), or what the caller gave the pointer itself (``Keep``).
struct Association {
  enum Kind { Associated, Disassociated, Keep, Ask, Unknown };
  Kind kind;
  mlir::Value ask = {};
  mlir::Operation* nullify = nullptr;  // Unknown: a ``nullify`` that may have run
};

/// What the pointer assignment ``st`` gives: ``Ask`` names the pointer or allocatable on its right-hand side.
Association assignedBy(fir::StoreOp st) {
  if (isNullifyStore(st)) return {Association::Disassociated};
  mlir::Value value = st.getValue();
  while (mlir::Operation* const def = value.getDefiningOp()) {
    if (auto load = mlir::dyn_cast<fir::LoadOp>(def)) {
      if (mlir::isa<fir::BaseBoxType>(load.getType())) return {Association::Ask, load.getMemref()};
      return {Association::Unknown};
    }
    if (mlir::isa<hlfir::DeclareOp, hlfir::DesignateOp, fir::AllocMemOp, fir::AllocaOp, fir::AddrOfOp>(def))
      return {Association::Associated};
    if (!mlir::isa<fir::ConvertOp, fir::EmboxOp, fir::ReboxOp, fir::BoxAddrOp>(def)) return {Association::Unknown};
    value = def->getOperand(0);
  }
  return {Association::Associated};
}

/// A store of a null descriptor that ``DEALLOCATE`` made.
bool isDeallocation(fir::StoreOp st) {
  for (mlir::Operation* op = st->getPrevNode(); op && !mlir::isa<fir::StoreOp, fir::CallOp>(op); op = op->getPrevNode())
    if (mlir::isa<fir::FreeMemOp>(op)) return true;
  return false;
}

/// ``nullify(p)`` and ``p => null()``, against the store that opens the life of a local pointer or ends ``DEALLOCATE``.
bool isNullifyStatement(fir::StoreOp st) {
  return !st.getMemref().getDefiningOp<fir::AllocaOp>() && !isDeallocation(st);
}

/// The null descriptor ``ALLOCATE`` of a pointer stores ahead of its runtime calls.
bool opensAllocation(fir::StoreOp st) {
  auto const taken = [&](mlir::Value value) {
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return value == st.getMemref();
  };
  for (mlir::Operation* op = st->getNextNode(); op; op = op->getNextNode()) {
    if (auto next = mlir::dyn_cast<fir::StoreOp>(op); next && next.getMemref() == st.getMemref()) break;
    if (auto call = mlir::dyn_cast<fir::CallOp>(op); call && llvm::any_of(call.getArgs(), taken))
      return call.getCallee() && call.getCallee()->getRootReference().getValue().starts_with("_FortranAPointer");
  }
  return false;
}

/// Drop every ``nullify(p)`` and ``p => null()``.  A nullify writes no data and every ``associated`` it decides is
/// answered, while the bridge would lower the store as ``p = 0`` into the target or into the caller's storage.  A
/// caller's pointer keeps the association it came in with, as no new association is handed back.
void eraseNullifyStatements(mlir::ModuleOp module) {
  llvm::SmallVector<fir::StoreOp, 8> statements;
  module.walk([&](fir::StoreOp st) {
    auto box = mlir::dyn_cast<fir::BaseBoxType>(fir::unwrapRefType(st.getMemref().getType()));
    if (box && mlir::isa<fir::PointerType>(box.getEleTy()) && isNullifyStore(st) && isNullifyStatement(st) &&
        !opensAllocation(st))
      statements.push_back(st);
  });
  for (fir::StoreOp st : statements) eraseWithDeadValues(st);
}

/// True when a use ``storageUses`` cannot follow may give the pointer at ``slot`` another association.  A procedure
/// given the enclosing struct, and not the pointer itself, is taken to leave its members associated, as
/// ``redirectToSlot`` does.
bool mayReassociate(mlir::OpOperand* use, mlir::Value slot) {
  mlir::Operation* const owner = use->getOwner();
  if (mlir::isa<hlfir::AssignOp>(owner)) return use->getOperandNumber() == 1;
  if (auto kept = mlir::dyn_cast<fir::StoreOp>(owner))
    return llvm::any_of(kept.getMemref().getUsers(), llvm::IsaPred<fir::LoadOp>);
  if (mlir::isa<fir::CallOp>(owner)) {
    mlir::Value value = use->get();
    while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
    return value.getType() == slot.getType();
  }
  return !mlir::isMemoryEffectFree(owner);
}

/// The path of a pointer whose association can be followed: a variable or a component, no array element on the way.
std::optional<SlotPath> statusPath(mlir::Value slot) {
  auto path = slotPath(slot);
  if (path && llvm::is_contained(path->steps, "()")) return std::nullopt;
  return path;
}

/// True when the pointer is the caller's: a dummy of the kernel or a module variable, or a component of either.
/// ``_QM<module>E<name>``; a procedure's saved variable has an ``F`` scope before the ``E``.
bool isCallers(const SlotPath& path) {
  return path.root ? mlir::isa<mlir::BlockArgument>(path.root) : !path.global.rsplit('E').first.contains('F');
}

/// True when ``value`` is the address of the pointer at ``path``.
bool isPointerAt(mlir::Value value, const SlotPath& path) {
  while (auto convert = value.getDefiningOp<fir::ConvertOp>()) value = convert.getValue();
  auto const named = statusPath(value);
  return named && named->root == path.root && named->global == path.global && named->steps == path.steps;
}

/// True when ``op`` is the runtime call ``_FortranAPointer<what>...`` on the pointer at ``path``.
bool isPointerRuntimeCall(mlir::Operation* op, llvm::StringRef what, const SlotPath& path) {
  auto call = mlir::dyn_cast<fir::CallOp>(op);
  if (!call || !call.getCallee() || call.getArgs().empty()) return false;
  llvm::StringRef name = call.getCallee()->getRootReference().getValue();
  return name.consume_front("_FortranAPointer") && name.starts_with(what) && isPointerAt(call.getArgs().front(), path);
}

/// The load of the pointer at ``path`` that ``condition == holds`` asks about, and whether it then is associated.
std::optional<std::pair<fir::LoadOp, bool>> asksAssociation(mlir::Value condition, bool holds, const SlotPath& path) {
  mlir::Operation* const def = condition.getDefiningOp();
  if (!def) return std::nullopt;
  if (auto convert = mlir::dyn_cast<fir::ConvertOp>(def)) return asksAssociation(convert.getValue(), holds, path);
  if (auto flip = mlir::dyn_cast<mlir::arith::XOrIOp>(def)) {
    if (!mlir::matchPattern(flip.getRhs(), mlir::m_One())) return std::nullopt;
    return asksAssociation(flip.getLhs(), !holds, path);
  }
  // A true ``.AND.`` and a false ``.OR.`` tell what each operand is.
  if (mlir::isa<mlir::arith::AndIOp, mlir::arith::OrIOp>(def)) {
    if (mlir::isa<mlir::arith::AndIOp>(def) == holds)
      for (mlir::Value const operand : def->getOperands())
        if (auto asked = asksAssociation(operand, holds, path)) return asked;
    return std::nullopt;
  }
  auto compare = mlir::dyn_cast<mlir::arith::CmpIOp>(def);
  if (!compare || !mlir::matchPattern(compare.getRhs(), mlir::m_Zero())) return std::nullopt;
  auto const predicate = compare.getPredicate();
  if (predicate != mlir::arith::CmpIPredicate::ne && predicate != mlir::arith::CmpIPredicate::eq) return std::nullopt;
  mlir::Value address = compare.getLhs();
  while (auto convert = address.getDefiningOp<fir::ConvertOp>()) address = convert.getValue();
  auto of = address.getDefiningOp<fir::BoxAddrOp>();
  auto load = of ? of.getVal().getDefiningOp<fir::LoadOp>() : fir::LoadOp{};
  if (!load || !isPointerAt(load.getMemref(), path)) return std::nullopt;
  return std::make_pair(load, (predicate == mlir::arith::CmpIPredicate::ne) == holds);
}

/// The condition and arms of a structured IF: ``fir.if``, or the ``scf.if`` an early ``RETURN`` is structurized into.
struct Branch {
  mlir::Value condition;
  mlir::Region* whenTrue;
  mlir::Region* whenFalse;
};

bool isLoop(mlir::Operation* op) {
  return mlir::isa<fir::DoLoopOp, fir::IterWhileOp, mlir::scf::ForOp, mlir::scf::WhileOp>(op);
}

std::optional<Branch> branchOf(mlir::Operation* op) {
  if (auto branch = mlir::dyn_cast<fir::IfOp>(op))
    return Branch{branch.getCondition(), &branch.getThenRegion(), &branch.getElseRegion()};
  if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
    return Branch{branch.getCondition(), &branch.getThenRegion(), &branch.getElseRegion()};
  return std::nullopt;
}

/// The IF that leaves the pointer at ``path`` associated: ``allocation`` is in its ``.NOT. ASSOCIATED`` arm, the other
/// arm has it associated, and nothing else in the IF changes it.  Null when there is none.
mlir::Operation* guardOf(fir::CallOp allocation, const SlotPath& path) {
  mlir::Operation* const parent = allocation->getParentOp();
  auto const branch = branchOf(parent);
  if (!branch) return nullptr;
  bool const inTrue = branch->whenTrue == allocation->getParentRegion();
  auto const here = asksAssociation(branch->condition, inTrue, path);
  auto const there = asksAssociation(branch->condition, !inTrue, path);
  if (!here || here->second || !there || !there->second) return nullptr;
  bool const changedAgain =
      parent
          ->walk([&](mlir::Operation* op) {
            auto st = mlir::dyn_cast<fir::StoreOp>(op);
            auto call = mlir::dyn_cast<fir::CallOp>(op);
            bool const changes = (st && isPointerAt(st.getMemref(), path) && !opensAllocation(st)) ||
                                 (call && call != allocation && !isPointerRuntimeCall(op, "SetBounds", path) &&
                                  llvm::any_of(call.getArgs(), [&](mlir::Value v) { return isPointerAt(v, path); }));
            return changes ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
          })
          .wasInterrupted();
  return changedAgain ? nullptr : parent;
}

/// True when the SDFG does nothing in the arm of ``guard`` that holds ``allocation``: the runtime calls are dropped, so
/// a loop may take the arm again although the bridge does not see that the pointer is now associated.
bool onlyAllocates(mlir::Operation* guard, fir::CallOp allocation, const SlotPath& path) {
  return !allocation->getParentRegion()
              ->walk([&](mlir::Operation* op) {
                auto st = mlir::dyn_cast<fir::StoreOp>(op);
                bool const more = (st && !opensAllocation(st)) ||
                                  mlir::isa<hlfir::AssignOp, hlfir::CopyOutOp, fir::SaveResultOp>(op) ||
                                  (mlir::isa<fir::CallOp>(op) && !isPointerRuntimeCall(op, "SetBounds", path) &&
                                   !isPointerRuntimeCall(op, "Allocate", path));
                return more ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
              })
              .wasInterrupted();
}

/// The answer of ``associated`` for the pointer at ``slot`` when ``at`` runs.
Association associationAt(mlir::func::FuncOp func, mlir::Value slot, mlir::Operation* at, int depth = 0) {
  auto const path = statusPath(slot);
  if (!path || depth > 16) return {Association::Unknown};
  StorageUses const uses = storageUses(func, *path);
  // Only ALLOCATE and DEALLOCATE of an ALLOCATABLE: the bridge tracks those, and not the ones of a POINTER.
  auto const byAllocate = [](fir::StoreOp st) {
    auto embox = st.getValue().getDefiningOp<fir::EmboxOp>();
    return embox && embox.getMemref().getDefiningOp<fir::AllocMemOp>();
  };
  auto const allocates = [&](mlir::OpOperand* use) { return isPointerRuntimeCall(use->getOwner(), "Allocate", *path); };
  // The null descriptor an ``ALLOCATE`` stores ahead of its runtime calls is no ``nullify``.
  auto const nullifies = [](fir::StoreOp st) { return isNullifyStatement(st) && !opensAllocation(st); };
  if (llvm::all_of(uses.rebinds, byAllocate) && llvm::none_of(uses.nullifies, nullifies) &&
      llvm::none_of(uses.unseen, allocates))
    return {Association::Keep};

  llvm::SmallVector<std::pair<mlir::Operation*, Association>, 8> events;
  auto const add = [&](mlir::Operation* op, Association gives) {
    if (mayRunAfter(at, op)) events.emplace_back(op, gives);
  };
  for (fir::StoreOp st : uses.rebinds) add(st, assignedBy(st));
  for (fir::StoreOp st : uses.nullifies)
    if (!opensAllocation(st)) add(st, {Association::Disassociated, {}, isNullifyStatement(st) ? st : nullptr});
  for (mlir::OpOperand* const use : uses.unseen) {
    mlir::Operation* const user = use->getOwner();
    if (isPointerRuntimeCall(user, "SetBounds", *path)) continue;
    if (!allocates(use)) {
      if (mayReassociate(use, slot)) add(user, {Association::Unknown});
      continue;
    }
    auto allocation = mlir::cast<fir::CallOp>(user);
    mlir::Operation* const guard = guardOf(allocation, *path);
    if (!guard) {
      add(user, {Association::Associated});
      continue;
    }
    // The guard of a caller's pointer asking again, in a loop, when its arm does nothing in the SDFG.
    auto const branch = branchOf(guard);
    auto asked = asksAssociation(branch->condition, branch->whenTrue != allocation->getParentRegion(), *path);
    if (asked->first.getOperation() == at && isCallers(*path) && onlyAllocates(guard, allocation, *path)) continue;
    // Past the IF the pointer is associated, whichever arm ran.
    add(guard->isAncestor(at) ? user : guard, {Association::Associated});
  }
  // The caller, or the previous call for a saved pointer, set the association of what is not a local variable.
  if (events.empty())
    return {!path->root || mlir::isa<mlir::BlockArgument>(path->root) ? Association::Keep : Association::Disassociated};

  mlir::DominanceInfo const dom;
  auto const certain = [&](auto const& event) { return runsBefore(dom, event.first, at); };
  Association::Kind const first = events.front().second.kind;
  if ((first == Association::Associated || first == Association::Disassociated) && llvm::any_of(events, certain) &&
      llvm::all_of(events, [&](auto const& event) { return event.second.kind == first; }))
    return {first};
  auto const* const last = llvm::find_if(events, [&](auto const& event) {
    return certain(event) && llvm::none_of(events, [&](auto const& other) {
             return other.first != event.first && mayRunAfter(other.first, event.first);
           });
  });
  if (last == events.end()) {
    for (auto const& event : events)
      if (event.second.nullify) return {Association::Unknown, {}, event.second.nullify};
    return {Association::Unknown};
  }
  if (last->second.kind != Association::Ask) return last->second;

  // ``p => q``: what ``q`` had at the assignment.
  mlir::Value const source = last->second.ask;
  Association taken = associationAt(func, source, last->first, depth + 1);
  if (taken.kind == Association::Keep) taken = {Association::Ask, source};
  if (taken.kind != Association::Ask) return taken;
  auto const from = statusPath(taken.ask);
  if (!from) return {Association::Unknown};
  StorageUses const later = storageUses(func, *from);
  auto const between = [&](mlir::Operation* op) { return mayRunAfter(op, last->first) && mayRunAfter(at, op); };
  if (llvm::any_of(later.rebinds, between) || llvm::any_of(later.nullifies, between) ||
      llvm::any_of(later.unseen,
                   [&](mlir::OpOperand* use) { return mayReassociate(use, taken.ask) && between(use->getOwner()); }))
    return {Association::Unknown};
  return taken;
}

/// True when nothing depends on ``value``.  A stripped ``CALL finish`` leaves its IF behind with the character
/// temporaries of the call: nothing in it writes or calls.
bool decidesNothing(mlir::Value value) {
  return llvm::all_of(value.getUsers(), [](mlir::Operation* user) {
    if (auto branch = mlir::dyn_cast<fir::IfOp>(user))
      return branch->getNumResults() == 0 &&
             !branch
                  ->walk([](mlir::Operation* op) {
                    return mlir::isa<fir::CallOp, fir::StoreOp, fir::SaveResultOp, fir::UnreachableOp, hlfir::AssignOp,
                                     hlfir::CopyOutOp>(op)
                               ? mlir::WalkResult::interrupt()
                               : mlir::WalkResult::advance();
                  })
                  .wasInterrupted();
    return mlir::isMemoryEffectFree(user) && llvm::all_of(user->getResults(), decidesNothing);
  });
}

/// The name in the source of the pointer at ``slot``.
std::string pointerName(mlir::Value slot) {
  auto const path = slotPath(slot);
  if (!path) return "the pointer";
  std::string uniq = path->global.str();
  if (path->root)
    for (mlir::Operation* const user : path->root.getUsers())
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(user)) uniq = decl.getUniqName().str();
  std::string name = shortName(uniq).str();
  for (auto const& step : path->steps)
    if (step != "*") name += step;
  return name;
}

/// Replace every ``associated`` of ``func`` that a pointer assignment or a ``nullify`` of the kernel answers.  False,
/// with the errors emitted, when one of them has no single answer.
bool answerAssociationQueries(mlir::func::FuncOp func) {
  llvm::SmallVector<std::pair<mlir::arith::CmpIOp, Association>, 8> answers;
  bool answered = true;
  func.walk([&](mlir::arith::CmpIOp compare) {
    auto const predicate = compare.getPredicate();
    if (predicate != mlir::arith::CmpIPredicate::ne && predicate != mlir::arith::CmpIPredicate::eq) return;
    if (!mlir::matchPattern(compare.getRhs(), mlir::m_Zero())) return;
    mlir::Value address = compare.getLhs();
    while (auto convert = address.getDefiningOp<fir::ConvertOp>()) address = convert.getValue();
    auto of = address.getDefiningOp<fir::BoxAddrOp>();
    auto load = of ? of.getVal().getDefiningOp<fir::LoadOp>() : fir::LoadOp{};
    auto box = load ? mlir::dyn_cast<fir::BaseBoxType>(load.getType()) : fir::BaseBoxType{};
    if (!box || !mlir::isa<fir::PointerType>(box.getEleTy()) || !statusPath(load.getMemref())) return;
    Association answer = associationAt(func, load.getMemref(), load);
    if (answer.kind == Association::Unknown && decidesNothing(compare.getResult()))
      answer = {Association::Disassociated};
    if (answer.kind != Association::Unknown) {
      answers.emplace_back(compare, answer);
      return;
    }
    std::string const name = pointerName(load.getMemref());
    std::string const query = "``associated(" + name + ")`` (HLFIR line " + std::to_string(sourceLine(load)) + ")";
    if (answer.nullify)
      load.emitError("hlfir-rewrite-pointer-assigns: ``" + name + "`` is nullified (HLFIR line " +
                     llvm::Twine(sourceLine(answer.nullify)) + ") on some ways to " + query +
                     " and not on others, which is unsupported: nullify or assign it on every way there");
    else
      load.emitError(
          "hlfir-rewrite-pointer-assigns: " + query +
          " where no one pointer assignment is certain to have run last (a condition, a loop, several assignments, "
          "ALLOCATE or a call), which is unsupported: assign it once on every way there");
    answered = false;
  });
  // ``associated(p, t)`` compares addresses and shapes in the Fortran runtime, which the bridge does not lower.
  func.walk([&](fir::CallOp call) {
    auto const callee = call.getCallee();
    if (!callee || callee->getRootReference().getValue() != "_FortranAPointerIsAssociatedWith") return;
    mlir::Value box = call.getArgs().front();
    while (auto convert = box.getDefiningOp<fir::ConvertOp>()) box = convert.getValue();
    auto load = box.getDefiningOp<fir::LoadOp>();
    call.emitError("hlfir-rewrite-pointer-assigns: ``associated(" +
                   (load ? pointerName(load.getMemref()) : std::string("the pointer")) + ", ...)`` (HLFIR line " +
                   llvm::Twine(sourceLine(call)) +
                   "), the test against a target, is unsupported: keep which target the pointer has in a variable");
    answered = false;
  });
  if (!answered) return false;

  for (auto& [compare, answer] : answers) {
    if (answer.kind == Association::Keep) continue;
    mlir::OpBuilder b(compare);
    mlir::Location const loc = compare.getLoc();
    mlir::Value result;
    if (answer.kind == Association::Ask) {
      mlir::Value const box = b.create<fir::LoadOp>(loc, reaching(b, answer.ask));
      mlir::Value const address = b.create<fir::BoxAddrOp>(loc, box);
      result = b.create<mlir::arith::CmpIOp>(loc, compare.getPredicate(),
                                             b.create<fir::ConvertOp>(loc, compare.getLhs().getType(), address),
                                             compare.getRhs());
    } else {
      bool const holds =
          (answer.kind == Association::Associated) == (compare.getPredicate() == mlir::arith::CmpIPredicate::ne);
      result = b.create<mlir::arith::ConstantOp>(loc, b.getBoolAttr(holds));
    }
    compare.getResult().replaceAllUsesWith(result);
    eraseWithDeadValues(compare);
  }
  return true;
}

/// True when the caller's pointer at ``path`` has no target whenever ``allocation`` runs: it runs under
/// ``.NOT. ASSOCIATED`` of the pointer, nothing between changes it, and no ``DEALLOCATE`` or ``nullify`` came before.
bool allocatesWithoutATarget(mlir::func::FuncOp func, fir::CallOp allocation, const SlotPath& path) {
  // ``SetBounds`` is the first half of an ALLOCATE, and a stored null descriptor leaves no target.
  auto const changes = [&](mlir::Operation& op) {
    return op
        .walk([&](mlir::Operation* inner) {
          auto st = mlir::dyn_cast<fir::StoreOp>(inner);
          auto call = mlir::dyn_cast<fir::CallOp>(inner);
          bool const changed = (st && !isNullifyStore(st) && isPointerAt(st.getMemref(), path)) ||
                               (call && !isPointerRuntimeCall(inner, "SetBounds", path) &&
                                llvm::any_of(call.getArgs(), [&](mlir::Value v) { return isPointerAt(v, path); }));
          return changed ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
        })
        .wasInterrupted();
  };
  // As the caller passed it, or already allocated under such a guard, which leaves the arm dead.
  auto const asks = [&](mlir::Value condition, bool holds) {
    auto const asked = asksAssociation(condition, holds, path);
    if (!asked || asked->second) return false;
    fir::LoadOp load = asked->first;
    Association::Kind const kind = associationAt(func, load.getMemref(), load).kind;
    return kind == Association::Keep || kind == Association::Associated;
  };
  for (mlir::Operation* op = allocation; op != func.getOperation(); op = op->getParentOp()) {
    for (mlir::Operation* before = op->getPrevNode(); before; before = before->getPrevNode())
      if (changes(*before)) return false;
    mlir::Operation* const parent = op->getParentOp();
    if (isLoop(parent)) return false;
    auto const branch = branchOf(parent);
    if (branch && asks(branch->condition, branch->whenTrue == op->getParentRegion())) return true;
  }
  return false;
}

/// Refuse the ``ALLOCATE`` of a pointer whose memory is not the kernel's own.  The runtime call is dropped, so the zero
/// descriptor stored ahead of it and every later write reach the target the pointer has.  A caller's pointer that has
/// none, see ``allocatesWithoutATarget``, takes the buffer the caller passes: that stored descriptor is collected in
/// ``zeroings``.  False, with the errors emitted, when an ``ALLOCATE`` is refused.
bool refuseAllocatedPointers(mlir::func::FuncOp func, llvm::SmallVectorImpl<fir::StoreOp>& zeroings) {
  bool accepted = true;
  func.walk([&](fir::CallOp call) {
    auto const callee = call.getCallee();
    if (!callee || !callee->getRootReference().getValue().starts_with("_FortranAPointerAllocate")) return;
    mlir::Value slot = call.getArgs().front();
    while (auto convert = slot.getDefiningOp<fir::ConvertOp>()) slot = convert.getValue();
    auto const path = slotPath(slot);
    if (!path) return;
    bool const inModule = !path->root && isCallers(*path);
    std::string const allocated = "ALLOCATEd (HLFIR line " + std::to_string(sourceLine(call)) + ")";
    StorageUses const uses = storageUses(func, *path);
    // QE's ``gshells`` picks ``gl => gg`` or ``ALLOCATE(gl)`` of a module pointer in the two arms of an IF, and is
    // inlined several times: such a pointer is left as it is.
    auto const inTheOtherArm = [&](fir::StoreOp st) {
      for (auto branch = call->getParentOfType<fir::IfOp>(); branch; branch = branch->getParentOfType<fir::IfOp>()) {
        bool const inThen = branch.getThenRegion().isAncestor(call->getParentRegion());
        if ((inThen ? branch.getElseRegion() : branch.getThenRegion()).isAncestor(st->getParentRegion())) return true;
      }
      return false;
    };
    if (inModule && llvm::any_of(uses.rebinds, inTheOtherArm)) return;
    if (!uses.rebinds.empty()) {
      call.emitError("hlfir-rewrite-pointer-assigns: ``" + pointerName(slot) +
                     "`` is assigned with ``=>`` (HLFIR line " + llvm::Twine(sourceLine(uses.rebinds.front())) +
                     ") and " + allocated +
                     ", which is unsupported: use two pointers, one for the assignment and one for the ALLOCATE");
      accepted = false;
      return;
    }
    if (!isCallers(*path)) return;
    if (auto const followed = statusPath(slot); followed && allocatesWithoutATarget(func, call, *followed)) {
      for (mlir::Operation* op = call->getPrevNode(); op; op = op->getPrevNode())
        if (auto st = mlir::dyn_cast<fir::StoreOp>(op); st && st.getMemref() == slot) {
          if (isNullifyStore(st)) zeroings.push_back(st);
          break;
        }
      return;
    }
    bool looped = false;
    for (mlir::Operation* up = call->getParentOp(); up != func.getOperation(); up = up->getParentOp())
      looped |= isLoop(up);
    call.emitError(
        "hlfir-rewrite-pointer-assigns: ``" + pointerName(slot) + "``, a pointer of the caller, is " + allocated +
        (looped ? " in a loop, which is unsupported unless its IF (.NOT. ASSOCIATED(...)) holds the ALLOCATE "
                  "alone: the kernel does not see the ALLOCATE of an earlier iteration.  ALLOCATE ahead of "
                  "the loop"
                : " where it may have a target or after its DEALLOCATE, which is unsupported: the new memory "
                  "is not handed back and the caller's old one would be written, with no check of its size.  "
                  "ALLOCATE under IF (.NOT. ASSOCIATED(...)), outside the kernel, or use a local pointer"));
    accepted = false;
  });
  return accepted;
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

    // Before any rewrite: the assignments the answers are read from are still there.
    bool answered = true;
    llvm::SmallVector<fir::StoreOp, 4> zeroings;
    getOperation().walk(
        [&](mlir::func::FuncOp f) { answered &= refuseAllocatedPointers(f, zeroings) && answerAssociationQueries(f); });
    if (!answered) return signalPassFailure();
    for (fir::StoreOp st : zeroings) eraseWithDeadValues(st);
    eraseNullifyStatements(getOperation());

    // Collect candidates first; rewriting mutates the IR and would
    // invalidate a fused walk.
    llvm::SmallVector<hlfir::DeclareOp, 8> ptrDecls;
    getOperation().walk([&](hlfir::DeclareOp d) {
      if (isPointerDecl(d)) ptrDecls.push_back(d);
    });

    // A rewrite erases inlined-callee aliases that are in this snapshot too.  Comparing their addresses is safe:
    // the snapshot predates every erase, so no op at a recycled address is in it.
    // ``q => p`` first: its reads move to ``p``, whose own rebind then covers them.
    std::stable_partition(ptrDecls.begin(), ptrDecls.end(), copiesAnAssociation);
    for (auto ptrDecl : ptrDecls) {
      if (erasedDecls.contains(ptrDecl.getOperation())) continue;
      rewrite(ptrDecl);
    }

    // Second class: ``comp%p => target``.  First drop what nothing reads, which leaves ``comp%p => free%p`` with no
    // reader of ``free%p`` either.  Then lower the rest in program order, a chain's source before its copy.
    llvm::SmallVector<fir::StoreOp, 8> componentStores;
    getOperation().walk([&](fir::StoreOp st) {
      if (!isNullifyStore(st) && componentSlotPath(st.getMemref())) componentStores.push_back(st);
    });
    for (bool changed = true; changed;) {
      changed = false;
      for (auto st : componentStores)
        if (!erasedStores.contains(st.getOperation())) changed |= rewriteComponent(st, /*lift=*/false);
    }
    for (auto st : componentStores)
      if (!erasedStores.contains(st.getOperation())) rewriteComponent(st, /*lift=*/true);

    // Nothing may be left that lowers as a copy of the data.
    getOperation().walk([&](fir::StoreOp st) {
      auto decl = st.getMemref().getDefiningOp<hlfir::DeclareOp>();
      if (!decl || !isPointerDecl(decl) || !copiedSlot(st) || refused.contains(decl)) return;
      if (llvm::none_of(decl.getResult(0).getUsers(), llvm::IsaPred<fir::LoadOp>)) return;
      st.emitError("hlfir-rewrite-pointer-assigns: ``" + messageName(decl) +
                   "`` takes the association of another pointer in a way that cannot be followed, which is "
                   "unsupported: its writes would go to a copy");
      signalPassFailure();
    });

    // Erase dead pointer declares.  Unsupported rebind shapes keep theirs: extract_vars peels the pointer
    // attribute only on use-empty ones, so they stay scalar passthroughs.
    getOperation().walk([&](hlfir::DeclareOp d) {
      if (isPointerDecl(d) && d.getResult(0).use_empty() && d.getResult(1).use_empty()) d.erase();
    });
  }

 private:
  /// Pointer declares already erased by a ``rewrite``, so the candidate snapshot never dereferences them.
  llvm::SmallPtrSet<mlir::Operation*, 16> erasedDecls;
  llvm::SmallPtrSet<mlir::Operation*, 16> erasedStores;
  /// Pointer declares whose assignment has its error already.
  llvm::SmallPtrSet<mlir::Operation*, 4> refused;
  unsigned snapshotCount = 0;

  /// The rewrite moves the subscripts of ``chain`` to the reads through ``loads``, past any reassignment of them.
  void keepSubscripts(const RebindChain& chain, llvm::ArrayRef<fir::LoadOp> loads) {
    if (chain.chain.empty()) return;
    llvm::SmallVector<mlir::Operation*, 8> uses;
    for (auto ld : loads) uses.append(SubscriptSnapshots::usesOf(ld.getResult()));
    hlfir::DesignateOp front = chain.chain.front();
    SubscriptSnapshots snapshots(front->getParentOfType<mlir::func::FuncOp>(), "_atp_", snapshotCount);
    for (auto dg : chain.chain) snapshots.keep(dg, uses);
  }

  /// ``p`` has a target of its own besides the one assigned under the condition.  ``p`` keeps the former, a new pointer
  /// gets the latter and a flag says which an element read takes, so neither target is written.
  void selectByFlag(hlfir::DeclareOp ptrDecl, fir::StoreOp rebindStore, llvm::ArrayRef<fir::LoadOp> loads,
                    llvm::StringRef target) {
    llvm::SmallVector<PointerAccess, 8> accesses;
    for (auto ld : loads)
      if (mayRunAfter(ld, rebindStore)) classifyAccesses(ld, accesses);
    llvm::StringRef const pointer = variableName(ptrDecl);
    for (auto const& access : accesses) {
      if (access.kind == AccessKind::Read) continue;
      auto error = rebindStore.emitError("hlfir-rewrite-pointer-assigns: after the conditional ``")
                   << pointer << " => " << target << "``, ``" << pointer << "`` ";
      if (access.kind == AccessKind::Write)
        error << "is assigned through (``" << pointer << "(...) = ...``), which is unsupported: the assignment may go "
              << "to either target. Assign to the target under the same IF instead";
      else if (access.kind == AccessKind::Status)
        error << "is asked for its association status, which is unsupported";
      else
        error << "is used other than to read one element (whole, as a section, for its bounds or as an argument), "
              << "which is unsupported: the two targets may differ in shape";
      signalPassFailure();
      return;
    }

    auto func = ptrDecl->getParentOfType<mlir::func::FuncOp>();
    mlir::MLIRContext* const ctx = &getContext();
    mlir::OpBuilder b(ctx);
    auto const loc = rebindStore.getLoc();
    auto const logical = fir::LogicalType::get(ctx, 4);
    auto flag = localVariable(func, (ptrDecl.getUniqName().getValue() + "_rebound").str(), loc, logical);
    auto const setFlag = [&](bool value) {
      auto bit = b.create<mlir::arith::ConstantOp>(loc, b.getBoolAttr(value));
      b.create<hlfir::AssignOp>(loc, b.create<fir::ConvertOp>(loc, logical, bit), flag.getResult(0));
    };
    b.setInsertionPointAfter(flag);
    setFlag(false);
    auto other = localVariable(func, (ptrDecl.getUniqName().getValue() + "_target").str(), loc,
                               fir::unwrapRefType(ptrDecl.getResult(0).getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    rebindStore.getMemrefMutable().assign(other.getResult(0));
    b.setInsertionPointAfter(rebindStore);
    setFlag(true);

    for (auto const& access : accesses) {
      mlir::Value const address = access.address->getResult(0);
      auto value = localVariable(func, (ptrDecl.getUniqName().getValue() + "_read").str(), loc,
                                 fir::dyn_cast_ptrEleTy(address.getType()));
      b.setInsertionPoint(access.use->getOwner());
      auto taken = b.create<fir::ConvertOp>(loc, b.getI1Type(), b.create<fir::LoadOp>(loc, flag.getResult(0)));
      auto branch = b.create<fir::IfOp>(loc, taken, /*withElseRegion=*/true);
      for (mlir::Region* region : {&branch.getThenRegion(), &branch.getElseRegion()}) {
        mlir::Block& block = region->front();
        if (block.empty() || !block.back().hasTrait<mlir::OpTrait::IsTerminator>()) {
          b.setInsertionPointToEnd(&block);
          b.create<fir::ResultOp>(loc);
        }
      }
      b.setInsertionPoint(branch.getThenRegion().front().getTerminator());
      mlir::IRMapping map;
      map.map(access.address->getOperand(0), b.create<fir::LoadOp>(loc, other.getResult(0)).getResult());
      mlir::Value const rebound = b.clone(*access.address, map)->getResult(0);
      b.create<hlfir::AssignOp>(loc, b.create<fir::LoadOp>(loc, rebound), value.getResult(0));
      b.setInsertionPoint(branch.getElseRegion().front().getTerminator());
      b.create<hlfir::AssignOp>(loc, b.create<fir::LoadOp>(loc, address), value.getResult(0));
      access.use->set(value.getResult(0));
    }
    rewrite(other);
  }

  /// A local pointer with no other target: a View of the one it gets under the condition is what every valid read
  /// sees.  False, with an error, for what that View would get wrong.
  bool viewCoversLocal(hlfir::DeclareOp ptrDecl, fir::StoreOp rebindStore, llvm::ArrayRef<fir::LoadOp> loads,
                       const RebindChain& chain) {
    mlir::DominanceInfo const dom;
    llvm::SmallVector<PointerAccess, 8> accesses;
    bool pastLoop = false;
    for (auto ld : loads) {
      if (dom.dominates(rebindStore.getOperation(), ld.getOperation())) continue;
      classifyAccesses(ld, accesses);
      for (auto* up = rebindStore->getParentOp(); up; up = up->getParentOp())
        if (mlir::isa<fir::DoLoopOp, fir::IterWhileOp>(up) && !up->isAncestor(ld)) pastLoop = true;
    }
    llvm::StringRef const pointer = variableName(ptrDecl);
    llvm::StringRef const target = variableName(chain.parent);
    char const* problem = nullptr;
    for (auto const& access : accesses) {
      if (access.kind == AccessKind::Write)
        problem = "is assigned through outside the branch that associates it, which is unsupported";
      else if (access.kind == AccessKind::Status)
        problem = "is asked for its association status, which is unsupported";
    }
    if (pastLoop && !chain.chain.empty())
      problem = "is read after the loop that associates it with a section, which is unsupported";
    if (!problem) return true;
    rebindStore.emitError("hlfir-rewrite-pointer-assigns: after the conditional ``")
        << pointer << " => " << target << "``, ``" << pointer << "`` " << problem;
    signalPassFailure();
    return false;
  }

  /// What moving the accesses ``after`` ``rebind`` away from the pointer ``name`` would miss: the pointer itself passed
  /// on.  Empty when nothing.  Collects the stores of a null descriptor.
  std::string missedByMoving(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp rebind, llvm::StringRef name,
                             llvm::SmallVectorImpl<fir::StoreOp>& nullifies) {
    for (auto decl : decls)
      for (mlir::Value const result : decl->getResults())
        for (mlir::OpOperand& use : result.getUses()) {
          mlir::Operation* const user = use.getOwner();
          if (auto st = mlir::dyn_cast<fir::StoreOp>(user); st && use.getOperandNumber() == 1) {
            if (isNullifyStore(st)) nullifies.push_back(st);
            continue;
          }
          auto convert = mlir::dyn_cast<fir::ConvertOp>(user);
          if (mlir::isa<fir::LoadOp, hlfir::DeclareOp>(user) ||
              (convert && llvm::all_of(convert->getUsers(), llvm::IsaPred<hlfir::DeclareOp>)) ||
              !mayRunAfter(user, rebind))
            continue;
          return ("``" + name + "`` itself is passed on (HLFIR line " + llvm::Twine(sourceLine(user)) + ")").str();
        }
    return {};
  }

  /// ``y = p(1); p => a``: the earlier read keeps ``p``'s association, so the assignment and the accesses after it move
  /// to a local pointer of their own.  ``decls`` is ``p`` followed by the inlined callees' dummies declared on it.
  void splitAtAssignment(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp rebind,
                         llvm::ArrayRef<fir::StoreOp> rebinds, llvm::ArrayRef<fir::LoadOp> after,
                         llvm::StringRef target) {
    hlfir::DeclareOp pointer = decls.front();
    llvm::StringRef const name = variableName(pointer);
    llvm::SmallVector<fir::StoreOp, 4> nullifies;
    std::string missed = missedByMoving(decls, rebind, name, nullifies);
    if (missed.empty() && llvm::any_of(after, isStatusQuery))
      missed = ("``" + name + "`` is read before the assignment and asked for its association status after it").str();
    if (!missed.empty()) {
      rebind.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " + target +
                       "`` (HLFIR line " + llvm::Twine(sourceLine(rebind)) + "), " + missed + ", which is unsupported");
      signalPassFailure();
      return;
    }
    if (callerSeesAssociation(pointer))
      refuseBinding(pointer->getParentOfType<mlir::ModuleOp>(),
                    ("the pointer '" + name +
                     "' is associated with another target in the kernel, and the new association is not handed back to "
                     "the caller, which is unsupported. Call the SDFG directly, or associate it outside the kernel")
                        .str());
    if (after.empty()) {
      for (fir::StoreOp st : rebinds) eraseWithDeadValues(st);
      return;
    }
    mlir::MLIRContext* const ctx = &getContext();
    auto local = localVariable(pointer->getParentOfType<mlir::func::FuncOp>(),
                               (pointer.getUniqName().getValue() + "_assoc").str(), rebind.getLoc(),
                               fir::unwrapRefType(pointer.getResult(0).getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    local->setAttr(kSourceNameAttr, mlir::StringAttr::get(ctx, name));
    for (fir::StoreOp st : rebinds) redirect(st->getOpOperand(1), local.getResult(0));
    for (fir::LoadOp ld : after) redirect(ld->getOpOperand(0), local.getResult(0));
    rewrite(local);
  }

  /// ``p => q`` and ``p => s%w`` with a pointer on the right: the reads of ``p`` take the right-hand descriptor.
  /// ``decls`` is ``p`` followed by the inlined callees' dummies declared on it.
  void redirectCopy(llvm::ArrayRef<hlfir::DeclareOp> decls, fir::StoreOp copy, mlir::Value slot,
                    llvm::ArrayRef<fir::StoreOp> rebinds, llvm::ArrayRef<fir::LoadOp> loads, const RebindChain& chain) {
    std::string const name = variableName(decls.front()).str();
    std::string target = variableName(chain.parent).str();
    for (auto step : llvm::reverse(chain.chain))
      if (auto component = step.getComponent()) target += "%" + component->str();
    hlfir::DeclareOp pointer = decls.front();
    auto const refuse = [&](const llvm::Twine& problem) {
      refused.insert(pointer.getOperation());
      copy.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " + target +
                     "`` (HLFIR line " + llvm::Twine(sourceLine(copy)) + "), " + problem + ", which is unsupported");
      signalPassFailure();
    };

    llvm::SmallVector<fir::LoadOp, 8> after;
    llvm::copy_if(loads, std::back_inserter(after), [&](fir::LoadOp ld) { return mayRunAfter(ld, copy); });

    llvm::SmallVector<fir::StoreOp, 4> nullifies;
    if (std::string const missed = missedByMoving(decls, copy, name, nullifies); !missed.empty()) {
      refuse(missed);
      return;
    }
    if (!redirectToSlot(copy, slot, after)) {
      refuse("``" + target + "`` is assigned again, passed on or out of reach before a later read of ``" + name + "``");
      return;
    }
    if (callerSeesAssociation(pointer))
      refuseBinding(pointer->getParentOfType<mlir::ModuleOp>(),
                    "the pointer '" + name +
                        "' takes another pointer's target, and the new association is not handed back to the caller, "
                        "which is unsupported. Call the SDFG directly, or associate it outside the kernel");
    for (fir::StoreOp st : rebinds) eraseWithDeadValues(st);
    // A local pointer that nothing reads any more needs no initial ``nullify`` either.
    auto const unread = [](hlfir::DeclareOp decl) {
      return llvm::none_of(decl.getResult(0).getUsers(), llvm::IsaPred<fir::LoadOp>);
    };
    hlfir::DeclareOp base = decls.front();
    if (auto storage = base.getMemref().getDefiningOp<fir::AllocaOp>(); storage && llvm::all_of(decls, unread)) {
      // Flang nullifies a local pointer through its storage, ahead of the declare.
      for (mlir::Operation* const user : llvm::make_early_inc_range(storage->getUsers()))
        if (auto st = mlir::dyn_cast<fir::StoreOp>(user)) eraseWithDeadValues(st);
      for (fir::StoreOp st : nullifies) eraseWithDeadValues(st);
    }
    for (auto alias : decls.drop_front())
      if (alias->use_empty()) {
        erasedDecls.insert(alias.getOperation());
        alias->erase();
      }
  }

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
        undominated.emitError("hlfir-rewrite-pointer-assigns: pointer ``" + messageName(ptrDecl) +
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
    if (runsOnSomePathsOnly(rebindStore) && callerSeesAssociation(ptrDecl))
      refuseBinding(ptrDecl->getParentOfType<mlir::ModuleOp>(),
                    ("the pointer '" + variableName(ptrDecl) +
                     "' is associated under a condition, and the new association is not handed back to the caller, "
                     "which is unsupported. Call the SDFG directly, or associate it outside the kernel")
                        .str());
    bool const proved = ptrDecl->hasAttr(kSourceNameAttr);
    // The accesses the assignment can reach, and whether it has certainly run at each: straight-line code after it, or
    // the condition it is under.  ``associated`` counts only where the assignment dominates it.
    llvm::SmallVector<fir::LoadOp, 4> after(loads);
    llvm::erase_if(after, [&](fir::LoadOp ld) { return !mayRunAfter(ld, rebindStore); });
    // A copy is lowered by moving the reads after it, which leaves the earlier ones alone anyway.
    bool const copies = copiedSlot(rebindStore) != mlir::Value{};
    bool const split = after.size() != loads.size();
    // A pointer with no other target has nothing for an earlier access to mean: those keep the handling below.
    bool const certain =
        proved || ((!split || copies || hasOtherTarget(ptrDecl)) && llvm::all_of(after, [&](fir::LoadOp ld) {
                     return dom.dominates(rebindStore.getOperation(), ld.getOperation()) ||
                            (!isStatusQuery(ld) && runsBefore(dom, rebindStore, ld));
                   }));
    if (!proved && !copies && certain && split) {
      splitAtAssignment(decls, rebindStore, nonNullifyStores, after, variableName(chain.parent));
      return;
    }
    // ``IF (c) p => a`` with an access that can run without the rebind.
    if (!certain && aliasDecls.empty() &&
        firstUndominatedLoad(dom, rebindStore.getOperation(), copies ? after : loads)) {
      if (hasOtherTarget(ptrDecl)) {
        selectByFlag(ptrDecl, rebindStore, loads, variableName(chain.parent));
        return;
      }
      if (!viewCoversLocal(ptrDecl, rebindStore, loads, chain)) return;
    }
    keepSubscripts(chain, loads);

    // An inlined POINTER dummy has its own declare, which the handling above does not cover: the rewrite would apply
    // the rebind unconditionally.
    if (!certain && !aliasDecls.empty())
      for (auto ld : loads)
        if (!dom.dominates(rebindStore.getOperation(), ld.getOperation()) &&
            !precedes(dom, ld.getOperation(), rebindStore.getOperation())) {
          ld.emitError("hlfir-rewrite-pointer-assigns: pointer ``" + messageName(ptrDecl) +
                       "`` is rebound under a condition and passed to a procedure with a POINTER dummy, which is not "
                       "supported");
          signalPassFailure();
          return;
        }

    if (mlir::Value const slot = copiedSlot(rebindStore)) {
      redirectCopy(decls, rebindStore, slot, nonNullifyStores, loads, chain);
      return;
    }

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

    if (chain.chain.size() == 1 && !loads.empty() && isElementOfUnsplitRecordArray(chain.chain.front(), chain.parent)) {
      rebindStore.emitError("hlfir-rewrite-pointer-assigns: ``" + variableName(ptrDecl) + " => " +
                            variableName(chain.parent) +
                            "(...)`` points to an element of an array of records that is a "
                            "dummy argument and none of whose members is named directly, which is unsupported: use the "
                            "element itself in place of the pointer");
      signalPassFailure();
      return;
    }

    ptrDecl.emitWarning() << "hlfir-rewrite-pointer-assigns: collapsing pointer "
                          << "rebind ``" << messageName(ptrDecl) << " => " << chain.parent.getUniqName().str()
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
      mlir::OpBuilder atLoad(ld);
      if (!chain.chain.empty() && recordRefOf(chain.chain.front().getResult().getType()))
        recordTarget = reaching(atLoad, chain.chain.front().getResult());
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
          sectionMemberBox = reaching(atLoad, front.getMemref());
        } else if (auto ref = mlir::dyn_cast<fir::ReferenceType>(front.getResult().getType())) {
          // Array members only.  Scalar-member pointers keep the scalar / element path.
          if (auto box = mlir::dyn_cast<fir::BaseBoxType>(ref.getEleTy())) {
            mlir::Type inner = box.getEleTy();
            if (auto p = mlir::dyn_cast<fir::PointerType>(inner))
              inner = p.getElementType();
            else if (auto h = mlir::dyn_cast<fir::HeapType>(inner))
              inner = h.getElementType();
            if (mlir::isa<fir::SequenceType>(inner)) wholeMemberSlot = reaching(atLoad, front.getResult());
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

  /// ``comp%p => target`` for the component ``store`` assigns, see ``slotPath``.  With ``lift`` false only the
  /// assignments that nothing reads are dropped.  True when the IR changed.
  bool rewriteComponent(fir::StoreOp store, bool lift) {
    auto path = componentSlotPath(store.getMemref());
    if (!path) return false;
    auto func = store->getParentOfType<mlir::func::FuncOp>();
    StorageUses uses = storageUses(func, *path);
    // ``ALLOCATE`` stores a descriptor with no variable behind it: no pointer assignment to lower.
    if (llvm::none_of(uses.rebinds, [](fir::StoreOp st) { return traceRebindChain(st.getValue()).parent != nullptr; }))
      return false;
    auto const runsAfterARebind = [&](mlir::Operation* op) {
      return llvm::any_of(uses.rebinds, [&](fir::StoreOp st) { return mayRunAfter(op, st); });
    };

    // The variable the struct is declared as, for the message and the name of the local pointer.
    std::string uniq = path->global.str();
    if (path->root)
      for (mlir::Operation* const user : path->root.getUsers())
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(user)) uniq = decl.getUniqName().str();
    std::string name = llvm::StringRef(uniq).rsplit('E').second.str();
    for (auto const& step : path->steps)
      if (step != "*") {
        name += step;
        uniq += "_" + step.substr(1);
      }
    auto const refuse = [&](const llvm::Twine& problem) {
      auto const target = traceRebindChain(store.getValue()).parent;
      store.emitError("hlfir-rewrite-pointer-assigns: after the pointer assignment ``" + name + " => " +
                      (target ? variableName(target) : "...") + "`` (HLFIR line " + llvm::Twine(sourceLine(store)) +
                      "), " + problem);
      signalPassFailure();
    };

    for (mlir::OpOperand* const use : uses.unseen) {
      mlir::Operation* const user = use->getOwner();
      auto kept = mlir::dyn_cast<fir::StoreOp>(user);
      // An address kept in a pointer that nothing loads is what a lowered pointer assignment leaves behind.
      bool const reached =
          kept ? llvm::any_of(kept.getMemref().getUsers(), llvm::IsaPred<fir::LoadOp>) : runsAfterARebind(user);
      if (!reached) continue;
      if (lift)
        refuse("the struct of the component pointer is used as a whole (HLFIR line " + llvm::Twine(sourceLine(user)) +
               ": a call, an assignment or a pointer to it), where the reads of ``" + name + "`` cannot be followed");
      return false;
    }

    llvm::SmallVector<fir::LoadOp, 8> after;
    llvm::copy_if(uses.reads, std::back_inserter(after), [&](fir::LoadOp ld) { return runsAfterARebind(ld); });
    if (after.empty()) {
      for (fir::StoreOp st : uses.rebinds) {
        erasedStores.insert(st.getOperation());
        eraseWithDeadValues(st);
      }
      return true;
    }
    if (!lift) return false;

    mlir::DominanceInfo const dom;
    auto const* const last = llvm::find_if(uses.rebinds, [&](fir::StoreOp s) {
      return llvm::all_of(uses.rebinds, [&](fir::StoreOp other) { return precedes(dom, other, s); });
    });
    auto const* const missed =
        llvm::find_if(after, [&](fir::LoadOp ld) { return last == uses.rebinds.end() || !runsBefore(dom, *last, ld); });
    if (missed != after.end()) {
      refuse("``" + name + "`` is read (HLFIR line " + llvm::Twine(sourceLine(*missed)) +
             ") where no one assignment is certain to have run last (a condition, a loop or several assignments), " +
             "which is unsupported: assign it once on every path to the read");
      return false;
    }

    // ``comp%p => q`` with ``q`` a pointer: the reads take ``q``'s own descriptor.
    if (mlir::Value const slot = copiedSlot(*last)) {
      if (!redirectToSlot(*last, slot, after)) {
        refuse("``" + name +
               "`` takes the association of a pointer that is assigned again, passed on or out of reach before a "
               "later read, which is unsupported: assign the target itself");
        return false;
      }
      for (fir::StoreOp st : uses.rebinds) {
        erasedStores.insert(st.getOperation());
        eraseWithDeadValues(st);
      }
      return true;
    }

    mlir::MLIRContext* const ctx = &getContext();
    // Not ``<struct>_<component>``, which the bridge gives the component itself.
    auto local = localVariable(func, uniq + "_assoc", store.getLoc(), fir::unwrapRefType(store.getMemref().getType()),
                               fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::pointer));
    local->setAttr(kSourceNameAttr, mlir::StringAttr::get(ctx, name));
    for (fir::StoreOp st : uses.rebinds) redirect(st->getOpOperand(1), local.getResult(0));
    for (fir::LoadOp ld : after) redirect(ld->getOpOperand(0), local.getResult(0));
    rewrite(local);
    return true;
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewritePointerAssignsPass() { return std::make_unique<RewritePointerAssignsPass>(); }

}  // namespace hlfir_bridge
