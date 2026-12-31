// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Rewrites sequence association (a scalar element passed to an array dummy) into an explicit slice.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

std::optional<int64_t> traceConstIndex(mlir::Value v);

/// The constant behind flang's ``__assoc_scalar`` adapter (a literal passed by reference): an alloca with exactly one
/// ``fir.store`` of a foldable value, seen through ``hlfir.declare`` re-declares.
std::optional<int64_t> traceStoredConstant(mlir::Value memref) {
  // Walk through hlfir.declare wrappers down to the underlying alloca.
  mlir::Value root = memref;
  for (int i = 0; i < 8; ++i) {
    auto* d = root.getDefiningOp();
    if (!d) return std::nullopt;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      root = decl.getMemref();
      continue;
    }
    if (mlir::isa<fir::AllocaOp>(d) || mlir::isa<fir::AllocMemOp>(d)) break;
    return std::nullopt;
  }
  // Collect all alias views (the alloca itself plus any hlfir.declare
  // re-declares of it) and look for a single fir.store among their users.
  llvm::SmallVector<mlir::Value, 4> aliases{root};
  for (auto* u : root.getUsers()) {
    if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
      aliases.push_back(d.getResult(0));
      aliases.push_back(d.getResult(1));
      for (auto* u2 : d.getResult(0).getUsers()) {
        if (auto d2 = mlir::dyn_cast<hlfir::DeclareOp>(u2)) {
          aliases.push_back(d2.getResult(0));
          aliases.push_back(d2.getResult(1));
        }
      }
    }
  }
  fir::StoreOp uniqueStore;
  int storeCount = 0;
  for (auto a : aliases) {
    for (auto* u : a.getUsers()) {
      if (auto s = mlir::dyn_cast<fir::StoreOp>(u)) {
        ++storeCount;
        uniqueStore = s;
      }
    }
  }
  if (storeCount != 1 || !uniqueStore) return std::nullopt;
  return traceConstIndex(uniqueStore.getValue());
}

/// The initial value (``fir.has_value``) of a ``parameter`` constant lowered to a ``fir.global``.  A module or SAVE
/// variable also has one, which says nothing about its value later.
std::optional<int64_t> traceGlobalInitialiser(mlir::SymbolRefAttr name, mlir::Operation* anchor) {
  auto module = anchor->getParentOfType<mlir::ModuleOp>();
  if (!module) return std::nullopt;
  auto sym = module.lookupSymbol(name.getLeafReference());
  auto global = mlir::dyn_cast_or_null<fir::GlobalOp>(sym);
  if (!global || global.getConstant() != true) return std::nullopt;
  if (global.getRegion().empty()) return std::nullopt;
  for (auto& op : global.getRegion().front()) {
    if (auto hv = mlir::dyn_cast<fir::HasValueOp>(op)) return traceConstIndex(hv.getResval());
  }
  return std::nullopt;
}

/// Fold ``v`` to a constant: constants, converts, + - * /, selects (flang's nonneg-extent clamp) and loads of
/// single-store allocas or ``parameter`` globals.  nullopt for anything runtime-varying.
std::optional<int64_t> traceConstIndex(mlir::Value v) {
  for (int i = 0; i < 32 && v; ++i) {
    auto* def = v.getDefiningOp();
    if (!def) return std::nullopt;
    if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return ia.getInt();
      return std::nullopt;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = cv.getValue();
      continue;
    }
    if (mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::DivSIOp>(def)) {
      auto a = traceConstIndex(def->getOperand(0));
      auto b = traceConstIndex(def->getOperand(1));
      if (!a || !b) return std::nullopt;
      if (mlir::isa<mlir::arith::AddIOp>(def)) return *a + *b;
      if (mlir::isa<mlir::arith::SubIOp>(def)) return *a - *b;
      if (mlir::isa<mlir::arith::MulIOp>(def)) return *a * *b;
      if (*b == 0) return std::nullopt;
      return *a / *b;
    }
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      auto t = traceConstIndex(sel.getTrueValue());
      auto f = traceConstIndex(sel.getFalseValue());
      if (t && f && *t == *f) return t;
      if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(sel.getCondition().getDefiningOp())) {
        auto lhs = traceConstIndex(cmp.getLhs());
        auto rhs = traceConstIndex(cmp.getRhs());
        if (!lhs || !rhs) return std::nullopt;
        auto const taken = evalSignedCmp(cmp.getPredicate(), *lhs, *rhs);
        if (!taken) return std::nullopt;
        return *taken ? t : f;
      }
      return std::nullopt;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      if (auto fromStore = traceStoredConstant(ld.getMemref())) return fromStore;
      mlir::Value mem = ld.getMemref();
      for (int j = 0; j < 8 && mem; ++j) {
        auto* d = mem.getDefiningOp();
        if (!d) return std::nullopt;
        if (auto ao = mlir::dyn_cast<fir::AddrOfOp>(d)) return traceGlobalInitialiser(ao.getSymbol(), def);
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
          mem = cv.getValue();
          continue;
        }
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          mem = decl.getMemref();
          continue;
        }
        return std::nullopt;
      }
      return std::nullopt;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

/// The element designate behind a sequence-association adapter (``fir.convert`` of ``ref<T>`` to
/// ``ref<array<..xT>>``), null otherwise.
hlfir::DesignateOp matchSeqAdapter(fir::ConvertOp conv) {
  auto srcTy = conv.getValue().getType();
  auto dstTy = conv.getResult().getType();
  auto srcRef = mlir::dyn_cast<fir::ReferenceType>(srcTy);
  auto dstRef = mlir::dyn_cast<fir::ReferenceType>(dstTy);
  if (!srcRef || !dstRef) return {};
  auto srcEle = srcRef.getEleTy();
  auto dstEle = dstRef.getEleTy();
  auto dstSeq = mlir::dyn_cast<fir::SequenceType>(dstEle);
  if (!dstSeq) return {};
  if (mlir::isa<fir::SequenceType>(srcEle)) return {};
  if (srcEle != dstSeq.getEleTy()) return {};
  auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(conv.getValue().getDefiningOp());
  if (!dg) return {};
  if (llvm::is_contained(dg.getIsTriplet(), true)) return {};  // already a section
  if (dg.getIndices().empty()) return {};
  return dg;
}

/// The extent under flang's nonnegative clamp when ``v`` is one, else ``v``.  An extent that is negative gives an
/// empty array, which no element access reaches, so the clamp is dropped from indices.
mlir::Value peelExtentClamp(mlir::Value v) {
  auto sel = v.getDefiningOp<mlir::arith::SelectOp>();
  mlir::Value const extent = sel ? nonnegativeExtent(sel) : mlir::Value{};
  return extent ? extent : v;
}

/// Lower bound and extent of one array dimension.  A null lower bound means 1.
struct Dim {
  mlir::Value lb;
  mlir::Value extent;
};

/// The dimensions a ``fir.shape`` / ``fir.shape_shift`` gives, empty for any other value.
llvm::SmallVector<Dim, 4> dimsOf(mlir::Value shapeVal) {
  auto* shapeDef = shapeVal ? shapeVal.getDefiningOp() : nullptr;
  llvm::SmallVector<Dim, 4> dims;
  if (auto shape = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeDef)) {
    for (mlir::Value const e : shape.getExtents()) dims.push_back({mlir::Value{}, peelExtentClamp(e)});
  } else if (auto shift = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
    for (auto [lb, e] : llvm::zip_equal(shift.getOrigins(), shift.getExtents()))
      dims.push_back({lb, peelExtentClamp(e)});
  }
  return dims;
}

/// The dimensions of the array an element designate indexes, read from the shape operand of its ``hlfir.declare`` or,
/// for an array member, of the designate itself.  Empty when there is none (a loaded allocatable box).
llvm::SmallVector<Dim, 4> parentDims(hlfir::DesignateOp eltDg) {
  mlir::Value shape = eltDg.getComponentShape();
  if (!eltDg.getComponentAttr())
    if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(eltDg.getMemref().getDefiningOp()))
      shape = decl.getShape();
  auto dims = dimsOf(shape);
  if (dims.size() != eltDg.getIndices().size()) return {};
  return dims;
}

/// A scalar variable or a scalar member of a record variable.
struct Variable {
  const void* id = nullptr;    ///< the variable: its symbol for a global, else the value that defines its storage
  mlir::StringAttr component;  ///< the member, null for the variable itself
  mlir::Value root;
  llvm::SmallVector<mlir::Value, 4> addresses;  ///< every address of the variable in the function
};

/// The variable behind the reference ``ref``, through re-declares.  No ``id`` for anything else, as an array element.
Variable variableOf(mlir::Value ref) {
  Variable var;
  for (var.root = peelFirConverts(ref); auto* def = var.root.getDefiningOp(); var.root = peelFirConverts(var.root)) {
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      var.root = decl.getMemref();
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def);
               dg && dg.getComponentAttr() && dg.getIndices().empty() && !var.component) {
      var.component = dg.getComponentAttr();
      var.root = dg.getMemref();
    } else {
      break;
    }
  }
  auto global = var.root.getDefiningOp<fir::AddrOfOp>();
  auto func = global ? global->getParentOfType<mlir::func::FuncOp>() : mlir::func::FuncOp{};
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(var.root);
  if (func) {
    var.id = global.getSymbol().getAsOpaquePointer();
    func.walk([&](fir::AddrOfOp other) {
      if (other.getSymbol() == global.getSymbol()) var.addresses.push_back(other.getResult());
    });
  } else if (var.root.getDefiningOp<fir::AllocaOp>() ||
             (arg && mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))) {
    var.id = var.root.getAsOpaquePointer();
    var.addresses.push_back(var.root);
  }
  return var;
}

/// What the function writes to a ``Variable``.
struct Writes {
  llvm::SmallVector<mlir::Value, 4> values;        ///< the values stored
  llvm::SmallVector<mlir::Operation*, 4> writers;  ///< the stores and the calls that may write it
};

/// The writes to ``var``, nullopt when one may be missed (its address goes somewhere unknown).
std::optional<Writes> writesTo(const Variable& var) {
  Writes writes;
  llvm::SmallVector<std::pair<mlir::Value, bool>, 8> aliases;  // and whether it is the record, not yet the member
  for (mlir::Value const address : var.addresses) aliases.emplace_back(address, static_cast<bool>(var.component));
  for (size_t i = 0; i < aliases.size(); ++i) {
    auto const [alias, record] = aliases[i];
    for (mlir::OpOperand& use : alias.getUses()) {
      mlir::Operation* const op = use.getOwner();
      auto store = mlir::dyn_cast<fir::StoreOp>(op);
      auto assign = mlir::dyn_cast<hlfir::AssignOp>(op);
      auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op);
      auto call = mlir::dyn_cast<fir::CallOp>(op);
      if (mlir::isa<fir::LoadOp, hlfir::EndAssociateOp>(op) || (assign && assign.getRhs() == alias)) continue;
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(op); decl && decl.getMemref() == alias) {
        aliases.emplace_back(decl.getResult(0), record);
        aliases.emplace_back(decl.getResult(1), record);
      } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(op); cv && mlir::isa<fir::ReferenceType>(cv.getType())) {
        aliases.emplace_back(cv.getResult(), record);
      } else if (record && dg && dg.getMemref() == alias && dg.getComponentAttr()) {
        if (dg.getComponentAttr() == var.component) aliases.emplace_back(dg.getResult(), false);
      } else if (!record && ((store && store.getMemref() == alias) || assign)) {
        writes.values.push_back(store ? store.getValue() : assign.getRhs());
        writes.writers.push_back(op);
      } else if (call) {
        if (!externalOnlyReads(call, use.getOperandNumber())) writes.writers.push_back(op);
      } else {
        return std::nullopt;
      }
    }
  }
  return writes;
}

/// Whether none of ``writers`` runs between ``a`` and ``b``, two operations of which one always runs before the other.
bool nothingBetween(mlir::Operation* a, mlir::Operation* b, llvm::ArrayRef<mlir::Operation*> writers) {
  if (a == b || writers.empty()) return true;
  mlir::Block* block = a->getBlock();
  while (block && !block->findAncestorOpInBlock(*b))
    block = block->getParentOp() ? block->getParentOp()->getBlock() : nullptr;
  if (!block) return false;
  mlir::Operation* first = block->findAncestorOpInBlock(*a);
  mlir::Operation* last = block->findAncestorOpInBlock(*b);
  if (last->isBeforeInBlock(first)) std::swap(first, last);
  return llvm::all_of(writers, [&](mlir::Operation* writer) {
    auto* at = block->findAncestorOpInBlock(*writer);
    return !at || at->isBeforeInBlock(first) || last->isBeforeInBlock(at);
  });
}

/// ``variable + offset`` with the value ``read`` finds in the variable, or ``offset`` alone.
struct Sum {
  const void* variable = nullptr;
  mlir::StringAttr component;
  int64_t offset = 0;
  mlir::Operation* read = nullptr;
  llvm::SmallVector<mlir::Operation*, 4> writers;  ///< what may change the variable

  /// Whether ``other`` has the same variable with the same value.
  bool sameVariable(const Sum& other) const {
    return variable == other.variable && component == other.component &&
           (!variable || nothingBetween(read, other.read, writers));
  }
};

/// ``v`` as a ``Sum``, through converts, the extent clamp, added constants and local variables written only once.
std::optional<Sum> sumOf(mlir::Value v) {
  int64_t offset = 0;
  for (int i = 0; i < 32 && v; ++i) {
    if (auto c = traceConstIndex(v)) return Sum{nullptr, {}, offset + *c};
    v = peelExtentClamp(v);
    auto* def = v.getDefiningOp();
    if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(def)) {
      v = cv.getValue();
    } else if (mlir::isa_and_nonnull<mlir::arith::AddIOp, mlir::arith::SubIOp>(def)) {
      bool const minus = mlir::isa<mlir::arith::SubIOp>(def);
      auto rhs = traceConstIndex(def->getOperand(1));
      auto lhs = rhs || minus ? std::nullopt : traceConstIndex(def->getOperand(0));
      if (!rhs && !lhs) return std::nullopt;
      offset += rhs ? (minus ? -*rhs : *rhs) : *lhs;
      v = def->getOperand(rhs ? 0 : 1);
    } else if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(def)) {
      auto const var = variableOf(ld.getMemref());
      if (auto temporary = var.root.getDefiningOp<hlfir::AssociateOp>()) {
        v = temporary.getSource();
        continue;
      }
      auto const writes = var.id ? writesTo(var) : std::nullopt;
      if (!writes) return std::nullopt;
      if (!var.root.getDefiningOp<fir::AllocaOp>() || writes->values.size() != 1 || writes->writers.size() != 1 ||
          !mlir::DominanceInfo().properlyDominates(writes->writers.front(), ld.getOperation()))
        return Sum{var.id, var.component, offset, ld.getOperation(), writes->writers};
      v = writes->values.front();
    } else {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

/// The dimensions of an allocatable at the element designate ``eltDg``: those of the only ALLOCATE of the variable in
/// the function, if it runs before every execution of ``eltDg``.  Empty when that is not certain.
llvm::SmallVector<Dim, 4> allocatedDims(hlfir::DesignateOp eltDg) {
  auto load = eltDg.getMemref().getDefiningOp<fir::LoadOp>();
  if (!load || eltDg.getComponentAttr()) return {};
  auto const var = variableOf(load.getMemref());
  if (!var.id || var.component) return {};
  auto func = eltDg->getParentOfType<mlir::func::FuncOp>();
  llvm::SmallVector<mlir::Value, 8> aliases(var.addresses.begin(), var.addresses.end());
  fir::StoreOp allocate;
  fir::EmboxOp box;
  for (size_t i = 0; i < aliases.size(); ++i) {
    mlir::Value const alias = aliases[i];
    for (mlir::Operation* const op : alias.getUsers()) {
      if (mlir::isa<fir::LoadOp>(op)) continue;
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(op)) {
        aliases.append({decl.getResult(0), decl.getResult(1)});
        continue;
      }
      auto store = mlir::dyn_cast<fir::StoreOp>(op);
      auto stored =
          store && store.getMemref() == alias ? store.getValue().getDefiningOp<fir::EmboxOp>() : fir::EmboxOp{};
      if (!stored) return {};
      if (peelFirConverts(stored.getMemref()).getDefiningOp<fir::ZeroOp>())
        continue;  // DEALLOCATE, or not allocated yet
      if (allocate) return {};
      allocate = store;
      box = stored;
    }
  }
  if (!allocate || !mlir::DominanceInfo(func).properlyDominates(allocate.getOperation(), load.getOperation()))
    return {};
  return dimsOf(box.getShape());
}

/// True when the ``n`` elements from the parent element on provably stay inside the parent's first dimension: then the
/// section ``parent(e0:e0+n-1, e1, ...)`` names exactly the associated elements.
bool withinFirstDimension(hlfir::DesignateOp eltDg, llvm::SmallVector<Dim, 4> dims, mlir::Value n) {
  if (eltDg.getIndices().size() == 1) return true;
  if (dims.empty()) dims = allocatedDims(eltDg);
  if (dims.size() != eltDg.getIndices().size()) return false;
  auto count = sumOf(n);
  auto e0 = sumOf(eltDg.getIndices()[0]);
  auto lb0 = dims[0].lb ? sumOf(dims[0].lb) : Sum{nullptr, {}, 1};
  auto ext0 = sumOf(dims[0].extent);
  if (!count || !e0 || !lb0 || !ext0 || !e0->sameVariable(*lb0) || !count->sameVariable(*ext0)) return false;
  return (e0->offset - lb0->offset) + count->offset <= ext0->offset;
}

/// The element designates that reach the formal through its declare and through re-declares of the formal in
/// inlined callees (``init_zero_contiguous_dp(var, n)`` passing ``var`` on to ``init_contiguous_dp``).  False when
/// any other use exists, or a re-declare has lower bounds other than 1.
bool collectElementUses(hlfir::DeclareOp decl, llvm::SmallVectorImpl<hlfir::DesignateOp>& uses,
                        llvm::SmallVectorImpl<hlfir::DeclareOp>& redeclares) {
  for (mlir::Value const r : {decl.getResult(0), decl.getResult(1)}) {
    for (auto* u : r.getUsers()) {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
        bool const element = dg.getMemref() == r && dg.getIndices().size() == 1 && !dg.getComponentAttr() &&
                             dg.getSubstring().empty() && !dg.getComplexPart() &&
                             llvm::none_of(dg.getIsTriplet(), [](bool t) { return t; });
        if (!element) return false;
        uses.push_back(dg);
        continue;
      }
      if (auto inner = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        auto shape =
            inner.getShape() ? mlir::dyn_cast_or_null<fir::ShapeOp>(inner.getShape().getDefiningOp()) : fir::ShapeOp{};
        if (inner.getMemref() != r || !shape || shape.getExtents().size() != 1) return false;
        redeclares.push_back(inner);
        if (!collectElementUses(inner, uses, redeclares)) return false;
        continue;
      }
      return false;
    }
  }
  return true;
}

/// Whether the elements from ``v`` on are contiguous in the bridge's storage, so that a dummy can be a view with
/// column-major strides over its own shape.  Not behind a copy-in, which the bridge reads as its strided
/// section, nor in a member of an array element, which it flattens with the record dimensions leading.
bool isContiguousStorage(mlir::Value v) {
  bool member = false;
  while (auto* def = v.getDefiningOp()) {
    if (mlir::isa<hlfir::CopyInOp>(def)) return false;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
      if (member && !dg.getIndices().empty()) return false;
      member = member || static_cast<bool>(dg.getComponentAttr());
    } else if (!mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp, fir::LoadOp, fir::EmboxOp, fir::ReboxOp>(
                   def)) {
      break;
    }
    v = def->getOperand(0);
  }
  return true;
}

struct RewriteSequenceAssociationPass
    : public mlir::PassWrapper<RewriteSequenceAssociationPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewriteSequenceAssociationPass)

  llvm::StringRef getArgument() const final { return "hlfir-rewrite-sequence-association"; }
  llvm::StringRef getDescription() const final {
    return "Replace Fortran sequence-association adapters "
           "(scalar element passed to array dummy) with an "
           "explicit section designate of the parent array.";
  }

  void runOnOperation() override {
    llvm::SmallVector<fir::ConvertOp, 8> targets;
    getOperation().walk([&](fir::ConvertOp c) {
      if (matchSeqAdapter(c)) targets.push_back(c);
    });
    for (auto c : targets)
      if (mlir::failed(rewrite(c))) {
        signalPassFailure();
        return;
      }
    if (mlir::failed(foldNestedSections())) signalPassFailure();
  }

 private:
  /// Rewrite every section taken directly of a section into one section of the latter's parent.  Removing a dummy's
  /// declare above leaves such chains, and everything downstream reads a designate's indices against its memref's
  /// declare, so the outer offset would be lost.  Element designates stay: the bridge composes one level.
  mlir::LogicalResult foldNestedSections() {
    llvm::SmallVector<hlfir::DesignateOp, 16> sections;
    getOperation().walk<mlir::WalkOrder::PreOrder>([&](hlfir::DesignateOp dg) {
      if (llvm::is_contained(dg.getIsTriplet(), true)) sections.push_back(dg);
    });
    // Program order folds a parent before its children, so one step reaches the root of any chain.
    for (auto dg : sections) {
      mlir::Value memref = dg.getMemref();
      while (auto cv = memref.getDefiningOp<fir::ConvertOp>()) memref = cv.getValue();
      auto parent = memref.getDefiningOp<hlfir::DesignateOp>();
      if (!parent || !llvm::is_contained(parent.getIsTriplet(), true)) continue;
      if (dg.getComponentAttr() || parent.getComponentAttr() || dg.getComplexPart() || parent.getComplexPart() ||
          !dg.getSubstring().empty() || !parent.getSubstring().empty())
        return dg.emitError(
            "hlfir-rewrite-sequence-association: a section of a section with a component, complex part or substring "
            "cannot be folded");

      mlir::OpBuilder b(dg);
      auto loc = dg.getLoc();
      auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(1)).getResult();
      auto const outerIdx = parent.getIndices();
      auto const innerIdx = dg.getIndices();
      auto const innerTriplets = dg.getIsTriplet();
      llvm::SmallVector<mlir::Value, 12> indices;
      llvm::SmallVector<bool, 4> isTriplet;
      unsigned outer = 0;
      unsigned inner = 0;
      size_t dim = 0;
      for (bool const sliced : parent.getIsTriplet()) {
        if (!sliced) {
          indices.push_back(outerIdx[outer++]);
          isTriplet.push_back(false);
          continue;
        }
        if (dim >= innerTriplets.size())
          return dg.emitError("hlfir-rewrite-sequence-association: a section has another rank than its parent section");
        mlir::Value const lo = toIndexValue(b, loc, outerIdx[outer]);
        mlir::Value const stride = toIndexValue(b, loc, outerIdx[outer + 2]);
        outer += 3;
        // Position ``p`` of the parent section is element ``lo + (p - 1) * stride`` of its own parent.
        auto position = [&](mlir::Value p) -> mlir::Value {
          mlir::Value const steps = b.create<mlir::arith::SubIOp>(loc, toIndexValue(b, loc, p), c1);
          return b.create<mlir::arith::AddIOp>(loc, lo, b.create<mlir::arith::MulIOp>(loc, steps, stride));
        };
        bool const triplet = innerTriplets[dim++];
        indices.push_back(position(innerIdx[inner]));
        if (triplet) {
          indices.push_back(position(innerIdx[inner + 1]));
          indices.push_back(b.create<mlir::arith::MulIOp>(loc, toIndexValue(b, loc, innerIdx[inner + 2]), stride));
          inner += 3;
        } else {
          inner += 1;
        }
        isTriplet.push_back(triplet);
      }
      if (dim != innerTriplets.size())
        return dg.emitError("hlfir-rewrite-sequence-association: a section has another rank than its parent section");
      dg.getIndicesMutable().assign(indices);
      dg.setIsTriplet(isTriplet);
      dg.getMemrefMutable().assign(parent.getMemref());
    }
    return mlir::success();
  }

  /// Replace each ``formal(i)`` in ``uses`` by the parent element at offset ``i - 1`` from ``eltDg`` in array
  /// element order: carry the offset through the leading dimensions, ``j_d = lb_d + (o_d mod ext_d)``,
  /// ``o_{d+1} = o_d div ext_d``, with ``o_0 = (i - 1) + (e_0 - lb_0)`` and ``o_d`` gaining ``e_d - lb_d``; the last
  /// dimension takes ``e_last + o_last``.  Offsets are nonnegative, so signed division and remainder are exact.
  static void delineariseElementUses(hlfir::DesignateOp eltDg, llvm::ArrayRef<Dim> dims,
                                     llvm::ArrayRef<hlfir::DesignateOp> uses) {
    size_t const rank = dims.size();
    for (auto use : uses) {
      mlir::OpBuilder b(use);
      auto loc = use.getLoc();
      auto idxTy = b.getIndexType();
      auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1)).getResult();
      mlir::Value offset = b.create<mlir::arith::SubIOp>(loc, toIndexValue(b, loc, use.getIndices()[0]), c1);
      llvm::SmallVector<mlir::Value, 4> indices;
      for (size_t d = 0; d < rank; ++d) {
        mlir::Value const lb = dims[d].lb ? toIndexValue(b, loc, dims[d].lb) : c1;
        mlir::Value const e = toIndexValue(b, loc, eltDg.getIndices()[d]);
        if (d + 1 == rank) {
          indices.push_back(b.create<mlir::arith::AddIOp>(loc, e, offset));
          break;
        }
        mlir::Value const ext = toIndexValue(b, loc, dims[d].extent);
        mlir::Value const start = b.create<mlir::arith::SubIOp>(loc, e, lb);
        mlir::Value const o = b.create<mlir::arith::AddIOp>(loc, offset, start);
        indices.push_back(b.create<mlir::arith::AddIOp>(loc, lb, b.create<mlir::arith::RemSIOp>(loc, o, ext)));
        offset = b.create<mlir::arith::DivSIOp>(loc, o, ext);
      }
      llvm::SmallVector<bool, 4> const isTriplet(rank, false);
      auto element = b.create<hlfir::DesignateOp>(
          loc, use.getResult().getType(), eltDg.getMemref(), eltDg.getComponentAttr(), eltDg.getComponentShape(),
          mlir::ValueRange{indices}, b.getDenseBoolArrayAttr(isTriplet), mlir::ValueRange{}, mlir::BoolAttr{},
          mlir::Value{}, mlir::ValueRange{}, fir::FortranVariableFlagsAttr{});
      use.getResult().replaceAllUsesWith(element.getResult());
      use.erase();
    }
  }

  static mlir::LogicalResult rewrite(fir::ConvertOp conv) {
    auto eltDg = matchSeqAdapter(conv);
    if (!eltDg) return mlir::success();

    auto formalDecl = firstUser<hlfir::DeclareOp>(conv.getResult());
    if (!formalDecl) return mlir::success();

    // The formal's declared length, constant when it folds, else the runtime extent value.
    auto shapeVal = formalDecl.getShape();
    if (!shapeVal) return mlir::success();
    auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeVal.getDefiningOp());
    // The bridge makes the dummy a view from the element on when the adapter stays.
    auto keepForView = [&](llvm::StringRef reach) -> mlir::LogicalResult {
      if (isContiguousStorage(eltDg.getResult())) return mlir::success();
      auto const uniq = formalDecl.getUniqName().str();
      return conv.emitError("hlfir-rewrite-sequence-association: an array element is passed to the dummy ``")
             << uniq.substr(uniq.rfind('E') + 1) << "`` " << reach
             << ", and the storage behind it is not contiguous (a strided section, or a member of an array of records)";
    };
    if (dimsOf(shapeVal).size() > 1) return keepForView("of rank 2 or more");
    if (!shapeOp) return mlir::success();
    mlir::Value const extentVal = shapeOp.getExtents()[0];
    auto Nopt = traceConstIndex(extentVal);
    if (Nopt && *Nopt <= 0) return mlir::success();

    mlir::Value const lo = eltDg.getIndices()[0];

    // A multi-dimensional parent whose associated elements may run past its first dimension (ICON's
    // ``init_zero_contiguous_dp(z_rho_e(1, 1, jb), nproma * nlev * n)``): a section would index out of bounds and tie
    // the code to column-major layout, so each ``formal(i)`` becomes the parent element at the same array element
    // order position instead.  A formal used as a whole (``var = 0``, ``sum(var)``) has no single index to split and
    // becomes a view.
    if (auto dims = parentDims(eltDg); !withinFirstDimension(eltDg, dims, extentVal)) {
      llvm::SmallVector<hlfir::DesignateOp, 8> uses;
      llvm::SmallVector<hlfir::DeclareOp, 4> redeclares;
      if (!dims.empty() && collectElementUses(formalDecl, uses, redeclares)) {
        delineariseElementUses(eltDg, dims, uses);
        for (auto it = redeclares.rbegin(); it != redeclares.rend(); ++it) it->erase();
        formalDecl.erase();
        conv.erase();
        if (eltDg.getResult().use_empty()) eltDg.erase();
        return mlir::success();
      }
      return keepForView("that may reach past the first dimension of the array");
    }

    // Otherwise a section of the parent's FIRST dimension (the column-major one the formal strides over), with the
    // other indices passed through.  A callee reading single elements through the formal keeps its declare, repointed
    // to ``box_addr`` of the section, so that extract_vars composes ``cac(i) -> parent(i, ...)``.  Erasing it would
    // collapse the rank of the memlet.  That needs a constant extent: the section then precedes the declare.  A
    // runtime extent is only defined inside the inlined callee, so the section goes after the declare.
    bool elementAccess = false;
    for (mlir::Value const r : {formalDecl.getResult(0), formalDecl.getResult(1)})
      for (auto* u : r.getUsers())
        if (mlir::isa<hlfir::DesignateOp>(u)) elementAccess = true;
    bool const keepDeclare = elementAccess && Nopt;

    mlir::OpBuilder b(keepDeclare ? formalDecl.getOperation() : formalDecl->getNextNode());
    auto loc = conv.getLoc();
    auto idxTy = b.getIndexType();
    mlir::Value const loIdx = toIndexValue(b, loc, lo);
    auto c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));

    mlir::Value hi;
    mlir::Value sectionShape;
    fir::SequenceType sectionSeqTy;
    auto refTy = mlir::cast<fir::ReferenceType>(conv.getResult().getType());
    auto eleTy = mlir::cast<fir::SequenceType>(refTy.getEleTy()).getEleTy();
    if (Nopt) {
      int64_t const N = *Nopt;
      auto cN = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N));
      auto cNm1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(N - 1));
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, cNm1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{cN.getResult()}).getResult();
      sectionSeqTy = fir::SequenceType::get({N}, eleTy);
    } else {
      mlir::Value const extentIdx = toIndexValue(b, loc, extentVal);
      auto extentMinus1 = b.create<mlir::arith::SubIOp>(loc, extentIdx, c1.getResult()).getResult();
      hi = b.create<mlir::arith::AddIOp>(loc, loIdx, extentMinus1).getResult();
      sectionShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{extentIdx}).getResult();
      sectionSeqTy = fir::SequenceType::get({fir::SequenceType::getUnknownExtent()}, eleTy);
    }
    auto boxTy = fir::BoxType::get(sectionSeqTy);

    auto parent = eltDg.getMemref();
    llvm::SmallVector<mlir::Value, 6> tripletOps{loIdx, hi, c1.getResult()};
    llvm::SmallVector<bool, 6> isTriplet{true};
    for (size_t i = 1; i < eltDg.getIndices().size(); ++i) {
      tripletOps.push_back(toIndexValue(b, loc, eltDg.getIndices()[i]));
      isTriplet.push_back(false);
    }
    auto sectionDg = b.create<hlfir::DesignateOp>(loc,
                                                  /*resultType0=*/boxTy,
                                                  /*memref=*/parent,
                                                  /*component=*/eltDg.getComponentAttr(),
                                                  /*component_shape=*/eltDg.getComponentShape(),
                                                  /*indices=*/mlir::ValueRange{tripletOps},
                                                  /*is_triplet=*/b.getDenseBoolArrayAttr(isTriplet),
                                                  /*substring=*/mlir::ValueRange{},
                                                  /*complex_part=*/mlir::BoolAttr{},
                                                  /*shape=*/sectionShape,
                                                  /*typeparams=*/mlir::ValueRange{},
                                                  /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});

    if (keepDeclare) {
      auto boxAddr = b.create<fir::BoxAddrOp>(loc, refTy, sectionDg.getResult());
      formalDecl.getMemrefMutable().assign(boxAddr.getResult());
      conv.erase();
      if (eltDg.getResult().use_empty()) eltDg.erase();
      return mlir::success();
    }

    // Both results of the declare (box view and raw ref) resolve to the section.
    mlir::Value sectionResult = sectionDg.getResult();
    auto rewireResult = [&](mlir::Value r) {
      if (r.use_empty()) return;
      mlir::Value replacement = sectionResult;
      if (r.getType() != sectionResult.getType()) {
        // box to ref is an illegal fir.convert.  The section is contiguous (sequence association), so box_addr is
        // valid.
        if (mlir::isa<fir::ReferenceType>(r.getType()) && mlir::isa<fir::BaseBoxType>(sectionResult.getType())) {
          replacement = b.create<fir::BoxAddrOp>(loc, r.getType(), sectionResult).getResult();
        } else {
          replacement = b.create<fir::ConvertOp>(loc, r.getType(), sectionResult).getResult();
        }
      }
      r.replaceAllUsesWith(replacement);
    };
    rewireResult(formalDecl.getResult(0));
    rewireResult(formalDecl.getResult(1));

    formalDecl.erase();
    conv.erase();
    if (eltDg.getResult().use_empty()) eltDg.erase();
    return mlir::success();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRewriteSequenceAssociationPass() {
  return std::make_unique<RewriteSequenceAssociationPass>();
}

}  // namespace hlfir_bridge
