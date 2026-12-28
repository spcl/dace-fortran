// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// buildElementalAssign, the MERGE libcall and the condition renderers (buildBoolExpr, buildExprWithSubscripts).
#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "bridge/ast/ast_helpers.h"
#include "bridge/ast/ast_internal.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace hlfir_bridge {

// Whether ``ref`` is a whole variable, which the MERGE node takes by name.
static bool isWholeVariable(mlir::Value ref) {
  if (auto ld = ref.getDefiningOp<fir::LoadOp>()) ref = ld.getMemref();
  return ref.getDefiningOp<hlfir::DeclareOp>() != nullptr;
}

// Whether ``ref`` is a scalar variable, or element ``(i, j, ...)`` of a whole array for the iterators of ``block``.
static bool readsWholeOperand(mlir::Value ref, mlir::Block& block) {
  auto dg = ref.getDefiningOp<hlfir::DesignateOp>();
  if (!dg) return isWholeVariable(ref);
  if (dg.getComponentAttr() || !isWholeVariable(dg.getMemref()) || dg.getIndices().size() != block.getNumArguments())
    return false;
  for (auto [index, iter] : llvm::zip(dg.getIndices(), block.getArguments())) {
    // A non-default lower bound shifts the iterator: ``i + (lb - 1)``.
    mlir::Value v = index;
    if (auto add = v.getDefiningOp<mlir::arith::AddIOp>()) v = add.getLhs() == iter ? add.getLhs() : add.getRhs();
    if (v != iter) return false;
  }
  return true;
}

std::vector<ASTNode> buildMergeLibcall(hlfir::AssignOp assign, hlfir::ElementalOp elem) {
  auto& region = elem.getRegion();
  if (region.empty()) return {};
  auto& block = region.front();

  mlir::Value const yielded = yieldedElement(block);
  if (!yielded) return {};
  auto sel = mlir::dyn_cast_or_null<mlir::arith::SelectOp>(yielded.getDefiningOp());
  if (!sel) return {};

  // Each select operand must be a load of a designate or declare. Anything else takes buildElementalAssign's generic
  // tasklet path.
  auto traceLoadSource = [&block](mlir::Value v) -> std::string {
    for (int i = 0; i < 8; ++i) {
      auto* op = v.getDefiningOp();
      if (!op) return "";
      auto cv = mlir::dyn_cast<fir::ConvertOp>(op);
      if (!cv) break;
      v = cv.getValue();
    }
    auto* op = v.getDefiningOp();
    if (!op) return "";
    auto ld = mlir::dyn_cast<fir::LoadOp>(op);
    if (!ld) return "";
    return readsWholeOperand(ld.getMemref(), block) ? traceToDecl(ld.getMemref()) : "";
  };

  std::string const mask_name = traceLoadSource(sel.getCondition());
  std::string const t_name = traceLoadSource(sel.getTrueValue());
  std::string const f_name = traceLoadSource(sel.getFalseValue());
  if (mask_name.empty() || t_name.empty() || f_name.empty() || !isWholeVariable(assign.getOperand(1))) return {};

  ASTNode lib;
  lib.kind = "libcall";
  lib.callee = "merge";
  auto dest = assign.getOperand(1);
  lib.target = targetName(dest);
  lib.target_is_array = isArrayRef(dest.getType());
  // MergeLibraryNode connector order: ``_t``, ``_f``, ``_mask``.
  lib.call_args.push_back(t_name);
  lib.call_args.push_back(f_name);
  lib.call_args.push_back(mask_name);
  return {std::move(lib)};
}

/// ``b = <elemental>``: one loop per shape dim (iters ei0, ei1, ...) around an elementwise assign.
std::vector<ASTNode> buildElementalAssign(hlfir::AssignOp assign, hlfir::ElementalOp elem) {
  auto dest = assign.getOperand(1);
  auto shape = elem.getShape();
  auto& region = elem.getRegion();
  if (region.empty()) return {};
  auto& block = region.front();
  unsigned const rank = block.getNumArguments();

  ASTNode inner;
  inner.kind = "assign";
  inner.target = targetName(dest);
  inner.target_is_array = true;

  IndexBindings bindings;
  auto const iter_names = bindings.bindIterators(block, "ei");

  // Write index per dim of the target: a triplet dim takes an iter rebased by its lower bound, a scalar dim its own
  // expr (elemental rank = triplet count, not the array's rank).
  AccessInfo wa;
  wa.array_name = inner.target;
  wa.is_write = true;
  auto writeIndex = [&wa](const std::string& var, std::string expr) {
    wa.index_vars.push_back(var);
    wa.index_exprs.push_back(std::move(expr));
  };
  auto dstDg = dest.getDefiningOp<hlfir::DesignateOp>();
  if (dstDg && dstDg.getComponentAttr() && dstDg.getIsTriplet().empty() && dstDg.getIndices().empty() &&
      isArrayRef(dstDg.getResult().getType())) {
    // Whole-member array LHS (``arr(jc,jk) % x``) has no triplet subscript, and a rank-0 write memlet does not compile:
    // take the record dims from the chain and append the member's dims.
    auto [arr, recDims] = expandDesignateChain(dstDg);
    if (!arr.empty()) {
      inner.target = arr;
      wa.array_name = arr;
    }
    for (auto& de : recDims) writeIndex(de.var, de.expr);
    // The member's lower bounds are on the designate that names it.
    auto const lbs = classifyShapeOperand(componentBoundsShape(dstDg)).lbs;
    for (unsigned i = 0; i < iter_names.size(); ++i) {
      auto const lb = i < lbs.size() ? traceConstInt(lbs[i]) : std::nullopt;
      writeIndex(iter_names[i], positionToIndex(iter_names[i], lb ? std::to_string(*lb) : "1"));
    }
  } else if (dstDg) {
    auto idxOps = dstDg.getIndices();
    unsigned cursor = 0;
    unsigned tDim = 0;
    for (bool const isT : dstDg.getIsTriplet()) {
      if (isT && tDim < rank && cursor + 3 <= idxOps.size()) {
        std::string ix = iter_names[tDim];
        if (auto lo = traceConstInt(idxOps[cursor])) {
          ix = offsetExpr(ix, *lo - 1);
        } else {
          auto loExpr = buildIndexExpr(idxOps[cursor], 0);
          if (!loExpr.empty() && loExpr != "?") ix = "(" + ix + " + " + loExpr + " - 1)";
        }
        writeIndex(iter_names[tDim], std::move(ix));
        cursor += 3;
        tDim++;
      } else if (!isT && cursor < idxOps.size()) {
        auto sc = buildIndexExpr(idxOps[cursor], 0);
        if (sc.empty()) sc = "?";
        writeIndex(sc, sc);
        cursor += 1;
      } else {
        // Malformed operand list: keep the cursor moving.
        cursor += isT ? 3 : 1;
        if (isT) tDim++;
      }
    }
  } else {
    for (unsigned i = 0; i < iter_names.size(); ++i)
      writeIndex(iter_names[i], positionToIndex(iter_names[i], declaredLowerBound(dest, inner.target, i)));
  }
  inner.accesses.push_back(std::move(wa));

  mlir::Value const yielded = yieldedElement(block);

  // A libcall expr in the body (``hlfir.apply`` of matmul, ...) is materialised into a ``_libtmp_`` transient before
  // the loop, else buildExpr renders "?".
  std::vector<ASTNode> preNodes;
  // Declares the transient for ``producer``'s result and returns the libcall node that fills it, operands unset.
  auto libCallIntoTmp = [&preNodes](mlir::Operation* producer) {
    std::string const tmp = "_libtmp_" + std::to_string(kLibTmpCounter++);
    kHlfirExprToTransient[producer] = tmp;
    mlir::Type const rty = producer->getResult(0).getType();
    auto const tmpShape = exprResultShape(rty, producer);
    preNodes.push_back(declareTransient(tmp, exprDtypeString(rty), tmpShape, !tmpShape.empty()));
    ASTNode lib;
    lib.kind = "libcall";
    lib.target = tmp;
    lib.target_is_array = !tmpShape.empty();
    lib.callee = libcallNameForExprOp(producer);
    return lib;
  };
  // The array operands of the libcall ``producer`` as ``call_args``, materialising those that have no declare (an
  // inline elemental, a nested libcall).
  std::function<void(ASTNode&, mlir::Operation*)> pushOperands = [&](ASTNode& node, mlir::Operation* producer) {
    // COUNT's DIM is no operand of the node.
    llvm::SmallVector<mlir::Value> operands(producer->getOperands());
    if (mlir::isa<hlfir::CountOp>(producer) && operands.size() > 1) {
      pushConstantDim(operands[1], operands[0], node, "COUNT");
      operands.resize(1);
    }
    unsigned argIdx = 0;
    for (auto operand : operands) {
      auto [n, sub] = resolveDesignateSliceSubset(operand, node.callee, argIdx++);
      if (auto* od = n.empty() ? operand.getDefiningOp() : nullptr) {
        if (auto inner_elem = mlir::dyn_cast<hlfir::ElementalOp>(od)) {
          auto [trName, mat_nodes] = materialiseElementalForLibcall(inner_elem);
          if (!trName.empty()) {
            for (auto& mn : mat_nodes) preNodes.push_back(std::move(mn));
            n = std::move(trName);
          }
        } else if (libcallNameForExprOp(od)) {
          // Memoised: two consumers of one transpose share the transient.
          if (auto it = kHlfirExprToTransient.find(od); it != kHlfirExprToTransient.end()) {
            n = it->second;
          } else {
            ASTNode nested = libCallIntoTmp(od);
            pushOperands(nested, od);
            n = nested.target;
            preNodes.push_back(std::move(nested));
          }
        }
      }
      node.call_args.push_back(n);
      node.call_arg_subsets.push_back(sub);
    }
  };
  if (yielded) {
    std::function<void(mlir::Value, int)> findApplies = [&](mlir::Value v, int depth) {
      if (depth > 40 || !v) return;
      auto* op = v.getDefiningOp();
      if (!op) return;
      auto apply = mlir::dyn_cast<hlfir::ApplyOp>(op);
      if (!apply) {
        for (auto operand : op->getOperands()) findApplies(operand, depth + 1);
        return;
      }
      auto* srcOp = apply.getExpr().getDefiningOp();
      if (!srcOp) return;
      // Inner elemental: walk its body, its operands are only shapes (nested ``MATMUL(TRANSPOSE())/tpi``).
      if (auto inner_elem = mlir::dyn_cast<hlfir::ElementalOp>(srcOp)) {
        if (!inner_elem.getRegion().empty()) findApplies(yieldedElement(inner_elem.getRegion().front()), depth + 1);
        return;
      }
      if (!libcallNameForExprOp(srcOp) || kHlfirExprToTransient.count(srcOp)) return;
      ASTNode lib = libCallIntoTmp(srcOp);
      // CSHIFT: the scalar shift goes to options["shift"], not call_args, else emit_library builds shift=None and
      // ``__shift`` stays unassigned.
      if (auto cshOp = mlir::dyn_cast<hlfir::CShiftOp>(srcOp)) {
        auto [arrName, arrSub] = resolveDesignateSliceSubset(cshOp.getArray(), "cshift", 0);
        if (arrName.empty())
          if (auto ae = cshOp.getArray().getDefiningOp<hlfir::ElementalOp>()) {
            auto [trName, mat] = materialiseElementalForLibcall(ae);
            if (!trName.empty()) {
              for (auto& mn : mat) preNodes.push_back(std::move(mn));
              arrName = std::move(trName);
            }
          }
        lib.call_args.push_back(arrName);
        lib.call_arg_subsets.push_back(arrSub);
        auto shiftVal = cshOp.getShift();
        if (auto c = traceConstInt(shiftVal)) {
          lib.options["shift"] = std::to_string(*c);
        } else {
          auto sExpr = buildIndexExpr(shiftVal, 0);
          if (!sExpr.empty() && sExpr != "?") lib.options["shift"] = sExpr;
        }
        if (auto dim = cshOp.getDim()) pushConstantDim(dim, cshOp.getArray(), lib, "CSHIFT");
        preNodes.push_back(std::move(lib));
        return;
      }
      pushOperands(lib, srcOp);
      preNodes.push_back(std::move(lib));
    };
    findApplies(yielded, 0);
  }

  // Bare names, as emit_tasklet's connector wiring expects: a subscripted a[ei0-1] would leak ei0 as a free symbol.
  {
    NoSubscriptGuard const g;
    inner.expr = yielded ? buildExpr(yielded, 0) : "?";
  }
  // One AccessInfo per occurrence: emit_tasklet counts array names in the RHS, so ``x * x`` needs two.
  if (yielded) collectReadAccesses(yielded, inner.accesses, 0);

  auto nest = [&](ASTNode body) { return wrapInUnitLoops(std::move(body), iter_names, elementalExtents(shape, rank)); };
  // Fortran evaluates the RHS first: a read of the target at another element goes through a buffer. Subscripts that
  // differ only where no iterator appears name the written element or a slice the assignment leaves alone.
  AccessInfo const write = inner.accesses[0];
  auto iterated = [&](const std::string& index) {
    return std::any_of(iter_names.begin(), iter_names.end(),
                       [&](const std::string& it) { return index.find(it) != std::string::npos; });
  };
  bool const overlaps = std::any_of(inner.accesses.begin() + 1, inner.accesses.end(), [&](const AccessInfo& a) {
    if (a.array_name != inner.target) return false;
    if (a.index_exprs.size() != write.index_exprs.size()) return true;
    for (size_t i = 0; i < a.index_exprs.size(); ++i)
      if (a.index_exprs[i] != write.index_exprs[i] && (iterated(a.index_exprs[i]) || iterated(write.index_exprs[i])))
        return true;
    return false;
  });
  ASTNode current = inner;
  if (overlaps) {
    std::string const buffer = "_rhs_buffer_" + std::to_string(kSynthTransientCounter++);
    AccessInfo element;
    element.array_name = buffer;
    element.index_vars = iter_names;
    element.index_exprs = iter_names;
    preNodes.push_back(declareTransient(buffer, exprDtypeString(elem.getType()), elementalExtents(shape, rank)));

    ASTNode fill = inner;
    fill.target = buffer;
    fill.accesses[0] = element;
    fill.accesses[0].is_write = true;
    preNodes.push_back(nest(std::move(fill)));

    current.expr = buffer;
    current.accesses = {write, element};
    current.accesses[1].is_read = true;
  }
  preNodes.push_back(nest(std::move(current)));
  return preNodes;
}

/// The Python operator of a cmpi predicate. Unsigned predicates render like the signed ones.
std::string cmpiPredStr(mlir::arith::CmpIPredicate p) {
  using P = mlir::arith::CmpIPredicate;
  switch (p) {
    case P::slt:
    case P::ult:
      return "<";
    case P::sle:
    case P::ule:
      return "<=";
    case P::sgt:
    case P::ugt:
      return ">";
    case P::sge:
    case P::uge:
      return ">=";
    case P::eq:
      return "==";
    case P::ne:
      return "!=";
  }
  return "";
}

/// The same for cmpf: ordered and unordered collapse, a Python condition cannot express NaN handling.
std::string cmpfPredStr(mlir::arith::CmpFPredicate p) {
  using P = mlir::arith::CmpFPredicate;
  switch (p) {
    case P::OLT:
    case P::ULT:
      return "<";
    case P::OLE:
    case P::ULE:
      return "<=";
    case P::OGT:
    case P::UGT:
      return ">";
    case P::OGE:
    case P::UGE:
      return ">=";
    case P::OEQ:
    case P::UEQ:
      return "==";
    case P::ONE:
    case P::UNE:
      return "!=";
    default:
      return "";
  }
}

/// ``a <pyOp> b <pyOp> c ...`` over ``elems``, left-associated.
static std::string foldPyOp(llvm::StringRef pyOp, const std::vector<std::string>& elems) {
  if (elems.empty()) return "?";
  std::string acc = elems[0];
  for (size_t i = 1; i < elems.size(); ++i) acc = applyPyOp(pyOp, acc, elems[i]);
  return acc;
}

/// buildExpr with explicit subscripts (``a[(i)-1]``): an interstate-edge condition has no memlet-wired connectors.
std::string buildExprWithSubscripts(mlir::Value val, int d) {
  if (d > limits::kBuildExprDepth || !val) return "?";
  auto* def = val.getDefiningOp();
  if (!def) {
    // Block args (loop inductions, elemental iters).
    auto r = resolveIndex(val);
    return r.empty() ? "?" : r;
  }
  // A condition reduction materialised into a scalar.
  if (auto it = kCondReductionScalars.find(def); it != kCondReductionScalars.end()) return it->second;

  if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
    if (mlir::isa<fir::LogicalType>(conv.getValue().getType()) && conv.getValue().getType() != conv.getType())
      return logicalTruth(conv.getValue(), d + 1, &buildExprWithSubscripts);
    return castForConvert(conv.getValue().getType(), conv.getType(), buildExprWithSubscripts(conv.getValue(), d + 1));
  }
  // Peel hlfir.no_reassoc here: falling to buildExpr would emit a bare array name.
  if (def->getName().getStringRef() == "hlfir.no_reassoc" && def->getNumOperands() == 1)
    return buildExprWithSubscripts(def->getOperand(0), d + 1);

  // A reduction over a constant-extent section or elemental (at most 64 elements) is unfolded inline. ALL / ANY are
  // not: the dispatch IF handlers materialise them into AllNode / AnyNode.
  if (const ReductionSpec* spec = reductionSpec(def->getName().getStringRef()); spec && !spec->logical) {
    if (def->getNumOperands() == 0) return "?";
    auto src = def->getOperand(0);
    while (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(src.getDefiningOp())) src = cv.getValue();
    auto* sd = src.getDefiningOp();
    if (!sd) return "?";

    if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(sd)) {
      auto shapeOp = mlir::dyn_cast_or_null<fir::ShapeOp>(elem.getShape().getDefiningOp());
      if (!shapeOp) return "?";
      std::vector<int64_t> extents;
      int64_t total = 1;
      for (auto extVal : shapeOp.getExtents()) {
        auto ce = traceConstInt(extVal);
        if (!ce) return "?";
        extents.push_back(*ce);
        total *= *ce;
        if (total > 64) return "?";
      }
      auto& region = elem.getRegion();
      if (region.empty()) return "?";
      auto& block = region.front();
      if (block.getNumArguments() != extents.size()) return "?";
      mlir::Value const yielded = yieldedElement(block);
      if (!yielded) return "?";
      // Fortran 1-based index combinations, last dim fastest.
      std::vector<int64_t> cur(extents.size(), 1);
      auto incCur = [&]() -> bool {
        for (int i = static_cast<int>(extents.size()) - 1; i >= 0; --i) {
          if (cur[i] < extents[i]) {
            cur[i]++;
            return true;
          }
          cur[i] = 1;
        }
        return false;
      };
      std::vector<std::string> elems;
      do {
        IndexBindings bindings;
        for (unsigned i = 0; i < block.getNumArguments(); ++i)
          bindings.bind(block.getArgument(i), std::to_string(cur[i]));
        std::string es = buildExprWithSubscripts(yielded, d + 1);
        if (es.empty() || es.find('?') != std::string::npos) return "?";
        elems.push_back(std::move(es));
      } while (incCur());
      return foldPyOp(spec->pyOp, elems);
    }

    auto dg = mlir::dyn_cast<hlfir::DesignateOp>(sd);
    if (!dg) return "?";
    auto arr = traceToDecl(dg.getMemref());
    if (arr.empty()) return "?";
    auto triplets = dg.getIsTriplet();
    auto allIdx = dg.getIndices();
    if (triplets.empty()) return "?";
    struct DimSpec {
      bool isTriplet;
      std::vector<int64_t> values;  // triplet  --  enumerated 1-based values
      std::string scalarExpr;       // non-triplet  --  Fortran 1-based expr
    };
    std::vector<DimSpec> dims;
    unsigned cursor = 0;
    int64_t totalExtent = 1;
    for (bool const isT : triplets) {
      DimSpec ds;
      ds.isTriplet = isT;
      if (isT) {
        if (cursor + 3 > allIdx.size()) return "?";
        auto cLo = traceConstInt(allIdx[cursor]);
        auto cHi = traceConstInt(allIdx[cursor + 1]);
        auto cSt = traceConstInt(allIdx[cursor + 2]);
        if (!cLo || !cHi || !cSt || *cSt == 0) return "?";
        int64_t const lo = *cLo;
        int64_t const hi = *cHi;
        int64_t const st = *cSt;
        if (st > 0)
          for (int64_t v = lo; v <= hi; v += st) ds.values.push_back(v);
        else
          for (int64_t v = lo; v >= hi; v += st) ds.values.push_back(v);
        if (ds.values.empty()) return "?";
        totalExtent *= static_cast<int64_t>(ds.values.size());
        if (totalExtent > 64) return "?";
        cursor += 3;
      } else {
        if (cursor + 1 > allIdx.size()) return "?";
        ds.scalarExpr = buildIndexExpr(allIdx[cursor], d + 1);
        if (ds.scalarExpr.empty() || ds.scalarExpr == "?") return "?";
        cursor += 1;
      }
      dims.push_back(std::move(ds));
    }
    std::vector<size_t> cur(dims.size(), 0);
    auto incCounters = [&dims](std::vector<size_t>& c) -> bool {
      for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
        if (!dims[i].isTriplet) continue;
        if (c[i] + 1 < dims[i].values.size()) {
          c[i]++;
          return true;
        }
        c[i] = 0;
      }
      return false;
    };
    std::vector<std::string> elems;
    do {
      std::string s = arr + "[";
      bool first = true;
      for (size_t i = 0; i < dims.size(); ++i) {
        if (!first) s += ", ";
        if (dims[i].isTriplet)
          s += std::to_string(dims[i].values[cur[i]] - 1);
        else
          s += "(" + dims[i].scalarExpr + ") - 1";
        first = false;
      }
      s += "]";
      elems.push_back(std::move(s));
    } while (incCounters(cur));
    return foldPyOp(spec->pyOp, elems);
  }

  // Load of a designate, through converts: keep the subscript.
  if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
    mlir::Value mem = ld.getMemref();
    while (auto cv = mem.getDefiningOp<fir::ConvertOp>()) mem = cv.getValue();
    if (auto md = mem.getDefiningOp())
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(md)) {
        // The designate result, so ``g % c`` does not resolve to the struct base ``g``.
        auto arr = traceToDecl(dg.getResult());
        if (arr.empty()) return "?";
        return dg.getIndices().empty() ? arr : subscriptedElement(dg, arr);
      }
  }

  // Math intrinsics and arithmetic recurse here so array refs keep their subscripts.
  static const std::map<llvm::StringRef, std::string> unary_intrinsics = {
      {"math.absf", "abs"},    {"math.absi", "abs"},    {"math.sqrt", "sqrt"}, {"math.exp", "exp"},
      {"math.exp2", "exp2"},   {"math.log", "log"},     {"math.log2", "log2"}, {"math.log10", "log10"},
      {"math.sin", "sin"},     {"math.cos", "cos"},     {"math.tan", "tan"},   {"math.asin", "asin"},
      {"math.acos", "acos"},   {"math.atan", "atan"},   {"math.sinh", "sinh"}, {"math.cosh", "cosh"},
      {"math.tanh", "tanh"},   {"math.floor", "floor"}, {"math.ceil", "ceil"}, {"math.round", "round"},
      {"math.trunc", "trunc"},
  };
  auto nm = def->getName().getStringRef();
  if (auto it = unary_intrinsics.find(nm); it != unary_intrinsics.end() && def->getNumOperands() == 1)
    return it->second + "(" + buildExprWithSubscripts(def->getOperand(0), d + 1) + ")";

  static const std::map<llvm::StringRef, std::string> bin_ops = {
      {"arith.mulf", " * "}, {"arith.addf", " + "}, {"arith.subf", " - "}, {"arith.divf", " / "},
      {"arith.muli", " * "}, {"arith.addi", " + "}, {"arith.subi", " - "},
  };
  if (auto it = bin_ops.find(nm); it != bin_ops.end() && def->getNumOperands() == 2)
    return "(" + buildExprWithSubscripts(def->getOperand(0), d + 1) + it->second +
           buildExprWithSubscripts(def->getOperand(1), d + 1) + ")";
  if ((nm == "arith.divsi" || nm == "arith.divui") && def->getNumOperands() == 2) {
    const std::string a = buildExprWithSubscripts(def->getOperand(0), d + 1);
    const std::string b = buildExprWithSubscripts(def->getOperand(1), d + 1);
    return nm == "arith.divsi" ? truncatedDivision(a, b) : floorDivision(a, b);
  }
  if (nm == "arith.negf" && def->getNumOperands() == 1)
    return "(-" + buildExprWithSubscripts(def->getOperand(0), d + 1) + ")";

  // Exponentiation.
  if ((nm == "math.fpowi" || nm == "math.powf" || nm == "math.powi") && def->getNumOperands() == 2) {
    return "(" + buildExprWithSubscripts(def->getOperand(0), d + 1) + " ** " +
           buildExprWithSubscripts(def->getOperand(1), d + 1) + ")";
  }

  // Any other op: buildExpr with element reads still subscripted.
  ForceSubscriptsGuard const _force;
  return buildExpr(val, d + 1);
}

std::string logicalTruth(mlir::Value logical, int d, std::string (*render)(mlir::Value, int)) {
  if (auto conv = logical.getDefiningOp<fir::ConvertOp>(); conv && conv.getValue().getType().isInteger(1))
    return buildBoolExpr(conv.getValue(), d + 1);
  return "(" + render(logical, d + 1) + " != 0)";
}

std::string buildBoolExpr(mlir::Value val, int d) {
  if (d > limits::kBuildExprDepth) return "?";
  auto* def = val.getDefiningOp();
  if (!def) return "?";

  // scf.if result scalars hold 0 / 1.
  {
    auto it = kScfValueMap.find(val);
    if (it != kScfValueMap.end()) return it->second;
  }

  if (auto isp = mlir::dyn_cast<fir::IsPresentOp>(def)) {
    auto e = lowerIsPresent(isp.getVal());
    if (!e.empty()) return e;
    return "?";
  }

  // Casts are transparent: any non-zero integer is True.
  if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
    if (mlir::isa<fir::LogicalType>(conv.getValue().getType()))
      return logicalTruth(conv.getValue(), d + 1, kBoolExprNoSubscripts ? &buildExpr : &buildExprWithSubscripts);
    return buildBoolExpr(conv.getValue(), d + 1);
  }
  auto nm = def->getName().getStringRef();
  if (nm == "arith.trunci" || nm == "arith.extui" || nm == "arith.extsi") {
    if (def->getNumOperands() == 1) return buildBoolExpr(def->getOperand(0), d + 1);
  }

  // Every leaf renders the same way: bare names in a tasklet body (NoSubscriptGuard), subscripted in a condition.
  bool const bareNames = kBoolExprNoSubscripts;
  auto leafExpr = [bareNames](mlir::Value v, int d) -> std::string {
    return bareNames ? buildExpr(v, d) : buildExprWithSubscripts(v, d);
  };

  if (auto cmp = mlir::dyn_cast<mlir::arith::CmpFOp>(def)) {
    auto pred = cmpfPredStr(cmp.getPredicate());
    if (pred.empty()) return "?";
    return "(" + leafExpr(cmp.getLhs(), d + 1) + " " + pred + " " + leafExpr(cmp.getRhs(), d + 1) + ")";
  }
  if (auto cmp = mlir::dyn_cast<mlir::arith::CmpIOp>(def)) {
    // ALLOCATED / ASSOCIATED read the ``_allocated`` scalar.
    bool negated = false;
    if (mlir::Value const src = matchAssociatedStatusBoxRef(cmp, &negated))
      if (auto arrName = traceToDecl(src); !arrName.empty())
        return negated ? "(" + arrName + "_allocated == 0)" : arrName + "_allocated";
    auto pred = cmpiPredStr(cmp.getPredicate());
    if (pred.empty()) return "?";
    return "(" + leafExpr(cmp.getLhs(), d + 1) + " " + pred + " " + leafExpr(cmp.getRhs(), d + 1) + ")";
  }
  if (nm == "arith.andi" && def->getNumOperands() == 2)
    return "(" + buildBoolExpr(def->getOperand(0), d + 1) + " and " + buildBoolExpr(def->getOperand(1), d + 1) + ")";
  if (nm == "arith.ori" && def->getNumOperands() == 2)
    return "(" + buildBoolExpr(def->getOperand(0), d + 1) + " or " + buildBoolExpr(def->getOperand(1), d + 1) + ")";
  // ``xori %x, true`` is NOT, any other boolean xor is ``!=``.
  if (nm == "arith.xori" && def->getNumOperands() == 2) {
    auto* rhsDef = def->getOperand(1).getDefiningOp();
    if (auto c = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(rhsDef))
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue()))
        if (ia.getInt() == 1) return "(not " + buildBoolExpr(def->getOperand(0), d + 1) + ")";
    return "(" + buildBoolExpr(def->getOperand(0), d + 1) + " != " + buildBoolExpr(def->getOperand(1), d + 1) + ")";
  }
  if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return ia.getInt() ? "True" : "False";

  return leafExpr(val, d + 1);
}

/// The synth scalar of an scf result, allocated on first reference. The builder declares ``__sc_`` names itself.
std::string scfSynthName(mlir::Value v) {
  auto it = kScfValueMap.find(v);
  if (it != kScfValueMap.end()) return it->second;
  std::string s = "__sc_" + std::to_string(kScfValueCounter++);
  kScfValueMap[v] = s;
  return s;
}

}  // namespace hlfir_bridge
