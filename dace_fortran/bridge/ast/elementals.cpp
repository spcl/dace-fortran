// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Reduction and elemental builders, SELECT CASE, extent and designate-chain resolution.
#include <functional>
#include <string>
#include <vector>

#include "bridge/ast/ast_helpers.h"
#include "bridge/ast/ast_internal.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace hlfir_bridge {

void IndexBindings::bindApply(hlfir::ApplyOp apply, mlir::Block& body) {
  auto indices = apply.getIndices();
  for (unsigned i = 0; i < body.getNumArguments() && i < indices.size(); ++i)
    bind(body.getArgument(i), resolveIndex(indices[i]));
}

std::vector<std::string> IndexBindings::bindIterators(mlir::Block& body, const std::string& prefix) {
  std::vector<std::string> names;
  for (unsigned i = 0; i < body.getNumArguments(); ++i) {
    names.push_back(prefix + std::to_string(i));
    bind(body.getArgument(i), names.back());
  }
  return names;
}

mlir::Value yieldedElement(mlir::Block& body) {
  for (auto& op : body)
    if (auto y = mlir::dyn_cast<hlfir::YieldElementOp>(op)) return y.getElementValue();
  return {};
}

const ReductionSpec* reductionSpec(llvm::StringRef opName) {
  static const ReductionSpec kTable[] = {
      {"hlfir.sum", "lambda a, b: a + b", "0", "+", false},
      {"hlfir.product", "lambda a, b: a * b", "1", "*", false},
      {"hlfir.minval", "lambda a, b: min(a, b)", "inf", "min", false},
      {"hlfir.maxval", "lambda a, b: max(a, b)", "-inf", "max", false},
      {"hlfir.any", "lambda a, b: a or b", "False", "or", true},
      {"hlfir.all", "lambda a, b: a and b", "True", "and", true},
  };
  for (auto const& spec : kTable)
    if (opName == spec.op) return &spec;
  return nullptr;
}

ASTNode declareTransient(const std::string& name, std::string dtype, std::vector<std::string> shape, bool isArray) {
  ASTNode decl;
  decl.kind = "declare_transient";
  decl.target = name;
  decl.expr = std::move(dtype);
  decl.target_is_array = isArray;
  AccessInfo extents;
  extents.array_name = name;
  extents.index_exprs = std::move(shape);
  decl.accesses.push_back(std::move(extents));
  return decl;
}

ASTNode elementAssign(const std::string& array, const std::vector<std::string>& iters) {
  ASTNode assign;
  assign.kind = "assign";
  assign.target = array;
  assign.target_is_array = true;
  AccessInfo write;
  write.array_name = array;
  write.is_write = true;
  write.index_vars = iters;
  write.index_exprs = iters;
  assign.accesses.push_back(std::move(write));
  return assign;
}

ASTNode wrapInUnitLoops(ASTNode inner, const std::vector<std::string>& iters, const std::vector<std::string>& bounds) {
  for (size_t i = bounds.size(); i-- > 0;) {
    ASTNode loop;
    loop.kind = "loop";
    loop.loop_iter = iters[i];
    loop.loop_lower = 1;
    loop.loop_bound = bounds[i];
    loop.children.push_back(std::move(inner));
    inner = std::move(loop);
  }
  return inner;
}

std::vector<std::string> elementalExtents(mlir::Value shape, unsigned rank) {
  std::vector<std::string> extents;
  for (unsigned i = 0; i < rank; ++i) extents.push_back(resolveExtent(shape, i));
  return extents;
}

ASTNode buildReduceNode(hlfir::AssignOp assign, mlir::Operation* redOp, std::string_view wcr,
                        std::string_view identity) {
  ASTNode n;
  n.kind = "reduce";

  captureElementDesignateWrite(assign.getOperand(1), n);
  captureSectionTarget(assign.getOperand(1), "a reduction", n);

  // Source array  --  operand 0 of the reduction op.
  if (redOp->getNumOperands() > 0) n.reduce_src = traceToDecl(redOp->getOperand(0));
  n.reduce_wcr = wcr;
  n.reduce_identity = identity;

  // ``hlfir.sum %arr dim %d``: trace operand 1; absent (whole-array reduction) leaves reduce_axes empty.
  if (redOp->getNumOperands() >= 2) {
    pushConstantDim(redOp->getOperand(1), redOp->getOperand(0), n, "a reduction");
  }
  return n;
}

/// SELECT CASE has no DaCe equivalent: each fir.select_case label becomes a guard, nesting into else. Cases sharing a
/// destination block (``case (2, 3, 5)``) are OR-joined.
ASTNode buildSelectCaseChain(fir::SelectCaseOp sel) {
  auto operands = sel.getOperands();
  std::string const xExpr = buildExprWithSubscripts(sel.getSelector(operands), 0);
  auto cases = sel.getCases();

  struct Group {
    std::string guard;
    mlir::Block* dest = nullptr;
  };
  std::vector<Group> groups;
  mlir::Block* defaultDest = nullptr;
  for (unsigned i = 0; i < cases.size(); ++i) {
    mlir::Block* dest = sel.getSuccessor(i);
    auto tag = cases[i];
    auto cmpOps = sel.getCompareOperands(operands, i);
    if (mlir::isa<mlir::UnitAttr>(tag)) {
      defaultDest = dest;
      continue;
    }
    // An unknown label shape keeps ``False``: the case is never taken and the chain stays well-formed.
    std::string guard = "False";
    auto bound = [&](unsigned k) { return buildExprWithSubscripts((*cmpOps)[k], 0); };
    if (mlir::isa<fir::PointIntervalAttr>(tag) && cmpOps && !cmpOps->empty()) {
      guard = "(" + xExpr + " == " + bound(0) + ")";
    } else if (mlir::isa<fir::ClosedIntervalAttr>(tag) && cmpOps && cmpOps->size() >= 2) {
      auto const lo = bound(0);
      auto const hi = bound(1);
      guard = "((" + xExpr + " >= " + lo + ") and (" + xExpr + " <= " + hi + "))";
    } else if (mlir::isa<fir::LowerBoundAttr>(tag) && cmpOps && !cmpOps->empty()) {
      guard = "(" + xExpr + " >= " + bound(0) + ")";
    } else if (mlir::isa<fir::UpperBoundAttr>(tag) && cmpOps && !cmpOps->empty()) {
      guard = "(" + xExpr + " <= " + bound(0) + ")";
    }
    if (!groups.empty() && groups.back().dest == dest)
      groups.back().guard += " or " + guard;
    else
      groups.push_back({std::move(guard), dest});
  }

  std::vector<ASTNode> elseBody;
  if (defaultDest) elseBody = buildAST(*defaultDest);
  // Only a default case: wrap it in a trivial ``if True``.
  if (groups.empty()) {
    ASTNode chain;
    chain.kind = "conditional";
    chain.condition = "True";
    chain.children = std::move(elseBody);
    return chain;
  }
  for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
    ASTNode node;
    node.kind = "conditional";
    node.condition = "(" + it->guard + ")";
    if (it->dest) node.children = buildAST(*it->dest);
    node.else_children = std::move(elseBody);
    elseBody = {std::move(node)};
  }
  return std::move(elseBody.front());
}

/// Extent of a fir.shape/fir.shape_shift operand at dim ``d``: a declare name, a literal, an expression, else ``"?"``.
std::string resolveExtent(mlir::Value shape, unsigned d) {
  auto const extents = extractExtents(shape);
  if (d >= extents.size()) return "?";
  mlir::Value ext = extents[d];
  // An extent read from an array ELEMENT (``nh(nt)``) must not take the bare name: traceToDecl names the base array and
  // drops the subscript, and the bare ``nh`` shape collides with the array descriptor. buildIndexExpr below renders
  // ``nh[nt]``. The check walks the whole def chain (flang wraps the load in extent arithmetic) but not a plain scalar
  // load's stored-value history: ``m = e(ia) - s(ia) + 1; SUM(a(1:m))`` keeps the bare ``m``.
  auto n = traceToDecl(ext);
  if (!n.empty()) {
    std::function<bool(mlir::Value, int)> isElemLoad = [&](mlir::Value v, int depth) -> bool {
      if (!v || depth > 8) return false;
      auto* d = v.getDefiningOp();
      if (!d) return false;
      if (mlir::isa<hlfir::DesignateOp, fir::CoordinateOp>(d)) return true;
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        // A scalar load (memref = the scalar's own declare) is a genuine scalar -- stop there.
        auto* md = ld.getMemref().getDefiningOp();
        return md && mlir::isa<hlfir::DesignateOp, fir::CoordinateOp>(md);
      }
      for (auto opnd : d->getOperands())
        if (isElemLoad(opnd, depth + 1)) return true;
      return false;
    };
    if (!isElemLoad(ext, 0)) return n;
  }
  if (auto c = traceConstInt(ext)) return std::to_string(*c);
  // Peel flang's section-extent clamp ``select(sgt(hi-lo+1,0), hi-lo+1, 0)``.
  if (auto sel = ext.getDefiningOp<mlir::arith::SelectOp>()) ext = sel.getTrueValue();
  auto idx = buildIndexExpr(ext, 0);
  if (!idx.empty() && idx != "?") return "(" + idx + ")";
  return "?";
}

/// The (var, expr) list is keyed to the underlying array's rank, not the innermost designate's: flang's intermediate
/// fixed-shape designates would otherwise drop the parent's scalar dims.
std::pair<std::string, std::vector<DimEntry>> expandDesignateChain(hlfir::DesignateOp innermost) {
  std::vector<DimEntry> entries;
  auto inIdxs = innermost.getIndices();
  for (unsigned d = 0; d < inIdxs.size(); ++d) {
    auto idx = inIdxs[d];
    auto n = resolveIndex(idx);
    entries.push_back({n.empty() ? "?" : n, buildDesignateIndexExpr(innermost, d, idx, 0)});
  }
  auto indexEntry = [](mlir::Value idx) -> DimEntry {
    auto n = resolveIndex(idx);
    return {n.empty() ? "?" : n, buildIndexExpr(idx, 0)};
  };

  // A parent carries the component attr (``vcut % corrected(i,j,k)``): the access is a flattened struct member although
  // the innermost designate has no component, so the flat name comes from the innermost RESULT.
  bool sawComponentParent = false;
  // Per-block AoR section hop (``vec_in(jc, jk) % x(k)`` over ``p_vn(:, :, blockno)``): composes the section
  // positionally into [jc, jk, blockno, k]. The generic triplet loop below would drop the member tail.
  auto applySectionHop = [&indexEntry](hlfir::DesignateOp sec, std::vector<DimEntry>& entries) {
    auto trips = sec.getIsTriplet();
    size_t const split = std::min<size_t>(llvm::count(trips, true), entries.size());
    std::vector<DimEntry> newRec;
    size_t hi = 0;
    size_t cur = 0;
    auto sidx = sec.getIndices();
    for (bool const trip : trips) {
      if (trip) {
        newRec.push_back(hi < split ? entries[hi] : DimEntry{"?", "?"});
        ++hi;
        cur += 3;  // triplet subscript = (lo, hi, step)
      } else {
        newRec.push_back(cur < sidx.size() ? indexEntry(sidx[cur]) : DimEntry{"?", "?"});
        cur += 1;
      }
    }
    newRec.insert(newRec.end(), entries.begin() + split, entries.end());
    entries = std::move(newRec);
  };
  // Takes over a parent's entries, PREPENDING its record indices ahead of the inner field indices for a struct chain.
  auto adoptParent = [&entries](std::vector<DimEntry> parentEntries, bool prepend) {
    if (prepend) parentEntries.insert(parentEntries.end(), entries.begin(), entries.end());
    entries = std::move(parentEntries);
  };
  mlir::Value parent_val = innermost.getMemref();
  for (int level = 0; level < limits::kAliasMemrefWalkDepth; ++level) {
    if (!parent_val) break;
    auto* def = parent_val.getDefiningOp();
    if (!def) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      parent_val = cv.getValue();
      continue;
    }
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      // Inlined AoR-section dummy (``vec_in``): stopping at its declare would drop ``blockno``.
      if (auto sec = asInlinedSectionOverComponent(dc)) {
        applySectionHop(sec, entries);
        parent_val = sec.getMemref();
        continue;
      }
      // Inlined dummy bound to a struct member: traceToDecl hops to the caller's chain, so this walk must too or the
      // record subscript is dropped and the memlet under-ranks.
      if (dc.getDummyScope() && leadsToComponentDesignate(dc.getMemref())) {
        parent_val = dc.getMemref();
        continue;
      }
      break;
    }
    // Pointer/allocatable member (``arr(ia) % box(ir)``): stopping at the load would lose the record index ``ia``.
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
      parent_val = ld.getMemref();
      continue;
    }
    auto parent = mlir::dyn_cast<hlfir::DesignateOp>(def);
    if (!parent) break;
    // Only an index-less member selector sets this: widening it to every component parent breaks the memlet subset of
    // ``arr(ia) % box(ir)``.
    if (parent.getComponentAttr() && parent.getIndices().empty()) sawComponentParent = true;
    // Direct AoR section parent (fully inlined, no ``vec_in`` declare).
    if (auto sec = asSectionOverComponent(parent.getResult())) {
      applySectionHop(sec, entries);
      parent_val = sec.getMemref();
      continue;
    }
    bool const isStructChain = innermost.getComponentAttr() || sawComponentParent;
    auto triplets = parent.getIsTriplet();
    auto pidxOps = parent.getIndices();
    std::vector<DimEntry> parentEntries;
    if (triplets.empty()) {
      // Element designate (every dim scalar): a plain nested access overwrites the inner indices.
      for (auto idx : pidxOps) parentEntries.push_back(indexEntry(idx));
      adoptParent(std::move(parentEntries), isStructChain);
      parent_val = parent.getMemref();
      continue;
    }
    size_t inner_i = 0;
    unsigned cursor = 0;
    for (bool const triplet : triplets) {
      if (triplet) {
        parentEntries.push_back(inner_i < entries.size() ? entries[inner_i] : DimEntry{"?", "?"});
        ++inner_i;
        cursor += 3;
      } else {
        parentEntries.push_back(cursor < pidxOps.size() ? indexEntry(pidxOps[cursor]) : DimEntry{"?", "?"});
        cursor += 1;
      }
    }
    // All-scalar parent (flang's runtime-indexed element designate) in a struct chain: record indices go first.
    adoptParent(std::move(parentEntries), isStructChain && !llvm::is_contained(triplets, true));
    parent_val = parent.getMemref();
  }

  // For struct chains the innermost RESULT accumulates the full flat name.
  std::string array_name;
  if (innermost.getComponentAttr() || sawComponentParent) array_name = traceToDecl(innermost.getResult());
  if (array_name.empty()) array_name = traceToDecl(parent_val);
  if (array_name.empty()) array_name = traceToDecl(innermost.getMemref());
  return {std::move(array_name), std::move(entries)};
}

std::vector<DimEntry> recordElementDims(hlfir::DesignateOp member) {
  auto dims = expandDesignateChain(member).second;
  if (llvm::any_of(dims, [](DimEntry const& dim) { return dim.expr.empty() || dim.expr == "?"; })) return {};
  if (!dims.empty() && mlir::isa<fir::SequenceType>(fir::unwrapRefType(member.getResult().getType())))
    throw std::runtime_error("assigning the array member " + traceToDecl(member.getResult()) +
                             " of one record as a whole is not supported: write it as a section (:)");
  return dims;
}

/// One AccessInfo per data read in a yielded SSA tree.
void collectReadAccesses(mlir::Value v, std::vector<AccessInfo>& accesses, int depth) {
  if (depth > 40) return;
  auto* op = v.getDefiningOp();
  if (!op) return;
  // ``fir.box_dims`` reads only shape metadata: recursing into its operand records a spurious rank-1 whole-array read
  // that fails sdfg.validate. A section's triplet bounds may read data (``SIZE(orb(1 : ngk(1), :))``): collect those.
  if (op->getName().getStringRef() == "fir.box_dims") {
    if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(op->getOperand(0).getDefiningOp()))
      for (auto idx : dg.getIndices()) collectReadAccesses(idx, accesses, depth + 1);
    return;
  }
  // A materialised condition reduction is owned by its Reduce node, not by the condition.
  if (kCondReductionScalars.count(op)) return;
  if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op)) {
    auto [arr, dims] = expandDesignateChain(dg);
    AccessInfo ra;
    ra.array_name = arr;
    ra.is_read = true;
    for (auto& de : dims) {
      ra.index_vars.push_back(de.var);
      ra.index_exprs.push_back(de.expr);
    }
    accesses.push_back(std::move(ra));
    for (auto idx : dg.getIndices()) collectReadAccesses(idx, accesses, depth + 1);
    return;
  }
  if (auto ld = mlir::dyn_cast<fir::LoadOp>(op)) {
    auto mem = ld.getMemref();
    if (auto* md = mem.getDefiningOp())
      if (mlir::isa<hlfir::DeclareOp>(md)) {
        AccessInfo ra;
        ra.array_name = traceToDecl(mem);
        ra.is_read = true;
        accesses.push_back(std::move(ra));
        return;
      }
  }
  if (auto apply = mlir::dyn_cast<hlfir::ApplyOp>(op)) {
    auto* sd = apply.getExpr().getDefiningOp();
    if (!sd) return;
    auto it = kHlfirExprToTransient.find(sd);
    if (it != kHlfirExprToTransient.end()) {
      AccessInfo ra;
      ra.array_name = it->second;
      ra.is_read = true;
      for (auto idx : apply.getIndices()) {
        auto n = resolveIndex(idx);
        std::string const s = n.empty() ? std::string("?") : n;
        ra.index_vars.push_back(s);
        ra.index_exprs.push_back(s);
      }
      accesses.push_back(std::move(ra));
    } else if (auto inner = mlir::dyn_cast<hlfir::ElementalOp>(sd); inner && !inner.getRegion().empty()) {
      auto& body = inner.getRegion().front();
      IndexBindings bindings;
      bindings.bindApply(apply, body);
      if (auto y = yieldedElement(body)) collectReadAccesses(y, accesses, depth + 1);
    }
    return;
  }
  if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
    // The reads of a value-yielding scf.if live in its scf.yield values, which the operand recursion does not reach.
    collectReadAccesses(ifOp.getCondition(), accesses, depth + 1);
    for (auto* reg : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
      if (reg->empty()) continue;
      for (auto& iop : reg->front())
        if (auto y = mlir::dyn_cast<mlir::scf::YieldOp>(iop))
          for (auto yv : y.getResults()) collectReadAccesses(yv, accesses, depth + 1);
    }
    return;
  }
  for (auto operand : printedOperands(op)) collectReadAccesses(operand, accesses, depth + 1);
}

/// The DaCe libcall tag of an hlfir expr-producing op, or nullptr.
const char* libcallNameForExprOp(mlir::Operation* op) {
  if (!op) return nullptr;
  auto name = op->getName().getStringRef();
  if (name == "hlfir.matmul") return "matmul";
  if (name == "hlfir.transpose") return "transpose";
  if (name == "hlfir.dot_product") return "dot_product";
  // MATMUL(TRANSPOSE(A), B) as fused by hlfir-optimized-bufferization.
  if (name == "hlfir.matmul_transpose") return "matmul_transpose";
  if (name == "hlfir.count") return "count";
  if (name == "hlfir.minloc") return "argmin";
  if (name == "hlfir.maxloc") return "argmax";
  if (name == "hlfir.cshift") return "cshift";
  return nullptr;
}

/// The rank of an array-valued operand type (reference, box or plain sequence), 0 for a scalar.
static unsigned operandRank(mlir::Type ty) {
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(fir::unwrapRefType(fir::unwrapPassByRefType(ty))))
    return seq.getDimension();
  return 0;
}

/// ``<operand>_d<k>``: the builder resolves it to dimension ``k`` (0-based) of the operand's own descriptor.
static std::string operandExtent(mlir::Value operand, unsigned dim) {
  auto name = traceToDecl(operand);
  return name.empty() ? std::string("?") : name + "_d" + std::to_string(dim);
}

std::vector<std::string> exprResultShape(mlir::Type ty, mlir::Operation* producer) {
  std::vector<std::string> out;
  auto e = mlir::dyn_cast<hlfir::ExprType>(ty);
  if (!e) return out;
  // A dynamic extent of a MATMUL / TRANSPOSE result is an extent of an operand: rows(A) x cols(B), or A's dims swapped.
  std::vector<std::string> fromOperands;
  if (producer && producer->getNumOperands() >= 1) {
    auto name = producer->getName().getStringRef();
    mlir::Value a = producer->getOperand(0);
    unsigned const ra = operandRank(a.getType());
    if (name == "hlfir.transpose" && ra == 2) {
      fromOperands = {operandExtent(a, 1), operandExtent(a, 0)};
    } else if ((name == "hlfir.matmul" || name == "hlfir.matmul_transpose") && producer->getNumOperands() >= 2) {
      mlir::Value b = producer->getOperand(1);
      unsigned const rb = operandRank(b.getType());
      // matmul_transpose is MATMUL(TRANSPOSE(A), B): A's rows are its second dimension.
      unsigned const aRows = name == "hlfir.matmul_transpose" ? 1 : 0;
      if (ra == 2) fromOperands.push_back(operandExtent(a, aRows));
      if (rb == 2) fromOperands.push_back(operandExtent(b, 1));
    }
  }
  auto const shape = e.getShape();
  for (size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] != hlfir::ExprType::getUnknownExtent())
      out.push_back(std::to_string(shape[d]));
    else
      out.push_back(fromOperands.size() == shape.size() ? fromOperands[d] : std::string("?"));
  }
  return out;
}

/// hlfir.expr element type to DaCe dtype, default float64. i1 (COUNT/ANY/ALL masks) maps to int32 because
/// CountLibraryNode and Reduce expect 0/1 ints.
std::string exprDtypeString(mlir::Type ty) {
  if (auto e = mlir::dyn_cast<hlfir::ExprType>(ty)) ty = e.getElementType();
  if (ty.isInteger(1)) return "int32";  // boolean masks
  std::string const name = dtypeName(ty);
  return name.empty() ? "float64" : name;
}

/// Materialises an elemental into a transient filled by a loop nest, as the source of a count libcall or a Reduce node.
static std::pair<std::string, std::vector<ASTNode>> materialiseElementalToTransient(hlfir::ElementalOp elem,
                                                                                    std::string_view prefix) {
  auto& region = elem.getRegion();
  if (region.empty()) return {{}, {}};
  auto& block = region.front();
  unsigned const rank = block.getNumArguments();
  auto shape = elem.getShape();

  std::string trName = std::string(prefix) + std::to_string(kSynthTransientCounter++);
  ASTNode decl = declareTransient(trName, exprDtypeString(elem.getType()), elementalExtents(shape, rank));

  IndexBindings bindings;
  auto const iter_names = bindings.bindIterators(block, "ei");
  ASTNode inner = elementAssign(trName, iter_names);
  mlir::Value const yielded = yieldedElement(block);

  // A reduction reached through the apply chain (``hlfir.apply`` of ``hlfir.sum %inner dim k``) is materialised into a
  // ``_libtmp_`` transient first, else buildExpr renders ``?``.
  std::vector<ASTNode> nodes;
  std::function<void(mlir::Value, int)> walkForReductions = [&](mlir::Value v, int depth) {
    if (depth > 40 || !v) return;
    auto* op = v.getDefiningOp();
    if (!op) return;
    if (auto apply = mlir::dyn_cast<hlfir::ApplyOp>(op)) {
      auto* srcOp = apply.getExpr().getDefiningOp();
      if (!srcOp) return;
      if (kHlfirExprToTransient.count(srcOp)) return;
      const ReductionSpec* spec = reductionSpec(srcOp->getName().getStringRef());
      if (!spec || spec->logical) {
        // A nested elemental's body can hold the reduction (``SUM(LOG(SUM(a,1)+1.0))``).
        if (auto innerElem = mlir::dyn_cast<hlfir::ElementalOp>(srcOp); innerElem && !innerElem.getRegion().empty())
          walkForReductions(yieldedElement(innerElem.getRegion().front()), depth + 1);
        for (auto operand : op->getOperands()) walkForReductions(operand, depth + 1);
        return;
      }
      mlir::Value const redSrc = srcOp->getOperand(0);
      std::string redSrcName;
      std::vector<ASTNode> srcMaterialNodes;
      if (auto innerElem = redSrc.getDefiningOp<hlfir::ElementalOp>())
        std::tie(redSrcName, srcMaterialNodes) = materialiseElementalForLibcall(innerElem);
      if (redSrcName.empty()) redSrcName = traceToDecl(redSrc);
      if (redSrcName.empty()) return;  // can't materialise: skip

      std::string const tmp = "_libtmp_" + std::to_string(kLibTmpCounter++);
      kHlfirExprToTransient[srcOp] = tmp;
      mlir::Type const rty = srcOp->getResult(0).getType();
      auto const rshape = exprResultShape(rty, srcOp);
      ASTNode red;
      red.kind = "reduce";
      red.target = tmp;
      red.target_is_array = !rshape.empty();
      red.reduce_src = redSrcName;
      red.reduce_wcr = spec->wcr;
      red.reduce_identity = spec->identity;
      if (srcOp->getNumOperands() >= 2) pushConstantDim(srcOp->getOperand(1), srcOp->getOperand(0), red, "a reduction");
      for (auto& n : srcMaterialNodes) nodes.push_back(std::move(n));
      nodes.push_back(declareTransient(tmp, exprDtypeString(rty), rshape, !rshape.empty()));
      nodes.push_back(std::move(red));
    }
    for (auto operand : op->getOperands()) walkForReductions(operand, depth + 1);
  };
  walkForReductions(yielded, 0);

  std::string body = "?";
  if (yielded) {
    // Tasklet-body mode: bare names, which emit_tasklet wires to connectors.
    NoSubscriptGuard const g;
    bool const isLogical = yielded.getType().isInteger(1) || mlir::isa<fir::LogicalType>(yielded.getType());
    if (isLogical) body = buildBoolExpr(yielded, 0);
    if (body == "?") body = buildExpr(yielded, 0);
  }
  // Cast only an i1 yield (COUNT/ANY/ALL masks): casting real values would truncate the reduction.
  bool const isI1Yield = yielded && yielded.getType().isInteger(1);
  inner.expr = isI1Yield ? ("int32(" + body + ")") : body;
  if (yielded) collectReadAccesses(yielded, inner.accesses, 0);

  // The reduction nodes come first: they declare the transients the elemental body reads.
  nodes.push_back(std::move(decl));
  nodes.push_back(wrapInUnitLoops(std::move(inner), iter_names, elementalExtents(shape, rank)));
  return {std::move(trName), std::move(nodes)};
}

/// The same for a libcall operand (emit_library needs a named SDFG array). Empty on failure, and the caller then keeps
/// the original libcall.
std::pair<std::string, std::vector<ASTNode>> materialiseElementalForLibcall(hlfir::ElementalOp elem) {
  auto& region = elem.getRegion();
  if (region.empty()) return {{}, {}};
  auto& block = region.front();
  unsigned const rank = block.getNumArguments();
  auto shape = elem.getShape();
  if (!shape) return {{}, {}};

  std::string trName = "_libsrc_" + std::to_string(kSynthTransientCounter++);
  ASTNode decl = declareTransient(trName, exprDtypeString(elem.getType()), elementalExtents(shape, rank));

  IndexBindings bindings;
  auto const iter_names = bindings.bindIterators(block, "li");
  ASTNode inner = elementAssign(trName, iter_names);
  mlir::Value const yielded = yieldedElement(block);
  if (!yielded) return {{}, {}};
  {
    NoSubscriptGuard const g;
    inner.expr = buildExpr(yielded, 0);
  }
  if (inner.expr == "?") return {{}, {}};
  collectReadAccesses(yielded, inner.accesses, 0);

  std::vector<ASTNode> nodes;
  nodes.push_back(std::move(decl));
  nodes.push_back(wrapInUnitLoops(std::move(inner), iter_names, elementalExtents(shape, rank)));
  return {std::move(trName), std::move(nodes)};
}

std::vector<ASTNode> buildElementalCountLibcall(hlfir::AssignOp assign, hlfir::ElementalOp elem, mlir::Value dim) {
  auto [trName, nodes] = materialiseElementalToTransient(elem, "_count_mask_");
  if (nodes.empty()) return {};

  ASTNode lib;
  lib.kind = "libcall";
  lib.callee = "count";
  auto dest = assign.getOperand(1);
  captureElementDesignateWrite(dest, lib);
  if (!lib.target_is_array) lib.target_is_array = isArrayRef(dest.getType());
  captureSectionTarget(dest, "count", lib);
  lib.call_args.push_back(trName);
  if (dim) pushConstantDim(dim, elem.getResult(), lib, "COUNT");

  nodes.push_back(std::move(lib));
  return nodes;
}

/// Accumulate loop for a reduction over an elemental with a DATA-DEPENDENT extent
/// (``SUM(deeq(ih, 1:nh(nt), ia) * v(1:nh(nt)))``): no mask transient can be declared with that shape and DaCe's Reduce
/// is whole-array only. Scalar LHS only: an element-designate target stays on the reduce path.
static std::vector<ASTNode> buildElementalAccumulateReduce(hlfir::AssignOp assign, hlfir::ElementalOp elem,
                                                           std::string_view pyOp, std::string_view identity) {
  auto& region = elem.getRegion();
  if (region.empty()) return {};
  auto& block = region.front();
  unsigned const rank = block.getNumArguments();
  auto shape = elem.getShape();
  if (!shape) return {};

  auto dst = assign.getOperand(1);
  if (dst.getDefiningOp<hlfir::DesignateOp>()) return {};
  std::string const tgtName = traceToDecl(dst);
  if (tgtName.empty()) return {};

  AccessInfo tgtWrite;
  tgtWrite.array_name = tgtName;
  tgtWrite.is_write = true;
  AccessInfo tgtRead = tgtWrite;
  tgtRead.is_write = false;
  tgtRead.is_read = true;

  IndexBindings bindings;
  auto const iterNames = bindings.bindIterators(block, "ei");
  mlir::Value const yielded = yieldedElement(block);
  if (!yielded) return {};
  std::string body;
  {
    NoSubscriptGuard const g;
    body = buildExpr(yielded, 0);
  }
  if (body == "?") return {};

  std::vector<ASTNode> nodes;

  ASTNode init;
  init.kind = "assign";
  init.target = tgtName;
  init.expr = std::string(identity);
  init.accesses.push_back(tgtWrite);
  nodes.push_back(std::move(init));

  ASTNode acc;
  acc.kind = "assign";
  acc.target = tgtName;
  acc.expr = applyPyOp(pyOp, tgtName, body);
  acc.accesses.push_back(tgtWrite);
  acc.accesses.push_back(tgtRead);
  collectReadAccesses(yielded, acc.accesses, 0);

  auto const bounds = elementalExtents(shape, rank);
  // An unrenderable bound stays on the materialise path.
  if (llvm::is_contained(bounds, "?")) return {};
  nodes.push_back(wrapInUnitLoops(std::move(acc), iterNames, bounds));
  return nodes;
}

/// ANY/ALL (and reductions) over an elemental: materialise, then a Reduce node. A data-dependent extent (resolveExtent
/// renders ``arr[idx]``) takes the accumulate loop instead.
std::vector<ASTNode> buildElementalAnyAllReduce(hlfir::AssignOp assign, hlfir::ElementalOp elem, std::string_view wcr,
                                                std::string_view identity, std::string_view pyOp) {
  if (!pyOp.empty()) {
    auto& region = elem.getRegion();
    if (!region.empty())
      if (auto shape = elem.getShape()) {
        unsigned const rank = region.front().getNumArguments();
        for (unsigned i = 0; i < rank; ++i)
          if (resolveExtent(shape, i).find('[') != std::string::npos) {
            if (auto built = buildElementalAccumulateReduce(assign, elem, pyOp, identity); !built.empty()) return built;
            break;
          }
      }
  }
  auto [trName, nodes] = materialiseElementalToTransient(elem, "_mask_");
  if (nodes.empty()) return {};

  ASTNode red;
  red.kind = "reduce";
  captureElementDesignateWrite(assign.getOperand(1), red);
  captureSectionTarget(assign.getOperand(1), "a reduction", red);
  red.reduce_src = trName;
  red.reduce_wcr = wcr;
  red.reduce_identity = identity;

  nodes.push_back(std::move(red));
  return nodes;
}

}  // namespace hlfir_bridge
