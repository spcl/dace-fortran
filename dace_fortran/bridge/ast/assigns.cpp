// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Assignment statements to ASTNodes, plus the index-expression renderer.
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
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace hlfir_bridge {

std::string targetName(mlir::Value dest) {
  // The alias map comes first: the declare's own name is stale after a re-ALLOCATE.
  std::string name;
  if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(dest.getDefiningOp()))
    name = allocAliasFor(extractName(decl.getUniqName().str()));
  return name.empty() ? traceToDecl(dest) : name;
}

std::pair<mlir::Value, std::string> boxDimsArray(mlir::Value box) {
  for (int hop = 0; hop < limits::kTraceToDeclMax && box; ++hop) {
    auto* def = box.getDefiningOp();
    if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(def))
      box = cv.getValue();
    else if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(def))
      box = ld.getMemref();
    else
      break;
  }
  auto name = traceToDecl(box);
  // traceToDecl keys on the declare's addr result and is empty for its box result (assumed-shape dummy).
  if (name.empty())
    if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(box.getDefiningOp()))
      name = extractName(decl.getUniqName().str());
  return {box, name};
}

/// Whether an op may write what ``ref`` leads to.  Loads, subscripts and views are followed, an unknown use counts.
static bool mayWriteThrough(mlir::Value ref) {
  for (auto* user : ref.getUsers()) {
    if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(user)) {
      if (assign.getLhs() == ref) return true;
    } else if (mlir::isa<fir::LoadOp, hlfir::DesignateOp, hlfir::DeclareOp, fir::DeclareOp, fir::ConvertOp,
                         fir::BoxAddrOp, fir::EmboxOp, fir::ReboxOp>(user)) {
      // A loaded value is done with; a loaded descriptor or address still reaches the storage.
      for (mlir::Value const result : user->getResults())
        if ((fir::isa_ref_type(result.getType()) || mlir::isa<fir::BaseBoxType>(result.getType())) &&
            mayWriteThrough(result))
          return true;
    } else if (!mlir::isa<fir::BoxDimsOp>(user)) {
      return true;
    }
  }
  return false;
}

/// ``mayWriteThrough`` for the whole storage behind ``ref``: from its root, so a write by the caller of an inlined
/// dummy (or by the callee) is seen, and through every address of a module array.
static bool mayBeWritten(mlir::Value ref) {
  while (auto* def = ref.getDefiningOp()) {
    if (!mlir::isa<fir::LoadOp, hlfir::DesignateOp, hlfir::DeclareOp, fir::DeclareOp, fir::ConvertOp, fir::BoxAddrOp,
                   fir::EmboxOp, fir::ReboxOp>(def))
      break;
    ref = def->getOperand(0);
  }
  if (auto address = ref.getDefiningOp<fir::AddrOfOp>()) {
    bool written = false;
    address->getParentOfType<mlir::func::FuncOp>().walk([&](fir::AddrOfOp other) {
      if (other.getSymbol() == address.getSymbol()) written |= mayWriteThrough(other.getResult());
    });
    return written;
  }
  return mayWriteThrough(ref);
}

bool isModuleRecordScalarMember(hlfir::DesignateOp dg) {
  for (mlir::Value v = dg.getResult(); v;) {
    v = peelBoxReinterpret(v);
    auto* d = v.getDefiningOp();
    if (auto member = mlir::dyn_cast_or_null<hlfir::DesignateOp>(d)) {
      if (!member.getComponentAttr() || !member.getIndices().empty()) return false;
      v = member.getMemref();
    } else if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(d)) {
      v = decl.getMemref();
    } else {
      return mlir::isa_and_nonnull<fir::AddrOfOp>(d);
    }
  }
  return false;
}

std::string buildIndexExpr(mlir::Value v, int d) {
  if (d > limits::kBuildIndexExprDepth || !v) return "?";

  // Block args (do-loop induction, elemental iter) have no defining op.
  if (!v.getDefiningOp()) {
    auto resolved = resolveIndex(v);
    if (!resolved.empty()) return resolved;
    return "?";
  }
  auto* def = v.getDefiningOp();

  // fir.convert is transparent.
  if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) return buildIndexExpr(conv.getValue(), d + 1);

  // Integer width casts and the parenthesis barrier are transparent in an index, as in buildExpr.
  {
    auto cn = def->getName().getStringRef();
    if ((cn == "arith.extsi" || cn == "arith.extui" || cn == "arith.trunci") && def->getNumOperands() == 1)
      return buildIndexExpr(def->getOperand(0), d + 1);
  }

  if (def->getName().getStringRef() == "hlfir.no_reassoc" && def->getNumOperands() == 1)
    return buildIndexExpr(def->getOperand(0), d + 1);

  // Character lengths are not modelled: a benign constant, as in buildExpr.
  if (auto uc = mlir::dyn_cast<fir::UnboxCharOp>(def))
    if (mlir::cast<mlir::OpResult>(v).getResultNumber() == 1) return "1";

  // Inline the applied elemental so a gather index renders as ``cols[i]`` rather than the bare iter name.
  if (auto apply = mlir::dyn_cast<hlfir::ApplyOp>(def)) {
    auto src = apply.getExpr();
    if (auto* sd = src.getDefiningOp())
      if (auto inner_elem = mlir::dyn_cast<hlfir::ElementalOp>(sd)) {
        auto& ireg = inner_elem.getRegion();
        if (!ireg.empty()) {
          auto& iblock = ireg.front();
          IndexBindings bindings;
          bindings.bindApply(apply, iblock);
          auto y = yieldedElement(iblock);
          return y ? buildIndexExpr(y, d + 1) : "?";
        }
      }
  }

  // A loaded scalar  --  either a named variable (loop iter) or an indirect
  // access via hlfir.designate on another array.
  if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
    auto mem = ld.getMemref();
    if (auto* md = mem.getDefiningOp()) {
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(md)) {
        // Any other struct-field index (``arr(g % idx)``) becomes an entry-time position symbol: the raw ``g_idx``
        // scalar in a memlet subset is an unresolved free symbol for DaCe.
        if (dg.getComponentAttr() && dg.getIndices().empty()) {
          auto flatName = traceToDecl(dg.getResult());
          if (flatName.empty()) return "?";
          return isModuleRecordScalarMember(dg) ? flatName : internPosSymbol(flatName, 1);
        }
        // ``s % lb(1)`` carries the component and the index in one designate: name the member, not the record.
        auto arrName = dg.getComponentAttr() ? traceToDecl(dg.getResult()) : resolveIndex(dg.getMemref());
        if (arrName.empty()) arrName = traceToDecl(dg.getMemref());
        if (arrName.empty()) return "?";
        // A constant-indexed element (``a(idx(1), j)``) folds to one entry-time symbol, ONLY for an array the function
        // never assigns: the symbol is loaded at SDFG entry and would miss later writes (or read uninitialised memory).
        auto idxOps = dg.getIndices();
        bool allConstScalar = !idxOps.empty();
        std::vector<int64_t> consts;
        for (auto idx : idxOps) {
          auto c = traceConstInt(idx);
          if (!c) {
            allConstScalar = false;
            break;
          }
          consts.push_back(*c);
        }
        if (allConstScalar && consts.size() == 1) {
          if (!mayBeWritten(dg.getMemref())) return internPosSymbol(arrName, consts[0]);
        }
        // Otherwise a Fortran 1-based subscript ``arr[idx, ...]``, rebased to 0-based by the Python emitter.
        // A rank-reducing section parent (``mill(1, off+1:blk)`` indexed by ``[k]``) hides dims of the root array:
        // compose the chain, else the indirect symbol is a rank-deficient (range) read.
        {
          auto [chainArr, chainDims] = expandDesignateChain(dg);
          if (!chainArr.empty() && chainDims.size() > dg.getIndices().size()) {
            std::string cs = chainArr + "[";
            bool cfirst = true;
            for (auto& de : chainDims) {
              if (!cfirst) cs += ",";
              cs += de.expr.empty() ? "?" : de.expr;
              cfirst = false;
            }
            cs += "]";
            return cs;
          }
        }
        std::string s = arrName + "[";
        bool first = true;
        unsigned di = 0;
        for (auto idx : dg.getIndices()) {
          if (!first) s += ",";
          s += buildDesignateIndexExpr(dg, di, idx, d + 1);
          first = false;
          ++di;
        }
        s += "]";
        return s;
      }
    }
    auto n = traceToDecl(mem);
    if (!n.empty()) return n;
    return "?";
  }

  // Inside an elemental body, an index value IS a tracked block arg.
  auto resolved = resolveIndex(v);
  if (!resolved.empty()) return resolved;

  // Constant integer.
  if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def))
    if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(i.getInt());

  // ``fir.box_dims`` (e.g. the bounds of an ``arr(:)`` section) maps onto the bridge's per-array shape / offset
  // symbols.
  if (def->getName().getStringRef() == "fir.box_dims" && def->getNumOperands() >= 2) {
    auto resIdx = mlir::cast<mlir::OpResult>(v).getResultNumber();
    if (resIdx == 2) return "1";  // stride  --  bridge requires contiguous
    auto dimC = traceConstInt(def->getOperand(1));
    auto const array = boxDimsArray(def->getOperand(0));
    mlir::Value const arrayVal = array.first;
    std::string const& arrName = array.second;
    if (dimC && !arrName.empty()) {
      // extract_vars resolves a local allocatable's extent to the ALLOCATE's operand and mints no ``<arr>_d<dim>``
      // symbol, so only arrays without a ``<decl>.alloc`` allocmem may use the synthesised one.
      int allocmemCount = 0;
      fir::AllocMemOp allocOp;
      if (auto* adef = arrayVal.getDefiningOp()) {
        if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(adef)) {
          std::string allocName = decl.getUniqName().str() + ".alloc";
          if (auto mod = decl->getParentOfType<mlir::ModuleOp>()) {
            mod.walk([&](fir::AllocMemOp a) {
              if (auto un = a.getUniqName())
                if (un->str() == allocName) {
                  ++allocmemCount;
                  if (!allocOp) allocOp = a;
                }
            });
          }
        }
      }
      if (resIdx == 0 && allocmemCount > 0) {
        auto const lower = allocatedLowerBound(arrayVal, arrName, static_cast<unsigned>(*dimC));
        return lower.empty() ? "1" : lower;
      }
      // Conditional ALLOCATE keeps one buffer with a branch-dependent extent: any single site's operand would over-run
      // the other branch, so use the merged ``<arr>_d<dim>`` symbol (a sequential re-ALLOCATE gets a new name).
      if (allocmemCount > 1) {
        if (resIdx == 1) return arrName + "_d" + std::to_string(*dimC);
      }
      // Single ALLOCATE: extent from its operand.
      if (allocOp) {
        if (resIdx == 1) {
          auto shp = allocOp.getShape();
          auto const udim = static_cast<unsigned>(*dimC);
          if (udim < shp.size()) {
            auto te = traceExtentExpr(shp[udim]);
            if (!te.empty() && te != "?") return te;
            auto s = buildIndexExpr(shp[udim], d + 1);
            if (!s.empty() && s != "?") return s;
          }
        }
      }
      if (!allocOp) {
        // Prefer the declare's extent (``arr(n)`` gives ``n``): the caller knows no synthetic ``<arr>_d<dim>``.
        if (resIdx == 1) {
          mlir::Value shapeVal;
          if (auto* adef = arrayVal.getDefiningOp()) {
            if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(adef)) {
              shapeVal = decl.getShape();
              if (!shapeVal) {
                if (auto outer = asAssumedShapeAlias(decl)) shapeVal = outer.getShape();
              }
            }
          }
          auto const extents = extractExtents(shapeVal);
          auto const udim = static_cast<unsigned>(*dimC);
          if (udim < extents.size()) {
            auto te = traceExtentExpr(extents[udim]);
            if (!te.empty() && te != "?") return te;
            auto s = buildIndexExpr(extents[udim], d + 1);
            if (!s.empty() && s != "?") return s;
          }
        }
        std::string const suffix = "_d" + std::to_string(*dimC);
        if (resIdx == 0) return "offset_" + arrName + suffix;
        if (resIdx == 1) return arrName + suffix;
      }
    }
  }

  auto nm = def->getName().getStringRef();
  static const std::map<llvm::StringRef, std::string> int_bin = {
      {"arith.addi", " + "},
      {"arith.subi", " - "},
      {"arith.muli", " * "},
  };
  if (auto it = int_bin.find(nm); it != int_bin.end() && def->getNumOperands() == 2) {
    return "(" + buildIndexExpr(def->getOperand(0), d + 1) + it->second + buildIndexExpr(def->getOperand(1), d + 1) +
           ")";
  }
  if ((nm == "arith.divsi" || nm == "arith.divui") && def->getNumOperands() == 2) {
    const std::string a = buildIndexExpr(def->getOperand(0), d + 1);
    const std::string b = buildIndexExpr(def->getOperand(1), d + 1);
    return nm == "arith.divsi" ? truncatedDivision(a, b) : floorDivision(a, b);
  }
  // ``FtnMod`` is the truncated remainder (sign of the dividend) of Fortran ``MOD``.
  if ((nm == "arith.remsi" || nm == "arith.remui") && def->getNumOperands() == 2) {
    return "FtnMod(" + buildIndexExpr(def->getOperand(0), d + 1) + ", " + buildIndexExpr(def->getOperand(1), d + 1) +
           ")";
  }

  static const std::map<llvm::StringRef, std::string> idx_minmax = {
      {"arith.maxsi", "max"},
      {"arith.maxui", "max"},
      {"arith.minsi", "min"},
      {"arith.minui", "min"},
  };
  if (auto it = idx_minmax.find(nm); it != idx_minmax.end() && def->getNumOperands() == 2) {
    return it->second + "(" + buildIndexExpr(def->getOperand(0), d + 1) + ", " +
           buildIndexExpr(def->getOperand(1), d + 1) + ")";
  }

  // cmp+select form of MAX / MIN. Flang may swap the predicate, so decide on which operand the true side takes.
  if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
    auto* cdef = sel.getCondition().getDefiningOp();
    if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(cdef)) {
      using P = mlir::arith::CmpIPredicate;
      auto pred = cmp.getPredicate();
      bool const is_lt = (pred == P::slt || pred == P::ult || pred == P::sle || pred == P::ule);
      bool const is_gt = (pred == P::sgt || pred == P::ugt || pred == P::sge || pred == P::uge);
      if (is_lt || is_gt) {
        bool const true_is_lhs = (cmp.getLhs() == sel.getTrueValue());
        bool const true_is_rhs = (cmp.getRhs() == sel.getTrueValue());
        const char* fn = nullptr;
        if ((is_lt && true_is_lhs) || (is_gt && true_is_rhs))
          fn = "min";
        else if ((is_lt && true_is_rhs) || (is_gt && true_is_lhs))
          fn = "max";
        if (fn) {
          return std::string(fn) + "(" + buildIndexExpr(sel.getTrueValue(), d + 1) + ", " +
                 buildIndexExpr(sel.getFalseValue(), d + 1) + ")";
        }
      }
      // LBOUND empty-array clamp ``select(extent == 0, 1, lb)``: take the non-empty bound (an empty array makes the
      // loop empty anyway).
      if ((pred == P::eq || pred == P::ne)) {
        auto isConst = [](mlir::Value x, int64_t want) {
          auto c = traceConstInt(x);
          return c && *c == want;
        };
        // Extents compare as ``index``; a Fortran integer never does, so ``merge(1, j, k == 0)`` stays out.
        bool const condIsZeroExtent =
            cmp.getLhs().getType().isIndex() && (isConst(cmp.getRhs(), 0) || isConst(cmp.getLhs(), 0));
        mlir::Value const t = sel.getTrueValue();
        mlir::Value const f = sel.getFalseValue();
        if (condIsZeroExtent && pred == P::eq && isConst(t, 1))
          return buildIndexExpr(f, d + 1);  // non-empty: real bound
        if (condIsZeroExtent && pred == P::ne && isConst(f, 1)) return buildIndexExpr(t, d + 1);
      }
    }
  }

  return "?";
}

// ---------------------------------------------------------------------------
// Per-statement builders
// ---------------------------------------------------------------------------

ASTNode buildAssignNode(hlfir::AssignOp assign) {
  ASTNode node;
  node.kind = "assign";

  // LHS. expandDesignateChain folds view-alias and section parents into the root array's full-rank coords.
  auto dest = assign.getOperand(1);
  if (auto dd = dest.getDefiningOp()) {
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(dd)) {
      // Struct field write (``g % y = ...``): the target is the flat ``g_y``, not the record ``g``.
      bool const member = dg.getComponentAttr() && dg.getIndices().empty();
      if (member && recordElementDims(dg).empty()) {
        node.target = traceToDecl(dg.getResult());
      } else {
        auto [arr, dims] = expandDesignateChain(dg);
        node.target = arr.empty() ? traceToDecl(dg.getMemref()) : arr;
        node.target_is_array = true;
        AccessInfo wa;
        wa.array_name = node.target;
        wa.is_write = true;
        for (auto& de : dims) {
          wa.index_vars.push_back(de.var);
          wa.index_exprs.push_back(de.expr);
        }
        node.accesses.push_back(std::move(wa));
      }
    } else {
      node.target = traceToDecl(dest);
    }
  } else {
    node.target = traceToDecl(dest);
  }

  auto src = assign.getOperand(0);
  node.expr = buildExpr(src, 0);

  // ``z%re = v`` / ``z%im = v`` stores the whole element: ``v`` beside the other part, which is read back.
  auto partDg = dest.getDefiningOp<hlfir::DesignateOp>();
  auto const part = partDg ? partDg.getComplexPart() : std::optional<bool>();
  auto readTarget = [&node] {
    if (node.accesses.empty() || !node.accesses.front().is_write) return;
    AccessInfo other = node.accesses.front();
    other.is_write = false;
    other.is_read = true;
    node.accesses.push_back(std::move(other));
  };
  // Accesses follow the order of the names in ``expr``: ``.real()`` of the target comes before ``v``.
  if (part && *part) readTarget();

  // One AccessInfo per designate OCCURRENCE, not per unique op: emit_tasklet wires one connector per occurrence of the
  // name in ``expr`` (``g * g`` shares one load).
  std::function<void(mlir::Value, int)> collectReads = [&](mlir::Value v, int depth) {
    if (depth > 40) return;
    auto* op = v.getDefiningOp();
    if (!op) return;
    // ``fir.box_dims`` reads descriptor metadata, not data: recursing would record a bogus whole-array read. A
    // section's triplet bounds may read data (``SIZE(orb(1 : ngk(1), :))``), so collect those. Matched by name because
    // ``isa<fir::BoxDimsOp>`` misses this op.
    if (op->getName().getStringRef() == "fir.box_dims") {
      if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(op->getOperand(0).getDefiningOp()))
        for (auto idx : dg.getIndices()) collectReads(idx, depth + 1);
      return;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op)) {
      // The chain walk gives AoR reads (``arr(i) % x(2)``) the flat name and both indices.
      auto [arr, dims] = expandDesignateChain(dg);
      AccessInfo ra;
      ra.array_name = arr;
      ra.is_read = true;
      for (auto& de : dims) {
        ra.index_vars.push_back(de.var);
        ra.index_exprs.push_back(de.expr);
      }
      for (auto idx : dg.getIndices()) collectReads(idx, depth + 1);
      node.accesses.push_back(std::move(ra));
      return;
    }
    // Without the elemental's body an applied gather registers no read connectors.
    if (auto apply = mlir::dyn_cast<hlfir::ApplyOp>(op)) {
      auto src = apply.getExpr();
      if (auto* sd = src.getDefiningOp()) {
        if (auto inner_elem = mlir::dyn_cast<hlfir::ElementalOp>(sd)) {
          auto& ireg = inner_elem.getRegion();
          if (!ireg.empty()) {
            auto& iblock = ireg.front();
            IndexBindings bindings;
            bindings.bindApply(apply, iblock);
            if (auto y = yieldedElement(iblock)) collectReads(y, depth + 1);
          }
        }
      }
      return;
    }
    for (auto operand : printedOperands(op)) collectReads(operand, depth + 1);
  };
  collectReads(src, 0);

  if (part) {
    if (!*part) readTarget();
    node.expr = *part ? "((" + node.target + ").real() + 1j*(" + node.expr + "))"
                      : "((" + node.expr + ") + 1j*(" + node.target + ").imag())";
  }
  return node;
}

int64_t traceLB(mlir::Value v) {
  if (auto c = traceConstInt(v)) return *c;
  return -1;
}

/// Peel ref / box / heap / pointer wrappers, in any nesting order.
mlir::Type peelWrappers(mlir::Type t) {
  for (int i = 0; i < limits::kTypeWrapperPeelDepth; ++i) {
    mlir::Type next = t;
    if (auto b = mlir::dyn_cast<fir::BoxType>(next))
      next = b.getEleTy();
    else if (auto r = mlir::dyn_cast<fir::ReferenceType>(next))
      next = r.getEleTy();
    else if (auto h = mlir::dyn_cast<fir::HeapType>(next))
      next = h.getEleTy();
    else if (auto p = mlir::dyn_cast<fir::PointerType>(next))
      next = p.getEleTy();
    else
      break;
    t = next;
  }
  return t;
}

/// True for a ``fir.array`` or a shaped ``hlfir.expr`` (elemental, matmul, ...), which must not be scalar-broadcast.
bool isArrayRef(mlir::Type t) {
  auto peeled = peelWrappers(t);
  if (mlir::isa<fir::SequenceType>(peeled)) return true;
  if (auto e = mlir::dyn_cast<hlfir::ExprType>(peeled)) return !e.getShape().empty();
  return false;
}

/// True for a constant integer or floating-point zero.
bool isConstantZero(mlir::Value v) {
  auto* def = v.getDefiningOp();
  if (!def) return false;
  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) return isConstantZero(cv.getValue());
  if (auto c = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
    if (auto f = mlir::dyn_cast<mlir::FloatAttr>(c.getValue())) return f.getValueAsDouble() == 0.0;
    if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) return i.getInt() == 0;
  }
  return false;
}

/// Whole-array ``dst = src``.
ASTNode buildCopyNode(hlfir::AssignOp assign) {
  ASTNode n;
  n.kind = "copy";
  auto dest = assign.getOperand(1);
  n.target = targetName(dest);
  n.target_is_array = true;
  n.reduce_src = traceToDecl(assign.getOperand(0));
  return n;
}

/// ``v``'s designate when at least one of its dims is a section, else null.
hlfir::DesignateOp asSectionDesignate(mlir::Value v) {
  auto* def = v.getDefiningOp();
  if (!def) return {};
  auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def);
  if (dg && llvm::is_contained(dg.getIsTriplet(), true)) return dg;
  return {};
}

/// ``fir.box_dims`` as descriptor symbols: lower bound "1" (a non-default lb is modelled as ``offset_<arr>_d<i>``),
/// extent ``<arr>_d<dim>``, "" when unresolved.
///
/// Only for a rank-reducing designate (``arr(:, 1)``), which would otherwise fall back to a whole-array copy and
/// overflow the destination. Wider use mints extent symbols for arrays without a descriptor, so keep the scope tight.
static std::string resolveBoxDimsBound(mlir::Value v) {
  auto* def = v.getDefiningOp();
  while (def) {
    auto conv = mlir::dyn_cast<fir::ConvertOp>(def);
    if (!conv) break;
    v = conv.getValue();
    def = v.getDefiningOp();
  }
  auto bd = mlir::dyn_cast_or_null<fir::BoxDimsOp>(def);
  if (!bd) return "";
  if (v == bd.getResult(0)) return "1";
  if (v != bd.getResult(1)) return "";
  auto dim = traceConstInt(bd.getDim());
  if (!dim) return "";
  // A derived-type array is flattened into one array per member, so the struct base name carries no descriptor
  // and ``<base>_d<i>`` would be a symbol nothing defines.
  auto seq = mlir::dyn_cast<fir::SequenceType>(peelWrappers(bd.getVal().getType()));
  if (!seq || mlir::dyn_cast<fir::RecordType>(seq.getEleTy())) return "";
  auto base = traceToDecl(bd.getVal());
  if (base.empty()) return "";
  return base + "_d" + std::to_string(*dim);
}

bool parseDesignateDims(hlfir::DesignateOp dg, std::vector<DesignateDim>& out) {
  auto triplets = dg.getIsTriplet();
  auto idxs = dg.getIndices();
  // Only a designate that DROPS a dim can be miscompiled by the whole-array fallback (see resolveBoxDimsBound).
  bool const rankReducing = llvm::is_contained(triplets, false);
  unsigned cursor = 0;
  for (bool const isT : triplets) {
    DesignateDim d;
    d.isTriplet = isT;
    if (isT) {
      if (cursor + 3 > idxs.size()) return false;
      d.lo = buildIndexExpr(idxs[cursor], 0);
      d.hi = buildIndexExpr(idxs[cursor + 1], 0);
      if (rankReducing) {
        if (d.lo == "?" || d.lo.empty())
          if (auto r = resolveBoxDimsBound(idxs[cursor]); !r.empty()) d.lo = r;
        if (d.hi == "?" || d.hi.empty())
          if (auto r = resolveBoxDimsBound(idxs[cursor + 1]); !r.empty()) d.hi = r;
      }
      if (d.lo.empty() || d.lo == "?" || d.hi.empty() || d.hi == "?") return false;
      if (auto sc = traceConstInt(idxs[cursor + 2])) {
        d.strideConst = *sc;
      } else {
        d.strideExpr = buildIndexExpr(idxs[cursor + 2], 0);
        if (d.strideExpr.empty() || d.strideExpr == "?") return false;
      }
      cursor += 3;
    } else {
      if (cursor + 1 > idxs.size()) return false;
      d.scalarIdx = buildIndexExpr(idxs[cursor], 0);
      if (d.scalarIdx.empty() || d.scalarIdx == "?") return false;
      cursor += 1;
    }
    out.push_back(std::move(d));
  }
  return true;
}

/// Calls ``compose(pdg, pdims)`` on every parent section of an inlined dummy above ``pv``, innermost first.
template <typename Compose>
static void walkParentSections(mlir::Value pv, Compose compose) {
  for (int hop = 0; hop < limits::kSsaBackWalkDepth && pv; ++hop) {
    if (mlir::Value const peeled = peelBoxReinterpret(pv); peeled != pv) {
      pv = peeled;
      continue;
    }
    auto* def = pv.getDefiningOp();
    if (!def) break;
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      if (decl.getDummyScope()) break;  // a real dummy scope: the section base bottoms out here
      pv = decl.getMemref();
      continue;
    }
    auto pdg = mlir::dyn_cast<hlfir::DesignateOp>(def);
    if (!pdg) break;
    if (!pdg.getIsTriplet().empty()) {  // component / element hops have no dims to compose
      std::vector<DesignateDim> pdims;
      if (!parseDesignateDims(pdg, pdims)) break;
      compose(pdg, pdims);
    }
    pv = pdg.getMemref();
  }
}

/// ``<section> = <scalar>`` as a loop nest over the triplet dims; scalar dims keep their index (``res(:, pos(1)) =
/// n``). Empty when there is no triplet dim.
std::vector<ASTNode> buildSectionScalarAssign(hlfir::AssignOp assign, hlfir::DesignateOp dst) {
  std::vector<DesignateDim> dims;
  if (!parseDesignateDims(dst, dims)) return {};
  auto const tripletRank =
      static_cast<unsigned>(llvm::count_if(dims, [](const DesignateDim& d) { return d.isTriplet; }));
  if (tripletRank == 0) return {};

  std::vector<std::string> iter_names;
  iter_names.reserve(tripletRank);
  for (unsigned i = 0; i < tripletRank; ++i) iter_names.push_back("as_" + std::to_string(i));

  auto dstName = traceToDecl(dst.getMemref());
  if (dstName.empty()) return {};

  ASTNode inner;
  inner.kind = "assign";
  inner.target = dstName;
  inner.target_is_array = true;
  inner.expr = buildExpr(assign.getOperand(0), 0);

  std::vector<std::string> srcIdx;
  {
    unsigned tDim = 0;
    for (auto& d : dims) srcIdx.push_back(d.isTriplet ? iter_names[tDim++] : d.scalarIdx);
  }
  // An inlined dummy bound to a section (``div_vec_c(:, :) = 0`` on ``z(:, :, blk)``) resolved ``dstName`` to the root
  // array, so splice the parents' fixed dims back in or the write memlet is rank-deficient.
  walkParentSections(dst.getMemref(), [&](hlfir::DesignateOp, llvm::ArrayRef<DesignateDim> pdims) {
    std::vector<std::string> composed;
    size_t cur = 0;
    for (auto& pd : pdims) {
      if (pd.isTriplet)
        composed.push_back(cur < srcIdx.size() ? srcIdx[cur++] : std::string("?"));
      else
        composed.push_back(pd.scalarIdx);
    }
    for (; cur < srcIdx.size(); ++cur) composed.push_back(srcIdx[cur]);
    srcIdx = std::move(composed);
  });

  AccessInfo wa;
  wa.array_name = dstName;
  wa.is_write = true;
  for (auto& idx : srcIdx) {
    wa.index_vars.push_back(idx);
    wa.index_exprs.push_back(idx);
  }
  inner.accesses.push_back(std::move(wa));

  // emit_tasklet needs one read AccessInfo per array name in the RHS, else the connector dangles.
  std::function<void(mlir::Value, int)> collectScalarRhsReads = [&](mlir::Value v, int depth) {
    if (depth > 40) return;
    auto* op = v.getDefiningOp();
    if (!op) return;
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(op)) {
      AccessInfo ra;
      ra.array_name = traceToDecl(dg.getMemref());
      ra.is_read = true;
      unsigned di = 0;
      for (auto idx : dg.getIndices()) {
        auto n = resolveIndex(idx);
        ra.index_vars.push_back(n.empty() ? "?" : n);
        ra.index_exprs.push_back(buildDesignateIndexExpr(dg, di, idx, 0));
        ++di;
        collectScalarRhsReads(idx, depth + 1);
      }
      inner.accesses.push_back(std::move(ra));
      return;
    }
    for (auto operand : printedOperands(op)) collectScalarRhsReads(operand, depth + 1);
  };
  collectScalarRhsReads(assign.getOperand(0), 0);

  // Bounds are strings so symbolic lowers (``res(a:b)``) survive.
  ASTNode current = inner;
  {
    unsigned tDim = tripletRank;
    for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
      if (!it->isTriplet) continue;
      --tDim;
      ASTNode wrap;
      wrap.kind = "loop";
      wrap.loop_iter = iter_names[tDim];
      wrap.loop_lower_expr = it->lo;
      wrap.loop_bound = it->hi;
      wrap.loop_step = it->strideConst;
      wrap.loop_step_expr = it->strideExpr;
      wrap.children.push_back(current);
      current = wrap;
    }
  }
  return {current};
}

/// Rank of the array ``decl`` declares, 0 for a scalar.
static unsigned declaredRank(hlfir::DeclareOp decl) {
  auto seq = mlir::dyn_cast<fir::SequenceType>(peelWrappers(decl.getResult(0).getType()));
  return seq ? seq.getShape().size() : 0;
}

/// Compose a section's per-dim index entries (``inner``, in source-dim order) onto its PARENT section ``pdims``,
/// giving one entry per source dim.  ``inner`` either spans every parent slot (dense: zipped by position) or only the
/// parent's sliced dims (sparse: triplet slot ``k`` takes ``inner[k]``).  A parent scalar slot contributes its own
/// index, extra inner entries (component tails) are appended.  Unlike ``applySectionHop`` this throws on a rank
/// mismatch instead of yielding ``?`` placeholders.  ``what`` names the statement for the message.
static std::vector<DimEntry> composeParentSection(llvm::ArrayRef<DesignateDim> pdims, llvm::ArrayRef<DimEntry> inner,
                                                  const std::string& what) {
  size_t innerSliced = 0;
  for (auto const& e : inner) {
    if (e.var == "?" || e.expr == "?")
      throw std::runtime_error("section \"" + what + "\": unresolved inner index while composing the parent section");
    if (e.sliced) ++innerSliced;
  }
  auto const parentSliced =
      static_cast<size_t>(llvm::count_if(pdims, [](const DesignateDim& d) { return d.isTriplet; }));
  if (innerSliced > parentSliced)
    throw std::runtime_error("section \"" + what + "\": inner section has " + std::to_string(innerSliced) +
                             " sliced dim(s) but its parent section slices only " + std::to_string(parentSliced) +
                             " (rank mismatch while composing the full-rank subset)");
  if (inner.size() < parentSliced)
    throw std::runtime_error("section \"" + what + "\": inner section has " + std::to_string(inner.size()) +
                             " dim(s) but its parent section slices " + std::to_string(parentSliced) +
                             " (rank mismatch while composing the full-rank subset)");

  bool const dense = inner.size() >= pdims.size();
  std::vector<DimEntry> composed;
  composed.reserve(pdims.size() + inner.size());
  size_t k = 0;  // cursor over `inner` in SPARSE mode (one step per parent TRIPLET slot)
  for (size_t d = 0; d < pdims.size(); ++d) {
    auto const& pd = pdims[d];
    if (!pd.isTriplet) {
      composed.push_back({pd.scalarIdx, pd.scalarIdx});
      continue;
    }
    size_t const pick = dense ? d : k;
    if (pick >= inner.size())
      throw std::runtime_error("section \"" + what + "\": parent section slices a dim the inner section does not " +
                               "cover (the composed subset would out-rank the loop nest)");
    DimEntry e = inner[pick];
    if (!dense) ++k;
    composed.push_back(e);
    // A collapsed index outside literal slice bounds is provably out of bounds.
    if (!e.sliced && !pd.lo.empty() && !pd.hi.empty()) {
      std::size_t posLo = 0, posHi = 0, posIdx = 0;
      try {
        int64_t const lo = std::stoll(pd.lo, &posLo);
        int64_t const hi = std::stoll(pd.hi, &posHi);
        int64_t const idx = std::stoll(e.expr, &posIdx);
        if (posLo == pd.lo.size() && posHi == pd.hi.size() && posIdx == e.expr.size() && (idx < lo || idx > hi))
          throw std::runtime_error("section \"" + what + "\": parent section slices a dim to " + pd.lo + ":" + pd.hi +
                                   " but the inner section collapses it to " + e.expr +
                                   " (out of bounds while composing the parent section)");
      } catch (std::logic_error const&) {
        // stoll: non-literal bounds or index are not provably inconsistent.
      }
    }
  }
  size_t const consumed = dense ? pdims.size() : k;
  composed.insert(composed.end(), inner.begin() + static_cast<std::ptrdiff_t>(consumed), inner.end());
  return composed;
}

std::vector<ASTNode> buildSectionToSectionAssign(hlfir::AssignOp assign, mlir::Value dst) {
  auto srcVal = assign.getOperand(0);
  auto* srcDef = srcVal.getDefiningOp();
  if (!srcDef) return {};

  // Either side is a designate (own slicing) or a bare declare (whole array: all-triplet dims, loop bounds taken from
  // the other side).
  auto* dstDef = dst.getDefiningOp();
  if (!dstDef) return {};
  auto dstDg = mlir::dyn_cast<hlfir::DesignateOp>(dstDef);
  auto dstDecl = mlir::dyn_cast<hlfir::DeclareOp>(dstDef);
  if (!dstDg && !dstDecl) return {};

  std::string dstName;
  unsigned dstTC = 0;
  if (dstDg) {
    auto dstTriplets = dstDg.getIsTriplet();
    if (dstTriplets.empty()) return {};
    dstTC = llvm::count(dstTriplets, true);
    if (dstTC == 0) return {};
    dstName = traceToDecl(dstDg.getMemref());
  } else {
    dstName = allocAliasFor(extractName(dstDecl.getUniqName().str()));
    dstTC = declaredRank(dstDecl);
    if (dstTC == 0) return {};
  }
  if (dstName.empty()) return {};

  auto srcDg = mlir::dyn_cast<hlfir::DesignateOp>(srcDef);
  auto srcDecl = mlir::dyn_cast<hlfir::DeclareOp>(srcDef);
  // An ALLOCATABLE whole-array RHS arrives as a load of its box; missing it would copy over the whole destination.
  if (!srcDg && !srcDecl)
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(srcDef))
      srcDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(ld.getMemref().getDefiningOp());
  if (!srcDg && !srcDecl) return {};

  // The whole-array copy fallback is wrong for a designate with a scalar dim: it runs past the destination.
  auto refuseUnparseable = [&](hlfir::DesignateOp dg, const char* side) {
    if (!dg || !llvm::is_contained(dg.getIsTriplet(), false)) return;
    throw std::runtime_error(std::string("section-to-section assign on \"") + dstName + "\": " + side +
                             " designate has a scalar (rank-reducing) dim but its bounds did not parse; a "
                             "whole-array copy would read or write outside the section");
  };

  // ``(:)`` per dim.  Only ``lo`` is used (the index shift): the loop bounds come from the other side.
  auto fullExtent = [](mlir::Value array, const std::string& name, unsigned rank) {
    std::vector<DesignateDim> dims(rank);
    for (unsigned i = 0; i < rank; ++i) {
      dims[i].isTriplet = true;
      dims[i].lo = declaredLowerBound(array, name, i);
      dims[i].hi = "1";
    }
    return dims;
  };

  std::string srcName;
  std::vector<DesignateDim> srcDims;
  unsigned srcTC = 0;
  if (srcDg) {
    srcName = traceToDecl(srcDg.getMemref());
    if (srcName.empty()) return {};
    if (!parseDesignateDims(srcDg, srcDims)) {
      refuseUnparseable(srcDg, "src");
      return {};
    }
    for (auto& d : srcDims)
      if (d.isTriplet) ++srcTC;
  } else {
    srcName = allocAliasFor(extractName(srcDecl.getUniqName().str()));
    if (srcName.empty()) return {};
    srcTC = declaredRank(srcDecl);
    if (srcTC == 0) return {};
    srcDims = fullExtent(srcVal, srcName, srcTC);
  }

  if (dstTC != srcTC)
    throw std::runtime_error("section-to-section assign \"" + dstName + " = " + srcName +
                             "\": triplet rank mismatch (dst=" + std::to_string(dstTC) +
                             ", src=" + std::to_string(srcTC) + ")");

  std::vector<DesignateDim> dstDims;
  if (dstDg) {
    if (!parseDesignateDims(dstDg, dstDims)) {
      refuseUnparseable(dstDg, "dst");
      return {};
    }
  } else {
    dstDims = fullExtent(dst, dstName, dstTC);
  }

  // Only stride 1: flattening another stride would touch the wrong elements.
  auto requireUnitStrides = [&](const std::vector<DesignateDim>& dims, const char* side) {
    for (size_t i = 0; i < dims.size(); ++i) {
      auto const& d = dims[i];
      if (!d.isTriplet || (d.strideExpr.empty() && d.strideConst == 1)) continue;
      std::string const stride = d.strideExpr.empty() ? std::to_string(d.strideConst) : d.strideExpr;
      throw std::runtime_error("section-to-section assign \"" + dstName + " = " + srcName + "\": " + side + " stride " +
                               stride + " on dim " + std::to_string(i) + " not yet supported");
    }
  };
  requireUnitStrides(dstDims, "LHS");
  requireUnitStrides(srcDims, "RHS");

  std::vector<std::string> iter_names;
  iter_names.reserve(dstTC);
  for (unsigned i = 0; i < dstTC; ++i) iter_names.push_back("ss_" + std::to_string(i));

  // The loop runs in the coords of the bounds side (dst when a designate, else src); each side shifts by
  // (own_lo - bounds_lo), skipped when equal to keep the memlet simple.
  auto shifted = [](const std::string& iter, const std::string& lo, const std::string& boundsLo) {
    return lo == boundsLo ? iter : "(" + iter + " + " + lo + " - " + boundsLo + ")";
  };
  const bool boundsFromDst = static_cast<bool>(dstDg);
  std::vector<std::string> srcLoExprs;
  for (auto& d : srcDims)
    if (d.isTriplet) srcLoExprs.push_back(d.lo);

  AccessInfo wa;
  wa.array_name = dstName;
  wa.is_write = true;
  std::vector<std::string> dstLoExprs;
  {
    unsigned tDim = 0;
    for (auto& d : dstDims) {
      if (d.isTriplet) {
        dstLoExprs.push_back(d.lo);
        wa.index_vars.push_back(iter_names[tDim]);
        wa.index_exprs.push_back(shifted(iter_names[tDim], d.lo, boundsFromDst ? d.lo : srcLoExprs[tDim]));
        tDim++;
      } else {
        wa.index_vars.push_back(d.scalarIdx);
        wa.index_exprs.push_back(d.scalarIdx);
      }
    }
  }

  AccessInfo ra;
  ra.array_name = srcName;
  ra.is_read = true;
  std::vector<DimEntry> srcReadDims;
  {
    unsigned tDim = 0;
    for (auto& d : srcDims) {
      if (d.isTriplet) {
        auto ix = shifted(iter_names[tDim], d.lo, boundsFromDst ? dstLoExprs[tDim] : d.lo);
        srcReadDims.push_back({iter_names[tDim], std::move(ix), /*sliced=*/true});
        tDim++;
      } else {
        srcReadDims.push_back({d.scalarIdx, d.scalarIdx});
      }
    }
  }

  // An inlined dummy read can bind straight to the actual section (``z = opt_q`` with ``opt_q => q(:,jt,:)``): compose
  // the parents so the read addresses the root's full rank.
  if (srcDg)
    walkParentSections(srcDg.getMemref(), [&](hlfir::DesignateOp, llvm::ArrayRef<DesignateDim> pdims) {
      srcReadDims = composeParentSection(pdims, srcReadDims, dstName + " = " + srcName);
    });
  for (auto& de : srcReadDims) {
    ra.index_vars.push_back(de.var);
    ra.index_exprs.push_back(de.expr);
  }

  // ``expr`` is the bare source name: the AccessInfo carries the subset, subscripting here would re-index a connector.
  ASTNode inner;
  inner.kind = "assign";
  inner.target = dstName;
  inner.target_is_array = true;
  inner.expr = srcName;
  inner.accesses.push_back(std::move(wa));
  inner.accesses.push_back(std::move(ra));

  const auto& boundsSide = dstDg ? dstDims : srcDims;
  std::vector<std::pair<std::string, std::string>> bounds;
  for (auto& d : boundsSide)
    if (d.isTriplet) bounds.emplace_back(d.lo, d.hi);
  auto nest = [&](ASTNode current) {
    for (int i = static_cast<int>(bounds.size()) - 1; i >= 0; --i) {
      ASTNode wrap;
      wrap.kind = "loop";
      wrap.loop_iter = iter_names[i];
      wrap.loop_lower_expr = bounds[i].first;
      wrap.loop_bound = bounds[i].second;
      wrap.children.push_back(current);
      current = wrap;
    }
    return current;
  };
  // Fortran evaluates the RHS first.  In place is safe only when each iteration reads the element it writes or one of a
  // part no iteration writes: both sides run the same dims from the same lower bounds.
  auto sameIterations = [&]() {
    auto const& write = inner.accesses[0];
    if (srcReadDims.size() != write.index_exprs.size() || dstDims.size() != write.index_exprs.size()) return false;
    for (size_t i = 0; i < srcReadDims.size(); ++i) {
      if (srcReadDims[i].sliced != dstDims[i].isTriplet) return false;
      if (dstDims[i].isTriplet && srcReadDims[i].expr != write.index_exprs[i]) return false;
    }
    return true;
  };
  if (srcName != dstName || sameIterations()) return {nest(std::move(inner))};

  std::string const buffer = "_rhs_buffer_" + std::to_string(kSynthTransientCounter++);
  AccessInfo extent;
  extent.array_name = buffer;
  AccessInfo element;
  element.array_name = buffer;
  for (size_t i = 0; i < bounds.size(); ++i) {
    auto const& [lo, hi] = bounds[i];
    extent.index_exprs.push_back("(" + hi + ") - (" + lo + ") + 1");
    element.index_vars.push_back(iter_names[i]);
    element.index_exprs.push_back("(" + iter_names[i] + " - (" + lo + ") + 1)");
  }
  ASTNode decl;
  decl.kind = "declare_transient";
  decl.target = buffer;
  decl.expr = exprDtypeString(mlir::cast<fir::SequenceType>(peelWrappers(dst.getType())).getEleTy());
  decl.accesses.push_back(std::move(extent));

  ASTNode fill = inner;
  fill.target = buffer;
  fill.accesses[0] = element;
  fill.accesses[0].is_write = true;

  ASTNode drain = std::move(inner);
  drain.expr = buffer;
  drain.accesses[1] = element;
  drain.accesses[1].is_read = true;
  return {std::move(decl), nest(std::move(fill)), nest(std::move(drain))};
}

/// Whole-array ``res = <scalar>`` (non-zero) as a loop nest over the declared extents.  Empty when the shape does not
/// resolve.
std::vector<ASTNode> buildWholeArrayScalarBroadcast(hlfir::AssignOp assign) {
  auto dst = assign.getOperand(1);
  auto* dDef = dst.getDefiningOp();
  if (!dDef) return {};
  auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dDef);
  if (!decl) return {};
  auto shape = decl.getShape();
  auto const rank = static_cast<unsigned>(extractExtents(shape).size());
  if (rank == 0) return {};

  std::vector<std::string> bounds, iter_names;
  for (unsigned i = 0; i < rank; ++i) {
    auto s = resolveExtent(shape, i);
    if (s == "?") return {};
    bounds.push_back(std::move(s));
    iter_names.push_back("ab_" + std::to_string(i));
  }

  ASTNode inner = elementAssign(traceToDecl(dst), iter_names);
  inner.expr = buildExpr(assign.getOperand(0), 0);
  // The loops count from 1, the elements from the declared lower bounds.
  auto& write = inner.accesses.back();
  for (unsigned i = 0; i < rank; ++i) {
    auto const index = positionToIndex(iter_names[i], declaredLowerBound(dst, inner.target, i));
    write.index_vars[i] = index;
    write.index_exprs[i] = index;
  }
  return {wrapInUnitLoops(std::move(inner), iter_names, bounds)};
}

ASTNode buildMemsetNode(hlfir::AssignOp assign) {
  ASTNode n;
  n.kind = "memset";
  n.target = targetName(assign.getOperand(1));
  n.target_is_array = true;
  return n;
}

std::string sectionLowerBound(hlfir::DesignateOp dg, const std::string& name, unsigned dim) {
  return dg.getComponentAttr() ? "1" : declaredLowerBound(dg.getMemref(), name, dim);
}

std::string declaredLowerBound(mlir::Value memref, const std::string& name, unsigned dim) {
  mlir::Value v = memref;
  for (int hop = 0; hop < limits::kSsaBackWalkDepth && v; ++hop) {
    auto* d = v.getDefiningOp();
    if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(d)) {
      v = ld.getMemref();
      continue;
    }
    if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(d)) {
      if (decl->hasAttr(kRebasedDummyAttr)) return declaredLowerBound(aliasedStorage(decl).getResult(0), name, dim);
      std::string lower = rootLowerBound(memref, name, dim);
      // An assumed-shape dummy has no shape operand and starts at 1. An inlined one has no offset symbol at all.
      bool const boundLater = decl.getFortranAttrs() &&
                              bitEnumContainsAny(*decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::allocatable |
                                                                              fir::FortranVariableFlagsEnum::pointer);
      if (!decl.getShape() && !boundLater && llvm::StringRef(lower).starts_with("offset_")) return "1";
      return lower;
    }
    auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(d);
    if (!parent || parent.getComponentAttr()) break;
    v = parent.getMemref();
  }
  return "1";
}

std::string positionToIndex(const std::string& position, const std::string& lower) {
  return lower == "1" ? position : "(" + position + " + " + lower + " - 1)";
}

std::string zeroBasedIndex(const std::string& expr, const std::string& lower) {
  if (expr == lower) return "0";
  if (lower == "1") return "(" + expr + " - 1)";
  return "((" + expr + ") - (" + lower + "))";
}

// The exclusive end of a triplet whose last Fortran index is ``hi``.
static std::string exclusiveEnd(const std::string& hi, const std::string& lower) {
  return lower == "1" ? hi : "((" + hi + ") - (" + lower + ") + 1)";
}

// The value behind the boxing a runtime call or a library operand wraps around a section.
static mlir::Value peelBoxing(mlir::Value v) {
  for (int hop = 0; hop < limits::kConvertChainDepth; ++hop) {
    auto* d = v.getDefiningOp();
    if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(d))
      v = cv.getValue();
    else if (auto eb = mlir::dyn_cast_or_null<fir::EmboxOp>(d); eb && !eb.getSlice())
      v = eb.getMemref();
    else if (auto rb = mlir::dyn_cast_or_null<fir::ReboxOp>(d); rb && !rb.getSlice())
      v = rb.getBox();
    else if (auto ba = mlir::dyn_cast_or_null<fir::BoxAddrOp>(d))
      v = ba.getVal();
    else
      break;
  }
  return v;
}

// A libcall operand as DaCe array name plus subset (DaCe 0-based half-open ``lo:hi``); empty for a whole array. A
// section that cannot be expressed throws: flattening it would include the elements the slice excludes.
std::pair<std::string, std::string> resolveDesignateSliceSubset(mlir::Value operand, llvm::StringRef calleeName,
                                                                unsigned argIdx) {
  auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(peelBoxing(operand).getDefiningOp());
  if (!dg) return {traceToDecl(operand), std::string{}};
  // A whole array member of an element (``diag % pvd(i) % x``) reads a flattened companion with the outer indices
  // prepended: take the element subset from the memref's designate plus the member's static extents.
  if (dg.getComponentAttr() && dg.getIsTriplet().empty()) {
    mlir::Type resTy = dg.getResult().getType();
    if (auto rt = mlir::dyn_cast<fir::ReferenceType>(resTy)) resTy = rt.getEleTy();
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(resTy)) {
      bool staticMember = true;
      for (auto ext : seq.getShape())
        if (ext == fir::SequenceType::getUnknownExtent()) staticMember = false;
      mlir::Value mv = dg.getMemref();
      for (int i = 0; staticMember && i < limits::kSsaBackWalkDepth && mv; ++i) {
        auto* d = mv.getDefiningOp();
        if (!d) break;
        if (auto idg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          if (!idg.getComponentAttr() && !idg.getIndices().empty()) {
            std::vector<DesignateDim> edims;
            if (parseDesignateDims(idg, edims)) {
              std::string sub;
              for (auto& ed : edims)
                if (!ed.isTriplet) {
                  if (!sub.empty()) sub += ", ";
                  sub += "(" + ed.scalarIdx + " - 1)";
                }
              for (auto ext : seq.getShape()) {
                if (!sub.empty()) sub += ", ";
                sub += "0:" + std::to_string(ext);
              }
              return {traceToDecl(operand), sub};
            }
          }
          mv = idg.getMemref();
          continue;
        }
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
          mv = cv.getValue();
          continue;
        }
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
          mv = ld.getMemref();
          continue;
        }
        if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
          mv = rb.getBox();
          continue;
        }
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
          mv = ba.getVal();
          continue;
        }
        break;
      }
    }
  }
  auto triplets = dg.getIsTriplet();
  if (!llvm::is_contained(triplets, true)) return {traceToDecl(operand), std::string{}};

  auto name = traceToDecl(dg.getMemref());
  if (name.empty())
    throw std::runtime_error("libcall \"" + std::string(calleeName) + "\" arg " + std::to_string(argIdx) +
                             ": cannot resolve sliced operand's array name");

  std::vector<DesignateDim> dims;
  if (!parseDesignateDims(dg, dims))
    throw std::runtime_error("libcall \"" + std::string(calleeName) + "\" arg " + std::to_string(argIdx) +
                             ": cannot lower sliced designate of \"" + name + "\"");

  // A literal index folds (``4`` rather than ``(5 - 1)``).
  auto zeroBased = [](mlir::Value idx, const std::string& expr, const std::string& lower) {
    auto const c = traceConstInt(idx);
    if (!c) return zeroBasedIndex(expr, lower);
    if (lower == "1") return std::to_string(*c - 1);
    return zeroBasedIndex(std::to_string(*c), lower);
  };
  std::string sub;
  auto idxs = dg.getIndices();
  unsigned flatCursor = 0;
  unsigned dimNo = 0;
  for (const auto& dim : dims) {
    if (!sub.empty()) sub += ", ";
    std::string const lower = sectionLowerBound(dg, name, dimNo++);
    if (dim.isTriplet) {
      sub += zeroBased(idxs[flatCursor], dim.lo, lower) + ":" + exclusiveEnd(dim.hi, lower);
      // Library nodes read consecutive elements: a stride would walk the wrong ones
      if (!dim.strideExpr.empty() || dim.strideConst != 1)
        throw std::runtime_error("libcall \"" + std::string(calleeName) + "\" arg " + std::to_string(argIdx) +
                                 ": non-unit stride in the section of \"" + name + "\"");
      flatCursor += 3;
    } else {
      sub += zeroBased(idxs[flatCursor], dim.scalarIdx, lower);
      flatCursor += 1;
    }
  }
  return {name, sub};
}

/// ``dg``'s dims composed onto the full rank of the chain root that ``captureElementDesignateWrite`` names: ``out(:,
/// :)`` bound to ``q(:, :, k)`` must regain ``k`` or the write memlet is rank-deficient.
static std::vector<DesignateDim> composeSectionChainDims(hlfir::DesignateOp dg) {
  std::vector<DesignateDim> dims;
  if (!parseDesignateDims(dg, dims)) return {};
  walkParentSections(dg.getMemref(), [&](hlfir::DesignateOp pdg, llvm::ArrayRef<DesignateDim> pdims) {
    size_t parentSliced = 0;
    for (auto const& pd : pdims)
      if (pd.isTriplet) ++parentSliced;
    std::vector<DesignateDim> sliced;
    std::vector<std::pair<size_t, DesignateDim>> fixed;
    for (auto const& d : dims) {
      if (d.isTriplet)
        sliced.push_back(d);
      else
        fixed.emplace_back(sliced.size(), d);
    }
    std::vector<DesignateDim> composed;
    composed.reserve(pdims.size() + fixed.size());
    // A fixed entry flushes once, at its boundary; a parent SCALAR does not advance the sliced position.
    size_t ti = 0;
    auto flushFixedAt = [&](size_t slotPos) {
      for (auto const& [at, entry] : fixed)
        if (at == slotPos) composed.push_back(entry);
    };
    flushFixedAt(0);
    for (auto const& pd : pdims) {
      if (!pd.isTriplet) {
        composed.push_back(pd);
        continue;
      }
      if (ti >= sliced.size()) {
        std::string const innerName = traceToDecl(dg.getMemref());
        std::string const parentName = traceToDecl(pdg.getMemref());
        throw std::runtime_error("section chain \"" + (innerName.empty() ? std::string("?") : innerName) + "\" -> \"" +
                                 (parentName.empty() ? std::string("?") : parentName) + "\": inner sliced rank " +
                                 std::to_string(sliced.size()) + " does not cover parent sliced rank " +
                                 std::to_string(parentSliced) +
                                 " while composing the full-rank libcall destination subset");
      }
      composed.push_back(sliced[ti]);
      ++ti;
      flushFixedAt(ti);
    }
    composed.insert(composed.end(), sliced.begin() + static_cast<std::ptrdiff_t>(ti), sliced.end());
    dims = std::move(composed);
  });
  return dims;
}

/// Composed dims in ``resolveDesignateSliceSubset``'s subset spelling.
static std::string renderSectionDimsSubset(hlfir::DesignateOp dg, llvm::ArrayRef<DesignateDim> dims,
                                           llvm::StringRef calleeName, unsigned argIdx) {
  std::string const name = traceToDecl(dg.getMemref());
  std::string sub;
  unsigned dimNo = 0;
  for (auto const& dim : dims) {
    if (!sub.empty()) sub += ", ";
    std::string const lower = sectionLowerBound(dg, name, dimNo++);
    if (dim.isTriplet) {
      if (!dim.strideExpr.empty() || dim.strideConst != 1)
        throw std::runtime_error("libcall \"" + std::string(calleeName) + "\" arg " + std::to_string(argIdx) +
                                 ": non-unit stride in a rank-reduced destination section");
      sub += zeroBasedIndex(dim.lo, lower) + ":" + exclusiveEnd(dim.hi, lower);
    } else {
      sub += zeroBasedIndex(dim.scalarIdx, lower);
    }
  }
  return sub;
}

void pushConstantDim(mlir::Value dim, mlir::Value array, ASTNode& n, llvm::StringRef intrinsic) {
  if (auto c = traceConstInt(dim)) {
    n.reduce_axes.push_back(*c - 1);  // Fortran 1-based, DaCe 0-based
    return;
  }
  auto seq = mlir::dyn_cast<fir::SequenceType>(hlfir::getFortranElementOrSequenceType(array.getType()));
  if (seq && seq.getDimension() > 1)
    throw std::runtime_error(intrinsic.str() + " of '" + traceToDecl(array) +
                             "': a DIM known only at run time is not lowered");
}

void captureSectionTarget(mlir::Value dest, llvm::StringRef callee, ASTNode& n) {
  auto dg = dest.getDefiningOp<hlfir::DesignateOp>();
  if (!dg || !llvm::is_contained(dg.getIsTriplet(), true)) return;
  if (dg.getComponentAttr())
    throw std::runtime_error(callee.str() + " into a section of the struct member " + traceToDecl(dg.getResult()) +
                             " is not supported");
  // Fall back to the plain rendering when the chain adds no dims.
  auto const chainDims = composeSectionChainDims(dg);
  bool const rankReduced = !chainDims.empty() && chainDims.size() > dg.getIsTriplet().size();
  n.target_subset = rankReduced ? renderSectionDimsSubset(dg, chainDims, callee, 0)
                                : resolveDesignateSliceSubset(dest, callee, 0).second;
  if (!n.accesses.empty() && n.accesses.back().is_write) n.accesses.pop_back();
}

ASTNode buildLibCallNode(hlfir::AssignOp assign, mlir::Operation* srcOp, std::string_view callee) {
  ASTNode n;
  n.kind = "libcall";
  n.callee = callee;

  auto dest = assign.getOperand(1);
  captureElementDesignateWrite(dest, n);
  if (!n.target_is_array) n.target_is_array = isArrayRef(dest.getType());
  captureSectionTarget(dest, callee, n);

  auto opName = srcOp->getName().getStringRef();
  bool const is_count = (opName == "hlfir.count");
  bool const is_minloc = (opName == "hlfir.minloc");
  bool const is_maxloc = (opName == "hlfir.maxloc");
  bool const is_cshift = (opName == "hlfir.cshift");
  if (is_count) {
    if (srcOp->getNumOperands() > 0) {
      auto [nm, sub] = resolveDesignateSliceSubset(srcOp->getOperand(0), callee, 0);
      n.call_args.push_back(nm);
      n.call_arg_subsets.push_back(sub);
    }
    if (srcOp->getNumOperands() >= 2) pushConstantDim(srcOp->getOperand(1), srcOp->getOperand(0), n, "COUNT");
  } else if (is_minloc || is_maxloc) {
    // Typed accessors: the optional DIM / MASK / BACK shift operand positions.
    auto pushMask = [&](mlir::Value mask) {
      auto [nm, sub] = resolveDesignateSliceSubset(mask, callee, 1);
      n.call_args.push_back(nm);
      n.call_arg_subsets.push_back(sub);
    };
    auto pushBack = [&](mlir::Value back_val) {
      auto c = traceConstInt(back_val);
      if (!c) throw std::runtime_error("MINLOC/MAXLOC: a non-constant BACK is not lowered");
      n.options["back"] = (*c != 0) ? "true" : "false";
    };
    auto pushLoc = [&](auto op) {
      auto [nm, sub] = resolveDesignateSliceSubset(op.getArray(), callee, 0);
      n.call_args.push_back(nm);
      n.call_arg_subsets.push_back(sub);
      if (auto dim = op.getDim()) pushConstantDim(dim, op.getArray(), n, "MINLOC/MAXLOC");
      if (auto mask = op.getMask()) pushMask(mask);
      if (auto back = op.getBack()) pushBack(back);
    };
    if (auto minOp = mlir::dyn_cast<hlfir::MinlocOp>(srcOp))
      pushLoc(minOp);
    else if (auto maxOp = mlir::dyn_cast<hlfir::MaxlocOp>(srcOp))
      pushLoc(maxOp);
  } else if (is_cshift) {
    // Whole-array source in ``call_args``, shift in ``options``, DIM in ``reduce_axes`` (0-based).
    if (auto cshOp = mlir::dyn_cast<hlfir::CShiftOp>(srcOp)) {
      auto [nm, sub] = resolveDesignateSliceSubset(cshOp.getArray(), callee, 0);
      n.call_args.push_back(nm);
      n.call_arg_subsets.push_back(sub);
      auto shiftVal = cshOp.getShift();
      if (auto c = traceConstInt(shiftVal)) {
        n.options["shift"] = std::to_string(*c);
      } else {
        auto sExpr = buildIndexExpr(shiftVal, 0);
        if (sExpr.empty() || sExpr == "?") throw std::runtime_error("hlfir.cshift: cannot resolve shift expression");
        n.options["shift"] = sExpr;
      }
      if (auto dim = cshOp.getDim()) pushConstantDim(dim, cshOp.getArray(), n, "CSHIFT");
    }
  } else {
    unsigned argIdx = 0;
    for (auto operand : srcOp->getOperands()) {
      // Fold a transposed operand into transA / transB instead of materialising it (only arg 1 for matmul_transpose,
      // whose op already transposes the LHS). The materialiser in dispatch.cpp skips these positions.
      bool const eligibleForFold = (callee == "matmul" && argIdx < 2) || (callee == "matmul_transpose" && argIdx == 1);
      if (eligibleForFold) {
        if (auto* def = operand.getDefiningOp()) {
          if (auto trans = mlir::dyn_cast<hlfir::TransposeOp>(def)) {
            n.options[argIdx == 0 ? "transA" : "transB"] = "true";
            operand = trans.getArray();
          }
        }
      }
      auto [nm, sub] = resolveDesignateSliceSubset(operand, callee, argIdx);
      n.call_args.push_back(nm);
      n.call_arg_subsets.push_back(sub);
      ++argIdx;
    }
  }
  return n;
}

/// Reduction over a section as an identity init plus an accumulating loop: a ``Reduce`` library node would read the
/// whole source.  The target is a scalar or an element.  Empty when the shape does not fit.
std::vector<ASTNode> buildSectionReduceAssign(hlfir::AssignOp assign, hlfir::DesignateOp src, std::string_view pyOp,
                                              std::string_view identity) {
  auto triplets = src.getIsTriplet();
  if (triplets.empty()) return {};
  auto srcIndices = src.getIndices();

  struct DimSpec {
    bool isTriplet = false;
    mlir::Value lo, hi, stride;
    mlir::Value index;
  };
  std::vector<DimSpec> dims;
  unsigned cursor = 0;
  for (bool const t : triplets) {
    DimSpec d;
    d.isTriplet = t;
    if (t) {
      if (cursor + 3 > srcIndices.size()) return {};
      d.lo = srcIndices[cursor++];
      d.hi = srcIndices[cursor++];
      d.stride = srcIndices[cursor++];
    } else {
      if (cursor + 1 > srcIndices.size()) return {};
      d.index = srcIndices[cursor++];
    }
    dims.push_back(d);
  }
  unsigned sectionRank = 0;
  for (auto& d : dims)
    if (d.isTriplet) sectionRank++;
  if (sectionRank == 0) return {};

  std::vector<std::string> iterNames;
  iterNames.reserve(sectionRank);
  for (unsigned i = 0; i < sectionRank; ++i) iterNames.push_back("ar_" + std::to_string(i));

  auto dst = assign.getOperand(1);
  std::string tgtName;
  hlfir::DesignateOp tgtDg;
  if (auto* dd = dst.getDefiningOp()) tgtDg = mlir::dyn_cast<hlfir::DesignateOp>(dd);
  if (tgtDg)
    tgtName = traceToDecl(tgtDg.getMemref());
  else
    tgtName = traceToDecl(dst);
  if (tgtName.empty()) return {};

  AccessInfo tgtWrite;
  tgtWrite.array_name = tgtName;
  tgtWrite.is_write = true;
  if (tgtDg) {
    for (auto idx : tgtDg.getIndices()) {
      auto nm = resolveIndex(idx);
      tgtWrite.index_vars.push_back(nm.empty() ? "?" : nm);
      tgtWrite.index_exprs.push_back(buildIndexExpr(idx, 0));
    }
  }
  bool const tgtIsArray = !tgtWrite.index_vars.empty();

  AccessInfo tgtRead = tgtWrite;
  tgtRead.is_write = false;
  tgtRead.is_read = true;

  std::string const srcName = traceToDecl(src.getMemref());
  AccessInfo srcRead;
  srcRead.array_name = srcName;
  srcRead.is_read = true;
  unsigned sectionIdx = 0;
  for (auto& d : dims) {
    if (d.isTriplet) {
      srcRead.index_vars.push_back(iterNames[sectionIdx]);
      srcRead.index_exprs.push_back(iterNames[sectionIdx]);
      sectionIdx++;
    } else {
      auto nm = resolveIndex(d.index);
      srcRead.index_vars.push_back(nm.empty() ? "?" : nm);
      srcRead.index_exprs.push_back(buildIndexExpr(d.index, 0));
    }
  }

  // Init assign: target = identity
  ASTNode init;
  init.kind = "assign";
  init.target = tgtName;
  init.target_is_array = tgtIsArray;
  init.expr = std::string(identity);
  init.accesses.push_back(tgtWrite);

  ASTNode acc;
  acc.kind = "assign";
  acc.target = tgtName;
  acc.target_is_array = tgtIsArray;
  acc.expr = applyPyOp(llvm::StringRef(pyOp), tgtName, srcName);
  acc.accesses.push_back(tgtWrite);
  acc.accesses.push_back(tgtRead);
  acc.accesses.push_back(srcRead);

  ASTNode current = acc;
  int revIdx = static_cast<int>(sectionRank);
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (!it->isTriplet) continue;
    --revIdx;
    ASTNode wrap;
    wrap.kind = "loop";
    wrap.loop_iter = iterNames[revIdx];
    wrap.loop_lower_expr = buildIndexExpr(it->lo, 0);
    wrap.loop_bound = buildIndexExpr(it->hi, 0);
    if (auto step = traceConstInt(it->stride))
      wrap.loop_step = *step;
    else
      wrap.loop_step_expr = buildIndexExpr(it->stride, 0);
    wrap.children.push_back(current);
    current = wrap;
  }

  return {init, current};
}

}  // namespace hlfir_bridge
