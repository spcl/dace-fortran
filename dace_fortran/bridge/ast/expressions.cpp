// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Expression rendering: buildExpr, lowerIsPresent, designate indices and the synthetic names.
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "bridge/ast/ast_helpers.h"
#include "bridge/ast/ast_internal.h"
#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace hlfir_bridge {

std::vector<std::pair<mlir::Value, std::string>>& indexStack() {
  static thread_local std::vector<std::pair<mlir::Value, std::string>> s;
  return s;
}

std::string resolveIndex(mlir::Value idx) {
  // Look up through fir.convert chains since the index might be wrapped.
  mlir::Value cur = idx;
  for (int i = 0; i < limits::kConvertChainDepth; ++i) {
    for (auto it = indexStack().rbegin(); it != indexStack().rend(); ++it)
      if (it->first == cur) return it->second;
    if (auto* d = cur.getDefiningOp())
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        cur = cv.getValue();
        continue;
      }
    break;
  }
  return traceToDecl(idx);
}

// ``fir.is_present`` as Python: "0" for ``fir.absent``, ``<name>_present`` for a host OPTIONAL dummy, "1" for any other
// storage, "" when the chain has no recognisable root. Only the host-scope declare (memref = block arg) decides: the
// inlined aliases carry the callee's ``optional`` whether or not the caller passed storage.
std::string lowerIsPresent(mlir::Value operand) {
  mlir::Value cur = operand;
  hlfir::DeclareOp lastDecl;
  for (int i = 0; i < limits::kTraceToDeclMax && cur; ++i) {
    if (auto* d = cur.getDefiningOp()) {
      if (mlir::isa<fir::AbsentOp>(d)) return "0";
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        cur = cv.getValue();
        continue;
      }
      if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        lastDecl = dc;
        cur = dc.getMemref();
        continue;
      }
      // Only ``fir.absent`` marks an argument absent, so descriptor wrappers are transparent: inlining resolves a
      // present actual's declare through them onto the caller's storage.
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
        cur = ba.getVal();
        continue;
      }
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
        cur = rb.getBox();
        continue;
      }
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
        cur = eb.getMemref();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        cur = ld.getMemref();
        continue;
      }
      // A POINTER/ALLOCATABLE actual for an OPTIONAL dummy is present iff associated, which flang lowers to a fir.if
      // yielding the box or ``fir.absent``: the presence is then the condition (or its negation).
      if (auto ifop = mlir::dyn_cast<fir::IfOp>(d)) {
        auto branchYield = [](mlir::Region& r) -> mlir::Value {
          if (r.empty()) return {};
          auto* term = r.back().getTerminator();
          if (term && term->getNumOperands() == 1) return term->getOperand(0);
          return {};
        };
        mlir::Value const tv = branchYield(ifop.getThenRegion());
        mlir::Value const ev = branchYield(ifop.getElseRegion());
        if (tv && ev) {
          std::string te = lowerIsPresent(tv);
          std::string const ee = lowerIsPresent(ev);
          if (!te.empty() && te == ee) return te;
          std::string cond = buildBoolExpr(ifop.getCondition(), 0);
          bool const condOk = !cond.empty() && cond.find('?') == std::string::npos;
          if (condOk && te == "1" && ee == "0") return cond;
          if (condOk && te == "0" && ee == "1") return "(not " + cond + ")";
        }
        break;
      }
      // A concrete data reference reached through the wrappers is a present actual.
      if (mlir::isa<hlfir::DesignateOp, fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp>(d)) return "1";
      break;
    }
    // A block argument is the storage root: the last declare walked through is the host-scope alias.
    if (mlir::isa<mlir::BlockArgument>(cur)) {
      bool isOpt = false;
      if (lastDecl)
        if (auto a = lastDecl.getFortranAttrs())
          isOpt = bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::optional);
      if (isOpt) {
        auto n = extractName(lastDecl.getUniqName().str());
        return allocAliasFor(n) + "_present";
      }
      return "1";
    }
    break;
  }
  return "";
}

std::string castForConvert(mlir::Type inT, mlir::Type outT, std::string inner) {
  auto intWidth = [](mlir::Type t) -> unsigned {
    for (unsigned const w : {8U, 16U, 32U, 64U})
      if (t.isInteger(w)) return w;
    return 0;
  };
  unsigned const inI = intWidth(inT);
  unsigned const outI = intWidth(outT);
  auto inF = mlir::dyn_cast<mlir::FloatType>(inT);
  auto outF = mlir::dyn_cast<mlir::FloatType>(outT);
  if (inF && outI) return (outI == 64 ? "int64(" : "int32(") + inner + ")";
  if (inI && outF) return (outF.getWidth() == 32 ? "float32(" : "float64(") + inner + ")";
  // Between float kinds the value rounds in the narrower one. A widened value is then converted, so that what is
  // computed from it is computed in the wider kind: ``dble(s) * dble(t)`` must not multiply in 32 bits.
  if (inF && outF && inF.getWidth() != outF.getWidth()) {
    auto cast = [](unsigned width, const std::string& text) {
      return "float" + std::to_string(width) + "(" + text + ")";
    };
    if (outF.getWidth() < inF.getWidth()) return cast(outF.getWidth(), inner);
    return cast(outF.getWidth(), cast(inF.getWidth(), inner));
  }
  // ``int(a, 8) * int(b, 8)`` must not multiply in 32 bits.
  if (inI && outI >= 32 && outI > inI) return (outI == 64 ? "int64(" : "int32(") + inner + ")";
  return inner;
}

mlir::Value conjSource(fir::InsertValueOp ins) {
  auto isImagSlot = [](mlir::ArrayAttr coords) {
    if (coords.size() != 1) return false;
    auto a = mlir::dyn_cast<mlir::IntegerAttr>(coords[0]);
    return a && a.getInt() == 1;
  };
  auto neg = mlir::dyn_cast_or_null<mlir::arith::NegFOp>(ins.getVal().getDefiningOp());
  if (!neg || !isImagSlot(ins.getCoor())) return {};
  auto ext = mlir::dyn_cast_or_null<fir::ExtractValueOp>(neg.getOperand().getDefiningOp());
  return ext && isImagSlot(ext.getCoor()) && ext.getAdt() == ins.getAdt() ? ins.getAdt() : mlir::Value{};
}

std::pair<mlir::Value, mlir::Value> complexDivSources(fir::CallOp call) {
  auto callee = call.getCallee();
  if (!callee || call.getNumOperands() != 4) return {};
  auto name = callee->getRootReference().getValue();
  if (name != "__divdc3" && name != "__divsc3") return {};
  auto source = [](mlir::Value re, mlir::Value im) -> mlir::Value {
    auto reOp = mlir::dyn_cast_or_null<fir::ExtractValueOp>(re.getDefiningOp());
    auto imOp = mlir::dyn_cast_or_null<fir::ExtractValueOp>(im.getDefiningOp());
    return reOp && imOp && reOp.getAdt() == imOp.getAdt() ? reOp.getAdt() : mlir::Value{};
  };
  return {source(call.getOperand(0), call.getOperand(1)), source(call.getOperand(2), call.getOperand(3))};
}

/// "min" / "max" for the idiom ``select(t < f, t, f)`` / ``select(t > f, t, f)``, else null.
static const char* minMaxName(mlir::arith::SelectOp sel) {
  auto* cdef = sel.getCondition().getDefiningOp();
  mlir::Value const t = sel.getTrueValue();
  mlir::Value const f = sel.getFalseValue();
  if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpFOp>(cdef)) {
    using P = mlir::arith::CmpFPredicate;
    auto pred = cmp.getPredicate();
    if (cmp.getLhs() != t || cmp.getRhs() != f) return nullptr;
    if (pred == P::OLT || pred == P::ULT) return "min";
    if (pred == P::OGT || pred == P::UGT) return "max";
  }
  if (auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(cdef)) {
    using P = mlir::arith::CmpIPredicate;
    auto pred = cmp.getPredicate();
    if (cmp.getLhs() != t || cmp.getRhs() != f) return nullptr;
    if (pred == P::slt || pred == P::ult) return "min";
    if (pred == P::sgt || pred == P::ugt) return "max";
  }
  return nullptr;
}

/// C expression over ``@`` (the tested value) for an ``llvm.is.fpclass`` mask on ``ty``: NaN 3; -inf 4, -normal 8,
/// -subnormal 16, -zero 32, +zero 64, +subnormal 128, +normal 256, +inf 512. ``#`` in the table is TINY of the kind.
static std::string fpclassPattern(int64_t mask, mlir::Type ty) {
  static constexpr int64_t kFinite = 504;
  static constexpr int64_t kNegative = 60;
  static constexpr int64_t kNan = 3;
  struct Kind {
    int64_t negative, positive;
    const char* test;
  };
  static const Kind kKinds[] = {
      {4, 512, "isinf(@)"},
      {8, 256, "(isfinite(@) and (abs(@) >= #))"},
      {16, 128, "((@ != 0) and (abs(@) < #))"},
      {32, 64, "(@ == 0)"},
  };
  if (!ty.isF32() && !ty.isF64()) throw std::runtime_error("IEEE class tests are lowered for real(4) and real(8) only");
  std::string const tiny = ty.isF32() ? "1.1754943508222875e-38" : "2.2250738585072014e-308";
  if ((mask & kNan) != 0 && (mask & kNan) != kNan)
    throw std::runtime_error("is_fpclass telling signaling from quiet NaN is not lowered");
  std::vector<std::string> terms;
  if ((mask & kNan) == kNan) terms.emplace_back("isnan(@)");
  if ((mask & kFinite) == kFinite) {
    terms.emplace_back("isfinite(@)");
    mask &= ~kFinite;
  } else if ((mask & ~kNan) == kNegative) {
    terms.emplace_back("(signbit(@) and (not isnan(@)))");
    mask = 0;
  }
  for (auto const& k : kKinds) {
    bool const negative = (mask & k.negative) != 0;
    bool const positive = (mask & k.positive) != 0;
    if (negative && positive)
      terms.emplace_back(k.test);
    else if (negative)
      terms.push_back(std::string("(") + k.test + " and signbit(@))");
    else if (positive)
      terms.push_back(std::string("(") + k.test + " and (not signbit(@)))");
  }
  if (terms.empty()) return "False";
  std::string out = "(" + llvm::join(terms, " or ") + ")";
  for (size_t at = out.find('#'); at != std::string::npos; at = out.find('#')) out.replace(at, 1, tiny);
  return out;
}

/// The ``llvm.is.fpclass`` mask of ``op``, or nullopt for any other op.
static std::optional<int64_t> fpclassMask(mlir::Operation* op) {
  if (op->getName().getStringRef() != "llvm.intr.is.fpclass") return std::nullopt;
  auto bit = op->getInherentAttr("bit");
  auto attr = bit ? mlir::dyn_cast_or_null<mlir::IntegerAttr>(*bit) : mlir::IntegerAttr{};
  if (!attr) return std::nullopt;
  return attr.getInt();
}

llvm::SmallVector<mlir::Value, 5> printedOperands(mlir::Operation* op) {
  if (auto mask = fpclassMask(op)) {
    auto const pattern = fpclassPattern(*mask, op->getOperand(0).getType());
    return llvm::SmallVector<mlir::Value, 5>(llvm::count(pattern, '@'), op->getOperand(0));
  }
  if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(op)) {
    if (minMaxName(sel)) return {sel.getTrueValue(), sel.getFalseValue()};
    return {sel.getTrueValue(), sel.getCondition(), sel.getFalseValue()};
  }
  if (auto ins = mlir::dyn_cast<fir::InsertValueOp>(op))
    if (auto z = conjSource(ins)) return {z};
  if (auto call = mlir::dyn_cast<fir::CallOp>(op))
    if (auto [a, b] = complexDivSources(call); a && b) return {a, b};
  if (op->getName().getStringRef() == "math.ipowi" && op->getResult(0).getType().isInteger(64))
    return {op->getOperand(0), op->getOperand(1), op->getOperand(1), op->getOperand(0), op->getOperand(1)};
  return llvm::SmallVector<mlir::Value, 5>(op->getOperands());
}

std::string rootLowerBound(mlir::Value memref, const std::string& arr, unsigned dim) {
  hlfir::DeclareOp decl;
  for (int hop = 0; hop < limits::kConvertChainDepth && memref && !decl; ++hop) {
    auto* d = memref.getDefiningOp();
    if (!d) break;
    decl = mlir::dyn_cast<hlfir::DeclareOp>(d);
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d))
      memref = dg.getMemref();
    else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d))
      memref = rb.getBox();
    else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d))
      memref = eb.getMemref();
    else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d))
      memref = cv.getValue();
    else if (auto ld = mlir::dyn_cast<fir::LoadOp>(d))
      memref = ld.getMemref();
    else if (!decl)
      break;
  }
  std::string const offset = "offset_" + arr + "_d" + std::to_string(dim);
  if (!decl) return offset;
  // The lower bounds an inlined dummy declares (``x(0:)``) hold for its own name, not those of the actual.
  auto const kind = classifyShapeOperand(decl.getShape()).kind;
  bool const ownBounds = (kind == ShapeOperandInfo::Shift || kind == ShapeOperandInfo::ShapeShift) &&
                         traceToDecl(decl.getResult(0)) == arr;
  if (decl->hasAttr(kRebasedDummyAttr))
    decl = aliasedStorage(decl);
  else if (auto outer = asAssumedShapeAlias(decl); outer && !ownBounds)
    decl = outer;
  // ALLOCATE and pointer association set the lower bounds after the declare: only the offset symbol has them.
  if (auto attrs = decl.getFortranAttrs()) {
    if (bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::allocatable) ||
        bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer))
      return offset;
  }
  // A flattened member has a plain shape: its real lower bounds are on the hint ``hlfir-flatten-structs`` left.
  if (auto hint = decl->getAttrOfType<mlir::ArrayAttr>(kLbHintAttr); hint && dim < hint.size()) {
    llvm::StringRef const lb = mlir::cast<mlir::StringAttr>(hint[dim]).getValue();
    int64_t value = 0;
    return lb.getAsInteger(10, value) ? offset : lb.str();
  }
  auto lbs = declareLowerBounds(decl);
  return dim < lbs.size() && lbs[dim] ? std::to_string(*lbs[dim]) : offset;
}

std::string allocatedLowerBound(mlir::Value array, const std::string& arr, unsigned dim) {
  auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(array.getDefiningOp());
  if (!decl) return {};
  // The allocmem uniq_name is keyed on the outer scope of an inlined alias.
  if (auto outer = asAssumedShapeAlias(decl)) decl = outer;
  auto mod = decl->getParentOfType<mlir::ModuleOp>();
  if (!mod) return {};
  std::string const allocName = decl.getUniqName().str() + ".alloc";
  std::string lower;
  bool differ = false;
  mod.walk([&](fir::AllocMemOp a) {
    if (auto un = a.getUniqName(); !un || un->str() != allocName) return;
    for (auto* user : a->getUsers()) {
      auto eb = mlir::dyn_cast<fir::EmboxOp>(user);
      if (!eb) continue;
      auto const lbs = classifyShapeOperand(eb.getShape()).lbs;
      std::string bound = "1";
      if (dim < lbs.size()) {
        auto const c = traceConstInt(lbs[dim]);
        bound = c ? std::to_string(*c) : buildIndexExpr(lbs[dim], 0);
      }
      differ = differ || (!lower.empty() && bound != lower);
      lower = std::move(bound);
    }
  });
  // Sites that disagree leave the bound the memlets subtract.
  if (differ || lower == "?") return "offset_" + arr + "_d" + std::to_string(dim);
  return lower;
}

std::string subscriptedElement(hlfir::DesignateOp dg, const std::string& arr) {
  auto [root, dims] = expandDesignateChain(dg);
  std::string s = arr + "[";
  for (unsigned i = 0; i < dims.size(); ++i) {
    if (i > 0) s += ", ";
    s += "(" + dims[i].expr + ") - " + rootLowerBound(dg.getMemref(), arr, i);
  }
  return s + "]";
}

/// Fortran 1-based index of one designate dim. Memlets subtract ``offset_<arr>_d<dim>``, so two rebases remain:
///   * a section parent (``designate %a (lo:hi:stride)``): the child's index is local to the section;
///   * an inlined assumed-shape alias: the callee's view starts at 1, the storage at the caller's lb, so add lb - 1.
std::string buildDesignateIndexExpr(hlfir::DesignateOp dg, unsigned dim, mlir::Value idx, int depth) {
  std::string raw = buildIndexExpr(idx, depth);
  auto memref = dg.getMemref();
  auto* defOp = memref.getDefiningOp();
  if (!defOp) return raw;

  // RewritePointerAssigns may substitute the memref with ``rebox(embox(designate(parent, slice)))``: find that section
  // designate, else ``ptr => arr(3:7)`` reads ``arr(i)`` for ``ptr(i)``.
  {
    mlir::Value v = memref;
    for (int hop = 0; hop < limits::kConvertChainDepth && v; ++hop) {
      auto* d = v.getDefiningOp();
      if (!d) break;
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
        v = rb.getBox();
        continue;
      }
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
        v = eb.getMemref();
        continue;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
        continue;
      }
      if (mlir::isa<hlfir::DesignateOp>(d)) {
        defOp = d;  // Found a section designate further up;
                    // fall into the existing parent path below.
      }
      break;
    }
  }

  // Section-designate parent contribution.
  if (auto parentDg = mlir::dyn_cast<hlfir::DesignateOp>(defOp)) {
    auto triplets = parentDg.getIsTriplet();
    if (!triplets.empty()) {
      // Dim ``dim`` of the (possibly rank-reduced) view is the ``dim``-th TRIPLET of the parent: scalar-fixed dims
      // (``mill(1, off+1:blk)``) are squeezed out of the view.
      unsigned cursor = 0;
      unsigned tripletSeen = 0;
      bool found = false;
      for (bool const triplet : triplets) {
        if (triplet) {
          if (tripletSeen == dim) {
            found = true;
            break;
          }
          ++tripletSeen;
          cursor += 3;
        } else {
          cursor += 1;
        }
      }
      auto idxOps = parentDg.getIndices();
      if (found && cursor < idxOps.size()) {
        auto stride = traceConstInt(idxOps[cursor + 2]);
        if (!stride || *stride != 1) {
          // The view's element k sits at lo + (k - 1) * stride of the parent.
          auto const lo = buildIndexExpr(idxOps[cursor], depth + 1);
          auto const step = buildIndexExpr(idxOps[cursor + 2], depth + 1);
          raw = "(" + lo + " + (" + raw + " - 1) * " + step + ")";
        } else if (auto lo = traceConstInt(idxOps[cursor])) {
          raw = offsetExpr(raw, *lo - 1);
        } else {
          // Symbolic ``lo`` (``a(pos(1):pos(2))``): rebase by ``lo - 1``.
          auto loExpr = buildIndexExpr(idxOps[cursor], depth + 1);
          if (!loExpr.empty() && loExpr != "?") raw = "(" + raw + " + " + loExpr + " - 1)";
        }
      }
    }
    return raw;
  }

  // Assumed-shape alias.
  auto declOp = mlir::dyn_cast<hlfir::DeclareOp>(defOp);
  if (!declOp || declOp->hasAttr(kRebasedDummyAttr)) return raw;
  auto outer = asAssumedShapeAlias(declOp);
  if (!outer) return raw;
  auto lbs = declareLowerBounds(outer);
  if (dim >= lbs.size()) return raw;
  auto const& lb = lbs[dim];
  if (!lb) return raw;
  return offsetExpr(raw, *lb - 1);
}

/// Names the LHS of an assign in ``node.target``. An element designate also gets a write AccessInfo, else the libcall
/// or reduction writes through the whole destination array.
void captureElementDesignateWrite(mlir::Value dest, ASTNode& node) {
  if (auto dd = dest.getDefiningOp()) {
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(dd)) {
      node.target = allocAliasFor(extractName(decl.getUniqName().str()));
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(dd)) {
      // Whole-field write (``g % y``): the flat ``<parent>_<member>`` name. traceToDecl(dg.getMemref()) would leak the
      // struct base ``g``.
      if (dg.getComponentAttr() && dg.getIndices().empty() && recordElementDims(dg).empty()) {
        node.target = traceToDecl(dg.getResult());
      } else {
        node.target = traceToDecl(dg.getMemref());
        node.target_is_array = true;
        AccessInfo wa;
        wa.array_name = node.target;
        wa.is_write = true;
        auto [root, chainDims] = expandDesignateChain(dg);
        if (!root.empty() && !chainDims.empty()) {
          // out(i,j) with out passed as q(:,:,k) must retain k.
          node.target = root;
          wa.array_name = root;
          for (auto const& dim : chainDims) {
            wa.index_vars.push_back(dim.var.empty() ? "?" : dim.var);
            wa.index_exprs.push_back(dim.expr);
          }
        } else {
          unsigned di = 0;
          for (auto idx : dg.getIndices()) {
            auto resolved = resolveIndex(idx);
            wa.index_vars.push_back(resolved.empty() ? "?" : resolved);
            wa.index_exprs.push_back(buildDesignateIndexExpr(dg, di, idx, 0));
            ++di;
          }
        }
        node.accesses.push_back(std::move(wa));
      }
    }
  }
  if (node.target.empty()) node.target = traceToDecl(dest);
}

// Synthetic names start with ``_``, which no flang-mangled Fortran name does (``_Q...``). The Python emitter matches
// some prefixes: __sym_ (position symbol), __al_ (bare alloca), __sc_ (scf result), _count_mask_ / _mask_ (elemental
// masks), _libtmp_ (libcall result inside an elemental).

std::string allocaSynthName(mlir::Value memref) {
  auto* def = memref.getDefiningOp();
  if (!def) return "";
  auto it = kAllocaMap.find(def);
  if (it != kAllocaMap.end()) return it->second;
  std::string s = "__al_" + std::to_string(kAllocaCounter++);
  kAllocaMap[def] = s;
  return s;
}

/// The SDFG symbol standing for ``<array>(<i1>, ...)``; posSymbolName is shared with the descriptor-shape side.
std::string internPosSymbol(const std::string& array, const std::vector<int64_t>& one_based_idxs) {
  auto k = std::make_pair(array, one_based_idxs);
  auto it = kPosSymbolRegistry.find(k);
  if (it != kPosSymbolRegistry.end()) return it->second;
  std::string s = posSymbolName(array, one_based_idxs);
  kPosSymbolRegistry[k] = s;
  return s;
}

std::string internPosSymbol(const std::string& array, int64_t one_based_idx) {
  return internPosSymbol(array, std::vector<int64_t>{one_based_idx});
}

/// The shortest decimal that round-trips to ``value`` (all digits for NaN).
template <typename T>
static std::string shortestLiteral(T value) {
  std::string lit;
  for (int precision = 1; precision <= std::numeric_limits<T>::max_digits10; ++precision) {
    std::ostringstream o;
    o << std::setprecision(precision) << value;
    lit = o.str();
    bool const roundTrips = std::is_same_v<T, float> ? std::strtof(lit.c_str(), nullptr) == value
                                                     : std::strtod(lit.c_str(), nullptr) == value;
    if (roundTrips) break;
  }
  return lit;
}

std::string buildExpr(mlir::Value val, int d) {
  if (d > limits::kBuildExprDepth) return "?";
  // An scf.if result has no single defining expression: read its synth scalar.
  {
    auto it = kScfValueMap.find(val);
    if (it != kScfValueMap.end()) return it->second;
  }
  auto* def = val.getDefiningOp();
  if (!def) {
    // Block args (loop inductions, elemental iters).
    auto r = resolveIndex(val);
    return r.empty() ? "?" : r;
  }
  if (kUnrenderableOps.contains(def)) return "?";
  // A condition reduction materialised into a scalar.
  if (auto it = kCondReductionScalars.find(def); it != kCondReductionScalars.end()) return it->second;

  // A ``fir.do_loop`` result reads as the variable it accumulates into.
  if (auto doLoop = mlir::dyn_cast<fir::DoLoopOp>(def)) {
    // With the finalValue result, result 0 is the induction variable and the iter_args start at 1.
    auto initArgs = doLoop.getInitArgs();
    unsigned const resultIdx = mlir::cast<mlir::OpResult>(val).getResultNumber();
    unsigned iterIdx = resultIdx;
    if (doLoop.getNumResults() == initArgs.size() + 1) {
      if (resultIdx == 0) {
        // The induction variable has no Fortran name: falls through to "?".
      } else {
        iterIdx = resultIdx - 1;
      }
    }
    if (iterIdx < initArgs.size()) {
      // The variable the init operand is loaded from (``out = out + ...``), else
      auto init = initArgs[iterIdx];
      if (auto* id = init.getDefiningOp())
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(id)) {
          auto n = traceToDecl(ld.getMemref());
          if (!n.empty()) return n;
        }
      // the one the body first stores the iter_arg to (an init through a convert).
      auto& body = doLoop.getRegion().front();
      mlir::Value const iterArg = body.getArgument(iterIdx + 1);  // +1: skip induction
      for (auto& op : body) {
        if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
          if (st.getValue() == iterArg) {
            auto n = traceToDecl(st.getMemref());
            if (!n.empty()) return n;
            break;
          }
        }
      }
    }
  }

  // Descriptor and name wrappers are transparent: the value is the underlying variable.
  if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) return buildExpr(eb.getMemref(), d + 1);

  if (auto ae = mlir::dyn_cast<hlfir::AsExprOp>(def)) return buildExpr(ae.getVar(), d + 1);

  if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
    auto name = traceToDecl(dc.getMemref());
    if (!name.empty()) return name;
    return buildExpr(dc.getMemref(), d + 1);
  }

  if (auto ebc = mlir::dyn_cast<fir::EmboxCharOp>(def)) return buildExpr(ebc.getMemref(), d + 1);

  if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(def)) return buildExpr(ba.getVal(), d + 1);

  // ``fir.zero_bits``: 0 fits every integer, real and pointer RHS.
  if (mlir::isa<fir::ZeroOp>(def)) return "0";

  if (auto ao = mlir::dyn_cast<fir::AddrOfOp>(def)) {
    auto name = traceToDecl(ao.getResult());
    if (!name.empty()) return name;
    // The bridge stores a global under its short name.
    auto sym = ao.getSymbol().getRootReference().getValue().str();
    return extractName(sym);
  }

  if (mlir::isa<fir::AllocaOp>(def)) {
    auto name = traceToDecl(def->getResult(0));
    // An alloca is its own def, so traceToDecl cannot reach a wrapping hlfir.declare (a USER of it).
    if (name.empty())
      for (auto* user : def->getResult(0).getUsers())
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(user))
          if (dc.getMemref() == def->getResult(0)) {
            name = extractName(dc.getUniqName().str());
            break;
          }
    if (!name.empty()) return name;
  }

  // ``fir.unboxchar``: the length (#1) is character bookkeeping the bridge does not model and only feeds LEN_TRIM
  // scaffolding, so it renders as a benign 1.
  if (auto uc = mlir::dyn_cast<fir::UnboxCharOp>(def)) {
    if (mlir::cast<mlir::OpResult>(val).getResultNumber() == 1) return "1";
    return buildExpr(uc.getOperand(), d + 1);
  }

  if (auto cc = mlir::dyn_cast<hlfir::ConcatOp>(def)) {
    std::string out;
    bool first = true;
    for (auto str : cc.getStrings()) {
      if (!first) out += " + ";
      out += buildExpr(str, d + 1);
      first = false;
    }
    return out;
  }

  auto nm = def->getName().getStringRef();

  // ``ALLOCATED(arr)`` reads the ``<arr>_allocated`` scalar.
  if (auto cmp = mlir::dyn_cast<mlir::arith::CmpIOp>(def)) {
    bool negated = false;
    if (mlir::Value const src = matchAssociatedStatusBoxRef(cmp, &negated))
      if (auto arrName = traceToDecl(src); !arrName.empty())
        return negated ? "(" + arrName + "_allocated == 0)" : arrName + "_allocated";
  }

  // ``fir.box_dims``: SIZE / LBOUND / UBOUND on boxed arrays. #0 is the lower bound, #1 the extent, #2 the stride
  // (1: sections with other strides do not reach here).
  if (nm == "fir.box_dims" && def->getNumOperands() >= 2) {
    auto resIdx = mlir::cast<mlir::OpResult>(val).getResultNumber();
    auto dimOp = def->getOperand(1);
    auto dimC = traceConstInt(dimOp);
    auto const array = boxDimsArray(def->getOperand(0));
    mlir::Value const arrayVal = array.first;
    std::string const& arrName = array.second;
    if (!dimC || arrName.empty()) return "?";
    auto const dim = static_cast<unsigned>(*dimC);
    if (resIdx == 0 && def->hasAttr(kStorageLowerBoundAttr)) return "offset_" + arrName + "_d" + std::to_string(dim);

    // The declare's shape, or the outer declare's for an inlined assumed-shape alias.
    mlir::Value shapeVal;
    if (auto* adef = arrayVal.getDefiningOp()) {
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(adef)) {
        shapeVal = decl.getShape();
        if (!shapeVal) {
          if (auto outer = asAssumedShapeAlias(decl)) shapeVal = outer.getShape();
        }
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(adef)) {
        // A section carries the result's extents on its own shape operand. For a LiftAos slice-box the concat's
        // leading dim is already dropped, and a ``<concat>_d<k>`` symbol would never be bound.
        shapeVal = dg.getShape();
      }
    }

    // Without a static shape an allocatable's bounds are on the embox of its ALLOCATE (single-allocate case only).
    auto resolveAllocShape = [&]() -> mlir::Value {
      auto* adef = arrayVal.getDefiningOp();
      if (!adef) return {};
      auto decl = mlir::dyn_cast<hlfir::DeclareOp>(adef);
      if (!decl) return {};
      // The allocmem uniq_name is keyed on the outer scope of an inlined alias.
      if (auto outer = asAssumedShapeAlias(decl)) decl = outer;
      std::string allocName = decl.getUniqName().str() + ".alloc";
      auto mod = decl->getParentOfType<mlir::ModuleOp>();
      if (!mod) return {};
      mlir::Value out;
      mod.walk([&](fir::AllocMemOp a) {
        if (out) return;
        auto un = a.getUniqName();
        if (!un || un->str() != allocName) return;
        for (auto* user : a->getUsers()) {
          auto eb = mlir::dyn_cast<fir::EmboxOp>(user);
          if (!eb) continue;
          auto sh = eb.getShape();
          if (sh && sh.getDefiningOp<fir::ShapeShiftOp>()) {
            out = sh;
            break;
          }
        }
      });
      return out;
    };

    // Lower bound (#0):
    if (resIdx == 0) {
      // ``fir.shape_shift``, or ``fir.shift`` for a dummy with local lower bounds (``a(10:)``).
      auto const info = classifyShapeOperand(shapeVal);
      if (dim < info.lbs.size()) {
        auto s = buildIndexExpr(info.lbs[dim], d + 1);
        if (!s.empty() && s != "?") return s;
      }
      auto const lower = allocatedLowerBound(arrayVal, arrName, dim);
      return lower.empty() ? "1" : lower;
    }
    // Extent (#1):
    if (resIdx == 1) {
      auto info = classifyShapeOperand(shapeVal);
      // ``x(0:)`` states only its lower bound: the extent is that of its actual.
      if (auto decl = arrayVal.getDefiningOp<hlfir::DeclareOp>(); decl && info.extents.empty())
        info = classifyShapeOperand(aliasedStorage(decl).getShape());
      if (dim < info.extents.size()) {
        auto s = buildIndexExpr(info.extents[dim], d + 1);
        if (!s.empty() && s != "?") return s;
        // traceExtentExpr also peels flang's ``max(ext, 0)`` clamp, so an explicit-shape ``arr(n)`` resolves to ``n``
        // and not to a synthetic symbol no caller binds.
        auto te = traceExtentExpr(info.extents[dim]);
        if (!te.empty() && te != "?") return te;
      }
      auto const alloc = classifyShapeOperand(resolveAllocShape());
      if (dim < alloc.extents.size())
        if (auto c = traceConstInt(alloc.extents[dim])) return std::to_string(*c);
      // Assumed shape: the ``<arr>_d<dim>`` symbol of extract_vars.
      return arrName + "_d" + std::to_string(dim);
    }
    // Stride (#2): contiguous default.
    if (resIdx == 2) return "1";
  }

  // Binary arithmetic.
  static const std::map<llvm::StringRef, std::string> bin_ops = {
      {"arith.mulf", " * "},
      {"arith.addf", " + "},
      {"arith.subf", " - "},
      {"arith.divf", " / "},
      {"arith.muli", " * "},
      {"arith.addi", " + "},
      {"arith.subi", " - "},
      // Fortran integer division truncates: C++ ``/`` on the integer connectors. ``truncatedDivision`` would name
      // each operand twice, and every operand occurrence here is its own connector.
      {"arith.divsi", " / "},
      // Unsigned: floored and truncated division agree.
      {"arith.divui", " // "},
      // Fortran COMPLEX arithmetic  --  flang emits dedicated ops on
      // ``complex<f32>`` / ``complex<f64>`` operands.
      {"fir.addc", " + "},
      {"fir.subc", " - "},
      {"fir.mulc", " * "},
      {"fir.divc", " / "},
  };
  if (auto it = bin_ops.find(nm); it != bin_ops.end() && def->getNumOperands() == 2) {
    return "(" + buildExpr(def->getOperand(0), d + 1) + it->second + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  if (nm == "arith.negf" && def->getNumOperands() == 1) return "(-" + buildExpr(def->getOperand(0), d + 1) + ")";

  // COMPLEX negation.
  if (nm == "fir.negc" && def->getNumOperands() == 1) return "(-" + buildExpr(def->getOperand(0), d + 1) + ")";

  // Fortran ``conjg(z)`` lowers to:
  //     %im  = fir.extract_value %z, [1] : complex<T> -> T
  //     %neg = arith.negf %im
  //     %r   = fir.insert_value %z, %neg, [1]
  // Recognise the full idiom and emit ``<z>.conjugate()`` so the
  // tasklet renders the Python complex method.  DaCe's tasklet
  // codegen lowers ``.conjugate()`` to ``std::conj`` on
  // ``std::complex<T>``.
  if (auto ins = mlir::dyn_cast<fir::InsertValueOp>(def)) {
    auto coords = ins.getCoor();
    // Fortran ``cmplx(re, im, kind=K)`` lowers to:
    //   %base = fir.undefined complex<T>
    //   %r0   = fir.insert_value %base, %re, [0]
    //   %r1   = fir.insert_value %r0, %im, [1]
    // Recognise the outermost insert at coord [1] whose adt is an
    // insert at coord [0] of an ``fir.undefined`` and emit
    // ``complex(<re>, <im>)``.
    if (coords.size() == 1) {
      if (auto coordAttr = mlir::dyn_cast<mlir::IntegerAttr>(coords[0]))
        if (coordAttr.getInt() == 1) {
          if (auto inner = mlir::dyn_cast_or_null<fir::InsertValueOp>(ins.getAdt().getDefiningOp())) {
            auto innerCoords = inner.getCoor();
            if (innerCoords.size() == 1)
              if (auto a0 = mlir::dyn_cast<mlir::IntegerAttr>(innerCoords[0]))
                if (a0.getInt() == 0)
                  if (mlir::isa_and_nonnull<fir::UndefOp>(inner.getAdt().getDefiningOp())) {
                    // Use the ``re + 1j*im`` form
                    // rather than ``complex(re, im)``:
                    // DaCe's tasklet C++ codegen
                    // doesn't lower a free
                    // ``complex(...)`` call to the
                    // ``std::complex`` constructor,
                    // but it does handle the
                    // ``1j`` literal arithmetic via
                    // its complex-arithmetic
                    // rewrites.
                    return "((" + buildExpr(inner.getVal(), d + 1) + ") + 1j * (" + buildExpr(ins.getVal(), d + 1) +
                           "))";
                  }
          }
        }
    }
    // ``conj(<expr>)``: DaCe's tasklet codegen emits the bare name, which resolves to ``std::conj`` for complex
    // operands by argument lookup and to the global ``conj`` of DaCe's ``math.h`` for a real value.
    if (auto z = conjSource(ins)) return "conj(" + buildExpr(z, d + 1) + ")";
  }

  // ``real(z)`` / ``aimag(z)``: the method-call form, which cppunparse emits as ``z.real()`` / ``z.imag()``.
  if (auto ext = mlir::dyn_cast<fir::ExtractValueOp>(def)) {
    auto srcTy = ext.getAdt().getType();
    if (mlir::isa<mlir::ComplexType>(srcTy)) {
      auto coords = ext.getCoor();
      if (coords.size() == 1) {
        if (auto cAttr = mlir::dyn_cast<mlir::IntegerAttr>(coords[0])) {
          int64_t const c = cAttr.getInt();
          if (c == 0) return "(" + buildExpr(ext.getAdt(), d + 1) + ".real())";
          if (c == 1) return "(" + buildExpr(ext.getAdt(), d + 1) + ".imag())";
        }
      }
    }
  }

  // Elementwise min / max  --  arith.minimumf / maximumf produce IEEE-min/max
  // (NaN-propagating); arith.minnumf / maxnumf are the numeric variants.
  static const std::map<llvm::StringRef, std::string> minmax_ops = {
      {"arith.minimumf", "min"}, {"arith.maximumf", "max"}, {"arith.minnumf", "min"}, {"arith.maxnumf", "max"},
      {"arith.minsi", "min"},    {"arith.maxsi", "max"},    {"arith.minui", "min"},   {"arith.maxui", "max"},
  };
  if (auto it = minmax_ops.find(nm); it != minmax_ops.end() && def->getNumOperands() == 2) {
    return it->second + "(" + buildExpr(def->getOperand(0), d + 1) + ", " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  // Math intrinsics as bare names, which DaCe's tasklet codegen resolves and overloads on the operand type.
  static const std::map<llvm::StringRef, std::string> unary_math = {
      {"math.sin", "sin"},
      {"math.cos", "cos"},
      {"math.tan", "tan"},
      {"math.asin", "asin"},
      {"math.acos", "acos"},
      {"math.atan", "atan"},
      {"math.sinh", "sinh"},
      {"math.cosh", "cosh"},
      {"math.tanh", "tanh"},
      {"math.exp", "exp"},
      {"math.log", "log"},
      {"math.log10", "log10"},
      {"math.sqrt", "sqrt"},
      {"math.absf", "abs"},
      {"math.absi", "abs"},
      {"math.floor", "floor"},
      {"math.ceil", "ceil"},
      {"math.round", "round"},  // LLVM 23 emits ANINT/NINT as math.round, earlier majors as llvm.round calls
      {"math.trunc", "trunc"},
      {"math.erf", "erf"},
      {"math.erfc", "erfc"},
      // LLVM-dialect intrinsic ops (the fir.call forms are in the table below).
      {"llvm.intr.round", "round"},
      {"llvm.intr.trunc", "trunc"},
      {"llvm.intr.floor", "floor"},
      {"llvm.intr.ceil", "ceil"},
      {"llvm.intr.fabs", "abs"},
      {"llvm.intr.sqrt", "sqrt"},
      {"llvm.intr.exp", "exp"},
      {"llvm.intr.log", "log"},
      {"llvm.intr.sin", "sin"},
      {"llvm.intr.cos", "cos"},
  };
  if (auto it = unary_math.find(nm); it != unary_math.end() && def->getNumOperands() == 1) {
    return it->second + "(" + buildExpr(def->getOperand(0), d + 1) + ")";
  }

  // Exponentiation: every variant is ``**``, DaCe picks the implementation from the types.
  static const std::set<llvm::StringRef> pow_ops = {
      "complex.powi",
      "math.fpowi",
      "math.powf",
      "math.powi",
  };
  if (auto mask = fpclassMask(def)) {
    std::string out;
    std::string const x = buildExpr(def->getOperand(0), d + 1);
    for (char const c : fpclassPattern(*mask, def->getOperand(0).getType())) c == '@' ? out += x : out += c;
    return out;
  }
  // ``**`` runs in double for an integer base: keep the integer quotient of a negative exponent with the cast, and go
  // through the exact ``ipow`` where a double cannot hold the kind. printedOperands lists this shape.
  if (nm == "math.ipowi" && def->getNumOperands() == 2) {
    std::string const a = buildExpr(def->getOperand(0), d + 1);
    std::string const b = buildExpr(def->getOperand(1), d + 1);
    // A literal exponent is non-negative, so the power is already the integer: index analyses read it bare.
    if (b.find_first_not_of("0123456789") == std::string::npos) return "(" + a + " ** " + b + ")";
    if (!def->getResult(0).getType().isInteger(64)) return "int32(" + a + " ** " + b + ")";
    return "(ipow(" + a + ", " + b + ") if (" + b + " >= 0) else int64(" + a + " ** " + b + "))";
  }
  if (pow_ops.count(nm) && def->getNumOperands() == 2) {
    return "(" + buildExpr(def->getOperand(0), d + 1) + " ** " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  // ``hlfir.no_reassoc`` wraps parenthesised subexpressions: passthrough.
  if (nm == "hlfir.no_reassoc" && def->getNumOperands() == 1) {
    return buildExpr(def->getOperand(0), d + 1);
  }

  static const std::map<llvm::StringRef, std::string> binary_math = {
      {"math.atan2", "atan2"},
      // Fortran ``SIGN(a, b)`` on float operands lowers to
      // ``math.copysign``; ``dace::math::copysign`` resolves at the
      // tasklet codegen layer.  Integer SIGN goes through the
      // generic ``arith.select`` ternary fallback (predicate-driven
      // min/max idiom shape).
      {"math.copysign", "copysign"},
  };
  if (auto it = binary_math.find(nm); it != binary_math.end() && def->getNumOperands() == 2) {
    return it->second + "(" + buildExpr(def->getOperand(0), d + 1) + ", " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  // Runtime and LLVM calls flang emits for intrinsics without a ``math.*`` op.
  if (auto call = mlir::dyn_cast<fir::CallOp>(def)) {
    auto callee = call.getCallee();
    if (callee) {
      llvm::StringRef const cname = callee->getRootReference().getValue();
      // ALLOCATE / DEALLOCATE with STAT= stay runtime calls. The model has no allocation-failure path, so every use of
      // the status reads 0, which also keeps the error arm out of the SDFG.
      if (isAllocationRuntimeCall(cname)) return "0";
      // QE profiling timers: their results are only timing bookkeeping, never physics.
      if (cname == "_QPf_tcpu" || cname == "_QPf_wall") return "0.0";
      // One-argument calls that map to a bare name.
      static const std::map<llvm::StringRef, std::string> unary_calls = {
          {"sinh", "sinh"},
          {"cosh", "cosh"},
          {"tanh", "tanh"},
          {"asinh", "asinh"},
          {"acosh", "acosh"},
          {"atanh", "atanh"},
          {"asin", "asin"},
          {"acos", "acos"},
          {"atan", "atan"},
          {"sin", "sin"},
          {"cos", "cos"},
          {"tan", "tan"},
          {"exp", "exp"},
          {"log", "log"},
          {"log10", "log10"},
          {"sqrt", "sqrt"},
          {"fabs", "abs"},
          // ``f``-suffixed real(4) variants.
          {"sinhf", "sinh"},
          {"coshf", "cosh"},
          {"tanhf", "tanh"},
          {"asinhf", "asinh"},
          {"acoshf", "acosh"},
          {"atanhf", "atanh"},
          {"asinf", "asin"},
          {"acosf", "acos"},
          {"atanf", "atan"},
          {"sinf", "sin"},
          {"cosf", "cos"},
          {"tanf", "tan"},
          {"expf", "exp"},
          {"logf", "log"},
          {"log10f", "log10"},
          {"sqrtf", "sqrt"},
          {"fabsf", "abs"},
          // C99 complex math runtime.
          {"csin", "sin"},
          {"ccos", "cos"},
          {"ctan", "tan"},
          {"csinh", "sinh"},
          {"ccosh", "cosh"},
          {"ctanh", "tanh"},
          {"casin", "asin"},
          {"cacos", "acos"},
          {"catan", "atan"},
          {"cexp", "exp"},
          {"clog", "log"},
          {"csqrt", "sqrt"},
          {"cabs", "abs"},
          {"csinf", "sin"},
          {"ccosf", "cos"},
          {"ctanf", "tan"},
          {"csinhf", "sinh"},
          {"ccoshf", "cosh"},
          {"ctanhf", "tanh"},
          {"casinf", "asin"},
          {"cacosf", "acos"},
          {"catanf", "atan"},
          {"cexpf", "exp"},
          {"clogf", "log"},
          {"csqrtf", "sqrt"},
          {"cabsf", "abs"},
          // AINT / ANINT  --  same-kind real return, value-only round/trunc.
          {"llvm.trunc.f64", "trunc"},
          {"llvm.trunc.f32", "trunc"},
          {"llvm.floor.f64", "floor"},
          {"llvm.floor.f32", "floor"},
          {"llvm.ceil.f64", "ceil"},
          {"llvm.ceil.f32", "ceil"},
          {"llvm.round.f64", "round"},
          {"llvm.round.f32", "round"},
          {"llvm.fabs.f64", "abs"},
          {"llvm.fabs.f32", "abs"},
          {"llvm.rint.f64", "nearbyint"},
          {"llvm.rint.f32", "nearbyint"},
          {"llvm.nearbyint.f64", "nearbyint"},
          {"llvm.nearbyint.f32", "nearbyint"},
      };
      if (auto it = unary_calls.find(cname); it != unary_calls.end() && call.getNumOperands() >= 1) {
        return it->second + "(" + buildExpr(call.getOperand(0), d + 1) + ")";
      }
      // NINT rounds then casts explicitly. INT(x) is a fir.convert instead.
      static const std::map<llvm::StringRef, std::string> cast_calls = {
          {"llvm.lround.i32.f64", "int32"}, {"llvm.lround.i32.f32", "int32"}, {"llvm.lround.i64.f64", "int64"},
          {"llvm.lround.i64.f32", "int64"}, {"llvm.lrint.i32.f64", "int32"},  {"llvm.lrint.i32.f32", "int32"},
          {"llvm.lrint.i64.f64", "int64"},  {"llvm.lrint.i64.f32", "int64"},
      };
      if (auto it = cast_calls.find(cname); it != cast_calls.end() && call.getNumOperands() >= 1) {
        return it->second + "(round(" + buildExpr(call.getOperand(0), d + 1) + "))";
      }
      // COMPLEX division arrives as ``__divdc3(re_a, im_a, re_b, im_b)``.
      if (auto [srcA, srcB] = complexDivSources(call); srcA && srcB)
        return "(" + buildExpr(srcA, d + 1) + " / " + buildExpr(srcB, d + 1) + ")";
      // Two-arg ATAN2 runtime fallback.
      if (cname == "atan2" && call.getNumOperands() >= 2) {
        return "atan2(" + buildExpr(call.getOperand(0), d + 1) + ", " + buildExpr(call.getOperand(1), d + 1) + ")";
      }
      // Fortran MOD on real operands: truncated remainder (sign of the dividend), the SDFG's ``FtnMod``.
      // Integer MOD lowers to ``arith.remsi`` and never reaches this fir.call branch.
      if ((cname == "_FortranAModReal4" || cname == "_FortranAModReal8") && call.getNumOperands() >= 2) {
        return "FtnMod(" + buildExpr(call.getOperand(0), d + 1) + ", " + buildExpr(call.getOperand(1), d + 1) + ")";
      }
      // Fortran SCALE(x, n)  --  returns ``x * 2^n``.  Maps to
      // ``dace::math::ldexp`` (templated; ``std::ldexp``
      // internally).  Runtime-call signature is ``(x, n,
      // src_file_ptr, src_line)``  --  first two operands are
      // semantic.
      if ((cname == "_FortranAScale4" || cname == "_FortranAScale8") && call.getNumOperands() >= 2) {
        return "ldexp(" + buildExpr(call.getOperand(0), d + 1) + ", " + buildExpr(call.getOperand(1), d + 1) + ")";
      }
      // Fortran EXPONENT(x)  --  returns ``e`` such that
      // ``x = mantissa * 2^e`` with ``0.5 <= |mantissa| < 1``.
      // ``ftn_exponent`` in DaCe's math.h provides this via ``std::frexp``
      // (returns ``int`` directly so callers can use the result
      // in a tasklet-integer context).
      if ((cname == "_FortranAExponent4_4" || cname == "_FortranAExponent8_4" || cname == "_FortranAExponent4_8" ||
           cname == "_FortranAExponent8_8" || cname == "_FortranAExponent4" || cname == "_FortranAExponent8") &&
          call.getNumOperands() >= 1) {
        return "ftn_exponent(" + buildExpr(call.getOperand(0), d + 1) + ")";
      }
      // Fortran MODULO: floored remainder (sign of the divisor), the SDFG's ``FtnModulo``.
      if ((cname == "_FortranAModuloReal4" || cname == "_FortranAModuloReal8" || cname == "_FortranAModuloInteger4" ||
           cname == "_FortranAModuloInteger8") &&
          call.getNumOperands() >= 2) {
        return "FtnModulo(" + buildExpr(call.getOperand(0), d + 1) + ", " + buildExpr(call.getOperand(1), d + 1) + ")";
      }
      // ``pow`` runtime helpers ``_FortranA<base-kind><exp-kind>`` (z/c complex, d/s real, i/k integer): all ``**``.
      if ((cname == "_FortranAzpowi" || cname == "_FortranAzpowk" || cname == "_FortranAcpowi" ||
           cname == "_FortranAcpowk" || cname == "_FortranAdpowi" || cname == "_FortranAdpowk" ||
           cname == "_FortranAspowi" || cname == "_FortranAspowk") &&
          call.getNumOperands() >= 2) {
        return "(" + buildExpr(call.getOperand(0), d + 1) + " ** " + buildExpr(call.getOperand(1), d + 1) + ")";
      }
    }
  }

  // fir.convert: widening within a family is transparent, float <-> int casts are explicit (castForConvert).
  if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
    auto inT = conv.getValue().getType();
    auto outT = conv.getRes().getType();
    // A LOGICAL read as a truth value, as another LOGICAL kind or as an integer is normalised to 0 / 1; a same-kind
    // copy keeps the stored bytes and a boolean (i1) stored into a LOGICAL is 0 / 1 already.
    if (mlir::isa<fir::LogicalType>(inT) && inT != outT) {
      NoSubscriptGuard const _g;
      return logicalTruth(conv.getValue(), d + 1, &buildExpr);
    }
    return castForConvert(inT, outT, buildExpr(conv.getValue(), d + 1));
  }

  // bool/int casts from lift-cf-to-scf flags are transparent: the synth scalars hold 0 / 1.
  if (nm == "arith.trunci" || nm == "arith.extui" || nm == "arith.extsi") {
    if (def->getNumOperands() == 1) return buildExpr(def->getOperand(0), d + 1);
  }

  // ``present(x)`` used as a value.
  if (auto isp = mlir::dyn_cast<fir::IsPresentOp>(def)) {
    auto e = lowerIsPresent(isp.getVal());
    if (!e.empty()) return e;
  }

  // Comparisons flowing into integer casts.
  if (nm == "arith.cmpf" || nm == "arith.cmpi") {
    auto b = buildBoolExpr(val, d + 1);
    if (b != "?") return b;
  }
  // ``xori %x, true`` is NOT, other i1 xori is ``!=``, wider ones are ``ieor``. i1 true reads as 1 or -1.
  if (nm == "arith.xori" && def->getNumOperands() == 2) {
    bool const i1_operands = def->getOperand(0).getType().isInteger(1);
    auto* rhs = def->getOperand(1).getDefiningOp();
    if (i1_operands) {
      if (auto c = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(rhs))
        if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue())) {
          auto v = ia.getInt();
          if (v == 1 || v == -1) return "(not " + buildExpr(def->getOperand(0), d + 1) + ")";
        }
      return "(" + buildExpr(def->getOperand(0), d + 1) + " != " + buildExpr(def->getOperand(1), d + 1) + ")";
    }
    return "(" + buildExpr(def->getOperand(0), d + 1) + " ^ " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  // AND / OR: i1 is ``.AND.`` / ``.OR.`` (bare names, this is a tasklet body), wider is ``iand`` / ``ior``.
  if ((nm == "arith.andi" || nm == "arith.ori") && def->getNumOperands() == 2) {
    if (def->getOperand(0).getType().isInteger(1)) {
      NoSubscriptGuard const _g;
      auto b = buildBoolExpr(val, d + 1);
      if (b != "?") return b;
    } else {
      const char* op = (nm == "arith.andi") ? " & " : " | ";
      return "(" + buildExpr(def->getOperand(0), d + 1) + op + buildExpr(def->getOperand(1), d + 1) + ")";
    }
  }

  // Shifts: ``shrsi`` is arithmetic. ``shli`` / ``shrui`` (ISHFT) are logical, so they go through helpers that shift
  // the unsigned type: a signed ``>>`` would sign-extend a negative operand.
  if (nm == "arith.shrsi" && def->getNumOperands() == 2) {
    return "(" + buildExpr(def->getOperand(0), d + 1) + " >> " + buildExpr(def->getOperand(1), d + 1) + ")";
  }
  if ((nm == "arith.shli" || nm == "arith.shrui") && def->getNumOperands() == 2) {
    const char* fn = (nm == "arith.shli") ? "logical_left_shift" : "logical_right_shift";
    // The operand's own C++ type is not the Fortran kind: an integer convert is transparent, so the cast restores the
    // width the unsigned shift runs in. Only int32 and int64 are casts in every expression context, interstate
    // included.
    auto resT = def->getResult(0).getType();
    // A narrow logical right shift needs an int8/int16 cast symbolic expressions lack. BTEST masks bit 0 of the result,
    // which the promoted int gets right.
    auto masksBitZero = [](mlir::OpOperand& use) {
      auto mask = mlir::dyn_cast<mlir::arith::AndIOp>(use.getOwner());
      if (!mask) return false;
      auto bit = traceConstInt(mask.getOperand(1 - use.getOperandNumber()));
      return bit && *bit == 1;
    };
    if (nm == "arith.shrui" && (resT.isInteger(8) || resT.isInteger(16)) &&
        !llvm::all_of(def->getResult(0).getUses(), masksBitZero))
      throw std::runtime_error("ISHFT / IBITS on integer(1) or integer(2) is not lowered");
    std::string operand = buildExpr(def->getOperand(0), d + 1);
    if (resT.isInteger(32) || resT.isInteger(64)) operand = (resT.isInteger(32) ? "int32(" : "int64(") + operand + ")";
    return std::string(fn) + "(" + operand + ", " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  // Integer Fortran MOD lowers to ``arith.remsi`` / ``arith.remui``: the SDFG's truncated ``FtnMod``.
  if ((nm == "arith.remsi" || nm == "arith.remui") && def->getNumOperands() == 2) {
    return "FtnMod(" + buildExpr(def->getOperand(0), d + 1) + ", " + buildExpr(def->getOperand(1), d + 1) + ")";
  }

  if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
    if (const char* fn = minMaxName(sel))
      return std::string(fn) + "(" + buildExpr(sel.getTrueValue(), d + 1) + ", " +
             buildExpr(sel.getFalseValue(), d + 1) + ")";
    // Inlined integer MODULO: ``select(andi((a^b) < 0, r != 0), r + b, r)`` with ``r = a rem b`` is one FtnModulo.
    do {
      auto trueOp = sel.getTrueValue().getDefiningOp();
      auto falseOp = sel.getFalseValue().getDefiningOp();
      auto condOp = sel.getCondition().getDefiningOp();
      auto add = mlir::dyn_cast_or_null<mlir::arith::AddIOp>(trueOp);
      auto rem = mlir::dyn_cast_or_null<mlir::arith::RemSIOp>(falseOp);
      auto andi = mlir::dyn_cast_or_null<mlir::arith::AndIOp>(condOp);
      if (!add || !rem || !andi) break;
      // add = (rem, b)
      auto add_lhs = add.getLhs().getDefiningOp();
      auto add_rem = mlir::dyn_cast_or_null<mlir::arith::RemSIOp>(add_lhs);
      if (!add_rem || add_rem.getResult() != rem.getResult()) break;
      mlir::Value a = rem.getLhs();
      mlir::Value b = rem.getRhs();
      if (add.getRhs() != b) break;
      // andi = (cmpi ne r 0, cmpi slt (xori a b) 0)  -- order-agnostic
      auto cm0 = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(andi.getLhs().getDefiningOp());
      auto cm1 = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(andi.getRhs().getDefiningOp());
      if (!cm0 || !cm1) break;
      auto isNeR = [&](mlir::arith::CmpIOp c) {
        return c.getPredicate() == mlir::arith::CmpIPredicate::ne && c.getLhs() == rem.getResult();
      };
      auto isSltXori = [&](mlir::arith::CmpIOp c) {
        if (c.getPredicate() != mlir::arith::CmpIPredicate::slt) return false;
        auto x = mlir::dyn_cast_or_null<mlir::arith::XOrIOp>(c.getLhs().getDefiningOp());
        return x && ((x.getLhs() == a && x.getRhs() == b) || (x.getLhs() == b && x.getRhs() == a));
      };
      if (!((isNeR(cm0) && isSltXori(cm1)) || (isNeR(cm1) && isSltXori(cm0)))) break;
      return "FtnModulo(" + buildExpr(a, d + 1) + ", " + buildExpr(b, d + 1) + ")";
    } while (false);
    // ``MERGE`` and flang's clamps: a Python conditional with a bare-name condition, like both arms.
    std::string condExpr;
    {
      NoSubscriptGuard const _g;
      condExpr = buildBoolExpr(sel.getCondition(), d + 1);
    }
    if (condExpr == "?") condExpr = buildExpr(sel.getCondition(), d + 1);
    return "(" + buildExpr(sel.getTrueValue(), d + 1) + " if " + condExpr + " else " +
           buildExpr(sel.getFalseValue(), d + 1) + ")";
  }

  if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
    auto mem = ld.getMemref();
    // ``z%re`` / ``z%im`` are complex-part designates, not components: traceToDecl would silently drop the part.
    if (auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(mem.getDefiningOp())) {
      if (auto cp = dg.getComplexPart()) {
        std::string base = traceToDecl(dg.getMemref());
        if (base.empty()) base = buildExpr(dg.getMemref(), d + 1);
        if (!base.empty() && base != "?") return "(" + base + (*cp ? ".imag()" : ".real()") + ")";
        return "?";
      }
    }
    // traceToDecl on the memref itself builds ``<parent>_<member>`` for a component read.
    auto n = traceToDecl(mem);
    if (!n.empty()) {
      // Condition context (kForceSubscripts): the element's subscript goes inline.
      if (kForceSubscripts) {
        mlir::Value mm = mem;
        while (auto cv = mm.getDefiningOp<fir::ConvertOp>()) mm = cv.getValue();
        if (auto* md = mm.getDefiningOp())
          if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(md)) {
            auto arr = traceToDecl(dg.getResult());
            if (!arr.empty() && !dg.getIndices().empty()) return subscriptedElement(dg, arr);
          }
      }
      return n;
    }
    // Bare alloca: the scratch counters of lowered DO loops.
    if (auto* md = mem.getDefiningOp())
      if (mlir::isa<fir::AllocaOp>(md)) return allocaSynthName(mem);
  }

  if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
    if (auto f = mlir::dyn_cast<mlir::FloatAttr>(cst.getValue())) {
      bool const isF32 = cst.getType().isF32();
      double const value = f.getValueAsDouble();
      std::string lit = isF32 ? shortestLiteral(static_cast<float>(value)) : shortestLiteral(value);
      // A trailing ``.0`` keeps integer-valued literals floating point, else ``max(0, expr)`` picks an int overload.
      if (lit.find('.') == std::string::npos && lit.find('e') == std::string::npos &&
          lit.find('E') == std::string::npos && lit.find("nan") == std::string::npos &&
          lit.find("inf") == std::string::npos)
        lit += ".0";
      // float32() keeps a real(4) chain from evaluating in double.
      if (isF32) return "float32(" + lit + ")";
      return lit;
    }
    if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) {
      // An i1 ``true`` reads back as -1 (all bits set); a LOGICAL stores flang's .TRUE., which is 1.
      if (i.getType().isInteger(1)) return i.getValue().isZero() ? "False" : "True";
      return std::to_string(i.getInt());
    }
  }

  // Read of one element of an expr: the materialised transient, or the elemental's body inlined at the indices.
  if (auto apply = mlir::dyn_cast<hlfir::ApplyOp>(def)) {
    if (auto* srcDef = apply.getExpr().getDefiningOp()) {
      // The transient read carries its indices in the AccessInfo of collectReadAccesses.
      if (auto it = kHlfirExprToTransient.find(srcDef); it != kHlfirExprToTransient.end()) return it->second;
      if (auto elem = mlir::dyn_cast<hlfir::ElementalOp>(srcDef); elem && !elem.getRegion().empty()) {
        auto& block = elem.getRegion().front();
        IndexBindings bindings;
        bindings.bindApply(apply, block);
        mlir::Value const y = yieldedElement(block);
        return y ? buildExpr(y, d + 1) : std::string("?");
      }
    }
  }

  // ``fir.rebox`` is value-transparent.
  if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
    return buildExpr(rb.getBox(), d + 1);
  }

  // A designate in value context. Element: ``name[i, ...]``, so emit_tasklet binds each occurrence to its memlet.
  // Section: the bare name, the slice is on the AccessInfo.
  if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
    auto comp = dg.getComponentAttr();
    if (comp && dg.getIndices().empty()) {
      auto parent = traceToDecl(dg.getMemref());
      if (!parent.empty()) return parent + "_" + comp.getValue().str();
    }
    // ``s % lb(1)``: the member names the element, not the record.
    auto name = traceToDecl(comp ? dg.getResult() : dg.getMemref());
    if (name.empty()) name = traceToDecl(dg.getResult());
    if (name.empty()) return "?";
    auto indices = dg.getIndices();
    if (indices.empty()) return name;
    if (llvm::is_contained(dg.getIsTriplet(), true)) return name;
    std::string out = name + "[";
    bool first = true;
    for (auto idx : indices) {
      if (!first) out += ", ";
      out += buildExpr(idx, d + 1);
      first = false;
    }
    out += "]";
    return out;
  }

  // A value-yielding scf.if is a Python conditional.
  if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
    if (ifOp.getNumResults() == 0) return "?";
    unsigned const resultIdx = mlir::cast<mlir::OpResult>(val).getResultNumber();
    auto extractYield = [&](mlir::Region& region) -> std::string {
      if (region.empty()) return "?";
      auto& block = region.front();
      for (auto& op : block) {
        if (auto y = mlir::dyn_cast<mlir::scf::YieldOp>(op)) {
          if (resultIdx < y.getNumOperands()) return buildExpr(y.getOperand(resultIdx), d + 1);
        }
      }
      return "?";
    };
    std::string const thenVal = extractYield(ifOp.getThenRegion());
    std::string const elseVal = extractYield(ifOp.getElseRegion());
    std::string const condStr = buildExpr(ifOp.getCondition(), d + 1);
    return "(" + thenVal + " if " + condStr + " else " + elseVal + ")";
  }

  // An scf.index_switch result the statement pass has not registered: inline pure value merges as nested conditionals.
  if (auto sw = mlir::dyn_cast<mlir::scf::IndexSwitchOp>(def)) {
    unsigned const ri = mlir::cast<mlir::OpResult>(val).getResultNumber();
    auto pureYield = [&](mlir::Region& r) -> mlir::scf::YieldOp {
      if (r.empty()) return {};
      mlir::scf::YieldOp y;
      for (auto& o : r.front()) {
        if (auto yy = mlir::dyn_cast<mlir::scf::YieldOp>(o)) {
          y = yy;
          continue;
        }
        if (!mlir::isMemoryEffectFree(&o)) return {};
      }
      return y;
    };
    auto defY = pureYield(sw.getDefaultRegion());
    bool ok = defY && ri < defY.getNumOperands();
    std::vector<mlir::scf::YieldOp> caseYs;
    if (ok)
      for (auto& cr : sw.getCaseRegions()) {
        auto y = pureYield(cr);
        if (!y || ri >= y.getNumOperands()) {
          ok = false;
          break;
        }
        caseYs.push_back(y);
      }
    if (ok) {
      auto cases = sw.getCases();
      std::string const sel = scfSwitchValueName(sw.getArg());
      std::string expr = buildExpr(defY.getOperand(ri), d + 1);
      for (int i = static_cast<int>(cases.size()) - 1; i >= 0; --i)
        expr = "(" + buildExpr(caseYs[i].getOperand(ri), d + 1) + " if " + sel + " == " + std::to_string(cases[i]) +
               " else " + expr + ")";
      return expr;
    }
    // Side-effecting regions must run as statements: register the synth name now, buildIndexSwitchNodes assigns it.
    kPendingSwitchResults.insert(sw.getOperation());
    return scfSynthName(val);
  }

  // Whole-array ``ALL`` / ``ANY``.
  if (auto allOp = mlir::dyn_cast<hlfir::AllOp>(def)) {
    return "all(" + buildExpr(allOp.getMask(), d + 1) + ")";
  }
  if (auto anyOp = mlir::dyn_cast<hlfir::AnyOp>(def)) {
    return "any(" + buildExpr(anyOp.getMask(), d + 1) + ")";
  }

  // Callers treat ``?`` as a fallback signal. Logged once per op so a missing case is visible.
  if (kUnrenderableOps.insert(def).second) {
    std::string const op_name = def->getName().getStringRef().str();
    std::string loc;
    llvm::raw_string_ostream os(loc);
    def->getLoc().print(os);
    llvm::errs() << "[buildExpr unhandled-op] op=" << op_name << " at " << loc << "\n";
  }
  return "?";
}

}  // namespace hlfir_bridge
