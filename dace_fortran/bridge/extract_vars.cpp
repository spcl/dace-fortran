// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// extract_vars.cpp -- collect and classify every hlfir.declare.

#include "bridge/extract_vars.h"

#include <algorithm>
#include <cctype>
#include <complex>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <utility>

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace hlfir_bridge {

// ``ShapeOperandInfo`` / ``classifyShapeOperand`` live in trace_utils
// now (shared with declareLowerBounds / extractExtents).

/// ``__sym_<array>_<index>``, the symbol of a runtime-indexed element used as a value (index made an identifier).
static std::string valueSymbolName(const std::string& array, const std::string& index) {
  std::string s = "__sym_" + array + "_";
  // Names are lower case (flang), so the upper-case letters standing for operators cannot collide with them.
  for (char const c : index) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_')
      s += c;
    else if (c == ',')
      s += '_';
    else if (c == '+')
      s += 'P';
    else if (c == '-')
      s += 'M';
    else if (c == '*')
      s += 'X';
    else if (c == '/')
      s += 'D';
    else if (c == '(')
      s += 'L';
    else if (c == ')')
      s += 'R';
    else if (c != ' ')
      s += "Q" + std::to_string(static_cast<unsigned char>(c));
  }
  return s;
}

/// ``(array, index_expr)`` of an extent that is a runtime-indexed element ``arr(idx)`` (ICON's
/// ``z_raylfac(nrdmax(jg))``), multi-index comma-joined (``"i,j"``, which the builder's seed splits); nullopt
/// otherwise. All-constant indices are ``traceExtentExpr``'s case.
static std::optional<std::pair<std::string, std::string>> arrayElementExtent(mlir::Value ext) {
  // Peel kind converts and Flang's non-negativity clamp to reach the element load.
  mlir::Value v = ext;
  for (int i = 0; i < limits::kConvertChainDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(d)) {
      v = nonnegativeExtent(sel);
      if (!v) return std::nullopt;  // some other conditional we don't model
      continue;
    }
    break;
  }
  if (!v) return std::nullopt;
  auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(v.getDefiningOp());
  if (!ld) return std::nullopt;
  if (constIndexedElementLoad(v)) return std::nullopt;  // const case handled elsewhere
  auto dg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(ld.getMemref().getDefiningOp());
  if (!dg) return std::nullopt;
  auto indices = dg.getIndices();
  if (indices.empty()) return std::nullopt;
  // ``s % lb(i)`` is one designate carrying both the component and the index: name the member, not the record.
  std::string const array = traceToDecl(dg.getComponentAttr() ? dg.getResult() : dg.getMemref());
  if (array.empty()) return std::nullopt;
  // Index expressions have no comma of their own, so ',' separates dimensions.
  std::string idx;
  for (auto ix : indices) {
    std::string one = traceExtentExpr(ix);
    if (one.empty()) one = traceToDecl(ix);
    if (one.empty()) return std::nullopt;
    if (!idx.empty()) idx += ",";
    idx += one;
  }
  return std::make_pair(array, idx);
}

/// Value-symbol of a runtime-indexed element, recorded in ``valueSyms`` for the builder to seed at entry.
static std::string mintValueSymbol(const std::pair<std::string, std::string>& element,
                                   std::vector<ValueSymbol>* valueSyms) {
  std::string const sym = valueSymbolName(element.first, element.second);
  if (valueSyms) valueSyms->push_back({sym, element.first, element.second});
  return sym;
}

/// The ``traceExtentExpr`` callback that names a runtime-indexed element inside a bound (``8 - lo(k) + 1``) by its
/// value-symbol and records it in ``valueSyms`` for the builder to seed at entry; none without a collector.
static ElementSymbolFn elementValueSymbols(std::vector<ValueSymbol>* valueSyms) {
  if (!valueSyms) return {};
  return [valueSyms](mlir::Value v) -> std::string {
    auto ae = arrayElementExtent(v);
    return ae ? mintValueSymbol(*ae, valueSyms) : "";
  };
}

static std::vector<std::string> resolveShapeSyms(hlfir::DeclareOp decl, std::vector<ValueSymbol>* valueSyms = nullptr) {
  std::vector<std::string> syms;

  // (1) Check the attribute set by the shape-propagation pass.
  if (auto hint = decl->getAttrOfType<mlir::ArrayAttr>(kShapeHintAttr)) {
    for (auto a : hint) {
      auto s = mlir::cast<mlir::StringAttr>(a).str();
      syms.push_back(s.empty() ? "?" : s);
    }
    return syms;
  }

  // (2) Trace the shape operand.
  auto shape = decl.getShape();
  if (!shape) return syms;

  // ``getUnknownExtent()`` (INT64_MIN, dynamic dim) and ``-1`` (flang's assumed-size ``arr(*)``) reach the shape op as
  // constants and DaCe rejects negative extents, so both become "?" and the caller mints ``<name>_d<i>``.
  auto pushExtent = [&](mlir::Value ext) {
    // Constants first, so the sentinels never reach traceExtentExpr.
    if (auto c = traceConstInt(ext)) {
      if (*c == fir::SequenceType::getUnknownExtent() || *c == -1) {
        syms.emplace_back("?");
        return;
      }
      syms.push_back(std::to_string(*c));
      return;
    }
    // traceToDecl would collapse a runtime-indexed element to the array name, which collides with the array's own
    // descriptor.
    if (auto ae = arrayElementExtent(ext)) {
      syms.push_back(mintValueSymbol(*ae, valueSyms));
      return;
    }
    // traceExtentExpr before traceToDecl: the latter collapses an element read to the whole-array name.
    auto expr = traceExtentExpr(ext, elementValueSymbols(valueSyms));
    if (!expr.empty()) {
      syms.push_back(expr);
      return;
    }
    auto n = traceToDecl(ext);
    if (!n.empty()) {
      syms.push_back(n);
      return;
    }
    syms.emplace_back("?");
  };
  // ``fir.shift`` carries no extents: the caller's SequenceType / synthetic-name fallback supplies them.
  for (auto ext : classifyShapeOperand(shape).extents) pushExtent(ext);

  return syms;
}

AllocSitesIndex buildAllocSitesIndex(mlir::ModuleOp module) {
  AllocSitesIndex idx;
  module.walk([&](fir::AllocMemOp a) {
    if (auto un = a.getUniqName()) idx[un->str()].push_back(a);
  });
  return idx;
}

std::vector<fir::AllocMemOp> collectAllocSites(const std::string& declName, mlir::ModuleOp module,
                                               const AllocSitesIndex* idx) {
  if (declName.empty()) return {};
  std::string allocName = declName + ".alloc";
  if (idx) {
    auto it = idx->find(allocName);
    return it == idx->end() ? std::vector<fir::AllocMemOp>{} : it->second;
  }
  std::vector<fir::AllocMemOp> sites;
  module.walk([&](fir::AllocMemOp a) {
    auto un = a.getUniqName();
    if (un && un->str() == allocName) sites.push_back(a);
  });
  return sites;
}

/// The mangled ``uniq_name`` of the declare that owns the storage a ``fir.freemem`` frees.
static std::string freememDeclUniqName(fir::FreeMemOp fm) {
  return declareUniqName(peelToDescriptorRef(fm.getHeapref()));
}

/// True iff ``cond`` tests ``ALLOCATED(declName)`` (``box_addr(load(declName)) != 0``).
static bool isAllocatedGuardFor(mlir::Value cond, const std::string& declName) {
  auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(cond.getDefiningOp());
  if (!cmp || cmp.getPredicate() != mlir::arith::CmpIPredicate::ne) return false;
  auto checkSide = [&](mlir::Value v, mlir::Value other) {
    auto c = traceConstInt(other);
    return c && *c == 0 && declareUniqName(peelToDescriptorRef(v)) == declName;
  };
  return checkSide(cmp.getLhs(), cmp.getRhs()) || checkSide(cmp.getRhs(), cmp.getLhs());
}

/// True iff ``if (allocated(declName)) { fir.freemem(declName); reset box }`` with an empty else: unconditionally
/// leaves ``declName`` unallocated at the join.
static bool isAllocCleanupFor(mlir::Region& thenReg, mlir::Region& elseReg, mlir::Value cond,
                              const std::string& declName) {
  if (thenReg.empty() || !elseReg.empty() || !isAllocatedGuardFor(cond, declName)) return false;
  bool freesTarget = false;
  for (auto& op : thenReg.front()) {
    if (auto fm = mlir::dyn_cast<fir::FreeMemOp>(&op)) {
      if (freememDeclUniqName(fm) == declName) freesTarget = true;
      continue;
    }
    auto nm = op.getName().getStringRef();
    if (nm == "fir.box_addr" || nm == "fir.zero_bits" || nm == "fir.embox" || nm == "fir.shape" || nm == "fir.store" ||
        nm == "fir.load" || nm == "fir.convert" || nm == "fir.result" || nm == "scf.yield" || nm == "arith.constant" ||
        nm == "arith.cmpi")
      continue;
    return false;
  }
  return freesTarget;
}

std::vector<std::vector<fir::AllocMemOp>> groupAllocSites(const std::string& declName, mlir::ModuleOp module,
                                                          const AllocSitesIndex* idx) {
  auto sites = collectAllocSites(declName, module, idx);
  std::vector<std::vector<fir::AllocMemOp>> classes;
  unsigned const n = sites.size();
  if (n == 0) return classes;
  // One site needs no walk, and the walk covers the whole (possibly fully inlined) function.
  if (n == 1) {
    classes.push_back(std::move(sites));
    return classes;
  }

  // site index by allocmem op; union-find over indices.
  std::map<mlir::Operation*, unsigned> idxOf;
  for (unsigned i = 0; i < n; ++i) idxOf[sites[i].getOperation()] = i;
  std::vector<unsigned> parent(n);
  for (unsigned i = 0; i < n; ++i) parent[i] = i;
  std::function<unsigned(unsigned)> find = [&](unsigned x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  auto unite = [&](unsigned a, unsigned b) { parent[find(a)] = find(b); };

  // Reaching-set walk. An ALLOCATE replaces the live buffer, a DEALLOCATE (bare or ``if (allocated(a))`` guarded) kills
  // it, and sites reaching a join from both arms of an if are merged: they are alternatives for one buffer.
  using Reaching = std::set<unsigned>;
  std::function<Reaching(mlir::Block&, Reaching)> walk = [&](mlir::Block& blk, Reaching reaching) -> Reaching {
    auto mergeBranches = [&](const Reaching& t, const Reaching& e) {
      if (t.empty() || e.empty()) return;
      std::vector<unsigned> all(t.begin(), t.end());
      all.insert(all.end(), e.begin(), e.end());
      for (size_t k = 1; k < all.size(); ++k) unite(all[0], all[k]);
    };
    for (auto& op : blk) {
      if (auto am = mlir::dyn_cast<fir::AllocMemOp>(&op)) {
        auto it = idxOf.find(&op);
        if (it != idxOf.end()) {
          reaching = {it->second};
          continue;
        }
      }
      if (auto fm = mlir::dyn_cast<fir::FreeMemOp>(&op)) {
        if (freememDeclUniqName(fm) == declName) reaching.clear();
        continue;
      }
      auto joinArms = [&](auto ifOp) {
        if (isAllocCleanupFor(ifOp.getThenRegion(), ifOp.getElseRegion(), ifOp.getCondition(), declName)) {
          reaching.clear();
          return;
        }
        Reaching const rt = walk(ifOp.getThenRegion().front(), reaching);
        Reaching const re = ifOp.getElseRegion().empty() ? reaching : walk(ifOp.getElseRegion().front(), reaching);
        mergeBranches(rt, re);
        reaching.clear();
        reaching.insert(rt.begin(), rt.end());
        reaching.insert(re.begin(), re.end());
      };
      if (auto sif = mlir::dyn_cast<mlir::scf::IfOp>(&op)) {
        joinArms(sif);
        continue;
      }
      if (auto fif = mlir::dyn_cast<fir::IfOp>(&op)) {
        joinArms(fif);
        continue;
      }
      // Other region ops (loops): thread the reaching set through each block.
      for (auto& reg : op.getRegions())
        for (auto& b : reg.getBlocks()) reaching = walk(b, reaching);
    }
    return reaching;
  };

  if (auto fop = sites[0].getOperation()->getParentOfType<mlir::func::FuncOp>()) walk(fop.getBody().front(), {});

  // Gather classes by root.  Members are pushed in site (first-def) order,
  // so members[0] is the class's minimum index; order classes by it.
  std::map<unsigned, std::vector<fir::AllocMemOp>> byRoot;
  for (unsigned i = 0; i < n; ++i) byRoot[find(i)].push_back(sites[i]);
  for (auto& kv : byRoot) classes.push_back(std::move(kv.second));
  std::sort(classes.begin(), classes.end(),
            [&](const std::vector<fir::AllocMemOp>& a, const std::vector<fir::AllocMemOp>& b) {
              fir::AllocMemOp fa = a.front();
              fir::AllocMemOp fb = b.front();
              return idxOf[fa.getOperation()] < idxOf[fb.getOperation()];
            });
  return classes;
}

/// Inlined-callee alias declares of ``v`` (declares taking it as memref), transitively through alias chains.
static std::vector<hlfir::DeclareOp> aliasDeclaresOf(mlir::Value v) {
  std::vector<hlfir::DeclareOp> out;
  std::vector<mlir::Value> frontier{v};
  for (int depth = 0; depth < limits::kSsaBackWalkDepth && !frontier.empty(); ++depth) {
    std::vector<mlir::Value> next;
    for (mlir::Value const f : frontier)
      for (auto* u : f.getUsers())
        if (auto ad = mlir::dyn_cast<hlfir::DeclareOp>(u); ad && ad.getMemref() == f) {
          out.push_back(ad);
          next.push_back(ad.getResult(0));
        }
    frontier = std::move(next);
  }
  return out;
}

static std::vector<std::string> shapeFromAllocSite(fir::AllocMemOp alloc) {
  std::vector<std::string> syms;
  for (auto sz : alloc.getShape()) {
    // An array-element extent (``ALLOCATE(deeaux(nh(nt)))``, also the ``__sym_`` position symbols seeded at entry)
    // stays
    // "?": the ALLOCATE binds ``<name>_d<i>`` to the element read in scope.
    auto e = traceExtentExpr(sz);
    if (arrayElementExtent(sz) || llvm::StringRef(e).starts_with("__sym_")) {
      syms.emplace_back("?");
      continue;
    }
    if (!e.empty()) {
      syms.push_back(e);
      continue;
    }
    auto n = traceToDecl(sz);
    if (!n.empty()) {
      syms.push_back(n);
      continue;
    }
    if (auto c = traceConstInt(sz)) {
      syms.push_back(std::to_string(*c));
      continue;
    }
    syms.emplace_back("?");
  }
  return syms;
}

/// Short names with an ``ALLOCATED`` / ``ASSOCIATED`` reader (both lower to ``box_addr(load box)``).
std::set<std::string> buildAllocatedReaderNames(mlir::ModuleOp module) {
  std::set<std::string> names;
  module.walk([&](fir::BoxAddrOp ba) {
    auto src = ba.getVal();
    if (auto* sd = src.getDefiningOp())
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(sd)) src = ld.getMemref();
    auto n = traceToDecl(src);
    if (!n.empty()) names.insert(n);
  });
  return names;
}

/// An ALLOCATE / DEALLOCATE site (keyed by mangled name) or a reader (keyed by short name) needs the tracker.
bool needsAllocatedTracker(const std::string& declUniqName, mlir::ModuleOp module, const AllocSitesIndex* idx,
                           const std::set<std::string>* readerNames) {
  if (declUniqName.empty()) return false;
  if (!collectAllocSites(declUniqName, module, idx).empty()) return true;
  return readerNames->count(extractName(declUniqName)) > 0;
}

/// Declares ALLOCATEd after a DEALLOCATE of the same storage, as opposed to the first ALLOCATE of a kernel array.
static std::set<std::string> buildReallocatedNames(mlir::ModuleOp module) {
  std::set<std::string> freed;
  std::set<std::string> reallocated;
  module.walk([&](mlir::Operation* op) {
    if (auto a = mlir::dyn_cast<fir::AllocMemOp>(op)) {
      if (auto un = a.getUniqName()) {
        // Copy: ``un->str()`` is a temporary std::string, and a StringRef bound to it dangles.
        std::string const name = un->str();
        if (llvm::StringRef(name).ends_with(".alloc")) {
          std::string const decl = name.substr(0, name.size() - std::string(".alloc").size());
          if (freed.count(decl)) reallocated.insert(decl);
        }
      }
      return;
    }
    if (auto f = mlir::dyn_cast<fir::FreeMemOp>(op))
      if (std::string const decl = freememDeclUniqName(f); !decl.empty()) freed.insert(decl);
  });
  return reallocated;
}

/// Site 0 keeps the Fortran name, later re-allocation sites get ``<x>_alloc<N>``.
std::string allocAliasName(const std::string& fortran, unsigned site) {
  if (site == 0) return fortran;
  return fortran + "_alloc" + std::to_string(site);
}

/// Per-dim lower bounds of a shape operand (literal, value-symbol, traced name or expression, else "?"). A plain
/// ``fir.shape`` is authoritative all-1. No shape operand (deferred shape) gives an empty vector, which proves nothing.
static std::vector<std::string> renderShapeLowerBounds(mlir::Value shape, std::vector<ValueSymbol>* valueSyms) {
  std::vector<std::string> lbs;
  auto si = classifyShapeOperand(shape);
  if (si.kind == ShapeOperandInfo::None) return lbs;
  if (si.kind == ShapeOperandInfo::Shape) {
    lbs.assign(si.rank, "1");
    return lbs;
  }
  // A bound read from an element (ICON's ``kstart_dd3d(p_patch%id)``) is frozen at entry as its value-symbol.
  auto element = elementValueSymbols(valueSyms);
  for (auto lb : si.lbs) {
    if (auto c = traceConstInt(lb)) {
      lbs.push_back(std::to_string(*c));
    } else {
      // The expression before the name: traceToDecl drops the arithmetic of ``-n`` and names an element's array.
      std::string n = element ? element(lb) : "";
      if (n.empty()) n = traceExtentExpr(lb, element);
      if (n.empty()) n = traceToDecl(lb);
      lbs.push_back(n.empty() ? "?" : n);
    }
  }
  return lbs;
}

/// The ``fir.shape_shift`` (or ``fir.shape``) of the embox consuming ``alloc``, null when there is none.
static mlir::Value allocSiteShape(fir::AllocMemOp alloc) {
  mlir::Value v = alloc.getResult();
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    mlir::Value next;
    for (auto* u : v.getUsers()) {
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(u)) return eb.getShape();
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) next = cv.getResult();
    }
    v = next;
  }
  return {};
}

/// Per-dim lower bounds that every ``ALLOCATE`` of one buffer class gives, "?" where they differ or cannot be
/// rendered. Empty when no site has a shape.
static std::vector<std::string> allocLowerBoundsOf(const std::vector<fir::AllocMemOp>& sites,
                                                   std::vector<ValueSymbol>* valueSyms) {
  std::vector<std::string> lbs;
  for (auto site : sites) {
    auto const one = renderShapeLowerBounds(allocSiteShape(site), valueSyms);
    if (lbs.empty())
      lbs = one;
    else
      for (size_t d = 0; d < lbs.size() && d < one.size(); ++d)
        if (lbs[d] != one[d]) lbs[d] = "?";
  }
  return lbs;
}

/// The offsets of an array are fixed for the whole kernel, so a bound that is not one expression has no translation.
static void requireRenderedLowerBounds(const std::vector<std::string>& lbs, const std::string& name) {
  for (size_t d = 0; d < lbs.size(); ++d)
    if (lbs[d] == "?")
      throw std::runtime_error("ALLOCATE of '" + name + "': the lower bound of dimension " + std::to_string(d + 1) +
                               " differs between the ALLOCATE statements or cannot be expressed, which is unsupported");
}

/// What the kernel ALLOCATEs for the caller, the bindings ALLOCATE from 1: the reason they cannot hand back ``shape``,
/// empty when it starts at 1. The SDFG itself indexes with the real bound.
static std::string handBackRefusal(mlir::Value shape, const std::string& name) {
  auto const lbs = renderShapeLowerBounds(shape, nullptr);
  for (size_t d = 0; d < lbs.size(); ++d)
    if (lbs[d] != "1")
      return "ALLOCATE of '" + name + "' with lower bound " + lbs[d] + " in dimension " + std::to_string(d + 1) +
             ": the bindings hand it to the caller with lower bound 1, which is unsupported";
  return "";
}

static std::vector<std::string> resolveLowerBounds(hlfir::DeclareOp decl, std::vector<ValueSymbol>* valueSyms) {
  // ``hlfir-flatten-structs`` lb_hint wins: the member's real lb lived on a designate that was rewritten away, and the
  // flat companion's plain ``fir.shape`` would default it to 1.
  if (auto hint = decl->getAttrOfType<mlir::ArrayAttr>(kLbHintAttr)) {
    std::vector<std::string> lbs;
    for (auto a : hint) lbs.push_back(mlir::cast<mlir::StringAttr>(a).str());
    return lbs;
  }
  return renderShapeLowerBounds(decl.getShape(), valueSyms);
}

/// Peel ``fir.convert``, integer width casts and ``hlfir.no_reassoc``.
static mlir::Value peelIndexCoercions(mlir::Value val) {
  for (int i = 0; i < limits::kConvertChainDepth && val; ++i) {
    auto* d = val.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      val = cv.getValue();
      continue;
    }
    if (mlir::isa<mlir::arith::TruncIOp, mlir::arith::ExtUIOp, mlir::arith::ExtSIOp>(d)) {
      val = d->getOperand(0);
      continue;
    }
    if (d->getName().getStringRef() == "hlfir.no_reassoc" && d->getNumOperands() == 1) {
      val = d->getOperand(0);
      continue;
    }
    break;
  }
  return val;
}

// True when the integer scalar is stored from a ``select`` whose condition is a loaded logical. Promoting it would read
// that condition as a bare symbol with no dataflow edge (``ilc = MERGE(a, b, lvn_pos)`` ran before ``lvn_pos`` was
// computed). Selects on an inline ``arith.cmp*`` (MIN/MAX) must stay promotable: they index arrays, and the tasklet
// path strips an element branch to a bare pointer (compile error).
static bool integerScalarIsSelectDefined(mlir::Value memref) {
  if (!memref) return false;
  for (auto* user : memref.getUsers()) {
    // The scalar is written either by ``fir.store`` or ``hlfir.assign``; check the stored/assigned value for a select
    // in each.
    mlir::Value val;
    if (auto st = mlir::dyn_cast<fir::StoreOp>(user)) {
      if (st.getMemref() != memref) continue;
      val = st.getValue();
    } else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(user)) {
      if (as.getLhs() != memref) continue;
      val = as.getRhs();
    } else {
      continue;
    }
    val = peelIndexCoercions(val);
    auto sel = mlir::dyn_cast_or_null<mlir::arith::SelectOp>(val ? val.getDefiningOp() : nullptr);
    if (!sel) continue;
    // Only the loaded-logical condition is unsafe.
    mlir::Value const cond = peelIndexCoercions(sel.getCondition());
    if (cond && mlir::isa_and_nonnull<fir::LoadOp>(cond.getDefiningOp())) return true;
  }
  return false;
}

static void collectIntegerScalarReads(mlir::Value v, std::set<std::string>& out,
                                      llvm::SmallPtrSet<mlir::Operation*, 32>* visited = nullptr) {
  if (!v) return;
  auto* def = v.getDefiningOp();
  if (!def) return;
  // Visit each op once: index expressions are DAGs and a naive recursion is exponential (ICON ``solve_nh``).
  llvm::SmallPtrSet<mlir::Operation*, 32> seen;
  if (!visited) visited = &seen;
  if (!visited->insert(def).second) return;

  // Comparison leaves: recurse into both operands to catch both sides
  // of ``i < n`` (i and n both become symbols if they're declared).
  if (mlir::isa<mlir::arith::CmpFOp, mlir::arith::CmpIOp>(def)) {
    for (auto operand : def->getOperands()) collectIntegerScalarReads(operand, out, visited);
    return;
  }

  // Integer arithmetic, logical combinators and casts: every scalar leaf counts.
  if (mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::DivSIOp,
                mlir::arith::DivUIOp, mlir::arith::RemSIOp, mlir::arith::RemUIOp, mlir::arith::XOrIOp,
                mlir::arith::AndIOp, mlir::arith::OrIOp, mlir::arith::TruncIOp, mlir::arith::ExtUIOp,
                mlir::arith::ExtSIOp, fir::ConvertOp>(def)) {
    for (auto operand : def->getOperands()) collectIntegerScalarReads(operand, out, visited);
    return;
  }

  // Transparent wrapper: ``a(x_bidx + 1)`` must still promote ``x_bidx``.
  if (def->getName().getStringRef() == "hlfir.no_reassoc" && def->getNumOperands() == 1) {
    collectIntegerScalarReads(def->getOperand(0), out, visited);
    return;
  }

  // Integer scalars only. The interstate-edge path for symbol writes handles trivial single-read RHSs only, so a float
  // or LOGICAL symbol would lose the rest of its expression.
  if (mlir::isa<fir::LoadOp>(def)) {
    if (v.getType().isIntOrIndex()) {
      // A select-defined index stays data (see integerScalarIsSelectDefined).
      if (integerScalarIsSelectDefined(mlir::cast<fir::LoadOp>(def).getMemref())) return;
      auto n = traceToDecl(v);
      if (!n.empty()) out.insert(n);
    }
    return;
  }

  // Anything else: traceToDecl knows more pass-through ops. Integers only, as above.
  if (v.getType().isIntOrIndex()) {
    auto n = traceToDecl(v);
    if (!n.empty()) out.insert(n);
  }
}

// Initial values of a ``fir.global`` as row-major doubles (Python narrows to the SDFG dtype); empty when there is no
// recognisable constant initialiser.
static std::vector<double> extractGlobalInitData(fir::GlobalOp gop) {
  std::vector<double> out;
  if (!gop) return out;
  // Dense initialiser on the op: PARAMETER arrays (``constant``) and DATA-initialised arrays (mutable, not marked).
  if (auto initOpt = gop.getInitVal()) {
    if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(*initOpt)) {
      auto eleTy = dense.getElementType();
      if (eleTy.isF64()) {
        for (auto v : dense.getValues<double>()) out.push_back(v);
      } else if (eleTy.isF32()) {
        for (auto v : dense.getValues<float>()) out.push_back(static_cast<double>(v));
      } else if (eleTy.isInteger(8)) {
        for (auto v : dense.getValues<int8_t>()) out.push_back(static_cast<double>(v));
      } else if (eleTy.isInteger(16)) {
        for (auto v : dense.getValues<int16_t>()) out.push_back(static_cast<double>(v));
      } else if (eleTy.isInteger(32)) {
        for (auto v : dense.getValues<int32_t>()) out.push_back(static_cast<double>(v));
      } else if (eleTy.isInteger(64)) {
        for (auto v : dense.getValues<int64_t>()) out.push_back(static_cast<double>(v));
      } else if (eleTy.isInteger(1)) {
        for (auto v : dense.getValues<bool>()) out.push_back(v ? 1.0 : 0.0);
      } else if (auto cplx = mlir::dyn_cast<mlir::ComplexType>(eleTy)) {
        // A complex element travels as its (re, im) pair; the builder folds the pairs back.
        auto pushPairs = [&](auto values) {
          for (auto z : values) {
            out.push_back(static_cast<double>(z.real()));
            out.push_back(static_cast<double>(z.imag()));
          }
        };
        if (cplx.getElementType().isF64()) pushPairs(dense.getValues<std::complex<double>>());
        if (cplx.getElementType().isF32()) pushPairs(dense.getValues<std::complex<float>>());
      }
      if (!out.empty()) return out;
    }
  }
  // Body initialiser (``real :: bob = 1``): ``arith.constant`` feeding ``fir.has_value``.
  if (auto val = globalInitValue(gop)) {
    if (auto cst = scalarConstantValue(val)) out.push_back(*cst);
    // A complex scalar is built by two ``fir.insert_value`` ops: real part, then imaginary part.
    if (auto im = val.getDefiningOp<fir::InsertValueOp>())
      if (auto re = im.getAdt().getDefiningOp<fir::InsertValueOp>())
        if (auto a = scalarConstantValue(re.getVal()), b = scalarConstantValue(im.getVal()); a && b)
          out.insert(out.end(), {*a, *b});
  }
  return out;
}

// The exact initial values of an integer(8) global: a double cannot carry them past 2**53.
static std::vector<int64_t> extractInt64InitData(fir::GlobalOp gop) {
  std::vector<int64_t> out;
  if (!gop) return out;
  if (auto initOpt = gop.getInitVal())
    if (auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(*initOpt); dense && dense.getElementType().isInteger(64)) {
      auto values = dense.getValues<int64_t>();
      out.assign(values.begin(), values.end());
      return out;
    }
  if (auto val = globalInitValue(gop); val && val.getType().isInteger(64))
    if (auto c = traceConstInt(val)) out.push_back(*c);
  return out;
}

// Global symbol behind a declare's memref (``fir.address_of``, possibly converted), "" if none.
static std::string traceToGlobalSymbol(mlir::Value memref) {
  for (int i = 0; i < limits::kSsaBackWalkDepth && memref; ++i) {
    auto* d = memref.getDefiningOp();
    if (!d) return {};
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      memref = cv.getValue();
      continue;
    }
    if (auto ad = mlir::dyn_cast<fir::AddrOfOp>(d)) {
      return ad.getSymbol().getRootReference().str();
    }
    return {};
  }
  return {};
}

/// ``_QM<module>E<entity>`` is a module variable. ``F``/``P`` before ``E`` marks a procedure SAVE-local, private.
static bool isModuleScopeSymbol(llvm::StringRef sym) {
  if (!sym.consume_front("_QM")) return false;
  for (char const ch : sym)
    if (std::isupper(static_cast<unsigned char>(ch))) return ch == 'E';
  return false;
}

static bool isFunctionArgument(mlir::Value v) {
  auto blk = mlir::dyn_cast<mlir::BlockArgument>(v);
  return blk && mlir::isa_and_nonnull<mlir::func::FuncOp>(blk.getOwner()->getParentOp());
}

/// Storage of this ALLOCATABLE declare belongs to the caller: an entry/callee dummy (block arg of a func) or a
/// module-scope global the kernel does not own.  Its extent is the caller's buffer extent, part of the ABI.
static bool hasCallerStorage(hlfir::DeclareOp op) {
  if (isFunctionArgument(op.getMemref())) {
    std::string const entry = getEntryScope();
    return entry.empty() || getFScope(op.getUniqName().str()) == entry;
  }
  std::string const sym = traceToGlobalSymbol(op.getMemref());
  return !sym.empty() && isModuleScopeSymbol(sym);
}

/// Answers whether nothing in the module writes a variable. The written names are collected once, on the first
/// question.
class NeverWritten {
 public:
  explicit NeverWritten(mlir::ModuleOp module) : module(module) {}

  /// ``ref``: a reference to the variable.
  bool operator()(mlir::Value ref) {
    std::string const name = traceToDecl(ref);
    if (name.empty()) return false;
    if (!written) collect();
    return !written->contains(name);
  }

 private:
  void collect() {
    written.emplace();
    module.walk([&](mlir::Operation* op) {
      if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) written->insert(traceToDecl(st.getMemref()));
      if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) written->insert(traceToDecl(as.getLhs()));
      // A call may write what it is handed by reference
      if (auto call = mlir::dyn_cast<fir::CallOp>(op))
        for (mlir::Value const arg : call.getArgs())
          if (fir::isa_ref_type(arg.getType())) written->insert(traceToDecl(arg));
    });
  }

  mlir::ModuleOp module;
  std::optional<llvm::StringSet<>> written;
};

/// Whether ``a`` and ``b`` hold the same value in every run: one value, or the same pure op over such operands, a load
/// only of a variable the kernel never writes.
static bool sameValue(mlir::Value a, mlir::Value b, NeverWritten& neverWritten, int depth = 0) {
  if (a == b) return true;
  auto* x = a.getDefiningOp();
  auto* y = b.getDefiningOp();
  if (!x || !y || depth > limits::kConvertChainDepth) return false;
  if (auto lx = mlir::dyn_cast<fir::LoadOp>(x)) {
    auto ly = mlir::dyn_cast<fir::LoadOp>(y);
    return ly && !traceToDecl(lx.getMemref()).empty() && traceToDecl(lx.getMemref()) == traceToDecl(ly.getMemref()) &&
           sameValue(lx.getMemref(), ly.getMemref(), neverWritten, depth + 1) && neverWritten(lx.getMemref());
  }
  if (x->getName() != y->getName() || x->getAttrDictionary() != y->getAttrDictionary() ||
      x->getNumOperands() != y->getNumOperands() || x->getNumRegions() != 0 ||
      mlir::cast<mlir::OpResult>(a).getResultNumber() != mlir::cast<mlir::OpResult>(b).getResultNumber() ||
      !(mlir::isMemoryEffectFree(x) || mlir::isa<hlfir::DeclareOp, fir::DeclareOp, hlfir::DesignateOp>(x)))
    return false;
  for (auto [p, q] : llvm::zip(x->getOperands(), y->getOperands()))
    if (!sameValue(p, q, neverWritten, depth + 1)) return false;
  return true;
}

/// One arm of an ``if`` around an op.
struct Guard {
  mlir::Operation* ifOp;
  mlir::Value cond;
  bool inThen;
};

/// The arms of the ``if`` ops around ``op`` up to ``top``, innermost first; nullopt when another region op, a loop,
/// is in between.
static std::optional<std::vector<Guard>> guardsUpTo(mlir::Operation* op, mlir::Region* top) {
  std::vector<Guard> guards;
  for (mlir::Region* r = op->getParentRegion(); r != top; r = r->getParentRegion()) {
    mlir::Operation* p = r->getParentOp();
    if (auto i = mlir::dyn_cast<mlir::scf::IfOp>(p))
      guards.push_back({p, i.getCondition(), r == &i.getThenRegion()});
    else if (auto i = mlir::dyn_cast<fir::IfOp>(p))
      guards.push_back({p, i.getCondition(), r == &i.getThenRegion()});
    else
      return std::nullopt;
  }
  return guards;
}

/// Whether every run that executes ``alloc`` executes ``free`` after it: the free is guarded by ``ALLOCATED`` of the
/// array, by a guard that also encloses the ALLOCATE, or by one whose condition is the same value.
static bool alwaysFreedAfter(mlir::Operation* alloc, fir::FreeMemOp free, NeverWritten& neverWritten) {
  mlir::Region* common = free->getParentRegion();
  while (common && !common->isAncestor(alloc->getParentRegion())) common = common->getParentRegion();
  if (!common || !common->hasOneBlock()) return false;
  mlir::Block& block = common->front();
  mlir::Operation* const allocTop = block.findAncestorOpInBlock(*alloc);
  mlir::Operation* const freeTop = block.findAncestorOpInBlock(*free);
  if (allocTop != freeTop && !allocTop->isBeforeInBlock(freeTop)) return false;
  auto freeGuards = guardsUpTo(free, common);
  auto allocGuards = guardsUpTo(alloc, common);
  if (!freeGuards || !allocGuards) return false;
  std::string const name = freememDeclUniqName(free);
  return llvm::all_of(*freeGuards, [&](const Guard& g) {
    if (g.inThen && isAllocatedGuardFor(g.cond, name)) return true;
    return llvm::any_of(*allocGuards, [&](const Guard& other) {
      return g.inThen == other.inThen && sameValue(g.cond, other.cond, neverWritten);
    });
  });
}

/// The globals allocated and freed within the call: ALLOCATE and DEALLOCATE sites alternate, and each DEALLOCATE runs
/// whenever its ALLOCATE did (QE's ``qgm``, both under ``IF (okvan)``). Such a global carries no host state, so the
/// kernel owns it as scratch. Any other global stays an argument.
static std::set<std::string> buildCallScopedGlobals(mlir::ModuleOp module) {
  std::map<std::string, std::vector<mlir::Operation*>> sitesOf;  // alloc / free sites per symbol, in program order
  module.walk([&](mlir::Operation* op) {
    if (auto a = mlir::dyn_cast<fir::AllocMemOp>(op)) {
      if (auto un = a.getUniqName()) {
        llvm::StringRef sym = *un;
        if (sym.consume_back(".alloc")) sitesOf[sym.str()].push_back(op);
      }
      return;
    }
    auto f = mlir::dyn_cast<fir::FreeMemOp>(op);
    if (!f) return;
    // ``fir.freemem (fir.box_addr (fir.load <declare of sym>))``
    auto addr = f.getHeapref().getDefiningOp<fir::BoxAddrOp>();
    auto load = addr ? addr.getVal().getDefiningOp<fir::LoadOp>() : fir::LoadOp{};
    if (!load) return;
    mlir::Value ref = load.getMemref();
    if (auto decl = ref.getDefiningOp<hlfir::DeclareOp>()) ref = decl.getMemref();
    if (std::string const sym = traceToGlobalSymbol(ref); !sym.empty()) sitesOf[sym].push_back(op);
  });
  NeverWritten neverWritten(module);
  auto freedAfterEachAlloc = [&](const std::vector<mlir::Operation*>& sites) {
    if (sites.size() % 2 != 0) return false;
    for (size_t i = 0; i < sites.size(); i += 2) {
      auto free = mlir::dyn_cast<fir::FreeMemOp>(sites[i + 1]);
      if (!mlir::isa<fir::AllocMemOp>(sites[i]) || !free || !alwaysFreedAfter(sites[i], free, neverWritten))
        return false;
    }
    return true;
  };
  std::set<std::string> found;
  for (const auto& [sym, sites] : sitesOf)
    if (freedAfterEachAlloc(sites)) found.insert(sym);
  return found;
}

std::pair<std::string, std::string> decodeModuleGlobalSymbol(const std::string& sym) {
  llvm::StringRef s(sym);
  // Module data only: ``_QF`` (SAVE local), ``_QP`` and ``_QQ`` (constant pool) are not USE-importable.
  if (!s.consume_front("_QM")) return {};
  // Split on the last ``E``. Submodule members carry inner ``S``/``N`` scopes in the module segment.
  auto eP = s.rfind('E');
  if (eP == llvm::StringRef::npos || eP == 0 || eP + 1 >= s.size()) return {};
  std::string const mod = s.substr(0, eP).str();
  std::string const name = s.substr(eP + 1).str();
  // Scope letters or dots mean compiler-internal symbols: Flang lower-cases user identifiers.
  for (char const c : name)
    if (!std::islower(static_cast<unsigned char>(c)) && !std::isdigit(static_cast<unsigned char>(c)) && c != '_')
      return {};
  if (mod.empty()) return {};
  return {mod, name};
}

/// Global symbols written anywhere (store or assign to a global declare or a designate rooted at one). A written one is
/// kernel state, a read-only one is caller input.
static std::set<std::string> buildWrittenGlobals(mlir::ModuleOp module) {
  llvm::DenseMap<mlir::Value, std::string> symByResult;
  llvm::SmallVector<std::pair<hlfir::DeclareOp, std::string>, 8> globalDecls;
  module.walk([&](hlfir::DeclareOp d) {
    std::string const sym = traceToGlobalSymbol(d.getMemref());
    if (sym.empty()) return;
    symByResult[d.getResult(0)] = sym;
    symByResult[d.getResult(1)] = sym;
    globalDecls.push_back({d, sym});
  });
  std::set<std::string> written;
  // Back to the global through element and component selectors and the declares of inlined dummies.
  auto markWrite = [&](mlir::Value dest) {
    for (int i = 0; i < limits::kSsaBackWalkDepth && dest; ++i) {
      if (auto it = symByResult.find(dest); it != symByResult.end()) {
        written.insert(it->second);
        return;
      }
      if (mlir::Value const peeled = peelBoxReinterpret(dest); peeled != dest) {
        dest = peeled;
        continue;
      }
      auto* d = dest.getDefiningOp();
      if (!d) return;
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d))
        dest = dg.getMemref();
      else if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d))
        dest = dc.getMemref();
      else
        return;
    }
  };
  module.walk([&](mlir::Operation* op) {
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      markWrite(st.getMemref());
    } else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      markWrite(as.getLhs());
    } else if (auto call = mlir::dyn_cast<fir::CallOp>(op)) {
      // A callee left outside the kernel may write what it gets by reference. Integer scalars stay inputs: they are
      // the sizes, tags and communicators that shape other arrays.
      auto callee = call.getCallee();
      if (callee && callee->getRootReference().getValue().starts_with("_FortranAio")) return;
      for (auto arg : call.getArgs()) {
        mlir::Type const ty = arg.getType();
        if (!mlir::isa<fir::ReferenceType, fir::BaseBoxType>(ty)) continue;
        if (auto ref = mlir::dyn_cast<fir::ReferenceType>(ty); ref && mlir::isa<mlir::IntegerType>(ref.getEleTy()))
          continue;
        markWrite(arg);
      }
    }
  });
  return written;
}

/// The lower bounds a fixed-shape array component declares (``w(0:2)``): flang puts them on the designate, not in the
/// type. Written into ``lowerBounds`` from position ``at``, after the record dims.
static void staticComponentLowerBounds(hlfir::DesignateOp dg, size_t at, std::vector<std::string>& lowerBounds) {
  mlir::Value const shape = componentBoundsShape(dg);
  auto shift = shape ? shape.getDefiningOp<fir::ShapeShiftOp>() : fir::ShapeShiftOp();
  if (!shift) return;
  auto ops = shift->getOperands();
  for (size_t i = 0; i + 1 < ops.size() && at < lowerBounds.size(); i += 2, ++at) {
    // A deferred component has its bounds in the descriptor ("?"), not here.
    if (auto lb = traceConstInt(ops[i]); lb && lowerBounds[at] != "?") lowerBounds[at] = std::to_string(*lb);
  }
}

/// ``<global symbol>%<component path>`` of every module-global component the kernel ALLOCATEs: its box takes a
/// ``fir.allocmem``, goes to an allocate runtime call, or is assigned as a whole (which allocates it when unallocated).
/// Flang names the allocmem after the type, one name for every instance, so the box's designate chain is what tells
/// them apart.
static std::map<std::string, std::vector<mlir::Value>> buildAllocatedMembers(mlir::ModuleOp module) {
  // The value is the shapes of the ``fir.allocmem`` sites, which carry the lower bounds.
  std::map<std::string, std::vector<mlir::Value>> allocated;
  auto record = [&](mlir::Value box, mlir::Value shape) {
    std::string path;
    for (int i = 0; i < limits::kSsaBackWalkDepth && box; ++i) {
      auto* d = box.getDefiningOp();
      if (!d) return;
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
        if (auto comp = dg.getComponentAttr()) path = "%" + comp.getValue().str() + path;
        box = dg.getMemref();
      } else if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        box = dc.getMemref();
      } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        box = cv.getValue();
      } else if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        box = ld.getMemref();
      } else {
        if (auto ad = mlir::dyn_cast<fir::AddrOfOp>(d); ad && !path.empty()) {
          auto& shapes = allocated[ad.getSymbol().getRootReference().str() + path];
          if (shape) shapes.push_back(shape);
        }
        return;
      }
    }
  };
  module.walk([&](fir::StoreOp st) {
    auto embox = st.getValue().getDefiningOp<fir::EmboxOp>();
    if (embox && embox.getMemref().getDefiningOp<fir::AllocMemOp>()) record(st.getMemref(), embox.getShape());
  });
  module.walk([&](fir::CallOp call) {
    auto callee = call.getCallee();
    if (!callee || call.getArgs().empty()) return;
    llvm::StringRef const name = callee->getRootReference().getValue();
    if (isAllocationRuntimeCall(name) && !name.contains("Deallocate")) record(call.getArgs()[0], {});
  });
  module.walk([&](hlfir::AssignOp assign) {
    if (assign.getRealloc()) record(assign.getLhs(), {});
  });
  return allocated;
}

namespace {

// Text after the last ``E`` of a mangled name, the whole name without one.
std::string entityName(const std::string& uniq) {
  auto const p = uniq.rfind('E');
  return p != std::string::npos ? uniq.substr(p + 1) : uniq;
}

// Intrinsics the bridge renders as bare Python tokens: a user variable of the same name would be rewritten by
// ``emit_tasklet``'s token regex and corrupt the call.
const std::set<std::string>& kRejectedIntrinsicNames() {
  static const std::set<std::string> v = {
      // Reductions emit as binary chain or builtin call:
      "min",
      "max",
      "sum",
      "product",
      "minval",
      "maxval",
      // Math.* intrinsics emit as bare Python function call:
      "sin",
      "cos",
      "tan",
      "asin",
      "acos",
      "atan",
      "atan2",
      "sinh",
      "cosh",
      "tanh",
      "exp",
      "log",
      "log10",
      "sqrt",
      "abs",
      "floor",
      "ceil",
      "erf",
      "erfc",
  };
  return v;
}

// Built-in SymPy constants: ``pi = pi + 1`` on an interstate edge would parse ``pi`` as the constant, so locals are
// renamed ``fortran_<short>``. Not listed on purpose: ``i`` (renaming breaks DaCe loop-iterator symbols), ``im``/``re``
// and ``test``/``doctest`` (handled by the Python shield).
const std::set<std::string>& kSympyReservedNames() {
  static const std::set<std::string> v = {
      "e",    // sympy.E -- Euler's number
      "pi",   // sympy.pi
      "oo",   // sympy.oo -- positive infinity
      "zoo",  // sympy.zoo -- complex infinity
      "nan",  // sympy.nan
      "s",    // sympy.S -- singleton registry
  };
  return v;
}

// Names a Python expression reads as an operator or a statement (``in``, ``is``, ``lambda``, ``from``). The builder
// keeps the Fortran name of a dummy by the prefix ``program_`` (builder/names.py).
const std::set<std::string>& kPythonKeywords() {
  static const std::set<std::string> v = {
      "and",      "as",     "assert",  "async", "await", "break",  "class", "continue", "def",  "del",   "elif",
      "else",     "except", "finally", "for",   "from",  "global", "if",    "import",   "in",   "is",    "lambda",
      "nonlocal", "not",    "or",      "pass",  "raise", "return", "try",   "while",    "with", "yield",
  };
  return v;
}

// A local that shadows an intrinsic is renamed ``var_<short>``, one that shadows a SymPy constant ``fortran_<short>``.
// A dummy is on the SDFG signature: an intrinsic collision is rejected, a SymPy one is left to the Python shield
// (``RESERVED_DACE_NAMES``). A Python keyword is renamed in both cases. Inlining aliases are skipped, they resolve to
// their original.
void rejectOrRenameReservedShortNames(mlir::ModuleOp module) {
  const auto& rejected = kRejectedIntrinsicNames();
  const auto& sympyReserved = kSympyReservedNames();
  std::set<std::string> hardHits;

  module.walk([&](hlfir::DeclareOp decl) {
    if (asAssumedShapeAlias(decl)) return;
    auto un = decl.getUniqName().str();
    std::string const shortName = entityName(un);
    if (shortName.empty()) return;
    std::string lower;
    lower.reserve(shortName.size());
    for (char const c : shortName) lower.push_back(static_cast<char>(std::tolower(c)));
    // A dummy has an intent or VALUE: callers bind it by name, so it is never renamed.
    bool const isDummy = hasFortranAttr(
        decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::intent_in | fir::FortranVariableFlagsEnum::intent_out |
                                    fir::FortranVariableFlagsEnum::intent_inout | fir::FortranVariableFlagsEnum::value);
    if (llvm::StringRef rest(lower); rest.consume_front("program_") && kPythonKeywords().count(rest.str()))
      throw std::runtime_error("the variable \"" + shortName + "\" has the name the bridge gives a dummy \"" +
                               rest.str() + "\", which is unsupported: rename it");
    if (rejected.count(lower)) {
      // Flang declares the name only when it is used as a variable, and the override rewrites only references through
      // this declare, so real ``max(...)`` calls are unaffected.
      if (isDummy) {
        hardHits.insert(lower + " (mangled: " + un + ")");
        return;
      }
      setReservedNamePrefix(un, "var_");
      return;
    }
    if (kPythonKeywords().count(lower)) {
      setReservedNamePrefix(un, isDummy ? "program_" : "fortran_");
      return;
    }
    if (sympyReserved.count(lower)) {
      if (isDummy) return;
      setReservedNamePrefix(un, "fortran_");
    }
  });
  if (!hardHits.empty()) {
    std::string msg =
        "Fortran variable name(s) collide with bridge-rendered "
        "intrinsics; rename to disambiguate. Offending names: ";
    bool first = true;
    for (auto& h : hardHits) {
      if (!first) msg += ", ";
      msg += h;
      first = false;
    }
    throw std::runtime_error(msg);
  }
}

// Multi-callsite ``_call<idx>`` rename and friends. Mutates the IR, idempotent. Shared by extractVariables and
// extractAST so both see the same names.
void runMultiCallsiteDisambiguation(mlir::ModuleOp module) {
  // The peel set must cover everything the section-alias recogniser walks. A dummy it turns into a ``section_alias``
  // but this walk misses keeps one uniq_name across inlined clones, which collapse in ``builder.arrays``: clones bound
  // to different sources (ICON ``grad_norm_psi_e``) silently lose writes.
  auto leadsToDesignate = [](mlir::Value v) -> bool {
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return false;
      if (mlir::isa<hlfir::DesignateOp>(d)) return true;
      v = boxOperand(d);
    }
    return false;
  };
  llvm::StringMap<llvm::SmallVector<hlfir::DeclareOp, 4>> byUniq;
  module.walk([&](hlfir::DeclareOp op) {
    auto* fn = op->getParentOfType<mlir::func::FuncOp>().getOperation();
    if (auto f = mlir::dyn_cast_or_null<mlir::func::FuncOp>(fn))
      if (f.isPrivate()) return;
    if (!op.getDummyScope()) return;
    if (!leadsToDesignate(op.getMemref())) return;
    byUniq[op.getUniqName()].push_back(op);
  });
  for (auto& kv : byUniq) {
    auto& group = kv.second;
    if (group.size() < 2) continue;
    llvm::SmallPtrSet<mlir::Operation*, 4> scopes;
    for (auto op : group)
      if (auto ds = op.getDummyScope().getDefiningOp()) scopes.insert(ds);
    if (scopes.size() < 2) continue;
    unsigned idx = 0;
    for (auto op : group) {
      auto un = op.getUniqName().str();
      std::string const newUniq = un + "_call" + std::to_string(idx++);
      op->setAttr("uniq_name", mlir::StringAttr::get(op.getContext(), newUniq));
    }
  }

  // A clone that reinterprets its actual's rank (``b(ldb, *)`` bound to ``ps(nkb, npol, m)``) has no designate, so it
  // still shares the uniq_name. A sibling that only aliases its actual names that uniq_name after the actual, turning
  // the actual into a view of ``ps`` (QE h_psi ``hpsi``). Give each reinterpreting clone its own name.
  auto reinterpretsRank = [&](hlfir::DeclareOp op) -> bool {
    mlir::Value v = op.getMemref();
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return false;
      if (auto src = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        int const srcRank = arrayRankOf(src.getResult(0));
        return srcRank > 0 && srcRank != arrayRankOf(op.getResult(0));
      }
      v = boxOperand(d);
    }
    return false;
  };
  llvm::StringMap<llvm::SmallVector<hlfir::DeclareOp, 4>> clonesByUniq;
  module.walk([&](hlfir::DeclareOp op) {
    auto* fn = op->getParentOfType<mlir::func::FuncOp>().getOperation();
    if (auto f = mlir::dyn_cast_or_null<mlir::func::FuncOp>(fn))
      if (f.isPrivate()) return;
    if (op.getDummyScope()) clonesByUniq[op.getUniqName()].push_back(op);
  });
  for (auto& kv : clonesByUniq) {
    if (kv.second.size() < 2) continue;
    // An aliasing clone maps the shared uniq_name to its actual (setAliasRoot), so a sibling with storage of its own
    // (ICON
    // ``recv2_dp``) would take that name: rename it too. An absent one (fir.absent) has no storage and keeps it.
    bool const anyAlias = llvm::any_of(kv.second, [](hlfir::DeclareOp op) { return bool(asAssumedShapeAlias(op)); });
    unsigned idx = 0;
    unsigned own = 0;
    for (auto op : kv.second) {
      if (reinterpretsRank(op)) {
        std::string const newUniq = op.getUniqName().str() + "_rank" + std::to_string(idx++);
        op->setAttr("uniq_name", mlir::StringAttr::get(op.getContext(), newUniq));
      } else if (anyAlias && !asAssumedShapeAlias(op) && !op.getMemref().getDefiningOp<fir::AbsentOp>()) {
        std::string const newUniq = op.getUniqName().str() + "_own" + std::to_string(own++);
        op->setAttr("uniq_name", mlir::StringAttr::get(op.getContext(), newUniq));
      }
    }
  }

  // Inlined callee LOCALS also share one uniq_name per call site (no dummy_scope, not sections), and name-keying
  // collapses them onto one SDFG scalar (CLOUDSC ``zbeta``: every ZPOW read the last pow). Suffix every copy but the
  // first
  // ``_inl<n>``, which keeps a re-run idempotent.
  auto tracesToLocalAlloca = [](mlir::Value v) -> mlir::Operation* {
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return nullptr;
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
        continue;
      }
      if (mlir::isa<fir::AllocaOp>(d)) return d;
      return nullptr;
    }
    return nullptr;
  };
  // Alloc sites are found by the allocmem's ``<declUniqName>.alloc``, so it is renamed with its declare, else the other
  // copies get no extent assignment and overrun their buffer.
  auto renameAllocSitesOf = [](hlfir::DeclareOp decl, const std::string& newUniq) {
    for (auto* user : decl.getResult(0).getUsers()) {
      auto store = mlir::dyn_cast<fir::StoreOp>(user);
      if (!store || store.getMemref() != decl.getResult(0)) continue;
      auto embox = mlir::dyn_cast_or_null<fir::EmboxOp>(store.getValue().getDefiningOp());
      if (!embox) continue;
      auto am = mlir::dyn_cast_or_null<fir::AllocMemOp>(embox.getMemref().getDefiningOp());
      if (!am) continue;  // embox of zero_bits (empty-init store) has no allocmem
      auto un = am.getUniqName();
      if (!un || !un->ends_with(".alloc")) continue;
      am->setAttr("uniq_name", mlir::StringAttr::get(am.getContext(), newUniq + ".alloc"));
    }
  };
  llvm::StringMap<llvm::SmallVector<hlfir::DeclareOp, 4>> localByUniq;
  module.walk([&](hlfir::DeclareOp op) {
    auto fn = op->getParentOfType<mlir::func::FuncOp>();
    if (fn && fn.isPrivate()) return;
    if (op.getDummyScope()) return;  // dummies handled above
    if (!tracesToLocalAlloca(op.getMemref())) return;
    localByUniq[op.getUniqName()].push_back(op);
  });
  for (auto& kv : localByUniq) {
    auto& group = kv.second;
    if (group.size() < 2) continue;
    // Genuine inline duplication only: the copies must have DISTINCT backing allocas
    // (one variable declared once shares a single alloca and must not be split).
    llvm::SmallPtrSet<mlir::Operation*, 4> allocas;
    for (auto op : group) allocas.insert(tracesToLocalAlloca(op.getMemref()));
    if (allocas.size() < 2) continue;
    unsigned idx = 0;
    for (auto op : group) {
      unsigned const n = idx++;
      if (n == 0) continue;  // first keeps the bare name
      auto un = op.getUniqName().str();
      auto renamed = un + "_inl" + std::to_string(n);
      op->setAttr("uniq_name", mlir::StringAttr::get(op.getContext(), renamed));
      renameAllocSitesOf(op, renamed);
    }
  }
}

// Collision set for ``extractName``: walks hlfir and fir declares, and resolves inlining aliases to their root so they
// do not count as a second scope.
void buildCollisionSet(mlir::ModuleOp module, const std::string& entryScope) {
  std::map<std::string, std::set<std::string>> shortToScopes;
  std::set<std::string> optionalCalleeShorts;
  // A module global has no F scope and keeps its bare name; it still counts as a scope of its own, so an inlined
  // callee's same-named local (QE grid_set's ``g(3)`` vs gvect's ``g(:, :)``) is qualified instead of merged into it.
  auto record = [&](mlir::Operation* /*op*/, llvm::StringRef uniq) {
    std::string const un = uniq.str();
    if (un.rfind("_QM", 0) != 0 && getFScope(un).empty()) return;
    std::string const scope = getFScope(un);
    std::string const shortName = entityName(un);
    if (shortName.empty()) return;
    shortToScopes[shortName].insert(scope);
  };
  module.walk([&](hlfir::DeclareOp decl) {
    // An alias never becomes an SDFG variable: ``extractName`` resolves its uniq_name through its root, including later
    // renames of the root (ast/ calls it directly on aliases).
    if (auto root = asAssumedShapeAlias(decl)) {
      while (auto outer = asAssumedShapeAlias(root)) root = outer;
      setAliasRoot(decl.getUniqName().str(), root.getUniqName().str());
      return;
    }

    // An inlined callee's OPTIONAL dummy that was not passed is dead (``fir.is_present`` folds), and counting it would
    // qualify the caller's same-named dummy into a spurious signature variable.
    if (hasFortranAttr(decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::optional)) {
      std::string const declScope = getFScope(decl.getUniqName().str());
      if (!declScope.empty() && declScope != entryScope) {
        std::string const un = decl.getUniqName().str();
        bool const isArray =
            mlir::isa<fir::SequenceType>(fir::unwrapPassByRefType(fir::unwrapRefType(decl.getResult(0).getType())));
        if (auto p = un.rfind('E'); isArray && p != std::string::npos) optionalCalleeShorts.insert(un.substr(p + 1));
        return;
      }
    }
    record(decl, decl.getUniqName());
  });
  module.walk([&](fir::DeclareOp decl) {
    // traceToDecl also resolves ``fir.declare``.
    record(decl, decl.getUniqName());
  });
  std::set<std::string> collisions;
  for (auto& kv : shortToScopes) {
    if (kv.second.size() >= 2) collisions.insert(kv.first);
  }
  // An inlined callee's optional ARRAY dummy naming an entry declare is still a different variable: unqualified, an
  // absent one merged with the entry's (QE ``becpsi_r`` vs the flattened ``becpsi % r``).
  for (auto const& shortName : optionalCalleeShorts) {
    auto it = shortToScopes.find(shortName);
    if (it != shortToScopes.end() && it->second.count(entryScope)) collisions.insert(shortName);
  }

  // A record that stays a record names members ``<base>_<member>`` without a declare, so a local of that name (QE
  // ``becp_r = becp % r``) became the same container. Signature names stay, the local is renamed: scope-qualified, or
  // by override in the entry scope.
  std::set<std::string> memberNames;
  std::function<void(fir::RecordType, const std::string&, int)> addMembers = [&](fir::RecordType rec,
                                                                                 const std::string& prefix, int depth) {
    for (auto& [member, memberTy] : rec.getTypeList()) {
      std::string const flat = prefix + "_" + member;
      memberNames.insert(flat);
      auto nested = mlir::dyn_cast<fir::RecordType>(fir::unwrapSequenceType(fir::unwrapPassByRefType(memberTy)));
      if (nested && depth < 8) addMembers(nested, flat, depth + 1);
    }
  };
  module.walk([&](hlfir::DeclareOp decl) {
    std::string const un = decl.getUniqName().str();
    if (!getFScope(un).empty()) return;  // module globals only
    auto rec =
        mlir::dyn_cast<fir::RecordType>(fir::unwrapSequenceType(fir::unwrapPassByRefType(decl.getResult(0).getType())));
    auto const p = un.rfind('E');
    if (rec && p != std::string::npos) addMembers(rec, un.substr(p + 1), 0);
  });
  if (!memberNames.empty()) {
    module.walk([&](hlfir::DeclareOp decl) {
      std::string const un = decl.getUniqName().str();
      std::string const scope = getFScope(un);
      auto const p = un.rfind('E');
      if (scope.empty() || p == std::string::npos || !memberNames.count(un.substr(p + 1))) return;
      if (scope != entryScope)
        collisions.insert(un.substr(p + 1));
      else if (!decl.getDummyScope())
        setManglingOverride(un, scope + "_" + un.substr(p + 1));
    });
  }
  setShortNameCollisions(collisions);
}

}  // namespace

void prepareExtractionState(mlir::ModuleOp module, const std::string& entry_symbol) {
  // Clear thread-locals first: traceToDecl reads them before the AST walk.
  clearManglingOverrides();
  clearAllocAliases();

  // First, so its error is the one reported and the overrides exist before any extractName.
  rejectOrRenameReservedShortNames(module);

  // Local EQUIVALENCE lowers to declares on one byte buffer. Separate arrays would lose writes through one member, so
  // used members are refused.
  module.walk([&](hlfir::DeclareOp decl) {
    auto cv = decl.getMemref().getDefiningOp<fir::ConvertOp>();
    auto co = cv ? cv.getValue().getDefiningOp<fir::CoordinateOp>() : nullptr;
    if (co && co.getRef().getDefiningOp<fir::AllocaOp>() && !decl->use_empty())
      throw std::runtime_error("EQUIVALENCE is not supported: " + extractName(decl.getUniqName().str()) +
                               " shares storage with another variable");
  });

  // Inlined copies of a POINTER-rebind local share one uniq_name but can rebind to different targets (``send_ptr =>
  // recv``), and name-keyed maps would link every read to one copy's source. Suffix 2nd+ copies ``_pv<N>`` on the op
  // (the override map is keyed by the shared name). Idempotent and stable across extraction passes.
  {
    llvm::StringMap<int> pvSeen;
    module.walk([&](hlfir::DeclareOp dc) {
      if (!dc->hasAttr("hlfir_bridge.pointer_view") && !dc->hasAttr("hlfir_bridge.pointer_view_scalar") &&
          !dc->hasAttr("hlfir_bridge.bounds_remap_view"))
        return;
      auto const un = dc.getUniqName().str();
      int const n = pvSeen[un]++;
      if (n == 0) return;
      dc.setUniqNameAttr(mlir::StringAttr::get(dc->getContext(), un + "_pv" + std::to_string(n)));
    });
  }

  // Prefer the user's entry name: passes may rename the public func, while declares keep the original F-scope.
  std::string entryScope;
  if (!entry_symbol.empty()) {
    auto pPos = entry_symbol.rfind('P');
    if (pPos != std::string::npos) entryScope = entry_symbol.substr(pPos + 1);
  } else {
    for (auto fn : module.getOps<mlir::func::FuncOp>()) {
      if (fn.isPrivate()) continue;
      auto sn = fn.getSymName().str();
      auto pPos = sn.rfind('P');
      if (pPos == std::string::npos) continue;
      entryScope = sn.substr(pPos + 1);
      break;
    }
  }
  setEntryScope(entryScope);

  // Rename before the collision walk, which must see the new names.
  runMultiCallsiteDisambiguation(module);

  buildCollisionSet(module, entryScope);
}

/// True iff a declare's memref is storage (block argument, allocation, global or nothing), not an inlining alias.
static bool isRootStorage(mlir::Value mem) {
  auto* md = mem.getDefiningOp();
  return !md || mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp, fir::ZeroOp>(md);
}

/// The ROOT ``hlfir.declare`` of a memref chain (memref is storage, not an inlined alias), whose lower bounds describe
/// the indexed array.
static hlfir::DeclareOp rootDeclareOf(mlir::Value v) {
  hlfir::DeclareOp last;
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    v = peelBoxReinterpret(v);
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      last = dc;
      mlir::Value const mem = dc.getMemref();
      if (isRootStorage(mem)) return dc;
      v = mem;
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      v = dg.getMemref();
      continue;
    }
    break;
  }
  return last;
}

/// The declare of the array that the bridge names for ``memref``: a dummy that reinterprets its actual (``x(0:)`` bound
/// to ``a(n, m)``) has a rank and bounds of its own, which the root does not.
static hlfir::DeclareOp sourceDeclareOf(mlir::Value memref) {
  std::string const name = traceToDecl(memref);
  mlir::Value v = memref;
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    v = peelBoxReinterpret(v);
    auto dc = v.getDefiningOp<hlfir::DeclareOp>();
    if (!dc) break;
    auto storage = aliasedStorage(dc);
    if (extractName(storage.getUniqName().str()) == name) return storage;
    v = storage.getMemref();
  }
  return rootDeclareOf(memref);
}

/// Number of source DIMS a designate selects (a triplet subscript is one dim,
/// though it carries three operands).
static size_t designateDimCount(hlfir::DesignateOp dg) {
  auto const trips = dg.getIsTriplet();
  return trips.empty() ? dg.getIndices().size() : static_cast<size_t>(trips.size());
}

/// Lower bounds of the ROOT declare behind ``sec``'s memref, empty for a deferred shape.
static std::vector<std::string> sourceRootLowerBounds(hlfir::DesignateOp sec, std::vector<ValueSymbol>* valueSymbols) {
  hlfir::DeclareOp srcDecl = sourceDeclareOf(sec.getMemref());
  if (!srcDecl) return {};
  // An inlined assumed-shape dummy starts at 1. That of the entry starts where its caller says.
  bool const later = hasFortranAttr(
      srcDecl.getFortranAttrs(), fir::FortranVariableFlagsEnum::allocatable | fir::FortranVariableFlagsEnum::pointer);
  if (!srcDecl.getShape() && !later && srcDecl.getDummyScope() && srcDecl.getMemref().getDefiningOp())
    return std::vector<std::string>(arrayRankOf(srcDecl.getResult(0)), "1");
  return resolveLowerBounds(srcDecl, valueSymbols);
}

/// Offset term per source dim of ``sec`` (``offset_<src>_d<i>``, "" when the bound is proved 1). Bounds come from the
/// component shape for a struct member, else from the root declare. An unknown bound proves nothing and keeps its
/// offset symbol bindable (#26). ``leadingDims`` shifts past the record dims of a flat AoS companion.
static std::vector<std::string> sourceOffsetTerms(hlfir::DesignateOp sec, std::vector<ValueSymbol>* valueSymbols,
                                                  size_t rank, size_t leadingDims = 0) {
  std::vector<std::string> out;
  std::string const srcName = traceToDecl(sec.getMemref());
  if (srcName.empty()) return out;
  auto const memberLbs = renderShapeLowerBounds(sec.getComponentShape(), valueSymbols);
  auto const rootLbs = sourceRootLowerBounds(sec, valueSymbols);
  for (size_t d = 0; d < rank; ++d) {
    std::string lb;
    if (d < memberLbs.size())
      lb = memberLbs[d];
    else if (leadingDims + d < rootLbs.size())
      lb = rootLbs[leadingDims + d];
    if (lb == "1") {
      out.emplace_back();
      continue;
    }
    out.push_back("offset_" + srcName + "_d" + std::to_string(leadingDims + d));
  }
  return out;
}

/// Section bound as text: integer literal, loaded scalar's name or extent expression, "" if unrenderable.
static std::string renderSectionBound(mlir::Value v) {
  if (auto c = traceConstInt(v)) return std::to_string(*c);
  mlir::Value cur = v;
  for (int i = 0; i < limits::kSsaBackWalkDepth && cur; ++i) {
    auto* d = cur.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      cur = cv.getValue();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d))
      if (std::string const n = traceToDecl(ld.getMemref()); !n.empty()) return n;
    if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d))
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
    break;
  }
  return traceExtentExpr(v);
}

// Per-dim 0-based DaCe subset of a designate section (``"lo-1:hi[:stride]"``, ``"k-1"``), offset by
// ``sourceOffsets`` when given. Empty when a scalar subscript does not render.
// NOLINTNEXTLINE(misc-use-internal-linkage): used cross-TU (forward-declared + called in dispatch.cpp).
std::vector<std::string> renderDesignateSubsetStrings(hlfir::DesignateOp sec,
                                                      llvm::ArrayRef<std::string> sourceOffsets) {
  auto triplets = sec.getIsTriplet();
  auto secIdx = sec.getIndices();
  std::vector<std::string> subset;
  if (triplets.empty()) return subset;
  // Triplet extents from the section's shape, for a full ``:`` dim whose box bounds do not render (ALLOCATABLE/POINTER
  // parent): without them a bounds-remap view would link the whole parent.
  llvm::SmallVector<mlir::Value, 4> shapeExtents;
  if (mlir::Value const shp = sec.getShape()) {
    auto* sd = shp.getDefiningOp();
    if (auto so = mlir::dyn_cast_or_null<fir::ShapeOp>(sd)) {
      shapeExtents.assign(so.getExtents().begin(), so.getExtents().end());
    } else if (auto sso = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(sd)) {
      auto pr = sso.getPairs();
      for (size_t i = 1; i < pr.size(); i += 2) shapeExtents.push_back(pr[i]);
    }
  }
  unsigned cursor = 0;
  unsigned dim = 0;         // source dim index (triplet or scalar)
  unsigned tripCursor = 0;  // index into shapeExtents (triplet dims only)
  auto offsetAt = [&](unsigned d) -> std::string {
    if (d < sourceOffsets.size()) return sourceOffsets[d];
    // A partially-known offset vector must never silently bake 1 for the
    // remaining dims -- refuse loudly instead.
    if (!sourceOffsets.empty())
      throw std::runtime_error("bounds-remap source has fewer offset terms than the designate's dim count");
    return std::string();
  };
  for (bool const triplet : triplets) {
    if (triplet && cursor + 2 < secIdx.size()) {
      std::string const lo = renderSectionBound(secIdx[cursor]);
      std::string const hi = renderSectionBound(secIdx[cursor + 1]);
      std::string const st = renderSectionBound(secIdx[cursor + 2]);
      auto loC = traceConstInt(secIdx[cursor]);
      auto hiC = traceConstInt(secIdx[cursor + 1]);
      auto stC = traceConstInt(secIdx[cursor + 2]);
      bool const reverse = stC && *stC < 0;
      if (lo.empty() || hi.empty()) {
        // Unrenderable full dim: use the shape extent, else a ":" marker the consumer resolves against the parent's
        // shape.
        std::string const ext =
            (tripCursor < shapeExtents.size()) ? renderSectionBound(shapeExtents[tripCursor]) : std::string();
        subset.push_back(ext.empty() ? std::string(":") : ("0:" + ext));
        cursor += 3;
        ++tripCursor;
        ++dim;
        continue;
      }
      std::string const off = offsetAt(dim);
      std::string s;
      if (!off.empty()) {
        s = "(" + lo + ")-" + off + ":(" + hi + ")-" + off + (reverse ? "-1" : "+1");
      } else {
        s = loC ? std::to_string(*loC - 1) : ("(" + lo + ")-1");
        if (reverse)
          s += ":" + (hiC ? std::to_string(*hiC - 2) : ("(" + hi + ")-2"));
        else
          s += ":" + hi;
      }
      if (!st.empty() && st != "1" && (!stC || *stC != 1)) s += ":" + st;
      subset.push_back(std::move(s));
      cursor += 3;
      ++tripCursor;
      ++dim;
    } else if (!triplet && cursor < secIdx.size()) {
      auto kC = traceConstInt(secIdx[cursor]);
      std::string const k = renderSectionBound(secIdx[cursor]);
      if (k.empty()) return {};
      std::string const off = offsetAt(dim);
      if (!off.empty())
        subset.push_back("(" + k + ")-" + off);
      else
        subset.push_back(kC ? std::to_string(*kC - 1) : ("(" + k + ")-1"));
      cursor += 1;
      ++dim;
    } else {
      return {};
    }
  }
  return subset;
}

/// A remap extent as a product of constants and scalar names, "" otherwise. ``unclamp`` also looks through flang's
/// ``select(x > 0, x, 0)``.
static std::string renderRemapExtent(mlir::Value v, bool unclamp) {
  for (int hops = 0; v && hops < 8; ++hops) {
    auto* d = v.getDefiningOp();
    if (!d) return "";
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
      return "";
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) return traceToDecl(ld.getMemref());
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(d); sel && unclamp) {
      v = nonnegativeExtent(sel);
      continue;
    }
    if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(d)) {
      std::string const lhs = renderRemapExtent(mul.getLhs(), unclamp);
      std::string const rhs = renderRemapExtent(mul.getRhs(), unclamp);
      return lhs.empty() || rhs.empty() ? "" : lhs + "*" + rhs;
    }
    return "";
  }
  return "";
}

/// The pointer's own lower bounds from a shape_shift's (lb, extent) pairs, so memlets subtract the real remap lb.
static std::vector<std::string> remapLowerBounds(mlir::OperandRange pairs, bool unclamp) {
  std::vector<std::string> lbs;
  for (size_t i = 0; i < pairs.size(); i += 2) {
    std::string e = renderRemapExtent(pairs[i], unclamp);
    // An unrendered lb "?" would be baked as 1.
    if (e.empty()) e = traceExtentExpr(pairs[i]);
    lbs.push_back(e.empty() ? std::string("?") : e);
  }
  return lbs;
}

/// Records on ``v`` the root declare a rebound pointer's ``parent`` value comes from, and the outermost section on the
/// way. ``throughBoxes`` also walks fir.rebox / fir.embox.
static void traceRemapSource(mlir::Value parent, bool throughBoxes, std::vector<ValueSymbol>* valueSymbols,
                             VarInfo& v) {
  for (int hops = 0; parent && hops < 16; ++hops) {
    auto* pd = parent.getDefiningOp();
    if (!pd) break;
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(pd)) {
      // An inlined dummy's name has no descriptor (``exchange_data_r3d`` ``recv``): stop only at root storage.
      if (mlir::Value const mem = dc.getMemref(); mem && !isRootStorage(mem)) {
        parent = mem;
        continue;
      }
      v.bounds_remap_source = extractName(dc.getUniqName().str());
      v.bounds_remap_view = !v.bounds_remap_source.empty();
      break;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(pd)) {
      // ALLOCATABLE / POINTER parent: its section reads a loaded box. Stopping here would lower the rebind as a scalar
      // copy.
      parent = ld.getMemref();
    } else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(pd)) {
      parent = cv.getValue();
    } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(pd)) {
      // The outermost designate is the source section: the view links that slab, with its offset.
      if (v.bounds_remap_source_subset.empty())
        v.bounds_remap_source_subset =
            renderDesignateSubsetStrings(dg, sourceOffsetTerms(dg, valueSymbols, designateDimCount(dg)));
      parent = dg.getMemref();
    } else if (auto rb = mlir::dyn_cast<fir::ReboxOp>(pd); rb && throughBoxes) {
      parent = rb.getBox();
    } else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(pd); eb && throughBoxes) {
      parent = eb.getMemref();
    } else {
      break;
    }
  }
}

/// Renames a dummy whose short name equals its view source's to ``<scope>_<name>``, for the AST walk too.
static void scopeQualify(VarInfo& v) {
  auto const eP = v.mangled_name.rfind('E');
  auto const fP = v.mangled_name.rfind('F', eP);
  if (eP == std::string::npos || fP == std::string::npos || fP + 1 >= eP) return;
  v.fortran_name = v.mangled_name.substr(fP + 1, eP - fP - 1) + "_" + v.fortran_name;
  setManglingOverride(v.mangled_name, v.fortran_name);
}

/// Declared intent of a dummy, "" without one.
static std::string intentOf(std::optional<fir::FortranVariableFlagsEnum> attrs) {
  if (hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::intent_inout)) return "inout";
  if (hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::intent_in)) return "in";
  if (hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::intent_out)) return "out";
  return "";
}

/// A rank-0 ``symbol``-role VarInfo for a name that has no declare.
static VarInfo symbolVar(const std::string& name, const std::string& mangled, const std::string& dtype,
                         const std::string& intent) {
  VarInfo v;
  v.fortran_name = name;
  v.mangled_name = mangled;
  v.dtype = dtype;
  v.intent = intent;
  v.role = "symbol";
  return v;
}

std::vector<VarInfo> extractVariables(mlir::ModuleOp module, std::vector<ValueSymbol>* value_symbols,
                                      const std::string& entry_symbol) {
  // Shared with extractAST so the two cannot drift.
  prepareExtractionState(module, entry_symbol);
  // This walk defines caller-owned storage for the extractAST that follows; prepareExtractionState is shared with
  // extractAST and must not clear it there.
  clearCallerOwnedAllocatables();

  std::vector<VarInfo> vars;

  // Indices built once: per-variable module walks are O(variables x module). Extraction does not mutate the IR.
  const AllocSitesIndex allocIdx = buildAllocSitesIndex(module);
  const std::set<std::string> writtenGlobals = buildWrittenGlobals(module);
  const std::set<std::string> callScopedGlobals = buildCallScopedGlobals(module);
  const auto allocatedMembers = buildAllocatedMembers(module);
  const std::set<std::string> allocatedReaderNames = buildAllocatedReaderNames(module);
  // Declares deallocated then allocated again: their extent belongs to the caller, not to the re-ALLOCATE.
  const std::set<std::string> reallocatedNames = buildReallocatedNames(module);

  // Pass 1: collect declares. Inlining aliases are skipped: registering them would give DaCe two arrays over one
  // buffer.
  std::vector<hlfir::DeclareOp> decls;
  module.walk([&](hlfir::DeclareOp op) {
    // Private functions are inlined leftovers whose dummies would surface as phantom program args.
    auto* parentOp = op->getParentOfType<mlir::func::FuncOp>().getOperation();
    if (auto fn = mlir::dyn_cast_or_null<mlir::func::FuncOp>(parentOp))
      if (fn.isPrivate()) return;
    if (asAssumedShapeAlias(op)) return;
    // Array-constructor temporaries are lowered per element in dispatch.cpp, and DaCe rejects the dotted name.
    if (op.getUniqName().str().find(".tmp.") != std::string::npos) return;
    // Type-info metadata (``.n.``, ``.b.``, ``.di.``): not user variables, dotted names break DaCe.
    {
      auto un = op.getUniqName().str();
      auto p = un.rfind('E');
      llvm::StringRef const tail =
          (p != std::string::npos) ? llvm::StringRef(un).drop_front(p + 1) : llvm::StringRef(un);
      if (tail.starts_with(".n.") || tail.starts_with(".b.") || tail.starts_with(".di.") || tail.starts_with(".dt."))
        return;
    }
    // Drop unused SCALAR dummies (``hlfir-default-intent`` gives all of them an intent, so intent cannot decide).
    // Arrays stay: they may be the only carrier of another dummy's shape symbols.
    auto resTy = peelTypeLayers(op.getResult(0).getType());
    bool const isArrayLike = mlir::isa<fir::SequenceType>(resTy);
    if (op.getDummyScope() && !isArrayLike && op.getResult(0).use_empty() && op.getResult(1).use_empty()) {
      return;
    }
    decls.push_back(op);
  });

  // Pass 2a: DO induction variables are always symbols.
  std::set<std::string> symbolNames;
  module.walk([&](fir::DoLoopOp lp) {
    auto n = traceLoopIter(lp);
    if (!n.empty()) symbolNames.insert(n);
  });

  // Pass 2b: shape symbols and do-loop bounds. A lower bound left scalar gives an int*/int64_t mismatch in codegen.
  for (auto& op : decls) {
    for (auto& s : resolveShapeSyms(op)) {
      if (s == "?") continue;
      // An expression is not a name: its leaves are collected from the SSA chain below.
      if (s.find_first_of("+-*/()") == std::string::npos) symbolNames.insert(s);
    }
    auto si = classifyShapeOperand(op.getShape());
    for (auto ext : si.extents) collectExtentExprScalars(ext, symbolNames);
    for (auto lb : si.lbs) collectExtentExprScalars(lb, symbolNames);
  }
  module.walk([&](fir::DoLoopOp lp) {
    auto ub = traceToDecl(lp.getUpperBound());
    if (!ub.empty()) symbolNames.insert(ub);
    auto lb = traceToDecl(lp.getLowerBound());
    if (!lb.empty()) symbolNames.insert(lb);
  });
  // ALLOCATE extents are symbols even when nothing else uses them (``allocate(s%w(n))``), and so are the scalars
  // of the lower bounds.
  module.walk([&](fir::AllocMemOp am) {
    for (auto lb : classifyShapeOperand(allocSiteShape(am)).lbs) collectExtentExprScalars(lb, symbolNames);
    for (auto sz : am.getShape()) {
      auto n = traceToDecl(sz);
      if (!n.empty()) symbolNames.insert(n);
    }
  });

  // Pass 2c: scalars used as array indices, also covers DO WHILE / EXIT loops that have no fir.do_loop.
  module.walk([&](hlfir::DesignateOp dg) {
    auto operands = dg.getIndices();
    auto triplets = dg.getIsTriplet();
    if (triplets.empty()) {
      // Recurse so leaves behind arithmetic (``a(base + jh)``) are promoted.
      for (auto idx : operands) collectIntegerScalarReads(idx, symbolNames);
      return;
    }
    // A triplet consumes (lb, ub, step). lb and ub feed gather-temp extent expressions.
    unsigned cursor = 0;
    for (bool const triplet : triplets) {
      if (triplet) {
        for (unsigned k = 0; k < 2 && cursor + k < operands.size(); ++k)
          collectIntegerScalarReads(operands[cursor + k], symbolNames);
        cursor += 3;
      } else {
        if (cursor < operands.size()) collectIntegerScalarReads(operands[cursor], symbolNames);
        cursor += 1;
      }
    }
  });

  // Pass 2d: condition scalars, else ``DO WHILE (i < n)`` reads only the zero-init.
  module.walk([&](mlir::scf::IfOp ifOp) { collectIntegerScalarReads(ifOp.getCondition(), symbolNames); });
  module.walk([&](fir::IfOp ifOp) { collectIntegerScalarReads(ifOp.getCondition(), symbolNames); });
  module.walk([&](mlir::scf::ConditionOp condOp) { collectIntegerScalarReads(condOp.getCondition(), symbolNames); });

  // Designates per declare their memref chain reaches, through inlined-callee aliases and nested designates.
  llvm::DenseMap<mlir::Operation*, llvm::SmallVector<hlfir::DesignateOp, 4>> designatesByDecl;
  module.walk([&](hlfir::DesignateOp dg) {
    mlir::Value v = dg.getMemref();
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      v = peelBoxReinterpret(v);  // shared storage-transparent peel
      auto* d = v.getDefiningOp();
      if (!d) break;
      if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        designatesByDecl[dc.getOperation()].push_back(dg);
        v = dc.getMemref();
        continue;
      }
      if (auto inner = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
        v = inner.getMemref();
        continue;
      }
      break;
    }
  });

  // Pass 3: one VarInfo per declare. groupAllocSites is memoised by name, which inlined copies share.
  std::map<std::string, std::vector<std::vector<fir::AllocMemOp>>> groupCache;
  for (auto& op : decls) {
    VarInfo v;
    v.mangled_name = op.getUniqName().str();
    v.fortran_name = extractName(v.mangled_name);
    if (auto why = op->getAttrOfType<mlir::StringAttr>(kUnbindableAttr)) v.unbindable_reason = why.str();

    auto const attrs = op.getFortranAttrs();
    v.intent = intentOf(attrs);
    // An OPTIONAL dummy without intent is still a dummy, not a transient: default ``in``. VALUE is a by-value copy.
    if (v.intent.empty() &&
        hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::optional | fir::FortranVariableFlagsEnum::value))
      v.intent = "in";

    // Element type and rank. Only allocatable and used pointer declares are peeled to fixpoint.
    auto ty = op.getResult(0).getType();
    bool const isAllocatableAttr = hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::allocatable);
    bool const isPointerAttr = hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::pointer);
    // An unused pointer declare is a collapsed-rebind leftover: peeling it would expose a phantom array.
    bool peelPointer = false;
    if (isPointerAttr) {
      if (!op.getResult(0).use_empty() || !op.getResult(1).use_empty()) peelPointer = true;
    }
    // A POINTER declare with no users is left over from hlfir-flatten-structs, and would put the struct base on the
    // signature next to its flat companion.
    if (isPointerAttr && op.getResult(0).use_empty() && op.getResult(1).use_empty()) {
      continue;
    }
    if (isAllocatableAttr || peelPointer) {
      ty = peelTypeLayers(ty);
    } else {
      // Single B->R->H->P sweep (one level each)  --  deliberately NOT
      // peel-to-fixpoint: a plain dummy keeps any inner wrapper.
      if (auto b = mlir::dyn_cast<fir::BoxType>(ty)) ty = b.getEleTy();
      if (auto r = mlir::dyn_cast<fir::ReferenceType>(ty)) ty = r.getEleTy();
      if (auto h = mlir::dyn_cast<fir::HeapType>(ty)) ty = h.getEleTy();
      if (auto p = mlir::dyn_cast<fir::PointerType>(ty)) ty = p.getEleTy();
    }
    // Type extents back up shape_symbols: flatten-structs companions have no ``fir.shape`` operand.
    std::vector<std::string> seqExtents;
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(ty)) {
      for (auto d : seq.getShape()) {
        if (d == fir::SequenceType::getUnknownExtent()) {
          v.is_dynamic = true;
          seqExtents.emplace_back("?");
        } else {
          seqExtents.push_back(std::to_string(d));
        }
      }
      v.rank = seq.getShape().size();
      ty = seq.getEleTy();
    }

    // Element type string.
    if (std::string const dt = dtypeName(ty); !dt.empty()) {
      v.dtype = dt;
    } else if (mlir::isa<fir::RecordType>(ty)) {
      // Record declares are type-info tables (drop), struct dummies already flattened (drop), or module struct globals,
      // which flatten-structs does not process. For the last kind, emit a transient per accessed leaf field under the
      // ``<parent>_<member>`` name traceToDecl uses. Only a global traces to ``fir.address_of``.
      auto rec = mlir::cast<fir::RecordType>(ty);
      std::string globalSym = traceToGlobalSymbol(op.getMemref());
      // Field designates may hang on inlined-callee alias declares only (QE ``vcut`` has none on the module declare),
      // possibly through several dummies (``fft_type_init`` -> ``fft_type_allocate``).
      auto designates_it = designatesByDecl.find(op.getOperation());
      std::vector<hlfir::DesignateOp> allDesignates;
      if (designates_it != designatesByDecl.end())
        for (auto dg : designates_it->second) allDesignates.push_back(dg);
      // Walk users of the module declare's result for inlined-callee alias declares, transitively: QE's
      // ``fft_type_init(dffts_exx)`` -> ``fft_type_allocate(desc)`` chains two dummies before ``desc % nr2p``.
      for (auto aliasDecl : aliasDeclaresOf(op.getResult(0))) {
        auto aliasIt = designatesByDecl.find(aliasDecl.getOperation());
        if (aliasIt == designatesByDecl.end()) continue;
        for (auto dg : aliasIt->second) allDesignates.push_back(dg);
      }
      bool const hasFieldUses = !allDesignates.empty();
      if (!globalSym.empty() && hasFieldUses) {
        // One VarInfo per accessed LEAF field, recursing into nested records. A leaf without a DaCe dtype is skipped,
        // and traceToDecl fails loudly if a kernel reads it.
        std::set<std::string> emittedFlatNames;
        std::function<void(mlir::Value, fir::RecordType, const std::string&, const std::string&, const std::string&,
                           int)>
            walkLevel = [&](mlir::Value designateResult, fir::RecordType levelRec, const std::string& flatNameBase,
                            const std::string& mangledBase, const std::string& memberPath, int depth) {
              if (depth > 8) return;  // bounded recursion
              std::set<std::string> componentsSeen;
              // Scan the result and its alias declares for field designates.
              llvm::SmallVector<mlir::Value, 4> scanRoots;
              auto addScanRoot = [&](mlir::Value root) {
                if (!llvm::is_contained(scanRoots, root)) scanRoots.push_back(root);
              };
              addScanRoot(designateResult);
              for (auto ad : aliasDeclaresOf(designateResult)) addScanRoot(ad.getResult(0));
              // Follow only hops reachable from THIS record path, so sibling records are not scanned (``g%i2%y`` is not
              // used just because ``g%i1%y`` is).
              for (size_t rootIndex = 0; rootIndex < scanRoots.size(); ++rootIndex) {
                for (auto* u : scanRoots[rootIndex].getUsers()) {
                  // Element designate of a fixed array-of-records.
                  if (auto edg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(u))
                    if (!edg.getComponentAttr()) addScanRoot(edg.getResult());
                  // POINTER/ALLOCATABLE array-of-records (``tabxx(ia) % box(ir)``): load, then element designate.
                  if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(u)) {
                    addScanRoot(ld.getResult());
                    for (auto* lu : ld.getResult().getUsers())
                      if (auto edg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(lu))
                        if (!edg.getComponentAttr()) addScanRoot(edg.getResult());
                  }
                  // A re-rooted whole-record POINTER rebind goes through ``fir.convert``. Without it the access name is
                  // minted but no descriptor is registered (KeyError).
                  if (auto cv = mlir::dyn_cast_or_null<fir::ConvertOp>(u)) {
                    mlir::Type inner = cv.getResult().getType();
                    if (auto r = mlir::dyn_cast<fir::ReferenceType>(inner))
                      inner = r.getEleTy();
                    else if (auto p = mlir::dyn_cast<fir::PointerType>(inner))
                      inner = p.getElementType();
                    else if (auto h = mlir::dyn_cast<fir::HeapType>(inner))
                      inner = h.getElementType();
                    if (mlir::isa<fir::RecordType>(inner)) addScanRoot(cv.getResult());
                  }
                }
              }
              for (auto root : scanRoots)
                for (auto* u : root.getUsers()) {
                  auto childDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(u);
                  if (!childDg) continue;
                  auto childComp = childDg.getComponentAttr();
                  if (!childComp) continue;
                  std::string const childName = childComp.getValue().str();
                  if (!componentsSeen.insert(childName).second) continue;
                  mlir::Type childMemberTy;
                  for (auto& p : levelRec.getTypeList())
                    if (p.first == childName) {
                      childMemberTy = p.second;
                      break;
                    }
                  if (!childMemberTy) continue;
                  std::string newFlat = flatNameBase;
                  newFlat += "_";
                  newFlat += childName;
                  std::string newMangled = mangledBase;
                  newMangled += "_";
                  newMangled += childName;
                  // Nested record: recurse into ITS designates.
                  if (auto childRec = mlir::dyn_cast<fir::RecordType>(childMemberTy)) {
                    std::string childPath = childName;
                    if (!memberPath.empty()) {
                      childPath = memberPath;
                      childPath += "%";
                      childPath += childName;
                    }
                    walkLevel(childDg.getResult(), childRec, newFlat, newMangled, childPath, depth + 1);
                    continue;
                  }
                  // Leaf: one VarInfo per flat name.
                  if (!emittedFlatNames.insert(newFlat).second) continue;
                  VarInfo mv;
                  mv.fortran_name = newFlat;
                  mv.mangled_name = newMangled;
                  mlir::Type elemTy = childMemberTy;
                  // Peel box/heap/ptr to reach an ALLOCATABLE / POINTER member's array (QE ``dfftt%nlm``).
                  if (auto b = mlir::dyn_cast<fir::BoxType>(childMemberTy)) childMemberTy = b.getEleTy();
                  // Pointer vs allocatable selects ``associated()`` vs ``allocated()`` in the binding.
                  bool const memberIsPointer = mlir::isa<fir::PointerType>(childMemberTy);
                  if (auto h = mlir::dyn_cast<fir::HeapType>(childMemberTy)) childMemberTy = h.getEleTy();
                  if (auto p = mlir::dyn_cast<fir::PointerType>(childMemberTy)) childMemberTy = p.getEleTy();
                  // Array of records: ``ke(np) % k(i,j)`` carries the record index first (expandDesignateChain), so the
                  // flat member is shaped [record_dims..., member_dims...]. seqExtents is empty for a scalar struct.
                  unsigned dimIdx = 0;
                  for (auto& rext : seqExtents) {
                    if (rext == "?")
                      mv.shape_symbols.push_back(newFlat + "_d" + std::to_string(dimIdx));
                    else
                      mv.shape_symbols.push_back(rext);
                    ++dimIdx;
                  }
                  if (auto seq = mlir::dyn_cast<fir::SequenceType>(childMemberTy)) {
                    elemTy = seq.getEleTy();
                    for (auto dimd : seq.getShape()) {
                      if (dimd == fir::SequenceType::getUnknownExtent()) {
                        // Runtime extent: assumed-shape symbol.
                        mv.shape_symbols.push_back(newFlat + "_d" + std::to_string(dimIdx));
                      } else {
                        mv.shape_symbols.push_back(std::to_string(dimd));
                      }
                      ++dimIdx;
                    }
                  }
                  mv.rank = mv.shape_symbols.size();
                  // A rank-0 member is a symbol where a module integer is one: used as an extent, a bound, an index or
                  // in a condition.
                  if (mv.rank > 0)
                    mv.role = "array";
                  else if (symbolNames.count(newFlat))
                    mv.role = "symbol";
                  else
                    mv.role = "scalar";
                  // A runtime extent (ALLOCATABLE / POINTER member, ``recv_limits(0:n)``) means a runtime lower bound:
                  // leave it "?". Baking 1 turns ``arr(0)`` into subset -1. A static extent keeps lb 1.
                  for (auto& ext : mv.shape_symbols) {
                    bool const staticExtent = !ext.empty() && ext.find_first_not_of("0123456789") == std::string::npos;
                    mv.lower_bounds.emplace_back(staticExtent ? "1" : "?");
                  }
                  staticComponentLowerBounds(childDg, seqExtents.size(), mv.lower_bounds);
                  // Record dims take the struct declare's own lower bounds (``g(-2:1)``).
                  {
                    size_t k = 0;
                    auto take = [&](mlir::Value lbv) {
                      if (k >= seqExtents.size() || k >= mv.lower_bounds.size()) return;
                      std::string s;
                      if (auto c = traceConstInt(lbv))
                        s = std::to_string(*c);
                      else
                        s = traceToDecl(lbv);
                      if (s.empty()) s = traceExtentExpr(lbv);
                      // An unrenderable record lb stays FREE and caller-bound,
                      // never a silently baked 1.
                      mv.lower_bounds[k] = s.empty() ? "?" : s;
                      ++k;
                    };
                    auto* sdef = op.getShape() ? op.getShape().getDefiningOp() : nullptr;
                    if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(sdef)) {
                      auto ops = ss->getOperands();
                      for (size_t i = 0; i + 1 < ops.size(); i += 2) take(ops[i]);
                    } else if (auto sf = mlir::dyn_cast_or_null<fir::ShiftOp>(sdef)) {
                      for (auto lbv : sf->getOperands()) take(lbv);
                    }
                  }
                  std::string const dtype = dtypeName(elemTy);
                  if (dtype.empty()) continue;
                  mv.dtype = dtype;
                  // Marshalling provenance: the flat array is the SoA image of a module-global struct component, which
                  // the binding copies element by element. A scalar struct is the rank-0 case and needs the tags too,
                  // or the wrapper local passed by
                  // ``c_loc`` is never declared.
                  {
                    auto org = decodeModuleGlobalSymbol(globalSym);
                    if (!org.first.empty()) {
                      setCallerOwnedAllocatable(newFlat);  // the lower bound of an ALLOCATE of it is checked
                      mv.aos_origin_mod = org.first;
                      mv.aos_origin_struct = org.second;
                      if (memberPath.empty()) {
                        mv.aos_member_path = childName;
                      } else {
                        std::string path = memberPath;
                        path += "%";
                        path += childName;
                        mv.aos_member_path = std::move(path);
                      }
                      mv.aos_outer_rank = static_cast<int>(seqExtents.size());
                      mv.aos_member_pointer = memberIsPointer;
                      // Struct global POINTER vs ALLOCATABLE picks the outer guard.
                      mv.aos_struct_pointer = isPointerAttr;
                      mv.aos_struct_static = !isAllocatableAttr && !isPointerAttr;
                      // ALLOCATEd by the kernel: the binding must allocate the host before copy-out.
                      mv.global_alloc_inside = !collectAllocSites(globalSym, module, &allocIdx).empty();
                      auto const memberSites = allocatedMembers.find(globalSym + "%" + mv.aos_member_path);
                      mv.member_alloc_inside = memberSites != allocatedMembers.end();
                      // Written: the binding copies the SoA buffer back on exit.
                      mv.is_written = writtenGlobals.count(globalSym) > 0;
                      // Only the records of an array the kernel creates are allocated by the bindings. The member of a
                      // single record is the caller's to allocate, with the bounds it then has.
                      if (mv.is_written && mv.global_alloc_inside && mv.aos_outer_rank > 0) {
                        std::string const name = mv.aos_origin_struct + "%" + mv.aos_member_path;
                        if (mv.member_alloc_inside)
                          for (auto shape : memberSites->second)
                            if (mv.unbindable_reason.empty()) mv.unbindable_reason = handBackRefusal(shape, name);
                        for (auto site : collectAllocSites(globalSym, module, &allocIdx))
                          if (mv.unbindable_reason.empty())
                            mv.unbindable_reason = handBackRefusal(allocSiteShape(site), mv.aos_origin_struct);
                      }
                      // A scalar member of a scalar struct global is host module state like a module scalar: the
                      // binding copies it in, and back out when the kernel writes it.
                      if (mv.rank == 0 && seqExtents.empty()) mv.intent = mv.is_written ? "inout" : "in";
                    }
                  }
                  vars.push_back(std::move(mv));
                }
            };
        // Kick off the recursive walk from the struct declare's
        // own result (the FIRST level of designates).
        walkLevel(op.getResult(0), rec, v.fortran_name, v.mangled_name, "", 0);
      }
      continue;
    } else {
      std::string s;
      llvm::raw_string_ostream os(s);
      ty.print(os);
      v.dtype = s;
    }

    v.shape_symbols = resolveShapeSyms(op, value_symbols);
    v.lower_bounds = resolveLowerBounds(op, value_symbols);

    // Without a shape operand use the type's extents, not free symbols.
    if (v.shape_symbols.empty() && !seqExtents.empty()) {
      v.shape_symbols = seqExtents;
      if (v.lower_bounds.size() != v.shape_symbols.size()) v.lower_bounds.assign(v.shape_symbols.size(), "1");
    }

    // Allocatable: the shape comes from the ALLOCATE site(s), and each further buffer class gets its own
    // ``x_alloc<N>``. Pointers are included: emission renders ALLOCATED and ASSOCIATED alike as ``<arr>_allocated``,
    // which must exist.
    bool const isAllocatable = isAllocatableAttr || isPointerAttr;
    std::vector<fir::AllocMemOp> allocSites;
    if (isAllocatable && v.rank > 0) allocSites = collectAllocSites(v.mangled_name, module, &allocIdx);
    std::vector<std::string> allocLowerBounds;
    // A single allocation in the declare's own block is guaranteed to execute on every path through that block. Do
    // not let a conditional site, or the first of several sequential allocations, supply a path-independent dummy lb.
    bool const uniqueAllocInDeclBlock = allocSites.size() == 1 && allocSites.front()->getBlock() == op->getBlock();
    // A class with several sites is conditional (branch-dependent extent symbol). Class 0 keeps the base name.
    auto gcIt = groupCache.find(v.mangled_name);
    if (gcIt == groupCache.end())
      gcIt = groupCache.emplace(v.mangled_name, groupAllocSites(v.mangled_name, module, &allocIdx)).first;
    const std::vector<std::vector<fir::AllocMemOp>>& allocClasses = gcIt->second;
    // A conditional base must not take one branch's shape: the AST builder assigns ``a_d<i>`` per branch.
    bool const baseCondAlloc = !allocClasses.empty() && allocClasses.front().size() > 1;
    // Caller storage: an in-kernel ALLOCATE must not become the shape. ``<name>_d<i>`` stays the ABI extent.
    bool const callerStorage =
        isAllocatable && reallocatedNames.count(op.getUniqName().str()) > 0 && hasCallerStorage(op);
    if (!callerStorage && !allocSites.empty() &&
        (v.shape_symbols.empty() ||
         std::all_of(v.shape_symbols.begin(), v.shape_symbols.end(), [](const std::string& s) { return s == "?"; }))) {
      if (!baseCondAlloc) {
        auto from_alloc = shapeFromAllocSite(allocSites.front());
        if (!from_alloc.empty()) v.shape_symbols = std::move(from_alloc);
      }
      // The embox shape_shift gives the runtime ``ALLOCATE(arr(lb:ub))`` bounds.
      allocLowerBounds = allocLowerBoundsOf(allocClasses.front(), value_symbols);
      if (isAllocatable && hasCallerStorage(op)) v.alloc_lower_bounds = allocLowerBounds;
      // A dummy's unresolved bound stays free below, the caller binds it.
      if (!isFunctionArgument(op.getMemref())) requireRenderedLowerBounds(allocLowerBounds, v.fortran_name);
      v.lower_bounds.resize(v.rank, "1");
      for (size_t d = 0; d < allocLowerBounds.size() && d < v.lower_bounds.size(); ++d)
        v.lower_bounds[d] = allocLowerBounds[d];
    }
    // Caller-owned storage always takes the synthetic ABI extent ``<name>_d<i>``: bindAllocSite's guard compares a
    // re-ALLOCATE against exactly that symbol, so it must exist and mean the caller's buffer extent.
    if (callerStorage) {
      for (int dim = 0; dim < v.rank; ++dim) {
        std::string const sym = v.fortran_name + "_d" + std::to_string(dim);
        if (dim < static_cast<int>(v.shape_symbols.size())) {
          v.shape_symbols[dim] = sym;
        } else {
          v.shape_symbols.push_back(sym);
        }
      }
    }

    // Synthesise ``<name>_d<i>`` for every missing or "?" extent.
    if (v.shape_symbols.empty() && v.rank > 0)
      for (int dim = 0; dim < v.rank; ++dim) v.shape_symbols.push_back(v.fortran_name + "_d" + std::to_string(dim));
    else
      for (size_t dim = 0; dim < v.shape_symbols.size(); ++dim)
        if (v.shape_symbols[dim] == "?") v.shape_symbols[dim] = v.fortran_name + "_d" + std::to_string(dim);

    // No lower-bound inference from literal subscripts (#26): N proves only lbound <= N, and baking it shifts every
    // access.

    // Deferred-shape ALLOCATABLE/POINTER dummy: the caller's ALLOCATE set the bounds, so the offsets stay free ("?").
    bool const isDummyArg = isFunctionArgument(op.getMemref());
    bool const declHasNoShape = (op.getShape() == nullptr);
    // Same for a module global allocated outside this TU (QE ``eigts1(-nr:nr, nat)``).
    bool const isCallerAllocatedGlobal =
        !isDummyArg && allocSites.empty() && !traceToGlobalSymbol(op.getMemref()).empty();
    if (v.rank > 0 && isAllocatable && declHasNoShape && (isDummyArg || isCallerAllocatedGlobal)) {
      if (isDummyArg && op->hasAttr("hlfir_bridge.aor_flat_entry")) {
        // Value-record AoR companion (hlfir-split-aor-dummies): bind_c_shim rebuilds it 1-based with no ``_lb`` slot,
        // so its lbound is 1. A freed bound would mint a slot the inner shim never declares.
        v.lower_bounds.assign(v.rank, "1");
        // EXCEPT a deferred (heap/ptr) record: its record lbounds exist only in the caller's descriptor.
        bool deferredRecord = false;
        for (mlir::Type ty = op.getResult(0).getType(); ty;) {
          if (mlir::isa<fir::HeapType, fir::PointerType>(ty)) {
            deferredRecord = true;
            break;
          }
          if (auto r = mlir::dyn_cast<fir::ReferenceType>(ty)) {
            ty = r.getEleTy();
          } else if (auto b = mlir::dyn_cast<fir::BaseBoxType>(ty)) {
            ty = b.getEleTy();
          } else {
            break;
          }
        }
        if (deferredRecord)
          for (int d = 0; d < v.rank; ++d) {
            if (d >= static_cast<int>(v.shape_symbols.size()) ||
                v.shape_symbols[d] != v.fortran_name + "_d" + std::to_string(d))
              break;  // static member dim: lb 1 stays exact
            v.lower_bounds[d] = "?";
          }
      } else {
        // Free every dim, non-negative literal subscripts included (``arr(1)`` says nothing about lbound, #26). This
        // also keeps one ``_lb`` slot per dim, matching the callee's bind_c_shim.
        for (int d = 0; d < v.rank; ++d) {
          // An unconditional in-TU ALLOCATE bound recovered above is authoritative even on a dummy: its value is set
          // here, not by the caller. The free-offset fallback applies only to bounds no such allocation resolved.
          if (uniqueAllocInDeclBlock && d < static_cast<int>(allocLowerBounds.size()) && allocLowerBounds[d] != "?")
            continue;
          if (d < static_cast<int>(v.lower_bounds.size()))
            v.lower_bounds[d] = "?";
          else
            v.lower_bounds.emplace_back("?");
        }
      }
    }

    // Classify.
    if (v.rank > 0)
      v.role = "array";
    else if (symbolNames.count(v.fortran_name))
      v.role = "symbol";
    else
      v.role = "scalar";

    // View-alias detection: storage-association reshape (``call cb(d(:,:,1))`` with ``dd(16)``) leaves no memlet
    // between
    // ``dd`` and ``d`` after inlining, so writes are dropped. Record source and subset for descriptors.py.
    if (v.role == "array") {
      mlir::Value m = op.getMemref();
      // Set when the peel walked a runtime-present OPTIONAL select (see
      // presentBranchOfRuntimeOptional): gates the rank-preserving alias below.
      bool viaOptionalSelect = false;
      // Peel to the actual. A ``hlfir.copy_in`` buffer is treated as a view of its section (writes propagate).
      for (int i = 0; i < limits::kSsaBackWalkDepth && m; ++i) {
        auto* def = m.getDefiningOp();
        if (!def) break;
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
          m = cv.getValue();
          continue;
        }
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(def)) {
          m = ba.getVal();
          continue;
        }
        if (auto cp = mlir::dyn_cast<hlfir::CopyInOp>(def)) {
          m = cp.getVar();
          continue;
        }
        // Boxed actuals: embox (internal subprogram), load (section of a POINTER/ALLOCATABLE), rebox. Without these the
        // dummy leaks as a program arg.
        if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
          m = eb.getMemref();
          continue;
        }
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
          m = ld.getMemref();
          continue;
        }
        if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
          m = rb.getBox();
          continue;
        }
        // OPTIONAL forwarded a POINTER/ALLOCATABLE: follow the present branch, else the dummy is a 0-extent program arg
        // (SIGABRT on read).
        if (auto ifOp = mlir::dyn_cast<fir::IfOp>(def)) {
          if (mlir::Value const pres = presentBranchOfRuntimeOptional(ifOp, m)) {
            m = pres;
            viaOptionalSelect = true;
            continue;
          }
        }
        break;
      }
      if (auto* defOp = m.getDefiningOp()) {
        if (auto sec = mlir::dyn_cast<hlfir::DesignateOp>(defOp)) {
          auto srcName = traceToDecl(sec.getMemref());
          auto triplets = sec.getIsTriplet();
          auto secIdx = sec.getIndices();
          if (!srcName.empty() && !triplets.empty()) {
            // Per parent dim: triplet -> ``"lo-1:hi[:stride]"``, scalar -> ``"k-1"``, runtime bounds as names or
            // expressions.
            std::vector<std::string> subset;
            // ``dim_map`` per source dim: ``"_d<N>"`` for a surviving dim, the 1-based index for a dropped one. A
            // trivial section (all lo=1, stride=1) routes accesses to the source instead of registering a view.
            std::vector<std::string> dim_map;
            bool is_trivial_section = !triplets.empty();
            unsigned surviving = 0;
            unsigned cursor = 0;
            // A full ``:`` of an ALLOCATABLE/POINTER base has a ``box_dims`` lower bound, not 1 (QE ``deexx(:, ii)``).
            // It is still a trivial dim: the source is 1-based in its own SDFG frame.
            auto isWholeBoxDim = [](mlir::Value loV, mlir::Value stV) -> bool {
              auto bd = mlir::dyn_cast_or_null<fir::BoxDimsOp>(loV.getDefiningOp());
              if (!bd || loV != bd.getResult(0)) return false;
              auto stC = traceConstInt(stV);
              return stC && *stC == 1;
            };
            // Only for a plain base: through a component (``becxx(ikq) % k(:, jbnd)``) the flattened source may not be
            // a registered array, and an alias onto it would dangle.
            auto baseThroughComponent = [](mlir::Value v) -> bool {
              for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
                if (mlir::Value const peeled = peelBoxReinterpret(v); peeled != v) {
                  v = peeled;
                  continue;
                }
                auto* d = v.getDefiningOp();
                if (!d) return false;
                if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
                  if (dg.getComponentAttr()) return true;
                  v = dg.getMemref();
                  continue;
                }
                return false;
              }
              return false;
            };
            bool const baseIsComponent = baseThroughComponent(sec.getMemref());
            // ``becxx(ikq) % k(:, jbnd)``: the flat source ``becxx_k`` is [element dims..., member dims...], so the
            // element indices from the parent designates are prepended to the maps, outermost first.
            std::vector<std::string> aosElemIdx;
            {
              mlir::Value w = sec.getMemref();
              std::vector<std::vector<std::string>> levels;
              for (int i = 0; i < limits::kSsaBackWalkDepth && w; ++i) {
                auto* d = w.getDefiningOp();
                if (!d) break;
                if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
                  if (!dg.getComponentAttr()) {
                    auto trip = dg.getIsTriplet();
                    bool allScalar = true;
                    for (auto t : trip)
                      if (t) {
                        allScalar = false;
                        break;
                      }
                    if (allScalar && !dg.getIndices().empty()) {
                      std::vector<std::string> here;
                      bool ok = true;
                      for (auto iv : dg.getIndices()) {
                        auto s = renderSectionBound(iv);
                        if (s.empty()) {
                          ok = false;
                          break;
                        }
                        here.push_back(s);
                      }
                      if (ok) levels.push_back(std::move(here));
                    }
                  }
                  w = dg.getMemref();
                  continue;
                }
                if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
                  w = ld.getMemref();
                  continue;
                }
                if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
                  w = cv.getValue();
                  continue;
                }
                if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
                  w = ba.getVal();
                  continue;
                }
                if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
                  w = rb.getBox();
                  continue;
                }
                if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
                  w = eb.getMemref();
                  continue;
                }
                break;
              }
              // ``levels`` is innermost-first; the outermost element designate
              // is the leading source dim, so emit in reverse.
              for (auto it = levels.rbegin(); it != levels.rend(); ++it)
                for (auto& s : *it) aosElemIdx.push_back(s);
            }
            // Source offsets from the source's own bounds (sourceOffsetTerms), shifted past the record dims.
            auto const srcOffsets = sourceOffsetTerms(sec, value_symbols, triplets.size(), aosElemIdx.size());
            auto sourceOffset = [&](size_t d) -> std::string {
              return d < srcOffsets.size() ? srcOffsets[d] : std::string();
            };
            for (bool const triplet : triplets) {
              if (triplet && cursor + 2 < secIdx.size()) {
                if (isWholeBoxDim(secIdx[cursor], secIdx[cursor + 2])) {
                  // Full dim: ``0:<box extent>``.
                  auto bd = mlir::cast<fir::BoxDimsOp>(secIdx[cursor].getDefiningOp());
                  std::string const ext = traceExtentExpr(bd.getResult(1));
                  subset.push_back(ext.empty() ? std::string(":") : ("0:" + ext));
                  dim_map.push_back("_d" + std::to_string(surviving++));
                  cursor += 3;
                  continue;
                }
                std::string const lo = renderSectionBound(secIdx[cursor]);
                std::string const hi = renderSectionBound(secIdx[cursor + 1]);
                std::string const st = renderSectionBound(secIdx[cursor + 2]);
                auto loC = traceConstInt(secIdx[cursor]);
                auto stC = traceConstInt(secIdx[cursor + 2]);
                // From 1 is from the start only where the source is proved to start at 1 (``a(1:4)`` of ``a(0:7)``).
                bool const is_full = (loC && *loC == 1) && (stC && *stC == 1) && sourceOffset(subset.size()).empty();
                if (!is_full) is_trivial_section = false;
                if (!lo.empty() && !hi.empty()) {
                  // 0-based, inclusive upper.
                  std::string s;
                  if (auto off = sourceOffset(subset.size()); !off.empty())
                    s = "(" + lo + ")-" + off + ":(" + hi + ")-" + off + "+1";
                  else if (loC)
                    s = std::to_string(*loC - 1) + ":" + hi;
                  else
                    s = "(" + lo + ")-1:" + hi;
                  if (!st.empty() && st != "1") s += ":" + st;
                  subset.push_back(std::move(s));
                } else {
                  subset.emplace_back("0:?");
                  is_trivial_section = false;
                }
                dim_map.push_back("_d" + std::to_string(surviving++));
                cursor += 3;
              } else if (!triplet && cursor < secIdx.size()) {
                std::string const k = renderSectionBound(secIdx[cursor]);
                if (!k.empty()) {
                  // ``subset`` is 0-based.
                  std::string zero_based;
                  if (auto off = sourceOffset(subset.size()); !off.empty())
                    zero_based = "(" + k + ")-" + off;
                  else if (auto c = traceConstInt(secIdx[cursor]))
                    zero_based = std::to_string(*c - 1);
                  else
                    zero_based = "(" + k + ")-1";
                  subset.push_back(zero_based);
                  // ``dim_map`` stays 1-based: build_memlet_index offsets it.
                  dim_map.push_back(k);
                } else {
                  subset.emplace_back("?");
                  dim_map.emplace_back("");
                  is_trivial_section = false;
                }
                cursor += 1;
              }
            }
            // Prepend the AoS element indices (``dim_map`` 1-based, ``subset`` 0-based).
            if (!aosElemIdx.empty()) {
              // The record dims' offsets are the flat source's leading dims:
              // subtract the real offset when one is known, never a baked 1.
              auto const rootLbs = sourceRootLowerBounds(sec, value_symbols);
              std::vector<std::string> dm;
              std::vector<std::string> ss;
              for (size_t d = 0; d < aosElemIdx.size(); ++d) {
                auto& e = aosElemIdx[d];
                dm.push_back(e);
                if (d < rootLbs.size() && rootLbs[d] != "1")
                  ss.push_back("(" + e + ")-offset_" + srcName + "_d" + std::to_string(d));
                else
                  ss.push_back("(" + e + ")-1");
              }
              for (auto& s : dim_map) dm.push_back(s);
              for (auto& s : subset) ss.push_back(s);
              dim_map = std::move(dm);
              subset = std::move(ss);
            }
            // view_alias only when every subset entry resolved.
            auto isResolved = [](const std::vector<std::string>& dims) {
              return !dims.empty() &&
                     llvm::none_of(dims, [](const std::string& s) { return s.find('?') != std::string::npos; });
            };
            bool const allOk = isResolved(subset);
            // A component section whose source is not a representable array (AoS global) is kernel-internal data:
            // register a read-only transient instead of a program argument.
            if (!allOk && baseIsComponent) v.unbindable_section = true;
            if (allOk) {
              // Caller and inlined dummy can share a short name (``inp``): scope-prefix the alias, through the override
              // so the AST walk agrees.
              if (srcName == v.fortran_name) scopeQualify(v);
              v.view_source = srcName;
              // Storage-association reshape (``d(:,:,1)`` -> ``dd(16)``) changes rank and needs the view_alias strides.
              bool const rank_matches = (static_cast<int>(surviving) == v.rank);
              // An assumed-shape dummy's extents are the section's: SIZE(f_in, 1) renders f_in_d0, which nothing
              // binds otherwise (it leaks as a program argument, or a view is sized by a free symbol).
              if (rank_matches && static_cast<int>(v.shape_symbols.size()) == v.rank && sec.getShape())
                if (auto shp = mlir::dyn_cast_or_null<fir::ShapeOp>(sec.getShape().getDefiningOp()))
                  if (static_cast<int>(shp.getExtents().size()) == v.rank)
                    for (int d = 0; d < v.rank; ++d) {
                      auto& sym = v.shape_symbols[d];
                      if (sym != "?" && sym != v.fortran_name + "_d" + std::to_string(d)) continue;
                      std::string const ext = traceExtentExpr(shp.getExtents()[d]);
                      if (!ext.empty()) sym = ext;
                    }
              if (is_trivial_section && rank_matches) {
                // Accesses rewrite to source memlets via dim_map, no view.
                v.role = "section_alias";
                v.view_dim_map = std::move(dim_map);
              } else {
                // A non-trivial inner section of a rank-reducing parent section (``q(:,:,:,j)`` ->
                // ``opt_q(:,:,k1:k2)``) needs the dropped parent dims spliced back at their source positions.
                // ``offsets`` is composed in parallel with ``subset``: a kept triplet takes the inner offset, a spliced
                // scalar the offset of its own source dim.
                mlir::Value pv = sec.getMemref();
                std::vector<std::string> offsets = srcOffsets;
                if (offsets.size() < subset.size()) offsets.resize(subset.size());
                for (int hop = 0; hop < limits::kSsaBackWalkDepth && pv; ++hop) {
                  if (mlir::Value const peeled = peelBoxReinterpret(pv); peeled != pv) {
                    pv = peeled;
                    continue;
                  }
                  auto* pdop = pv.getDefiningOp();
                  if (!pdop) break;
                  if (auto pdecl = mlir::dyn_cast<hlfir::DeclareOp>(pdop)) {
                    if (!pdecl.getDummyScope()) {
                      pv = pdecl.getMemref();
                      continue;
                    }
                    break;
                  }
                  auto pdg = mlir::dyn_cast<hlfir::DesignateOp>(pdop);
                  if (!pdg) break;
                  auto pTrip = pdg.getIsTriplet();
                  if (pTrip.empty()) {
                    pv = pdg.getMemref();
                    continue;
                  }
                  auto pIdx = pdg.getIndices();
                  auto const pOffsets = sourceOffsetTerms(pdg, value_symbols, pTrip.size(), aosElemIdx.size());
                  auto const inner = std::move(subset);
                  auto const innerOffsets = std::move(offsets);
                  subset.clear();
                  offsets.clear();
                  size_t cur = 0;
                  unsigned pcursor = 0;
                  unsigned pdim = 0;
                  for (bool const triplet : pTrip) {
                    if (triplet) {
                      subset.push_back(cur < inner.size() ? inner[cur] : "0:?");
                      offsets.push_back(cur < innerOffsets.size() ? innerOffsets[cur] : std::string());
                      ++cur;
                      pcursor += 3;
                    } else {
                      std::string const k = pcursor < pIdx.size() ? renderSectionBound(pIdx[pcursor]) : std::string();
                      std::string const off = pdim < pOffsets.size() ? pOffsets[pdim] : std::string();
                      if (k.empty()) {
                        subset.emplace_back("?");
                      } else if (!off.empty()) {
                        subset.push_back("(" + k + ")-" + off);
                      } else if (auto c = traceConstInt(pIdx[pcursor])) {
                        subset.push_back(std::to_string(*c - 1));
                      } else {
                        subset.push_back("(" + k + ")-1");
                      }
                      offsets.push_back(off);
                      ++pcursor;
                    }
                    ++pdim;
                  }
                  size_t const keep = std::min(cur, inner.size());
                  subset.insert(subset.end(), inner.begin() + keep, inner.end());
                  for (size_t i = keep; i < innerOffsets.size(); ++i) offsets.push_back(innerOffsets[i]);
                  pv = pdg.getMemref();
                }
                // Re-check after the splice: a parent triplet with no inner dim gives ``0:?``, which must never reach
                // descriptors.py.
                bool composedOk = isResolved(subset);
                // Consumers index view_subset positionally against the source dims, so a short subset shifts every
                // offset. The root declare's rank is only reliable without component / AoS hops, which prepend record
                // dims.
                if (composedOk && aosElemIdx.empty() && !baseIsComponent) {
                  int expected = -1;
                  if (hlfir::DeclareOp root = sourceDeclareOf(sec.getMemref()))
                    if (auto seq = mlir::dyn_cast<fir::SequenceType>(peelTypeLayers(root.getResult(0).getType())))
                      expected = static_cast<int>(seq.getDimension());
                  if (expected > 0 && static_cast<int>(subset.size()) != expected) composedOk = false;
                }
                if (composedOk) {
                  v.role = "view_alias";
                  v.view_subset = std::move(subset);
                } else if (baseIsComponent) {
                  v.unbindable_section = true;
                } else {
                  throw std::runtime_error("section dummy \"" + v.fortran_name + "\" bound to \"" + v.view_source +
                                           "\": failed to compose a resolved full-rank subset (unresolved index or "
                                           "source-rank mismatch); refusing to treat the dummy as a program argument");
                }
              }
            }
          }
        } else if (auto srcDecl = mlir::dyn_cast<hlfir::DeclareOp>(defOp)) {
          // Whole-array rank reinterpretation (1D ``tv(N)`` passed to ``tv(5,M,K)``): no designate, only a convert. It
          // is a view_alias over the source's flat storage with column-major strides over its own shape. ``view_subset
          // == [""]`` marks this case.
          int const srcRank = arrayRankOf(srcDecl.getResult(0));
          if (srcRank > 0 && srcRank != v.rank) {
            auto srcName = extractName(srcDecl.getUniqName().str());
            // Scope-prefix the dummy when its short name collides with the source's.
            if (srcName == v.fortran_name) scopeQualify(v);
            if (!srcName.empty() && srcName != v.fortran_name) {
              v.view_source = srcName;
              v.role = "view_alias";
              v.view_subset.clear();
              v.view_subset.emplace_back("");
            }
          } else if (viaOptionalSelect && srcRank > 0 && srcRank == v.rank) {
            // OPTIONAL forwarded a whole same-rank POINTER/ALLOCATABLE actual: an identity section_alias, so reads hit
            // the real storage. ``<name>_present`` still gates them.
            auto srcName = extractName(srcDecl.getUniqName().str());
            if (!srcName.empty() && srcName != v.fortran_name) {
              v.view_source = srcName;
              v.role = "section_alias";
              v.view_dim_map.clear();
              for (int d = 0; d < v.rank; ++d) v.view_dim_map.push_back("_d" + std::to_string(d));
            }
          }
        }
      }
    }

    // ``present(x)`` renders as ``<x>_present``: register it as a symbol, next to its host in dummy order.
    if (hasFortranAttr(attrs, fir::FortranVariableFlagsEnum::optional)) {
      VarInfo pv = symbolVar(v.fortran_name + "_present", v.mangled_name + "_present", "int32", "in");
      vars.push_back(std::move(pv));
    }

    // ``<arr>_allocated``: written 1/0 at ALLOCATE/DEALLOCATE, read by ALLOCATED(). A symbol, not a scalar: a transient
    // scalar lets DaCe's intra-state scheduling reorder the write against reads.
    if (isAllocatable && needsAllocatedTracker(v.mangled_name, module, &allocIdx, &allocatedReaderNames)) {
      VarInfo av = symbolVar(v.fortran_name + "_allocated", v.mangled_name + "_allocated", "int32", "");
      symbolNames.insert(av.fortran_name);
      vars.push_back(std::move(av));
    }

    // Branch-extent symbols of a conditional base: assigned on every branch, so they stay off the signature.
    auto registerExtentSyms = [&](const std::vector<std::string>& syms) {
      for (const auto& s : syms) {
        if (s.empty() || symbolNames.count(s)) continue;
        symbolNames.insert(s);
        vars.push_back(symbolVar(s, s, "int64", ""));
      }
    };
    if (baseCondAlloc) {
      registerExtentSyms(v.shape_symbols);
    } else if (!allocSites.empty() && v.rank > 0) {
      // ``size(a)`` / ``LBOUND`` render as ``<name>_d<i>``, bound at the ALLOCATE site.
      std::vector<std::string> baseExtentSyms;
      baseExtentSyms.reserve(v.rank);
      for (int d = 0; d < v.rank; ++d) baseExtentSyms.push_back(v.fortran_name + "_d" + std::to_string(d));
      registerExtentSyms(baseExtentSyms);
    }

    std::string sym = traceToGlobalSymbol(op.getMemref());
    const bool ownedGlobal = isModuleScopeSymbol(sym) && callScopedGlobals.count(sym) > 0;
    // One transient per non-base buffer class (``a_alloc<N>``).
    for (unsigned g = 1; g < allocClasses.size(); ++g) {
      const auto& cls = allocClasses[g];
      VarInfo av;
      av.fortran_name = allocAliasName(v.fortran_name, g);
      av.mangled_name = v.mangled_name + "_alloc" + std::to_string(g);
      av.dtype = v.dtype;
      av.rank = v.rank;
      av.is_dynamic = v.is_dynamic;
      av.role = "array";
      av.kernel_scoped_alloc = ownedGlobal;
      // No caller binds a versioned buffer, so its extent symbols are always assigned at the ALLOCATE site(s).
      for (int d = 0; d < v.rank; ++d) av.shape_symbols.push_back(av.fortran_name + "_d" + std::to_string(d));
      av.lower_bounds.assign(av.shape_symbols.size(), "1");
      // Non-default bounds of a re-ALLOCATE (``ALLOCATE(arr(0:10))``).
      auto lb_from_alloc = allocLowerBoundsOf(cls, value_symbols);
      requireRenderedLowerBounds(lb_from_alloc, av.fortran_name);
      for (size_t d = 0; d < lb_from_alloc.size() && d < av.lower_bounds.size(); ++d)
        av.lower_bounds[d] = lb_from_alloc[d];
      registerExtentSyms(av.shape_symbols);
      vars.push_back(std::move(av));
    }

    // Initial values of constant-pool and initialised module globals. Writes to the variable still apply.
    if (!sym.empty()) {
      auto gop = module.lookupSymbol<fir::GlobalOp>(sym);
      v.const_data = extractGlobalInitData(gop);
      v.const_ints = extractInt64InitData(gop);
      // Only a kind without a transport (``complex(16)``) comes back empty; the builder would zero the global.
      if (v.const_data.empty() && gop && (gop.getInitVal() || !gop.getRegion().empty()) &&
          mlir::isa<mlir::ComplexType>(fir::unwrapSequenceType(gop.getType())))
        throw std::runtime_error("COMPLEX initial data of " + v.fortran_name + " is not lowered");
      const bool written = writtenGlobals.count(sym) > 0;
      const bool isParameter = (gop && gop.getConstant().has_value() && *gop.getConstant());
      // SAVE-locals are private: no inout, write-back or provenance.
      const bool isModuleScope = isModuleScopeSymbol(sym);
      auto recordModuleOrigin = [&] {
        auto origin = decodeModuleGlobalSymbol(sym);
        if (!origin.first.empty()) {
          v.module_origin_mod = origin.first;
          v.module_origin_name = origin.second;
          // Box kind of the global, so the binding can guard a deferred-storage host.
          if (gop) {
            if (auto bt = mlir::dyn_cast<fir::BoxType>(gop.getType())) {
              mlir::Type const inner = bt.getEleTy();
              v.module_origin_pointer = mlir::isa<fir::PointerType>(inner);
              v.module_origin_allocatable = mlir::isa<fir::HeapType>(inner);
            }
          }
        }
      };
      if (written) {
        v.is_written = true;
        // A global the kernel allocates and frees within the call stays a kernel-owned transient: as an argument
        // the binding would have to size it before the call, by an extent only the kernel computes.
        v.kernel_scoped_alloc = isModuleScope && !isParameter && v.intent.empty() && callScopedGlobals.count(sym) > 0;
        if (isModuleScope && !isParameter && v.intent.empty() && !v.kernel_scoped_alloc) {
          // A written module global is host-shared inout state: the binding copies it in and back, so no baked
          // initialiser.
          v.intent = "inout";
          v.const_data.clear();
          recordModuleOrigin();
          // Kernel-ALLOCATEd: the host has nothing to copy in (reading it unallocated is UB).
          auto const sites = collectAllocSites(sym, module, &allocIdx);
          v.global_alloc_inside = !sites.empty();
          for (auto site : sites)
            if (v.unbindable_reason.empty())
              v.unbindable_reason = handBackRefusal(allocSiteShape(site), v.fortran_name);
        }
        // A written SAVE-local keeps ``const_data`` and is seeded as a writable transient.
      } else {
        // Read-only module global without initialiser: a caller input, hence inout. Not for a free symbol (``nproma``):
        // a zero-init data descriptor would shadow the symbol and size local arrays to 0.
        if (v.const_data.empty() && v.intent.empty() && v.role != "symbol" && gop && !isParameter && isModuleScope)
          v.intent = "inout";
        // Provenance even with a baked default, for an optional host override.
        if (gop && !isParameter && isModuleScope) recordModuleOrigin();
      }
    }

    // Pointer views tagged by hlfir-mark-bounds-remap-views / RewritePointerAssigns: trace the rebind store back to the
    // parent declare and record its name, the total flat extent and the section subset. A chain that does not trace
    // leaves bounds_remap_view false.
    if (op->hasAttr("hlfir_bridge.bounds_remap_view") || op->hasAttr("hlfir_bridge.pointer_view") ||
        op->hasAttr("hlfir_bridge.pointer_view_scalar")) {
      // All three tags share this trace: pointer_view and pointer_view_scalar become view_alias below. Take the LAST
      // non-nullify store.
      fir::StoreOp rebindStore;
      for (auto* u : op.getResult(0).getUsers()) {
        auto st = mlir::dyn_cast<fir::StoreOp>(u);
        if (!st) continue;
        auto* valDef = st.getValue().getDefiningOp();
        if (auto eb = mlir::dyn_cast_or_null<fir::EmboxOp>(valDef))
          if (mlir::isa_and_nonnull<fir::ZeroOp>(eb.getMemref().getDefiningOp())) continue;  // skip nullify
        if (!rebindStore || rebindStore->isBeforeInBlock(st)) rebindStore = st;
      }
      if (rebindStore) {
        // The outermost rebox or embox (``p(1:M,1:K) => arr1d``) carries the shape_shift with the view's extents.
        mlir::Value cur = rebindStore.getValue();
        fir::ReboxOp topRebox;
        fir::EmboxOp topEmbox;
        for (int hops = 0; cur && hops < 8 && !topRebox && !topEmbox; ++hops) {
          auto* def = cur.getDefiningOp();
          if (!def) break;
          if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
            topRebox = rb;
            break;
          }
          if (auto eb = mlir::dyn_cast<fir::EmboxOp>(def)) {
            topEmbox = eb;
            break;
          }
          if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
            cur = cv.getValue();
            continue;
          }
          break;
        }
        if (topEmbox) {
          mlir::Value const shape = topEmbox.getShape();
          if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shape ? shape.getDefiningOp() : nullptr)) {
            auto pairs = ss.getPairs();
            // Total extent is the product of the shape_shift extents. Also fill shape_symbols per dim, else the View's
            // stride symbols stay unbound. pairs: lb0, ext0, lb1, ext1, ...
            std::string total;
            std::vector<std::string> perDim;
            for (size_t i = 1; i < pairs.size(); i += 2) {
              auto e = renderRemapExtent(pairs[i], /*unclamp=*/false);
              if (e.empty()) {
                total.clear();
                perDim.clear();
                break;
              }
              perDim.push_back(e);
              total += total.empty() ? e : "*" + e;
            }
            v.bounds_remap_total_extent = total;
            if (!perDim.empty() && static_cast<int>(perDim.size()) == v.rank) v.shape_symbols = std::move(perDim);
            if (auto lbs = remapLowerBounds(pairs, /*unclamp=*/false); !lbs.empty()) v.lower_bounds = std::move(lbs);
          }
          traceRemapSource(topEmbox.getMemref(), /*throughBoxes=*/false, value_symbols, v);
        }
        if (topRebox) {
          // The first extent is the flat size of a rank-1 remap. A plain section rebind has no shape.
          mlir::Value const rbShape = topRebox.getShape();
          if (auto ss = rbShape ? mlir::dyn_cast_or_null<fir::ShapeShiftOp>(rbShape.getDefiningOp()) : nullptr) {
            auto pairs = ss.getPairs();
            if (pairs.size() >= 2) {
              // Unrenderable extents give "", and descriptors.py mints a symbol the caller binds.
              v.bounds_remap_total_extent = renderRemapExtent(pairs[1], /*unclamp=*/true);
              // Rank-changing remap: every per-dim extent, total = product.
              if (pairs.size() > 2 && pairs.size() / 2 == static_cast<size_t>(v.rank)) {
                std::vector<std::string> perDim;
                std::string total;
                bool totalOk = true;
                size_t dimI = 0;
                for (size_t i = 1; i < pairs.size(); i += 2, ++dimI) {
                  std::string e = renderRemapExtent(pairs[i], /*unclamp=*/true);
                  if (e.empty()) {
                    // Free extent symbol for this dim, keeping the known ones.
                    totalOk = false;
                    perDim.push_back(v.fortran_name + "_d" + std::to_string(dimI));
                    continue;
                  }
                  perDim.push_back(e);
                  total = total.empty() ? e : total + "*" + e;
                }
                if (!perDim.empty()) {
                  if (totalOk) v.bounds_remap_total_extent = total;
                  v.shape_symbols = std::move(perDim);
                }
              }
              if (auto lbs = remapLowerBounds(pairs, /*unclamp=*/true); !lbs.empty()) v.lower_bounds = std::move(lbs);
            }
          }
          traceRemapSource(topRebox.getBox(), /*throughBoxes=*/true, value_symbols, v);
        }
      }
    }

    // A plain section rebind (``pointer_view``) is a view_alias: it computes real strides, including non-packed ones.
    if (op->hasAttr("hlfir_bridge.pointer_view") && !v.bounds_remap_source.empty()) {
      v.role = "view_alias";
      v.view_source = v.bounds_remap_source;
      if (!v.bounds_remap_source_subset.empty()) {
        // Section view: the shape is the triplet dims of the subset, scalar entries are dropped dims.
        v.view_subset = v.bounds_remap_source_subset;
        std::vector<std::string> viewShape;
        for (auto& s : v.view_subset) {
          auto colon = s.find(':');
          if (colon == std::string::npos) continue;  // scalar-fixed dim
          if (s == ":") {
            // Unrendered full dim: descriptors.py takes the source's extent.
            viewShape.emplace_back(":");
            continue;
          }
          std::string const lo = s.substr(0, colon);
          std::string const rest = s.substr(colon + 1);
          auto colon2 = rest.find(':');  // strip a trailing ``:stride``
          std::string const hi = (colon2 == std::string::npos) ? rest : rest.substr(0, colon2);
          std::string entry = "(";
          entry += hi;
          entry += ")-(";
          entry += lo;
          entry += ")";
          viewShape.push_back(std::move(entry));
        }
        // A rank-changing remap has more dims than the source slab: keep the shape_shift extents then.
        if (viewShape.size() == static_cast<size_t>(v.rank)) v.shape_symbols = viewShape;
      } else {
        // Whole-array view: the [""] sentinel, descriptors.py inherits the source shape.
        v.view_subset = {std::string("")};
      }
      // Remap lower bound (``w(0:n-1) => src(1:n)``), captured by the rewrite pass.
      if (auto lbAttr = op->getAttrOfType<mlir::DenseI64ArrayAttr>("hlfir_bridge.pointer_view_lb")) {
        std::vector<std::string> lbs;
        for (int64_t const lb : lbAttr.asArrayRef()) lbs.push_back(std::to_string(lb));
        if (!lbs.empty()) v.lower_bounds = lbs;
      }
      // Route through view_alias, not the flatten-view descriptor.
      v.bounds_remap_view = false;
      v.bounds_remap_source.clear();
      v.bounds_remap_total_extent.clear();
    }

    // Scalar rebind (``tmp => x``): a View cannot alias a const Scalar, so ``tmp`` is a length-1 view_alias and ``x``
    // becomes a length-1 Array.
    if (op->hasAttr("hlfir_bridge.pointer_view_scalar") && !v.bounds_remap_source.empty()) {
      v.role = "view_alias";
      v.view_source = v.bounds_remap_source;
      v.view_subset = {std::string("")};  // whole (length-1) source
      v.rank = 1;
      v.shape_symbols = {std::string("1")};
      v.lower_bounds = {std::string("1")};
      v.bounds_remap_view = false;
      v.bounds_remap_source.clear();
      v.bounds_remap_total_extent.clear();
    }

    // Caller-owned ALLOCATABLE storage (entry dummy / module-scope global the kernel does not own): extractAST
    // keeps the caller extent for it and guards an in-kernel re-ALLOCATE instead of rebinding the buffer.
    if (callerStorage && v.role == "array" && !v.kernel_scoped_alloc) setCallerOwnedAllocatable(v.mangled_name);

    vars.push_back(std::move(v));
  }

  // Companions for nested struct members reached through pointer-/alloc-array-of-records intermediates
  // (``patch_3d%p_patch_1d(jb)%dolic_e(je,jk)``). flatten-structs leaves those designate chains, so traceToDecl renders
  // a flat name that nothing declares. Integer scalar leaves become symbols, array leaves deferred-shape arrays the
  // caller binds. Only for component chains rooted at a struct DUMMY without a VarInfo: locals are split, module
  // globals are handled above, and other collapses must still be reported as unresolved free symbols.
  {
    // Walk a designate's memref back through the reinterpret hops to its root
    // declare; true iff that root is a struct-typed DUMMY (has a dummy scope).
    auto rootedAtStructDummy = [](hlfir::DesignateOp dg) -> bool {
      mlir::Value v = dg.getMemref();
      for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) return false;
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          if (!dc.getDummyScope()) {
            // Local POINTER rebound to a dummy's component: follow it (as traceToDecl does).
            if (mlir::Value const src = traceLocalPointerRebindSource(dc)) {
              v = src;
              continue;
            }
            v = dc.getMemref();
            continue;
          }  // inlined alias (no dummy scope)
          // Dummy aliasing another inlined dummy (multi-level inlining).
          if (auto outer = asAssumedShapeAlias(dc)) {
            v = outer.getResult(0);
            continue;
          }
          // Inlined AoR-section dummy (``vec_in`` bound to ``p_vn(:,:,blockno)``): walk into the section's base.
          if (auto sec = asInlinedSectionOverComponent(dc)) {
            v = sec.getMemref();
            continue;
          }
          // Dummy bound to a struct member: the access roots at the OUTER struct.
          if (leadsToComponentDesignate(dc.getMemref())) {
            v = dc.getMemref();
            continue;
          }
          return mlir::isa<fir::RecordType>(peelTypeLayers(dc.getResult(0).getType()));
        }
        if (auto inner = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          v = inner.getMemref();
          continue;
        }
        mlir::Value const peeled = peelBoxReinterpret(v);
        if (peeled != v) {
          v = peeled;
          continue;
        }
        return false;
      }
      return false;
    };
    // Component path of a nested-AoR member from its root dummy. names / is_pointer / record_dims run root->leaf,
    // record_dims[i] counting the record subscripts on segment i. Drives the AoS marshalling fields.
    struct MemberChain {
      bool ok = false;
      std::string root_dummy;
      std::vector<std::string> names;
      std::vector<bool> is_pointer;
      // Neither POINTER nor ALLOCATABLE, so it cannot be tested for presence.
      std::vector<bool> is_static;
      std::vector<int> record_dims;
      // True when every record subscript of the segment is constant (``p_patch_2d(1)``). The access memlet folds such a
      // hop away, so it must not shape the flat companion.
      std::vector<bool> record_const;
      int outer_rank = 0;
    };
    // POINTER (box<ptr>) and ALLOCATABLE need different intrinsics in the binding.
    auto boxIsPointer = [](mlir::Type t) -> bool {
      if (auto rt = mlir::dyn_cast<fir::ReferenceType>(t)) t = rt.getEleTy();
      if (auto bt = mlir::dyn_cast<fir::BoxType>(t)) t = bt.getEleTy();
      return mlir::isa<fir::PointerType>(t);
    };
    // True when every scalar subscript of an AoR section is constant.
    auto sectionScalarsAllConst = [](hlfir::DesignateOp sec) -> bool {
      auto trips = sec.getIsTriplet();
      auto idxs = sec.getIndices();
      unsigned cursor = 0;
      for (bool const t : trips) {
        if (t) {
          cursor += 3;
        } else {
          if (cursor < idxs.size() && !traceConstInt(idxs[cursor])) return false;
          cursor += 1;
        }
      }
      return true;
    };
    auto isStaticComponent = [](hlfir::DesignateOp dg) -> bool {
      return !mlir::isa<fir::BaseBoxType>(fir::unwrapRefType(dg.getResult().getType()));
    };
    auto walkMemberChain = [&](hlfir::DesignateOp leaf) -> MemberChain {
      MemberChain mc;
      auto leafComp = leaf.getComponentAttr();
      if (!leafComp) return mc;
      // Collected leaf->root, reversed before return.
      std::vector<std::string> namesR{leafComp.getValue().str()};
      std::vector<bool> ptrR{boxIsPointer(leaf.getResult().getType())};
      std::vector<bool> staticR{isStaticComponent(leaf)};
      std::vector<int> recR{0};
      std::vector<bool> recConstR{true};
      mlir::Value v = leaf.getMemref();
      int pendingRec = 0;  // record subscripts seen, awaiting their component
      // Whether every pending record subscript is constant.
      bool pendingConst = true;
      auto allConstIdx = [](mlir::OperandRange idxs) -> bool {
        return std::all_of(idxs.begin(), idxs.end(), [](mlir::Value iv) { return traceConstInt(iv).has_value(); });
      };
      for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) break;
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          if (!dc.getDummyScope()) {  // inlined alias -- keep walking
            // Same hops as rootedAtStructDummy.
            if (mlir::Value const src = traceLocalPointerRebindSource(dc)) {
              v = src;
              continue;
            }
            v = dc.getMemref();
            continue;
          }
          if (auto outer = asAssumedShapeAlias(dc)) {
            v = outer.getResult(0);
            continue;
          }
          // Inlined AoR-section dummy: its fixed scalar dims (``blockno``) are record subscripts, the triplet dims were
          // already counted by the element read.
          if (auto sec = asInlinedSectionOverComponent(dc)) {
            pendingRec += static_cast<int>(countScalarSectionDims(sec));
            pendingConst = pendingConst && sectionScalarsAllConst(sec);
            v = sec.getMemref();
            continue;
          }
          // Dummy bound to a struct member: root at the outer dummy, so pvd(i) indexes ``pvd``.
          if (leadsToComponentDesignate(dc.getMemref())) {
            v = dc.getMemref();
            continue;
          }
          mc.root_dummy = extractName(dc.getUniqName().str());
          mc.ok = !mc.root_dummy.empty();
          break;
        }
        // The peel returns a designate unchanged.
        if (mlir::Value const peeled = peelBoxReinterpret(v); peeled != v) {
          v = peeled;
          continue;
        }
        if (auto dg2 = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          // Direct AoR section without a copy_in declare: add only its scalar dims.
          if (auto sec = asSectionOverComponent(dg2.getResult())) {
            pendingRec += static_cast<int>(countScalarSectionDims(sec));
            pendingConst = pendingConst && sectionScalarsAllConst(sec);
            v = sec.getMemref();
            continue;
          }
          if (auto comp = dg2.getComponentAttr()) {
            // A component selector -- the pending record subscripts (and any
            // it carries directly) index THIS segment.
            namesR.push_back(comp.getValue().str());
            ptrR.push_back(boxIsPointer(dg2.getResult().getType()));
            staticR.push_back(isStaticComponent(dg2));
            recR.push_back(pendingRec + static_cast<int>(dg2.getIndices().size()));
            recConstR.push_back(pendingConst && allConstIdx(dg2.getIndices()));
            pendingRec = 0;
            pendingConst = true;
          } else {
            // A pure element/record-index designate over a loaded box: its
            // subscripts index the component reached next (root-ward).
            pendingRec += static_cast<int>(dg2.getIndices().size());
            pendingConst = pendingConst && allConstIdx(dg2.getIndices());
          }
          v = dg2.getMemref();
          continue;
        }
        break;
      }
      if (!mc.ok) return mc;
      for (int i = static_cast<int>(namesR.size()) - 1; i >= 0; --i) {
        mc.names.push_back(namesR[i]);
        mc.is_pointer.push_back(ptrR[i]);
        mc.is_static.push_back(staticR[i]);
        mc.record_dims.push_back(recR[i]);
        mc.record_const.push_back(recConstR[i]);
        mc.outer_rank += recR[i];
      }
      return mc;
    };
    std::set<std::string> existingNames;
    for (auto& vv : vars) existingNames.insert(vv.fortran_name);
    // One representative WHOLE-MEMBER component designate per flat name (the
    // selector carrying the member's full type), keyed by the flat name.
    llvm::StringMap<hlfir::DesignateOp> memberDg;
    module.walk([&](hlfir::DesignateOp dg) {
      if (!dg.getComponentAttr()) return;  // element / section, not a member
      std::string const flat = traceToDecl(dg.getResult());
      if (flat.empty() || flat.find('_') == std::string::npos) return;
      if (!rootedAtStructDummy(dg)) return;
      // Prefer the WHOLE-MEMBER selector (no own indices) so an array member's
      // full SequenceType is visible; a scalar member has no indices either.
      auto it = memberDg.find(flat);
      if (it == memberDg.end() || dg.getIndices().empty()) memberDg[flat] = dg;
    });
    // Guards ordinary struct chains: only AoR-section reads recover the full member type from an element witness.
    auto readsThroughAoRSection = [&](hlfir::DesignateOp dg) -> bool {
      mlir::Value v = dg.getMemref();
      for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
        if (asSectionOverComponent(v)) return true;
        if (mlir::Value const p = peelBoxReinterpret(v); p != v) {
          v = p;
          continue;
        }
        auto* d = v.getDefiningOp();
        if (!d) return false;
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          if (asInlinedSectionOverComponent(dc)) return true;
          if (auto outer = asAssumedShapeAlias(dc)) {
            v = outer.getResult(0);
            continue;
          }
          if (leadsToComponentDesignate(dc.getMemref())) {
            v = dc.getMemref();
            continue;
          }
          return false;
        }
        if (auto ds = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          v = ds.getMemref();
          continue;
        }
        return false;
      }
      return false;
    };
    for (auto& kv : memberDg) {
      std::string const s = kv.first().str();
      if (existingNames.count(s)) continue;
      // The only witness may be an ELEMENT of a fixed array member (``vec_in(jc,jk) % x(k)``): take the member's type
      // from the record so the companion has full rank.
      mlir::Type memberTy = kv.second.getResult().getType();
      if (auto comp = kv.second.getComponentAttr();
          comp && !kv.second.getIndices().empty() && readsThroughAoRSection(kv.second)) {
        mlir::Type baseTy = peelTypeLayers(kv.second.getMemref().getType());
        if (auto rec = mlir::dyn_cast<fir::RecordType>(baseTy))
          if (mlir::Type const ct = rec.getType(comp.getValue().str())) memberTy = ct;
      }
      mlir::Type peeled = peelTypeLayers(memberTy);
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(peeled)) {
        // Array member: a deferred-shape companion the caller binds from the host.
        std::string const dt = dtypeName(seq.getEleTy());
        if (dt.empty()) continue;  // unsupported element type
        int const memberRank = static_cast<int>(seq.getShape().size());
        // expandDesignateChain prepends the record indices, so the rank is record_dims + member_rank. Exactly one
        // record segment (one or several indices) drives the AoS marshalling. A scalar-struct member keeps its own
        // rank, and several record segments fall back to plain registration.
        MemberChain mc = walkMemberChain(kv.second);
        VarInfo mv;
        mv.fortran_name = s;
        mv.mangled_name = s;
        mv.dtype = dt;
        mv.intent = "in";
        mv.role = "array";
        int recSeg = -1;
        int recSegCount = 0;
        int const nseg = static_cast<int>(mc.record_dims.size());
        for (int i = 0; i < nseg; ++i) {
          if (mc.record_dims[i] == 0) continue;
          // The access memlet keeps only the leaf-most record access, so a constant segment shadowed by an inner record
          // segment adds no dim. One without an inner record does.
          if (mc.record_const[i]) {
            bool innerRecord = false;
            for (int j = i + 1; j < nseg; ++j)
              if (mc.record_dims[j] > 0) {
                innerRecord = true;
                break;
              }
            if (innerRecord) continue;
          }
          ++recSegCount;
          if (recSeg < 0) recSeg = i;
        }
        int const recDims = (mc.ok && recSegCount == 1) ? mc.record_dims[recSeg] : 0;
        // Record extents are resolved caller-side (_sym_from_intrinsic).
        for (int rd = 0; rd < recDims; ++rd) {
          mv.is_dynamic = true;
          mv.shape_symbols.push_back(s + "_d" + std::to_string(rd));
          mv.lower_bounds.emplace_back("1");
        }
        for (int didx = 0; didx < memberRank; ++didx) {
          int64_t const ext = seq.getShape()[didx];
          if (ext == fir::SequenceType::getUnknownExtent()) {
            mv.is_dynamic = true;
            mv.shape_symbols.push_back(s + "_d" + std::to_string(recDims + didx));
            // A runtime extent means a runtime lower bound: "?" (baking 1 gives subset -1 for a 0-based ``arr(0)``).
            mv.lower_bounds.emplace_back("?");
          } else {
            mv.shape_symbols.push_back(std::to_string(ext));
            mv.lower_bounds.emplace_back("1");
          }
        }
        staticComponentLowerBounds(kv.second, recDims, mv.lower_bounds);
        mv.rank = static_cast<int>(mv.shape_symbols.size());
        if (recDims >= 1) {
          // aos_origin_struct is the host expression through the record segment, aos_member_path the rest. No module: a
          // dummy root needs no ``use``.
          int const recIdx = recSeg;
          std::string originStruct = mc.root_dummy;
          for (int i = 0; i <= recIdx; ++i) {
            originStruct += " % " + mc.names[i];
            // A constant hop before the record segment keeps its ``(1)`` here, else the binding emits an illegal
            // Fortran designator. The record segment itself stays bare.
            if (i < recIdx && mc.record_dims[i] > 0 && mc.record_const[i]) originStruct += "(1)";
          }
          std::string memberPath;
          for (int i = recIdx + 1; i < static_cast<int>(mc.names.size()); ++i)
            memberPath += (memberPath.empty() ? "" : "%") + mc.names[i];
          mv.aos_origin_struct = originStruct;
          mv.aos_member_path = memberPath;
          mv.aos_outer_rank = recDims;
          mv.aos_struct_pointer = mc.is_pointer[recIdx];
          mv.aos_struct_static = mc.is_static[recIdx];
          mv.aos_member_pointer = mc.is_pointer.back();
        }
        vars.push_back(std::move(mv));
        existingNames.insert(s);
        continue;
      }
      // (A/C) Integer scalar member used symbolically.
      if (!mlir::isa<mlir::IntegerType>(peeled)) continue;
      unsigned const w = mlir::cast<mlir::IntegerType>(peeled).getWidth();
      std::string const dtype = (w == 64) ? "int64" : (w == 16) ? "int16" : (w == 8) ? "int8" : "int32";
      VarInfo mv = symbolVar(s, s, dtype, "in");  // caller-bound free symbol
      symbolNames.insert(s);
      vars.push_back(std::move(mv));
      existingNames.insert(s);
    }

    // ``ASSOCIATED(x % member)`` renders as ``<flat>_allocated``, which has no declare: mint an int32 symbol the
    // binding seeds from the host's associated()/allocated(). The kernel's ALLOCATE and DEALLOCATE of the member
    // assign the same symbol. For members rooted at a struct dummy or a module-global record.
    auto rootedAtModuleRecord = [](hlfir::DesignateOp dg) -> bool {
      mlir::Value v = dg.getMemref();
      for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) return false;
        if (auto addr = mlir::dyn_cast<fir::AddrOfOp>(d))
          return mlir::isa<fir::RecordType>(fir::unwrapRefType(addr.getType()));
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          auto outer = asAssumedShapeAlias(dc);
          v = outer ? outer.getResult(0) : dc.getMemref();
          continue;
        }
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
          v = cv.getValue();
          continue;
        }
        return false;
      }
      return false;
    };
    auto mintMemberStatus = [&](mlir::Value src) {
      auto* sd = src ? src.getDefiningOp() : nullptr;
      auto dg = sd ? mlir::dyn_cast<hlfir::DesignateOp>(sd) : nullptr;
      if (!dg || !dg.getComponentAttr()) return;  // must be a member designate
      // rooted at a caller struct DUMMY, or at a module-global record
      if (!rootedAtStructDummy(dg) && !rootedAtModuleRecord(dg)) return;
      std::string const flat = traceToDecl(src);
      if (flat.empty() || flat.find('_') == std::string::npos) return;
      std::string const sym = flat + "_allocated";
      if (existingNames.count(sym)) return;
      VarInfo av = symbolVar(sym, sym, "int32", "in");
      symbolNames.insert(sym);
      vars.push_back(std::move(av));
      existingNames.insert(sym);
    };
    module.walk([&](fir::FreeMemOp fm) { mintMemberStatus(peelToDescriptorRef(fm.getHeapref())); });
    module.walk([&](fir::StoreOp store) {
      auto embox = mlir::dyn_cast_or_null<fir::EmboxOp>(store.getValue().getDefiningOp());
      if (embox && mlir::isa_and_nonnull<fir::AllocMemOp>(embox.getMemref().getDefiningOp()))
        mintMemberStatus(store.getMemref());
    });
    module.walk([&](mlir::arith::CmpIOp cmp) {
      bool negated = false;
      mlir::Value const src = matchAssociatedStatusBoxRef(cmp, &negated);
      if (!src) return;
      // A whole module allocatable with no variable of its own: track it with its module origin.
      if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(src.getDefiningOp())) {
        auto addr = mlir::dyn_cast_or_null<fir::AddrOfOp>(decl.getMemref().getDefiningOp());
        auto box = addr ? mlir::dyn_cast<fir::BoxType>(fir::unwrapRefType(addr.getType())) : fir::BoxType{};
        if (!box || !mlir::isa<fir::HeapType>(box.getEleTy())) return;
        std::string const name = traceToDecl(src);
        std::string const sym = name + "_allocated";
        auto origin = decodeModuleGlobalSymbol(addr.getSymbol().getRootReference().getValue().str());
        if (name.empty() || origin.first.empty() || existingNames.count(name) || existingNames.count(sym)) return;
        VarInfo av = symbolVar(sym, sym, "int32", "in");  // caller-bound free symbol
        av.module_origin_mod = origin.first;
        av.module_origin_name = origin.second;
        av.module_origin_allocatable = true;
        symbolNames.insert(sym);
        vars.push_back(std::move(av));
        existingNames.insert(sym);
        return;
      }
      mintMemberStatus(src);
    });
  }

  // Each symbol is seeded once, however many arrays it sizes.
  if (value_symbols && !value_symbols->empty()) {
    std::set<std::string> seen;
    std::vector<ValueSymbol> uniq;
    for (auto& vs : *value_symbols)
      if (seen.insert(vs.symbol).second) uniq.push_back(vs);
    *value_symbols = std::move(uniq);
  }
  return vars;
}

FortranInterfaceInfo extractFortranInterface(mlir::ModuleOp module, const std::string& entry) {
  // The source-level interface must not inherit collision overrides from a previously extracted module.
  clearManglingOverrides();
  FortranInterfaceInfo out;

  // Locate the entry function: by mangled name, else the single public one.
  mlir::func::FuncOp fn;
  module.walk([&](mlir::func::FuncOp f) {
    if (fn) return;
    if (!entry.empty()) {
      if (f.getSymName() == entry) fn = f;
    } else if (!f.isDeclaration() &&
               mlir::SymbolTable::getSymbolVisibility(f) == mlir::SymbolTable::Visibility::Public) {
      fn = f;
    }
  });
  if (!fn || fn.getBody().empty()) return out;

  // Name -> mangled, to find the module of a module-parameter shape bound.
  llvm::StringMap<std::string> nameToMangled;
  module.walk([&](hlfir::DeclareOp d) {
    nameToMangled.try_emplace(extractName(d.getUniqName().str()), d.getUniqName().str());
  });
  auto addUseFromMangled = [&](llvm::StringRef mangled) {
    // Module data only: a procedure local also decodes to (mod, name), and ``use`` of it names a missing module.
    if (mangled.starts_with("_QM") && !isModuleScopeSymbol(mangled)) return;
    auto md = decodeModuleGlobalSymbol(mangled.str());
    if (!md.first.empty() && !md.second.empty()) out.used_modules[md.first].insert(md.second);
  };

  // ``_QM<mod>T<type>`` -> (mod, type); ``_QF..T<type>`` / ``_QT<type>``
  // -> ("", type) for a non-module (host-associated / program) type.
  auto parseRecordName = [](llvm::StringRef rn, std::string& mod, std::string& tname) {
    if (rn.consume_front("_QM")) {
      auto t = rn.find('T');
      if (t != llvm::StringRef::npos) {
        mod = rn.substr(0, t).str();
        tname = rn.substr(t + 1).str();
        return;
      }
    }
    rn.consume_front("_Q");
    auto t = rn.rfind('T');
    tname = (t == llvm::StringRef::npos) ? rn.str() : rn.substr(t + 1).str();
  };

  // Register the layout of every reachable record type. A member has a dtype (scalar or array), or a struct_name
  // (nested record), or neither when unsupported.
  std::function<void(fir::RecordType, const std::string&, const std::string&)> recordStructLayoutRecursive =
      [&](fir::RecordType rec, const std::string& mod, const std::string& tname) {
        if (out.struct_types.find(tname) != out.struct_types.end()) return;
        FortranStructLayout layout;
        layout.name = tname;
        layout.module = mod;
        // Insert before recursing so recursive types terminate.
        auto& slot = (out.struct_types[tname] = std::move(layout));
        std::vector<std::pair<fir::RecordType, std::pair<std::string, std::string>>> nested;
        for (auto& p : rec.getTypeList()) {
          // Pointer-to-record handles have no SoA image: MarshalExternalStructs and FlattenStructs skip them, so this
          // walker must too or the C ABI desyncs.
          if (auto pointee = pointerToRecordMember(p.second)) {
            FortranMemberInfo h;
            h.name = p.first;
            bool const heap = mlir::isa<fir::HeapType>(mlir::cast<fir::BoxType>(p.second).getEleTy());
            h.alloc = heap ? "allocatable" : "pointer";
            parseRecordName(pointee.getName(), h.struct_module, h.struct_name);
            if (!h.struct_name.empty()) {
              nested.emplace_back(pointee, std::make_pair(h.struct_module, h.struct_name));
              slot.handles.push_back(std::move(h));
            }
            continue;
          }
          FortranMemberInfo m;
          m.name = p.first;
          mlir::Type mt = p.second;
          // Box-of-array member: expose the underlying sequence.
          if (auto box = mlir::dyn_cast<fir::BoxType>(mt)) {
            mlir::Type inner = box.getEleTy();
            // The binding must guard these: descriptor bounds of an unallocated member are garbage.
            if (auto heap = mlir::dyn_cast<fir::HeapType>(inner)) {
              m.alloc = "allocatable";
              inner = heap.getEleTy();
            } else if (auto ptr = mlir::dyn_cast<fir::PointerType>(inner)) {
              m.alloc = "pointer";
              inner = ptr.getEleTy();
            }
            mt = inner;
          }
          if (auto seq = mlir::dyn_cast<fir::SequenceType>(mt)) {
            m.rank = static_cast<int>(seq.getShape().size());
            for (auto e : seq.getShape()) {
              if (e == fir::SequenceType::getUnknownExtent())
                m.shape_symbols.emplace_back("?");
              else
                m.shape_symbols.emplace_back(std::to_string(e));
            }
            mt = seq.getEleTy();
          }
          if (std::string const dt = dtypeName(mt); !dt.empty() && !mlir::isa<mlir::ComplexType>(mt)) {
            m.dtype = dt;
          } else if (auto nested_rec = mlir::dyn_cast<fir::RecordType>(mt)) {
            // Nested derived-type member: register its name + module
            // on this member, queue the type for its own layout entry.
            parseRecordName(nested_rec.getName(), m.struct_module, m.struct_name);
            if (!m.struct_module.empty() && !m.struct_name.empty())
              out.used_modules[m.struct_module].insert(m.struct_name);
            if (!m.struct_name.empty()) nested.emplace_back(nested_rec, std::make_pair(m.struct_module, m.struct_name));
          }
          // Complex / character / function pointer: leave both
          // ``dtype`` and ``struct_name`` empty.
          slot.members.push_back(std::move(m));
        }
        for (auto& q : nested) recordStructLayoutRecursive(q.first, q.second.first, q.second.second);
      };

  auto& block = fn.getBody().front();
  for (auto barg : block.getArguments()) {
    auto declareOf = [](mlir::Value v) -> hlfir::DeclareOp {
      for (auto* u : v.getUsers())
        if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) return d;
      return {};
    };
    hlfir::DeclareOp decl = declareOf(barg);
    // A VALUE dummy arrives by value: flang stores it into a local and declares that.
    if (!decl)
      for (auto* u : barg.getUsers())
        if (auto st = mlir::dyn_cast<fir::StoreOp>(u); st && st.getValue() == barg)
          if (auto local = st.getMemref().getDefiningOp<fir::AllocaOp>())
            if ((decl = declareOf(local.getResult()))) break;
    if (!decl) continue;

    FortranArgInfo a;
    a.name = extractName(decl.getUniqName().str());
    a.intent = intentOf(decl.getFortranAttrs());
    // VALUE is a by-value copy: without an INTENT the caller's actual is read only.
    if (a.intent.empty() && hasFortranAttr(decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::value))
      a.intent = "in";
    a.optional = hasFortranAttr(decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::optional);
    if (hasFortranAttr(decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::allocatable)) a.alloc = "allocatable";
    if (hasFortranAttr(decl.getFortranAttrs(), fir::FortranVariableFlagsEnum::pointer)) a.alloc = "pointer";

    // Peel box / ref / heap / pointer wrappers, then a SequenceType for
    // the rank, leaving the element (scalar or RecordType).
    mlir::Type ty = peelTypeLayers(decl.getResult(0).getType());
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(ty)) {
      a.rank = static_cast<int>(seq.getShape().size());
      ty = seq.getEleTy();
    }

    if (auto rec = mlir::dyn_cast<fir::RecordType>(ty)) {
      a.is_struct = true;
      parseRecordName(rec.getName(), a.struct_module, a.struct_name);
      if (!a.struct_module.empty() && !a.struct_name.empty()) out.used_modules[a.struct_module].insert(a.struct_name);
      // Member layouts, once per type, for build_auto_interface.
      if (!a.struct_name.empty()) recordStructLayoutRecursive(rec, a.struct_module, a.struct_name);
    } else {
      a.dtype = dtypeName(ty);  // empty for an unknown element (character), so the Python side raises
    }

    a.shape_symbols = resolveShapeSyms(decl);
    for (auto& s : a.shape_symbols) {
      auto it = nameToMangled.find(s);
      if (it != nameToMangled.end()) addUseFromMangled(it->second);
    }
    out.args.push_back(std::move(a));
  }
  return out;
}

}  // namespace hlfir_bridge
