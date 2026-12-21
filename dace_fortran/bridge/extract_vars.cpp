// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// extract_vars.cpp  --  Collect and classify every hlfir.declare.
// ============================================================================

#include "bridge/extract_vars.h"

#include <algorithm>
#include <cctype>
#include <complex>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

namespace hlfir_bridge {

// ---------------------------------------------------------------------------
// Shape and lower-bound resolution for one declare.
// ---------------------------------------------------------------------------

// ``ShapeOperandInfo`` / ``classifyShapeOperand`` live in trace_utils
// now (shared with declareLowerBounds / extractExtents).

/// Strip the array-descriptor wrappers Flang stacks over an element
/// type -- ``fir.box`` / ``fir.ref`` / ``fir.heap`` / ``fir.ptr`` --
/// repeating until none remain (or ``maxDepth`` is hit).  Used wherever
/// the bridge needs the ``fir.array`` / element type underneath an
/// allocatable / pointer / boxed declare.
static mlir::Type peelTypeLayers(mlir::Type t, int maxDepth = limits::kTypeWrapperPeelDepth) {
  for (int i = 0; i < maxDepth; ++i) {
    if (auto b = mlir::dyn_cast<fir::BoxType>(t)) {
      t = b.getEleTy();
      continue;
    }
    if (auto r = mlir::dyn_cast<fir::ReferenceType>(t)) {
      t = r.getEleTy();
      continue;
    }
    if (auto h = mlir::dyn_cast<fir::HeapType>(t)) {
      t = h.getEleTy();
      continue;
    }
    if (auto p = mlir::dyn_cast<fir::PointerType>(t)) {
      t = p.getEleTy();
      continue;
    }
    break;
  }
  return t;
}

/// Mangled symbol name for an array-element value used as a symbol:
/// ``__sym_<array>_<index>`` (index sanitised to a valid identifier).  Shares
/// the ``__sym_`` prefix with the constant-indexed ``posSymbolName`` so both
/// kinds of array-value symbol read consistently.
static std::string valueSymbolName(const std::string& array, const std::string& index) {
  std::string s = "__sym_" + array + "_";
  for (char const c : index) s += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  return s;
}

/// Recognise an extent that is a *runtime*-indexed array element
/// ``arr(idx)`` (the ICON ``z_raylfac(nrdmax(jg))`` shape pattern): a load of a
/// ``hlfir.designate`` whose index is NOT all-compile-time-constant (the all-const
/// case is handled by ``traceExtentExpr`` -> ``__sym_arr_N``).  Returns
/// ``(array, index_expr)`` -- the array read from and the 1-based Fortran index
/// expression, with the per-dimension indices of a multi-index element
/// (``mat(i, j)``) comma-joined (``"i,j"``) -- or ``nullopt`` when the extent is
/// not such an element.  ``valueSymbolName`` maps the comma to ``_``
/// (``__sym_mat_i_j``) and the builder's seed splits on it to read the element.
static std::optional<std::pair<std::string, std::string>> arrayElementExtent(mlir::Value ext) {
  // Peel the kind-coercion converts and Flang's non-negativity clamp
  // (``max(ext, 0)`` = ``select(cmpi sgt/sge X, 0, X, 0)``) that wrap an
  // automatic-array extent, the same way ``traceExtentExpr`` does, to reach
  // the underlying element load.
  mlir::Value v = ext;
  for (int i = 0; i < limits::kConvertChainDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(d)) {
      auto* cdef = sel.getCondition().getDefiningOp();
      auto cmp = cdef ? mlir::dyn_cast<mlir::arith::CmpIOp>(cdef) : nullptr;
      using P = mlir::arith::CmpIPredicate;
      if (cmp && cmp.getLhs() == sel.getTrueValue() && cmp.getRhs() == sel.getFalseValue() &&
          (cmp.getPredicate() == P::sgt || cmp.getPredicate() == P::sge)) {
        if (auto c = traceConstInt(sel.getFalseValue()); c && *c == 0) {
          v = sel.getTrueValue();
          continue;
        }
      }
      return std::nullopt;  // some other conditional we don't model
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
  // Join the per-dimension 1-based index expressions with ',' (``mat(i, j)`` ->
  // ``"i,j"``).  Each index is a scalar / arithmetic expr with no comma of its
  // own, so the comma cleanly separates dimensions for both ``valueSymbolName``
  // (comma -> ``_``) and the builder's seed (splits, applies ``-1`` per dim).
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

/// The ``traceExtentExpr`` callback that names a runtime-indexed element inside a bound (``8 - lo(k) + 1``) by its
/// value-symbol and records it in ``valueSyms`` for the builder to seed at entry; none without a collector.
static ElementSymbolFn elementValueSymbols(std::vector<ValueSymbol>* valueSyms) {
  if (!valueSyms) return {};
  return [valueSyms](mlir::Value v) -> std::string {
    auto ae = arrayElementExtent(v);
    if (!ae) return "";
    std::string sym = valueSymbolName(ae->first, ae->second);
    valueSyms->push_back({sym, ae->first, ae->second});
    return sym;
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

  // Two unknown-extent sentinels reach the shape op as plain
  // ``arith.constant`` operands and must NOT be stringified into
  // the DaCe descriptor (which rejects negative extents with
  // "Found negative shape in Data"):
  //
  //   * ``fir::SequenceType::getUnknownExtent()`` (= INT64_MIN)  --
  //     the canonical "this dim is dynamic" marker on
  //     ``fir.array<?xT>`` types.
  //   * ``-1``  --  the convention flang uses on the shape op of an
  //     assumed-size dummy (``arr(*)``).  See the IR
  //     ``%shape = fir.shape %c-1 : (index) -> !fir.shape<1>``
  //     emitted for ``real, intent(in) :: src(*)``  --  flang picks
  //     ``-1`` rather than ``INT64_MIN`` here because the operand
  //     is an ``index`` value the runtime would otherwise treat as
  //     a real extent.
  //
  // Either case -> push ``"?"`` so the per-dim synthetic-name
  // fallback at the caller site mints ``<name>_d<i>``.  Any other
  // negative integer is genuinely invalid and we let it surface
  // (flang shouldn't emit such a thing for legal programs).
  auto pushExtent = [&](mlir::Value ext) {
    // Constant extents first -- this catches the dynamic / assumed-size
    // sentinels (INT64_MIN, -1) before they reach traceExtentExpr, which
    // would otherwise stringify them into an invalid negative shape.
    if (auto c = traceConstInt(ext)) {
      if (*c == fir::SequenceType::getUnknownExtent() || *c == -1) {
        syms.emplace_back("?");
        return;
      }
      syms.push_back(std::to_string(*c));
      return;
    }
    // Runtime-indexed array element as an extent (``z_raylfac(nrdmax(jg))``):
    // ``traceExtentExpr`` / ``traceToDecl`` would collapse it to the bare
    // array name, colliding the array with its own data descriptor.  Mint a
    // distinct value-symbol (``__sym_nrdmax_jg``) and record it so the builder
    // seeds it from the element read (and asserts the element stays constant).
    if (auto ae = arrayElementExtent(ext)) {
      std::string const sym = valueSymbolName(ae->first, ae->second);
      syms.push_back(sym);
      if (valueSyms) valueSyms->push_back({sym, ae->first, ae->second});
      return;
    }
    // Symbolic extent.  ``traceExtentExpr`` resolves a scalar, arithmetic,
    // or constant-indexed element extent -- the last as its position
    // symbol (``dims(1)`` -> ``__sym_dims_1``, peeling Flang's
    // ``max(ext, 0)`` clamp) rather than collapsing the element read to
    // its whole-array name the way ``traceToDecl`` would (which then
    // collides the array with its own data descriptor).  It also renders
    // the dynamic gather-temp extent
    // (``arith.select(cmpi_sgt, addi(subi(load_ub, load_lb), 1), 0)``)
    // as a closed-form expression over already-promoted scalar symbols.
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
  // ``fir.shift`` carries no extents (they live on the box); leaving
  // ``syms`` empty lets the caller's SequenceType / synthetic-name
  // fallback supply them, which is correct for assumed-shape.
  for (auto ext : classifyShapeOperand(shape).extents) pushExtent(ext);

  return syms;
}

/// Build the :type:`AllocSitesIndex` (declared in extract_vars.h) with one
/// module walk, so the per-variable helpers below look a name up instead of
/// re-walking the module each time.
AllocSitesIndex buildAllocSitesIndex(mlir::ModuleOp module) {
  AllocSitesIndex idx;
  module.walk([&](fir::AllocMemOp a) {
    if (auto un = a.getUniqName()) idx[un->str()].push_back(a);
  });
  return idx;
}

/// Collect every ``fir.allocmem`` whose ``uniq_name`` matches
/// ``<declUniqName>.alloc``, in IR walk order.  Multiple matches indicate
/// that the user wrote more than one ``ALLOCATE`` for the variable
/// (e.g. across an explicit ``DEALLOCATE`` + re-``ALLOCATE``).
///
/// :param idx: when given, the prebuilt name->sites index is consulted in O(1)
///     instead of walking the module; pass it from a loop over many variables.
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

/// Are these ALLOCATE sites mutually exclusive  --  each in a different
/// branch of one common ``scf.if`` / ``fir.if`` (a conditional ALLOCATE,
/// ``IF (c) ALLOCATE(a(n)) ELSE ALLOCATE(a(m))``) rather than sequential
/// re-allocation (``ALLOCATE; DEALLOCATE; ALLOCATE``)?
///
/// The two differ fundamentally: a conditional ALLOCATE stores to the same
/// box and the array is used jointly after the IF, so it must stay ONE
/// transient with a branch-dependent extent symbol (each branch assigns
/// the extent; they merge at the join).  Versioning it into ``a_alloc1``
/// would split it into two transients and bind post-IF reads statically to
/// whichever branch ran last  --  wrong.
///
/// Recognised shape: every site sits inside one common enclosing if, and
/// no two sites share that if's branch region (so exactly one alloc fires).
bool allocSitesInExclusiveBranches(const std::vector<fir::AllocMemOp>& sites) {
  if (sites.size() < 2) return false;
  // Map each enclosing if of ``op`` to the region of it that holds ``op``.
  auto ifRegions = [](mlir::Operation* op) {
    std::map<mlir::Operation*, mlir::Region*> m;
    for (mlir::Region* r = op->getParentRegion(); r;) {
      mlir::Operation* p = r->getParentOp();
      if (!p) break;
      if (mlir::isa<mlir::scf::IfOp, fir::IfOp>(p)) m[p] = r;
      r = p->getParentRegion();
    }
    return m;
  };
  // Two ops are mutually exclusive iff a common-ancestor if holds them in
  // different regions (then vs else).
  auto exclusive = [&](mlir::Operation* a, mlir::Operation* b) {
    auto am = ifRegions(a);
    for (auto& kv : ifRegions(b)) {
      auto it = am.find(kv.first);
      if (it != am.end() && it->second != kv.second) return true;
    }
    return false;
  };
  for (size_t i = 0; i < sites.size(); ++i)
    for (size_t j = i + 1; j < sites.size(); ++j) {
      fir::AllocMemOp si = sites[i];
      fir::AllocMemOp sj = sites[j];
      if (!exclusive(si.getOperation(), sj.getOperation())) return false;
    }
  return true;
}

/// Trace a ``fir.freemem`` operand back to its owning ``hlfir.declare`` / ``fir.declare`` mangled ``uniq_name``.
static std::string freememDeclUniqName(fir::FreeMemOp fm) {
  mlir::Value cur = fm.getHeapref();
  for (int i = 0; i < limits::kConvertChainDepth && cur; ++i) {
    auto* cd = cur.getDefiningOp();
    if (!cd) break;
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(cd)) {
      cur = cv.getValue();
      continue;
    }
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(cd)) {
      cur = ba.getVal();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(cd)) {
      cur = ld.getMemref();
      continue;
    }
    break;
  }
  if (!cur) return {};
  if (auto* cd = cur.getDefiningOp()) {
    if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(cd)) return decl.getUniqName().str();
    if (auto decl = mlir::dyn_cast<fir::DeclareOp>(cd)) return decl.getUniqName().str();
  }
  return {};
}

/// True iff ``cond`` tests ``ALLOCATED(declName)`` (``box_addr(load(declName)) != 0``).
static bool isAllocatedGuardFor(mlir::Value cond, const std::string& declName) {
  auto cmp = mlir::dyn_cast_or_null<mlir::arith::CmpIOp>(cond.getDefiningOp());
  if (!cmp || cmp.getPredicate() != mlir::arith::CmpIPredicate::ne) return false;
  auto checkSide = [&](mlir::Value v, mlir::Value other) {
    auto c = traceConstInt(other);
    if (!c || *c != 0) return false;
    for (int i = 0; i < limits::kConvertChainDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) break;
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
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
      break;
    }
    if (!v) return false;
    if (auto* d = v.getDefiningOp()) {
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) return decl.getUniqName().str() == declName;
      if (auto decl = mlir::dyn_cast<fir::DeclareOp>(d)) return decl.getUniqName().str() == declName;
    }
    return false;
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
  // The reaching-set walk below only resolves which of *several* sites merge
  // into one buffer; the overwhelmingly common single-ALLOCATE case needs none
  // of it -- and that walk is over the whole enclosing function, which is the
  // expensive part on a fully-inlined entry.  Short-circuit it.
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

  // Structured reaching-set walk.  A new ALLOCATE replaces the current
  // buffer (Fortran allows only one live buffer per name); a DEALLOCATE
  // (bare ``fir.freemem`` or guarded ``if (allocated(a)) deallocate(a)``)
  // kills the reaching set so independent branch-local or post-deallocate
  // lifetimes split into distinct transients; an scf.if / fir.if whose two
  // branches BOTH stay live at the join merges their sites (they are
  // alternatives for the post-IF buffer).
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
      if (auto sif = mlir::dyn_cast<mlir::scf::IfOp>(&op)) {
        if (isAllocCleanupFor(sif.getThenRegion(), sif.getElseRegion(), sif.getCondition(), declName)) {
          reaching.clear();
          continue;
        }
        Reaching const rt = walk(sif.getThenRegion().front(), reaching);
        Reaching const re = sif.getElseRegion().empty() ? reaching : walk(sif.getElseRegion().front(), reaching);
        mergeBranches(rt, re);
        reaching.clear();
        reaching.insert(rt.begin(), rt.end());
        reaching.insert(re.begin(), re.end());
        continue;
      }
      if (auto fif = mlir::dyn_cast<fir::IfOp>(&op)) {
        if (isAllocCleanupFor(fif.getThenRegion(), fif.getElseRegion(), fif.getCondition(), declName)) {
          reaching.clear();
          continue;
        }
        Reaching const rt = walk(fif.getThenRegion().front(), reaching);
        Reaching const re = fif.getElseRegion().empty() ? reaching : walk(fif.getElseRegion().front(), reaching);
        mergeBranches(rt, re);
        reaching.clear();
        reaching.insert(rt.begin(), rt.end());
        reaching.insert(re.begin(), re.end());
        continue;
      }
      // Any other region-bearing op (loops, ...): thread the reaching set
      // through each contained block.  An ALLOCATE inside a loop body
      // re-allocates per iteration -- ``reaching`` simply tracks the last.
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

/// Resolve the runtime shape of one ``fir.allocmem`` site to a symbol
/// name list, the same way ``resolveShapeSyms`` resolves a static
/// declare's shape  --  trace each size operand to its host declare
/// (preferred), fall back to a constant literal, then to ``?``.
/// Inlined-callee alias declares of ``v`` (a declare taking ``v`` as its memref), transitively through
/// alias-of-alias chains, bounded like the other SSA back-walks.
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
    // An array-ELEMENT extent (``ALLOCATE(deeaux(nh(nt),...))``, also ``ngk(1)``, whose position symbol
    // ``__sym_ngk_1`` is seeded at entry) defers to the caller's per-dim synthetic ``<name>_d<i>``, which the
    // ALLOCATE handler binds to the element read IN-SCOPE: an allocatable binds its extent AT the ALLOCATE.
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

/// Recover per-dim lower bounds from an ``ALLOCATE(arr(lb:ub))``
/// site.  Flang lowers this to a chain
///
///     %alloc = fir.allocmem !fir.array<?xT>, %extent
///     %ss    = fir.shape_shift %lb, %extent : !fir.shapeshift<1>
///     %box   = fir.embox %alloc(%ss) : ...
///     fir.store %box, %decl_box_slot
///
/// where the first operand of every (lb, extent) pair on the
/// ``shape_shift`` is the Fortran-declared lower bound.  Find the
/// ``embox`` consuming this allocmem, peel through any
/// ``fir.convert`` wrappers, then read the ``shape_shift``'s
/// lower-bound operands.  Per-dim values are stringified literal
/// integers, ``traceToDecl``-mapped symbol names, or ``"?"`` when
/// neither resolves.
static std::vector<std::string> lowerBoundsFromAllocSite(fir::AllocMemOp alloc) {
  std::vector<std::string> lbs;

  // Walk users for an embox.  ``fir.convert`` may sit between the
  // allocmem result and the embox memref operand; peel it via a
  // tight worklist (depth bounded).
  auto peelToEmbox = [](mlir::Value v) -> fir::EmboxOp {
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      for (auto* u : v.getUsers()) {
        if (auto eb = mlir::dyn_cast<fir::EmboxOp>(u)) return eb;
      }
      // ``fir.convert`` produces a fresh value -- check its users.
      mlir::Value next;
      for (auto* u : v.getUsers()) {
        if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
          next = cv.getResult();
          break;
        }
      }
      if (!next) break;
      v = next;
    }
    return nullptr;
  };
  auto embox = peelToEmbox(alloc.getResult());
  if (!embox) return lbs;

  auto shape = embox.getShape();
  if (!shape) return lbs;
  auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shape.getDefiningOp());
  if (!ss) return lbs;

  // ShapeShift operand layout: (lb_d0, ext_d0, lb_d1, ext_d1, ...).
  auto ops = ss->getOperands();
  for (unsigned i = 0; i < ops.size(); i += 2) {
    if (auto c = traceConstInt(ops[i])) {
      lbs.push_back(std::to_string(*c));
    } else {
      auto n = traceToDecl(ops[i]);
      lbs.push_back(n.empty() ? "?" : n);
    }
  }
  return lbs;
}

/// True iff some ``fir.box_addr`` op in the module reads the
/// allocatable / pointer descriptor of the declare whose
/// (short, post-``extractName``) name is ``shortName``.
/// ``ALLOCATED(arr)`` and ``ASSOCIATED(ptr)`` both lower to
/// ``box_addr(load arr_box) != 0``; if no such reader exists the
/// per-allocatable ``<arr>_allocated`` tracker scalar and its init
/// state are dead weight in the SDFG.
/// Short (post-``extractName``) names that have an ``ALLOCATED`` /
/// ``ASSOCIATED`` reader (a ``fir.box_addr``), built with one module walk. Lets
/// ``needsAllocatedTracker`` look a name up instead of re-walking per variable.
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

static bool hasAllocatedReader(const std::string& shortName, mlir::ModuleOp module,
                               const std::set<std::string>* readerNames = nullptr) {
  if (shortName.empty()) return false;
  if (readerNames) return readerNames->count(shortName) > 0;
  bool found = false;
  module.walk([&](fir::BoxAddrOp ba) {
    if (found) return;
    // ``box_addr``'s operand is normally a ``fir.load`` of a
    // box-ref; trace through that load to the declare.
    auto src = ba.getVal();
    if (auto* sd = src.getDefiningOp())
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(sd)) src = ld.getMemref();
    // ``traceToDecl`` returns the short (extracted) name  --  match
    // against ``shortName``, not the full mangled uniq_name.
    if (traceToDecl(src) == shortName) found = true;
  });
  return found;
}

/// True iff the allocatable / pointer ``declUniqName`` needs the
/// ``<short>_allocated`` tracker scalar  --  either because some
/// kernel-body code writes it (an ALLOCATE / DEALLOCATE site exists,
/// keyed on the full mangled uniq_name) OR because some kernel-body
/// code reads it (an ``ALLOCATED(arr)`` / ``ASSOCIATED(ptr)`` reader
/// exists, keyed on the short post-``extractName`` name).  Dummy /
/// module-level allocatables passed in already-allocated and never
/// queried by ``ALLOCATED(...)`` skip the tracker entirely.
bool needsAllocatedTracker(const std::string& declUniqName, mlir::ModuleOp module, const AllocSitesIndex* idx,
                           const std::set<std::string>* readerNames) {
  if (declUniqName.empty()) return false;
  if (!collectAllocSites(declUniqName, module, idx).empty()) return true;
  return hasAllocatedReader(extractName(declUniqName), module, readerNames);
}

/// Declares (mangled uniq_name) whose allocatable storage is DEALLOCATEd and later ALLOCATEd again somewhere in the
/// module: a genuine RE-allocation, as opposed to the first ALLOCATE of an array the kernel creates itself.  One
/// module walk; a freemem matches a declare by peeling box_addr/load/convert to it.
static std::set<std::string> buildReallocatedNames(mlir::ModuleOp module) {
  std::map<std::string, bool> freed;
  std::set<std::string> reallocated;
  module.walk([&](mlir::Operation* op) {
    if (auto a = mlir::dyn_cast<fir::AllocMemOp>(op)) {
      if (auto un = a.getUniqName()) {
        // Copy: ``un->str()`` is a temporary std::string, and a StringRef bound to it dangles.
        std::string const name = un->str();
        if (llvm::StringRef(name).ends_with(".alloc")) {
          std::string const decl = name.substr(0, name.size() - std::string(".alloc").size());
          if (freed[decl]) reallocated.insert(decl);
        }
      }
      return;
    }
    auto f = mlir::dyn_cast<fir::FreeMemOp>(op);
    if (!f) return;
    mlir::Value ref = f.getHeapref();
    for (int i = 0; i < limits::kSsaBackWalkDepth && ref; ++i) {
      auto* d = ref.getDefiningOp();
      if (!d) break;
      if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        freed[decl.getUniqName().str()] = true;
        break;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        ref = cv.getValue();
        continue;
      }
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
        ref = ba.getVal();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        ref = ld.getMemref();
        continue;
      }
      break;
    }
  });
  return reallocated;
}

/// First ALLOCATE keeps the allocatable's original Fortran name (so
/// every existing single-allocation test stays green); subsequent
/// allocations mint fresh transient names ``<x>_alloc1``,
/// ``<x>_alloc2``, ... one per re-allocation site.
std::string allocAliasName(const std::string& fortran, unsigned site) {
  if (site == 0) return fortran;
  return fortran + "_alloc" + std::to_string(site);
}

/// Render a shape operand's per-dim lower bounds to their string form:
/// literal integers, value-symbol / traced declare names, or extent
/// expressions; ``"?"`` when nothing resolves.  A plain ``fir.shape``
/// carries extents only -- HLFIR guarantees lbs are omitted iff every dim
/// is the Fortran default 1, so it is authoritative as all-1.  No shape
/// operand (deferred shape: ALLOCATABLE / POINTER) yields an empty vector,
/// which proves nothing about the bound.
static std::vector<std::string> renderShapeLowerBounds(mlir::Value shape, std::vector<ValueSymbol>* valueSyms) {
  std::vector<std::string> lbs;
  auto si = classifyShapeOperand(shape);
  if (si.kind == ShapeOperandInfo::None) return lbs;
  if (si.kind == ShapeOperandInfo::Shape) {
    lbs.assign(si.rank, "1");
    return lbs;
  }
  // ``fir.shape_shift`` (lb,ext pairs) and ``fir.shift`` (lbs only) both
  // carry explicit per-dim lower bounds.  An automatic array's bound read
  // from an element (ICON's ``kstart_dd3d(p_patch%id)``) is frozen at entry
  // like its extent: its value-symbol, not the bare array name traceToDecl
  // would give.
  auto element = elementValueSymbols(valueSyms);
  for (auto lb : si.lbs) {
    if (auto c = traceConstInt(lb)) {
      lbs.push_back(std::to_string(*c));
    } else {
      std::string n = element ? element(lb) : "";
      if (n.empty()) n = traceToDecl(lb);
      if (n.empty()) n = traceExtentExpr(lb, element);
      lbs.push_back(n.empty() ? "?" : n);
    }
  }
  return lbs;
}

static std::vector<std::string> resolveLowerBounds(hlfir::DeclareOp decl, std::vector<ValueSymbol>* valueSyms) {
  // ``hlfir-flatten-structs`` lb_hint: authoritative per-dim lower
  // bounds for a synthesised flat companion whose declare carries
  // only a plain ``fir.shape`` (the nested member's real lb lived on
  // the rewritten-away designate's ``fir.shape_shift``).  Consulted
  // before the shape operand so the SequenceType fallback can't
  // default the dims to 1 (E8).
  if (auto hint = decl->getAttrOfType<mlir::ArrayAttr>(kLbHintAttr)) {
    std::vector<std::string> lbs;
    for (auto a : hint) lbs.push_back(mlir::cast<mlir::StringAttr>(a).str());
    return lbs;
  }
  return renderShapeLowerBounds(decl.getShape(), valueSyms);
}

/// True iff ``dg``'s memref chain bottoms out at ``decl``'s result.
/// Walks through the same op set ``traceToDecl`` peels (fir.load,
/// fir.rebox, fir.convert, fir.box_addr, hlfir.designate as a
/// chain link).  Bounded depth to keep the walk cheap.
static bool designateRootedAt(hlfir::DesignateOp dg, hlfir::DeclareOp decl) {
  mlir::Value v = dg.getMemref();
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    v = peelBoxReinterpret(v);  // shared storage-transparent peel
    auto* d = v.getDefiningOp();
    if (!d) return false;
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      if (dc == decl) return true;
      // Inlined-callee aliasing declare: its memref derives from
      // ``decl#0`` (or a peelable chain over it).  Trace through
      // to keep matching designates that live inside inlined
      // subroutines on the same root storage.
      v = dc.getMemref();
      continue;
    }
    if (auto inner = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      v = inner.getMemref();
      continue;
    }
    break;
  }
  return false;
}

/// Static lower-bound inference for deferred-shape allocatable /
/// pointer arrays whose declare carries no explicit bounds.
///
/// Background: ``INTEGER, ALLOCATABLE :: arr(:)`` (or the equivalent
/// dummy-arg form) leaves the lower bound unknown at extract time --
/// it's set at runtime by the upstream ``ALLOCATE(arr(lb:ub))``,
/// which the bridge generally can't see.  ``resolveLowerBounds``
/// returns empty; the caller (line 919/946) fills with ``"1"``s,
/// which is correct iff every access in the body uses an index >= 1.
///
/// ICON breaks that assumption: ``p_patch%edges%start_block(:)`` is
/// declared deferred-shape, allocated upstream with bounds
/// ``min_rlcell_int:max_rlcell_int`` (= ~``-10:7``), and read in the
/// kernel body via literal negative indices like ``end_block(-10)``.
/// Without an offset correction the access lowers to ``end_block[-11]``
/// -- invalid pointer dereference at runtime.
///
/// Inference: a literal index ``N`` appearing on ``arr`` in any
/// ``hlfir.designate`` is a *lower bound on the array's actual lower
/// bound*: the array must extend to at least ``N`` for the access to
/// be valid.  Take the min over all literal indices per dim; if it
/// drops below the current default, replace.  Symbolic indices
/// (loop iterators, indirect table reads) don't contribute -- those
/// are out of scope for this pass.
///
/// Backward-compatible: arrays whose body accesses use only literals
/// ``>= 1`` keep ``lb = "1"`` unchanged.
///
/// Populates ``seenLit`` (out): per-dim flag for whether ANY literal
/// index was observed.  Used by the dummy-arg-allocatable free-offset
/// fallback to distinguish "purely symbolic access (need caller-bound
/// offset)" from "literal-positive access (1-based default is fine)".
/// Try to recover a constant integer that ``v`` evaluates to,
/// peeling one or more ``fir.load %decl`` indirections by scanning
/// the function for ``fir.store <const>, %decl`` writes.
///
/// Used by ``inferLowerBoundsFromLiteralAccesses`` to handle the
/// inlined-callee pattern ICON's ``get_indices_c`` uses:
///
///     irl_end = opt_rl_end             ! ``fir.store -5, %irl_end_decl``
///     i_endidx_in = arr(irl_end)       ! designate index = ``fir.load
///     %irl_end_decl``
///
/// Plain ``traceConstInt`` returns nullopt for the loaded value;
/// this helper recursively peels the inlined-callee chain:
///   * ``hlfir.associate %c-5``        (callee arg materialised by value)
///   * ``hlfir.declare`` aliases       (inlined dummy re-declares)
///   * ``fir.convert``                 (i32 -> i64 index coercions)
///   * ``fir.load %X`` -> ``fir.store <v>, %X``  (local stash)
/// recursing on the stored value at each store.  Returns the
/// most-negative literal that reaches the index (matching the
/// per-dim ``min`` semantics in the caller).  Bounded recursion.
///
/// :param v: SSA value used as a designate index.
/// :param func: enclosing function (scopes the store walk).
/// :param depth: recursion guard.
/// :returns: const value if a literal reaches the index, else nullopt.
/// Writes (``fir.store`` / ``hlfir.assign``) to a function's memrefs, indexed
/// once so ``traceConstIntThroughLoad`` need not re-walk every store/assign per
/// load.  ``byValue`` keys the exact target SSA value; ``byName`` keys
/// ``traceToDecl`` of the target -- the inlined-alias case where a load reads
/// ``decl#1`` while the store wrote ``decl#0``.
struct FuncWrites {
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value, 2>> byValue;
  std::map<std::string, std::vector<mlir::Value>> byName;
};

/// Build (once, cached per function) the store/assign target index.  This
/// replaces two per-load ``func.walk``s that, on a large kernel, re-scanned the
/// whole function for every loaded index -- O(declares x designates x loads x
/// IR), the dominant ``extractVariables`` cost on ICON's ``solve_nh``.
static const FuncWrites& funcWritesFor(mlir::func::FuncOp func, std::map<mlir::Operation*, FuncWrites>& cache) {
  auto it = cache.find(func.getOperation());
  if (it != cache.end()) return it->second;
  FuncWrites& w = cache[func.getOperation()];
  func.walk([&](fir::StoreOp st) {
    w.byValue[st.getMemref()].push_back(st.getValue());
    auto n = traceToDecl(st.getMemref());
    if (!n.empty()) w.byName[n].push_back(st.getValue());
  });
  func.walk([&](hlfir::AssignOp as) {
    w.byValue[as.getLhs()].push_back(as.getRhs());
    auto n = traceToDecl(as.getLhs());
    if (!n.empty()) w.byName[n].push_back(as.getRhs());
  });
  return w;
}

static std::optional<int64_t> traceConstIntThroughLoad(mlir::Value v, mlir::func::FuncOp func,
                                                       std::map<mlir::Operation*, FuncWrites>& writeCache,
                                                       int depth = 0,
                                                       llvm::SmallPtrSet<mlir::Operation*, 16>* visited = nullptr) {
  if (depth > 64 || !v) return std::nullopt;
  if (auto c = traceConstInt(v)) return c;
  auto* def = v.getDefiningOp();
  if (!def) return std::nullopt;
  // SSA def chains are DAGs (a stored value reused by several loads); mark each
  // op once so a shared sub-chain is explored once, not re-walked per path.
  // The most-negative literal is still reached -- each literal's op is visited
  // exactly once and folded into the caller's running min.
  llvm::SmallPtrSet<mlir::Operation*, 16> seen;
  if (!visited) visited = &seen;
  if (!visited->insert(def).second) return std::nullopt;

  // hlfir.associate %c {adapt.valuebyref} -- the callee received
  // the literal by value; its source is the constant.
  if (auto as = mlir::dyn_cast<hlfir::AssociateOp>(def))
    return traceConstIntThroughLoad(as.getSource(), func, writeCache, depth + 1, visited);
  // fir.convert (kind coercion).
  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def))
    return traceConstIntThroughLoad(cv.getValue(), func, writeCache, depth + 1, visited);
  // hlfir.declare alias -- trace its backing memref.
  if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def))
    return traceConstIntThroughLoad(dc.getMemref(), func, writeCache, depth + 1, visited);

  auto ld = mlir::dyn_cast<fir::LoadOp>(def);
  if (!ld) return std::nullopt;
  auto target = ld.getMemref();

  // Candidate writes to this load's target.  The precomputed index yields the
  // same set the old per-load store/assign walks matched via ``sameTarget``:
  // when the target has a declare name, every write to that name (covers the
  // inlined-alias case AND exact-value writes, since a write to ``target`` has
  // the same ``traceToDecl`` name); otherwise exact-value writes only.
  auto targetName = traceToDecl(target);
  const FuncWrites& w = funcWritesFor(func, writeCache);
  std::optional<int64_t> result;
  bool anyNonConst = false;
  size_t nWrites = 0;
  bool stop = false;
  auto consider = [&](mlir::Value writeVal) {
    ++nWrites;
    if (auto c = traceConstIntThroughLoad(writeVal, func, writeCache, depth + 1, visited)) {
      if (!result || *c < *result) result = c;
    } else {
      anyNonConst = true;
    }
    // Once a NON-constant write is seen with >1 write total, the return
    // condition below (``result && (!anyNonConst || nWrites <= 1)``) can never
    // hold and the peel fallback can't fire either (a store WAS reached), so the
    // answer is fixed at ``nullopt``.  Stop -- otherwise a loop counter indexed
    // through ``byName`` re-walks the writes of EVERY same-short-name inlined
    // copy (``i`` / ``jb`` across hundreds of inlined bodies), the dominant
    // extract-vars cost on a fully-inlined entry.
    if (anyNonConst && nWrites > 1) stop = true;
  };
  if (!targetName.empty()) {
    if (auto it = w.byName.find(targetName); it != w.byName.end())
      for (auto wv : it->second) {
        consider(wv);
        if (stop) break;
      }
  } else if (auto it = w.byValue.find(target); it != w.byValue.end()) {
    for (auto wv : it->second) {
      consider(wv);
      if (stop) break;
    }
  }
  // A target WRITTEN with a NON-constant value (a mutated accumulator like
  // ``ictr = ictr + 1``, or a runtime / module-global source) is NOT a fixed
  // literal: its constant inits (``ictr = 0``) do NOT determine its value at the
  // access, so folding them poisons the lower-bound inference.  ICON's
  // ``edge2edge_viavert_coeff(.., ictr)`` (ictr initialised to 0 then
  // incremented) otherwise mis-infers lb=0 -> offset 0 -> an off-by-one read of
  // that pointer member.  Only a target whose EVERY write folds -- a
  // single-store inlined-callee dummy, or several constant call-site stores --
  // yields a bound.  A DIRECT literal index (``a(-10)``) never reaches here (it
  // folds at ``traceConstInt`` above), so genuine explicit negative bounds are
  // unaffected.
  if (result && (!anyNonConst || nWrites <= 1)) return result;

  // No store reached -- the load may read a declare that aliases an
  // ``hlfir.associate`` (inlined by-value dummy with no explicit
  // store).  Peel the load target through the declare chain.
  if (auto* tdef = target.getDefiningOp()) {
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(tdef))
      return traceConstIntThroughLoad(dc.getMemref(), func, writeCache, depth + 1, visited);
  }
  return std::nullopt;
}

/// Per-``hlfir.designate`` constant index literals (one slot per index dim,
/// nullopt when non-constant), computed once and cached.  ``designatesByDecl``
/// registers a designate under EVERY declare in its alias/peel chain, so on a
/// fully-inlined entry a hot root array's designate is processed under many
/// declares -- without this memo the (expensive) ``traceConstIntThroughLoad``
/// walk re-ran per (designate, chain-declare) pair, the dominant extraction cost
/// on h_psi.  Pure function of the designate + entry func, so caching is exact.
using DesignateLiterals = llvm::SmallVector<std::optional<int64_t>, 4>;
static const DesignateLiterals& designateIndexLiterals(hlfir::DesignateOp dg, mlir::func::FuncOp func,
                                                       std::map<mlir::Operation*, FuncWrites>& writeCache,
                                                       llvm::DenseMap<mlir::Operation*, DesignateLiterals>& cache) {
  auto it = cache.find(dg.getOperation());
  if (it != cache.end()) return it->second;
  DesignateLiterals lits;
  // Peel a single ``fir.load %x`` indirection (inlined-callee pattern: caller
  // passes -5, callee stores it to a local, then loads it for the index).
  for (auto idx : dg.getIndices()) lits.push_back(traceConstIntThroughLoad(idx, func, writeCache));
  return cache.try_emplace(dg.getOperation(), std::move(lits)).first->second;
}

static void inferLowerBoundsFromLiteralAccesses(
    hlfir::DeclareOp decl, std::vector<std::string>& lbs, int rank, std::map<mlir::Operation*, FuncWrites>& writeCache,
    const llvm::DenseMap<mlir::Operation*, llvm::SmallVector<hlfir::DesignateOp, 4>>& designatesByDecl,
    llvm::DenseMap<mlir::Operation*, DesignateLiterals>& dgLitCache, std::vector<bool>* seenLitOut = nullptr) {
  if (rank <= 0) return;
  auto func = decl->getParentOfType<mlir::func::FuncOp>();
  if (!func) return;

  std::vector<int64_t> minLit(rank, std::numeric_limits<int64_t>::max());
  std::vector<bool> seenLit(rank, false);

  // Designates rooted at ``decl`` are looked up from the once-built index
  // (see the builder in ``extractVariables``) instead of re-walking every
  // designate in the function per declare; each designate's constant index
  // literals are themselves memoised (``designateIndexLiterals``).
  auto dit = designatesByDecl.find(decl.getOperation());
  if (dit != designatesByDecl.end())
    for (auto dg : dit->second) {
      const DesignateLiterals& lits = designateIndexLiterals(dg, func, writeCache, dgLitCache);
      unsigned const nIdx = std::min<unsigned>(lits.size(), static_cast<unsigned>(rank));
      for (unsigned d = 0; d < nIdx; ++d)
        if (lits[d]) {
          minLit[d] = std::min(*lits[d], minLit[d]);
          seenLit[d] = true;
        }
    }

  if (static_cast<int>(lbs.size()) < rank) lbs.resize(rank, "1");
  for (int d = 0; d < rank; ++d) {
    if (!seenLit[d]) continue;
    // Only adjust the current default ``"1"`` (the bridge's
    // unknown-bound fallback).  An explicit non-default value
    // (e.g. extracted from a fir.ShapeShiftOp on the declare)
    // wins -- it's authoritative source-of-truth.
    if (lbs[d] != "1") continue;
    int const curr = 1;
    if (minLit[d] < curr) lbs[d] = std::to_string(minLit[d]);
  }

  if (seenLitOut) *seenLitOut = std::move(seenLit);
}

/// Find the fir.do_loop induction variable's Fortran name by looking for
/// `fir.store %block_arg, %alloca` in the loop body.
static std::string traceLoopIter(fir::DoLoopOp loop) {
  for (auto& op : loop.getRegion().front())
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      auto n = traceToDecl(st.getMemref());
      if (!n.empty()) return n;
    }
  return "";
}

/// Walk the defining-op graph backwards from an integer-valued
/// expression, collecting the Fortran names of every ``hlfir.declare``'d
/// integer scalar that feeds into it.  Used by pass 2c to promote scalars
/// that appear in an array-index expression (``a(base + jh)`` -> ``base``
/// is a symbol) and by pass 2d for loop / branch-condition scalars.
///
/// The principle is the same for both: a scalar whose value reaches an
/// index subset or a control-flow condition must be a symbol, because
/// DaCe memlet subsets and interstate conditions are symbolic.  Writing
/// to a symbol then routes the assignment through the interstate-edge
/// path in ``_emit_assign``, keeping the value live across states.
///
/// Recognised shape: ``arith.cmp*`` (condition leaf), the integer
/// arithmetic Flang emits inside an index (``arith.addi/subi/muli/
/// divsi/divui/remsi/remui``), the logical combinators / int casts the
/// lift-cf-to-scf chain wraps a condition in (``arith.xori/andi/ori/
/// trunci/extui/extsi``) and ``fir.convert``.  Stops at a ``fir.load``
/// (hands off to ``traceToDecl``) or an op it doesn't recognise.
// Peel ``fir.convert`` / logical width casts / ``hlfir.no_reassoc`` off ``val`` in place.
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

// True when the integer scalar stored at ``memref`` is defined by a ``select`` (Fortran ``MERGE`` /
// a conditional index) WHOSE CONDITION is a materialized data scalar -- i.e. a ``fir.load`` of a
// stored logical, not an inline comparison.  Only that shape is unsafe to symbol-promote: the
// interstate symbol-write path models a trivial single-array-read RHS, so promoting it reads the
// condition scalar as a bare symbol with no dataflow edge, and an index built from this scalar is
// then emitted before the condition scalar's data producer (the ``lvn_pos`` read-before-write
// miscompile: ``ilc = MERGE(cidx(j,1), cidx(j,2), lvn_pos)`` used as ``arr(ilc)`` ordered ``ilc``
// ahead of ``lvn_pos = vn>=0``).  Leaving it un-promoted routes it through the tasklet/data path,
// exactly as the logical/float exclusion below already does.
//
// A select whose condition is an inline ``arith.cmp*`` (Fortran ``MIN``/``MAX``, or ``MERGE`` with a
// literal comparison predicate) has no such hazard -- the comparison reads its operands through the
// tasklet's own connectors -- and MUST stay promotable: those results are used as array subscripts
// (``ikp1 = MIN(nlev, ikidx(...)+2)`` indexing ``theta_v(...,ikp1,...)``), and demoting them drops
// them onto the select tasklet path, which strips an array-element branch's subscript to a bare
// pointer (``min(nlev, ikidx+2)`` -> ``min(int&,int*)``, a hard compile error).  Walks the scalar's
// own users (cheap -- a scalar has few), not the whole function.
static bool integerScalarIsSelectDefined(mlir::Value memref) {
  if (!memref) return false;
  for (auto* user : memref.getUsers()) {
    // The scalar is written either by ``fir.store`` or ``hlfir.assign`` (both are what funcWritesFor
    // indexes); check the stored/assigned value for a select in each.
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
    // Only the data-scalar-condition shape is unsafe: the select's condition must peel to a
    // ``fir.load`` (a stored logical read back as a bare symbol).  An inline ``arith.cmp*`` condition
    // is safe and must remain promotable.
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
  // Index expressions form a DAG: one arith sub-expression (a shared ``base``,
  // a reused induction term) feeds many ``hlfir.designate`` indices and recurs
  // within a single index.  Without a visited set the operand recursion
  // re-explores shared subtrees, which is exponential on a real kernel (ICON's
  // ``solve_nh`` spins here for tens of minutes at 100% CPU).  Visit each
  // defining op once instead: a fresh set is seeded on the top-level call and
  // threaded through the recursion, making the walk linear in the DAG size.
  llvm::SmallPtrSet<mlir::Operation*, 32> seen;
  if (!visited) visited = &seen;
  if (!visited->insert(def).second) return;

  // Comparison leaves: recurse into both operands to catch both sides
  // of ``i < n`` (i and n both become symbols if they're declared).
  if (mlir::isa<mlir::arith::CmpFOp, mlir::arith::CmpIOp>(def)) {
    for (auto operand : def->getOperands()) collectIntegerScalarReads(operand, out, visited);
    return;
  }

  // Integer arithmetic inside an index expression (``base + jh``,
  // ``c*i + d``), the logical combinators and int casts the
  // lift-cf-to-scf chain emits: recurse into every operand so each
  // declared scalar leaf is promoted.
  if (mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::DivSIOp,
                mlir::arith::DivUIOp, mlir::arith::RemSIOp, mlir::arith::RemUIOp, mlir::arith::XOrIOp,
                mlir::arith::AndIOp, mlir::arith::OrIOp, mlir::arith::TruncIOp, mlir::arith::ExtUIOp,
                mlir::arith::ExtSIOp, fir::ConvertOp>(def)) {
    for (auto operand : def->getOperands()) collectIntegerScalarReads(operand, out, visited);
    return;
  }

  // ``hlfir.no_reassoc`` is Flang's reassociation-barrier wrapper around an
  // index operand (``a(x_bidx + 1)`` -> ``addi(no_reassoc(load x_bidx), 1)``);
  // transparent for symbol collection.  Recurse into the wrapped value so the
  // scalar leaf behind it is promoted -- else an access-used computed scalar
  // (histogram ``x_cb1(x_bidx + 1)``) stays a transient the memlet subset can't
  // allocate.  Mirrors the buildIndexExpr / control_flow no_reassoc passthroughs.
  if (def->getName().getStringRef() == "hlfir.no_reassoc" && def->getNumOperands() == 1) {
    collectIntegerScalarReads(def->getOperand(0), out, visited);
    return;
  }

  // Scalar read: trace to its declare; every op on the trace chain
  // (fir.load + hlfir.declare) resolves to the Fortran name.  Only
  // collect INTEGER-typed scalars -- float and LOGICAL scalars used
  // in branch conditions (e.g. ``IF (zsupsat > zepsec)``,
  // ``IF (llo1)`` where ``llo1 = (a>b) .AND. (c>d) .AND. ...``) must
  // stay as plain scalars so their assignments route through the
  // tasklet path (which preserves complex RHS like
  // ``MAX((a-b*c)/d, 0)`` or a multi-AND boolean expression); the
  // interstate-edge path used for symbol writes only handles trivial
  // single-array-read RHSs, so promoting a non-integer scalar here
  // drops everything past the first array read in the expression.
  if (mlir::isa<fir::LoadOp>(def)) {
    if (v.getType().isIntOrIndex()) {
      // A select/MERGE-defined index scalar is data-derived, not a symbol -- see
      // integerScalarIsSelectDefined.  Leave it un-promoted so its assignment stays on the tasklet
      // path and the condition scalar keeps its dataflow edge.
      if (integerScalarIsSelectDefined(mlir::cast<fir::LoadOp>(def).getMemref())) return;
      auto n = traceToDecl(v);
      if (!n.empty()) out.insert(n);
    }
    return;
  }

  // Anything else (constants, an unrecognised producer, ...)  --  trace
  // through traceToDecl as a last resort; it already handles several
  // pass-through ops.  Same integer-only filter so non-integer scalars
  // don't get promoted to symbols here either.
  if (v.getType().isIntOrIndex()) {
    auto n = traceToDecl(v);
    if (!n.empty()) out.insert(n);
  }
}

// Extract the dense initial values of a ``fir.global ... constant``
// op into a flat ``std::vector<double>`` (row-major).  Returns an
// empty vector when the global isn't a recognisable constant pool
// entry (no initialiser, non-dense init, non-numeric element type).
//
// Background: Flang lowers Fortran array literals like
// ``(/ 2.0d0, 3.0d0, 4.0d0 /)`` to a read-only ``fir.global`` with
// a ``dense<[...]>`` attribute, addressed via ``fir.address_of``.
// We surface the data on the corresponding VarInfo so the SDFG
// builder can synthesise an init state writing those values into
// the transient  --  the kernel's reads then see the right data
// instead of zeros.
//
// All values widen to ``double`` for transport; the Python side
// narrows to the actual SDFG dtype (``int32`` / ``float32`` / ...)
// at descriptor-write time.
static std::vector<double> extractGlobalInitData(fir::GlobalOp gop) {
  std::vector<double> out;
  if (!gop) return out;
  // Path 1: a ``DenseElementsAttr`` initialiser living directly on the
  // ``fir.global`` op.  Two Fortran shapes lower this way -- both are an
  // "array of constants" that the SDFG bakes into a constexpr array
  // (``sdfg.add_constant``) downstream:
  //   * ``parameter, dimension(...) :: x = (/ ... /)`` / ``parameter ::
  //     x = <literal>``  --  the global is marked ``constant``;
  //   * a DATA-statement-initialised array (``real :: c(3); data c
  //     /.../``  --  an array of extrapolation / coefficient constants,
  //     common in scientific codes).  The global is NOT marked
  //     ``constant`` (DATA variables are mutable), but the dense
  //     attribute is still its canonical static initial data.
  // Extract in BOTH cases; the classification downstream bakes a
  // read-only one and seeds a kernel-written one (``is_written``).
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
  // Path 2: scalar ``fir.global`` (e.g. ``real :: bob = 1`` declared
  // at module scope without ``parameter``).  The initialiser lives
  // in the body as an ``arith.constant`` feeding a ``fir.has_value``
  // terminator.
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

// Trace a declare's memref back to the global it references via
// ``fir.address_of``.  Returns the symbol name (without leading
// ``@``) or empty string if the chain doesn't end at an address_of.
// Walks through ``fir.convert`` shims that flang occasionally
// inserts between the address_of and the declare's memref.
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

/// A module-scope VARIABLE symbol is ``_QM<module>E<entity>`` -- the first scope separator after the lowercase
/// module name is ``E``.  A module-PROCEDURE SAVE-local is ``_QM<module>F<proc>E<entity>`` (an ``F``/``P`` scope
/// before the ``E``); it is function-private, NOT host-shared module data.
static bool isModuleScopeSymbol(llvm::StringRef sym) {
  if (!sym.consume_front("_QM")) return false;
  for (char const ch : sym)
    if (std::isupper(static_cast<unsigned char>(ch))) return ch == 'E';
  return false;
}

/// Storage of this ALLOCATABLE declare belongs to the caller: an entry/callee dummy (block arg of a func) or a
/// module-scope global the kernel does not own.  Its extent is the caller's buffer extent, part of the ABI.
static bool hasCallerStorage(hlfir::DeclareOp op) {
  if (auto blk = mlir::dyn_cast<mlir::BlockArgument>(op.getMemref())) {
    if (mlir::isa_and_nonnull<mlir::func::FuncOp>(blk.getOwner()->getParentOp())) {
      std::string const entry = getEntryScope();
      return entry.empty() || getFScope(op.getUniqName().str()) == entry;
    }
  }
  std::string const sym = traceToGlobalSymbol(op.getMemref());
  return !sym.empty() && isModuleScopeSymbol(sym);
}

/// Whether the global ``sym`` is allocated and freed within the call: its ``ALLOCATE`` and ``DEALLOCATE`` sites, in
/// program order, alternate starting with an ``ALLOCATE`` and ending with a ``DEALLOCATE`` (QE's ``qgm``: allocated by
/// ``qvan_init``, freed by ``qvan_clean``). Such a global is unallocated before and after the call, so it carries no
/// host state: the kernel owns it as a scratch buffer sized where it is allocated.
///
/// shortcut: program order, not control flow -- an ALLOCATE and a DEALLOCATE under different conditions read as
/// paired; upgrade to a dominance check if a kernel ever frees a global on a path that did not allocate it.
static bool allocatedAndFreedWithinCall(const std::string& sym, mlir::ModuleOp module) {
  std::string const allocName = sym + ".alloc";
  std::vector<bool> isAlloc;  // the alloc (true) / free (false) sites of ``sym``, in program order
  module.walk([&](mlir::Operation* op) {
    if (auto a = mlir::dyn_cast<fir::AllocMemOp>(op)) {
      if (auto un = a.getUniqName(); un && un->str() == allocName) isAlloc.push_back(true);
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
    if (traceToGlobalSymbol(ref) == sym) isAlloc.push_back(false);
  });
  if (isAlloc.empty() || isAlloc.size() % 2 != 0) return false;
  for (size_t i = 0; i < isAlloc.size(); ++i)
    if (isAlloc[i] != (i % 2 == 0)) return false;
  return true;
}

std::pair<std::string, std::string> decodeModuleGlobalSymbol(const std::string& sym) {
  llvm::StringRef s(sym);
  // Module data only.  ``_QF`` = function-scope SAVE local (private,
  // not caller-bindable), ``_QP`` = program/procedure, ``_QQ`` =
  // compiler-synthesised (read-only literal constant pool); none of
  // those is a ``USE``-importable module global.
  if (!s.consume_front("_QM")) return {};
  // The entity is the segment after the FINAL scope separator.  For a
  // plain module variable the symbol is ``_QM<mod>E<entity>``; for a
  // submodule / nested-module member Flang inserts further ``S`` / ``N``
  // scope letters before the terminal ``E`` (``_QM<mod>S<sub>E<ent>``).
  // We split on the last ``E`` so the module segment carries whatever
  // inner scoping Flang produced  --  the emitter only needs a name it
  // can ``USE``; the top-level module name is its leading token, and
  // ``USE`` of a submodule member resolves through the parent module.
  auto eP = s.rfind('E');
  if (eP == llvm::StringRef::npos || eP == 0 || eP + 1 >= s.size()) return {};
  std::string const mod = s.substr(0, eP).str();
  std::string const name = s.substr(eP + 1).str();
  // Reject names that still contain scope letters or dots  --  those
  // are compiler-internal (type-info tables, constructor thunks), not
  // user module data.  A real Fortran entity name is lower-case
  // identifier characters only (Flang lowercases source identifiers).
  for (char const c : name)
    if (!std::islower(static_cast<unsigned char>(c)) && !std::isdigit(static_cast<unsigned char>(c)) && c != '_')
      return {};
  if (mod.empty()) return {};
  return {mod, name};
}

// True iff the module-scope global ``sym`` is written anywhere in the module
// (a ``fir.store`` to it, or an ``hlfir.assign`` to it or to an
// ``hlfir.designate`` rooted at it -- e.g. an element write ``tablew(i) =
// ...``).  Distinguishes a written module-scope scratch global (a lookup
// table an init routine such as ``qsmith_init_w`` fills, then a reader
// consumes) from a read-only caller-supplied config global: the former is
// the kernel's own transient, not an input the caller must provide.
/// Set of global symbols written somewhere in the module, built with one walk.
/// Mirrors ``globalIsWritten``'s per-symbol logic (a write is a store/assign
/// whose target is a global-backed declare's result, or a designate rooted at
/// one) so a variable-loop caller can look a symbol up instead of re-walking
/// the module -- twice -- per global-backed variable.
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
  auto markWrite = [&](mlir::Value dest) {
    auto it = symByResult.find(dest);
    if (it != symByResult.end()) {
      written.insert(it->second);
      return;
    }
    if (auto* dd = dest.getDefiningOp())
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(dd))
        for (auto& [d, sym] : globalDecls)
          if (designateRootedAt(dg, d)) {
            written.insert(sym);
            break;
          }
  };
  module.walk([&](mlir::Operation* op) {
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op))
      markWrite(st.getMemref());
    else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op))
      markWrite(as.getLhs());
  });
  return written;
}

static bool globalIsWritten(const std::string& sym, mlir::ModuleOp module,
                            const std::set<std::string>* writtenGlobals = nullptr) {
  if (writtenGlobals) return writtenGlobals->count(sym) > 0;
  llvm::SmallVector<hlfir::DeclareOp, 4> decls;
  module.walk([&](hlfir::DeclareOp d) {
    if (traceToGlobalSymbol(d.getMemref()) == sym) decls.push_back(d);
  });
  if (decls.empty()) return false;
  auto writes = [&](mlir::Value dest) -> bool {
    for (auto d : decls) {
      if (dest == d.getResult(0) || dest == d.getResult(1)) return true;
      if (auto* dd = dest.getDefiningOp())
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(dd))
          if (designateRootedAt(dg, d)) return true;
    }
    return false;
  };
  bool written = false;
  module.walk([&](mlir::Operation* op) {
    if (written) return;
    if (auto st = mlir::dyn_cast<fir::StoreOp>(op)) {
      if (writes(st.getMemref())) written = true;
    } else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(op)) {
      if (writes(as.getLhs())) written = true;
    }
  });
  return written;
}

// ---------------------------------------------------------------------------
// Shared extraction-state setup (D1, D2, D4, latent #1, #2, #8)
// ---------------------------------------------------------------------------

namespace {

// Fortran intrinsics the bridge renders inline as bare Python tokens
// in tasklet bodies / interstate-edge expressions.  A user variable
// sharing one of these names would shadow the intrinsic in
// ``emit_tasklet``'s regex rewriter -- the rewriter walks token
// matches and replaces with ``_in_<token>_<N>``, silently corrupting
// the intrinsic call.  We HARD-REJECT these because there's no way
// to disambiguate the bridge's rendering (``max(a, b)``) from a
// user-named variable ``max``.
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

// Names reserved by SymPy's symbolic expression layer.  SymPy treats
// these as built-in constants regardless of any local binding, so an
// interstate-edge expression like ``pi = pi + 1`` would be silently
// parsed with ``pi`` as the constant pi.  These names are TOO COMMON
// in real Fortran code to reject (``pi`` math constant, ``e`` Euler) --
// so we RENAME locals on extraction to ``fortran_<short>``.
// Dummies (signature variables) are EXEMPT from the rename to preserve
// the caller-side ABI; their existing Python-side reserved-name shield
// (``builder/__init__.py::_RESERVED_DACE_NAMES``) handles sanitisation
// in specific contexts (memlet subsets) without changing the signature.
//
// EXCLUDED from this set on purpose:
//   * ``i`` -- the universal Fortran loop iterator.  SymPy DOES treat
//     bare ``i`` as the imaginary unit, but renaming it to
//     ``fortran_i`` collides with DaCe's LoopRegion iterator-symbol
//     machinery (``_loop_it_<N>`` on the loop labelled
//     ``loop_fortran_i_0``) and surfaces as ``InvalidSDFGError: Loop
//     iterator must not appear on the LHS of an interstate-edge
//     assignment``.  ``i`` virtually always IS a loop iterator (which
//     DaCe handles as a LoopRegion symbol, not a sympy expression
//     leaf), so the rename does more harm than good.  The rare
//     ``i``-as-complex-scalar case is covered by the existing
//     complex-literal lowering, not this set.
//   * ``im`` / ``re`` -- handled by the Python shield (complex-part
//     field name convention is too universal to fight at the bridge).
//   * ``test`` / ``doctest`` -- handled by the Python shield (renamed
//     to ``program_test`` / ``program_doctest`` via the existing
//     ``_RESERVED_DACE_NAMES`` path).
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

// Walk every user-declared hlfir.declare in the module.  Two passes:
//
//   * Hard-reject when a short name collides with a Fortran intrinsic
//     the bridge emits as a bare token (``max``, ``sin``, etc.) --
//     no way to disambiguate, fail fast with a diagnostic.
//
//   * Auto-rename when a short name collides with a SymPy reserved
//     constant / function (``i``, ``pi``, ``re``, ``im``, ...) --
//     install a ``kManglingOverride`` so every subsequent
//     ``extractName`` call returns ``fortran_<short>``.  The binding
//     emitter is expected to preserve the user-facing Fortran name on
//     the SDFG signature side; internal references all see the
//     prefixed form so SymPy's symbolic engine cannot collapse the
//     variable into a constant.
//
// Skip compiler-synthesised aliases (assumed-shape inlining
// duplicates) -- those route through ``traceToDecl`` to their entry-
// scope original, which will be processed on its own walk hit.
void rejectOrRenameReservedShortNames(mlir::ModuleOp module) {
  const auto& rejected = kRejectedIntrinsicNames();
  const auto& sympyReserved = kSympyReservedNames();
  std::set<std::string> hardHits;
  std::set<std::string> softHits;

  module.walk([&](hlfir::DeclareOp decl) {
    if (asAssumedShapeAlias(decl)) return;
    auto un = decl.getUniqName().str();
    auto p = un.rfind('E');
    std::string const shortName = p != std::string::npos ? un.substr(p + 1) : un;
    if (shortName.empty()) return;
    std::string lower;
    lower.reserve(shortName.size());
    for (char const c : shortName) lower.push_back(static_cast<char>(std::tolower(c)));
    // Dummy arguments (variables with an ``intent_*`` attribute) are
    // user-facing on the SDFG signature -- the binding layer maps
    // caller-side ``x=...`` directly to the SDFG arg name, so a silent
    // rename to ``fortran_x`` would break the call.  Computed once and
    // shared by both the intrinsic-shadow and SymPy-reserved branches.
    bool isDummy = false;
    if (auto fattrs = decl.getFortranAttrs()) {
      auto fa = *fattrs;
      isDummy = bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_in) ||
                bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_out) ||
                bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_inout);
    }
    if (rejected.count(lower)) {
      // A user VARIABLE whose name shadows an intrinsic the bridge
      // renders as a bare token (``max``, ``sum``, ``sqrt``, ...).
      // Flang only emits this ``hlfir.declare`` when the name is
      // actually USED as a variable -- it has already resolved the
      // name-vs-intrinsic ambiguity for us.  A dead
      // ``DOUBLE PRECISION :: max`` that the code never reads (QE's
      // case) is dropped by Flang, so we never see it here and the real
      // ``max(...)`` intrinsic calls render normally.  When the declare
      // DOES exist, RENAME the variable to ``var_<short>``: the mangling
      // override only rewrites references that flow through THIS declare,
      // so genuine intrinsic ``max(...)`` calls (separate ``hlfir`` ops)
      // keep rendering as ``max(...)``.  A DISTINCT prefix from the
      // SymPy-reserved ``fortran_<short>`` (a variable shadowing a
      // CONSTANT) makes the two collision kinds self-documenting:
      // ``var_max`` reads as "the user variable max, not the function".
      // DUMMIES keep the hard-reject -- their short name is the
      // user-facing SDFG arg and (unlike the SymPy names) there is no
      // Python-side shield to sanitise an intrinsic collision on the
      // signature.
      if (isDummy) {
        hardHits.insert(lower + " (mangled: " + un + ")");
        return;
      }
      setManglingOverride(un, "var_" + lower);
      softHits.insert(lower);
      return;
    }
    if (sympyReserved.count(lower)) {
      // SymPy reserved constants (``pi``, ``e``, ...).  Dummies stay
      // un-renamed and rely on the Python-side reserved-name shield
      // (``builder/__init__.py::_RESERVED_DACE_NAMES``) which sanitises
      // specific contexts (memlet subsets) without changing the
      // signature.
      if (isDummy) return;
      // Install a mangling override that prefixes the short name with
      // ``fortran_``.  ``extractName`` consults
      // ``kManglingOverride`` first (trace_utils.cpp:60) so every
      // downstream consumer of this declare's name sees the prefixed
      // form.
      std::string const prefixed = "fortran_" + lower;
      setManglingOverride(un, prefixed);
      softHits.insert(lower);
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
  // softHits are silent (renamed transparently) -- log only at debug.
  (void)softHits;
}

// Pass 0b -- multi-callsite ``_call<idx>`` rename.  Mutates the IR;
// idempotent (a re-run sees groups of size 1 after the first rename
// and is a no-op).  Extracted here so both ``extractVariables`` and
// ``extractAST`` see post-rename names in the collision pre-walk.
void runMultiCallsiteDisambiguation(mlir::ModuleOp module) {
  // Peel exactly the wrapper set the section-alias recogniser walks
  // (``v.role == "array"`` view-alias detection below, extract_vars.cpp
  // ~2583): ``fir.convert`` / ``fir.box_addr`` / ``hlfir.copy_in`` /
  // ``fir.embox`` / ``fir.load`` / ``fir.rebox``.  The two MUST agree: a
  // dummy the recogniser turns into a ``section_alias`` but that this
  // walk stops short of is NOT eligible for the ``_call<idx>`` rename, so
  // its N inlined clones keep ONE shared ``uniq_name`` and collapse in
  // ``builder.arrays`` (keyed by short ``fortran_name``).  When those
  // clones bind to DIFFERENT sources (the ICON ``grad_fd_norm_oce_3d_onblock``
  // output dummy ``grad_norm_psi_e``: one call-site -> a local transient,
  // three -> the ``p_diag%grad`` component) the collapse SILENTLY DROPS the
  // foreign clones' writes.  A subset peel here (only convert + box_addr)
  // left every ``copy_in``-materialised section (Flang's contiguous-buffer
  // pack for a non-contiguous actual) short of the designate.
  auto leadsToDesignate = [](mlir::Value v) -> bool {
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return false;
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
        continue;
      }
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
        v = ba.getVal();
        continue;
      }
      if (auto cp = mlir::dyn_cast<hlfir::CopyInOp>(d)) {
        v = cp.getVar();
        continue;
      }
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
        v = eb.getMemref();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        v = ld.getMemref();
        continue;
      }
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
        v = rb.getBox();
        continue;
      }
      if (mlir::isa<hlfir::DesignateOp>(d)) return true;
      return false;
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

  // A clone that reinterprets its actual's rank (``b(ldb, *)`` bound to ``ps(nkb, npol, m)``) reaches the source
  // declare through a bare ``fir.convert``, no designate, so the loop above leaves it the shared uniq_name. A sibling
  // clone that only aliases its actual (``b`` bound to ``vkb``) names that uniq_name after the actual, and the
  // reinterpreting clone keyed the same would turn the actual itself (QE h_psi's ``hpsi`` dummy) into a view of
  // ``ps``. Each reinterpreting clone gets its own name.
  auto rankOf = [](mlir::Value val) -> int {
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(peelTypeLayers(val.getType()))) return seq.getDimension();
    return 0;
  };
  auto reinterpretsRank = [&](hlfir::DeclareOp op) -> bool {
    mlir::Value v = op.getMemref();
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return false;
      if (auto src = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
        int const srcRank = rankOf(src.getResult(0));
        return srcRank > 0 && srcRank != rankOf(op.getResult(0));
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
        continue;
      }
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
        v = ba.getVal();
        continue;
      }
      if (auto cp = mlir::dyn_cast<hlfir::CopyInOp>(d)) {
        v = cp.getVar();
        continue;
      }
      if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
        v = eb.getMemref();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
        v = ld.getMemref();
        continue;
      }
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
        v = rb.getBox();
        continue;
      }
      return false;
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
    // A clone that aliases its actual maps the shared uniq_name to that actual (setAliasRoot), so a sibling that is a
    // variable of its own (ICON's OPTIONAL recv2_dp bound to a POINTER member through a present test) would take
    // that actual's name and keep its own source: it gets its own name too. An absent one (fir.absent) has no storage
    // to confuse and keeps the shared name.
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

  // hlfir-inline-all also copies each call site's callee LOCALS (the result scalar,
  // temporaries) with a shared uniq_name. Unlike dummies these have no dummy_scope and
  // aren't section aliases, so the loop above skips them; downstream name-keying then
  // collapses N inlined copies onto ONE SDFG scalar (last write wins). CLOUDSC zbeta: five
  // ZPOW(...) in one expression all read the final pow (~170x wrong). Give each copy
  // (fresh backing fir.alloca, shared uniq_name) a distinct _inl<n> suffix. First copy kept
  // bare for idempotency (a re-run leaves it alone in its group).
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
  // An ALLOCATE's fir.allocmem carries its own "<declUniqName>.alloc" uniq_name, and alloc-site grouping resolves
  // sites by that string. Renaming only the declare leaves the allocmem halves of N inlined copies collided, so
  // every copy but the first finds no site, emits no "<buf>_d<i> = <extent>" assign, and its extent stays a free
  // symbol -- an uninitialised local sizes the buffer and the pack overruns it. Keep both halves in lockstep.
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

// Build the collision set fed to ``extractName``.  Walks BOTH
// ``hlfir::DeclareOp`` and ``fir::DeclareOp`` (latent #2) and PEELS
// ``asAssumedShapeAlias`` before recording the scope (D4) so an
// inlined-callee alias whose memref traces back to the entry-scope
// declare contributes to the entry-scope's bucket, not the inlined
// scope's -- collapsing the false-positive collision.
void buildCollisionSet(mlir::ModuleOp module, const std::string& entryScope) {
  std::map<std::string, std::set<std::string>> shortToScopes;
  std::set<std::string> optionalCalleeShorts;
  // A module global has no F scope and keeps its bare name; it still counts as a scope of its own, so an inlined
  // callee's same-named local (QE grid_set's ``g(3)`` vs gvect's ``g(:, :)``) is qualified instead of merged into it.
  auto record = [&](mlir::Operation* /*op*/, llvm::StringRef uniq) {
    std::string const un = uniq.str();
    if (un.rfind("_QM", 0) != 0 && getFScope(un).empty()) return;
    std::string const scope = getFScope(un);
    auto p = un.rfind('E');
    std::string const shortName = p != std::string::npos ? un.substr(p + 1) : un;
    if (shortName.empty()) return;
    shortToScopes[shortName].insert(scope);
  };
  module.walk([&](hlfir::DeclareOp decl) {
    // D4: an inlined-callee alias (asAssumedShapeAlias) is a view of the outer declare and never becomes an SDFG
    // variable (extract_vars skips it): its scope is not recorded for collisions, and ``extractName`` resolves its
    // uniq_name to whatever its ROOT declare's name turns out to be -- also when the root is an inlined callee's
    // local whose name gets scope-qualified or renamed later.  Without that, direct ``extractName(alias)`` calls
    // (~16 sites across ast/*.cpp) return the alias's own short name, which the SDFG never registered.
    if (auto root = asAssumedShapeAlias(decl)) {
      while (auto outer = asAssumedShapeAlias(root)) root = outer;
      setAliasRoot(decl.getUniqName().str(), root.getUniqName().str());
      return;
    }

    // Inlined-callee OPTIONAL dummies: after ``hlfir-inline-all``
    // splices the callee's body into the caller, an OPTIONAL dummy
    // that the caller didn't pass survives as a declare with the
    // OPTIONAL attribute but no caller-side storage (its memref is
    // synthesised / fir.absent).  ``fir.is_present`` folds its body
    // statically so the runtime value is never read -- it's effectively
    // dead.  Counting it in the collision map would qualify the
    // CALLER's same-named dummy and produce a spurious signature
    // variable.  Skip OPTIONAL dummies in non-entry F-scopes (the
    // entry's own OPTIONAL dummies still need their bare name).
    if (auto attrs = decl.getFortranAttrs()) {
      bool const isOptional = bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::optional);
      std::string const declScope = getFScope(decl.getUniqName().str());
      if (isOptional && !declScope.empty() && declScope != entryScope) {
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
    // Latent #2: ``fir.declare`` (non-hlfir) is invisible to the
    // hlfir-only walk above but ``traceToDecl`` walks both -- so a
    // ``fir.declare``-only short name colliding with an
    // ``hlfir.declare`` short name in another scope would silently
    // miss collision detection.
    record(decl, decl.getUniqName());
  });
  std::set<std::string> collisions;
  for (auto& kv : shortToScopes) {
    if (kv.second.size() >= 2) collisions.insert(kv.first);
  }
  // An inlined callee's optional ARRAY dummy that names an entry-scope declare is a different variable all the same: an
  // absent one still becomes an SDFG container, and unqualified it merged with the entry's (QE's addusxx_g
  // ``becpsi_r(nkb)`` with the entry's flattened ``becpsi % r``, so the binding bound one to the other).
  for (auto const& shortName : optionalCalleeShorts) {
    auto it = shortToScopes.find(shortName);
    if (it != shortToScopes.end() && it->second.count(entryScope)) collisions.insert(shortName);
  }

  // A module record that stays a record (not flattened into companion declares) names each member by composition,
  // ``<base>_<member>``, which is not a declare and so never entered ``shortToScopes``: a local of that short name
  // (QE's ``becp_r = becp % r``) became the same SDFG container as the member, and the copy a self-cycle.  Module
  // globals and the entry's dummies keep their bare names (they are the signature), so the local is renamed: a
  // non-entry local is scope-qualified like any cross-scope collision, an entry-scope local gets the same
  // ``<scope>_<short>`` form through an override.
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
  // Latent #1 + D1: clear thread-locals FIRST.  ``buildAllocatedReaderNames``
  // and similar pre-walk helpers must not see stale per-thread state
  // from a previous extract (e.g. a prior module's collision set, or its
  // re-allocation aliases, which ``traceToDecl`` reads here before the AST walk).
  clearManglingOverrides();
  clearAllocAliases();

  // Latent #8: reject user variable names that collide with bridge-
  // rendered intrinsics; auto-rename user variable names that collide
  // with SymPy reserved constants/functions (``i``, ``pi``, ``re``,
  // ``im`` etc.) to ``fortran_<short>``.  Runs first so the error
  // (if any) is the most diagnostic and so the override map is
  // populated before any subsequent ``extractName`` consults it.
  rejectOrRenameReservedShortNames(module);

  // A local EQUIVALENCE lowers to declares on one local byte buffer (convert of coordinate_of of an alloca); the
  // bridge would give each member its own array, so a write through one member would never reach a read through
  // another. Refuse used members loudly.
  module.walk([&](hlfir::DeclareOp decl) {
    auto cv = decl.getMemref().getDefiningOp<fir::ConvertOp>();
    auto co = cv ? cv.getValue().getDefiningOp<fir::CoordinateOp>() : nullptr;
    if (co && co.getRef().getDefiningOp<fir::AllocaOp>() && !decl->use_empty())
      throw std::runtime_error("EQUIVALENCE is not supported: " + extractName(decl.getUniqName().str()) +
                               " shares storage with another variable");
  });

  // Post-``hlfir-inline-all`` copies of a POINTER-rebind local share one
  // uniq_name, but each copy's rebind target can differ --
  // ``exchange_data_r3d``'s ``send_ptr => recv`` inlined once per call site
  // binds a DIFFERENT ``recv``.  Downstream keying is name-based end to end
  // (VarInfos land in a ``{fortran_name: v}`` dict; memlets carry the
  // extracted short name), so same-named copies collapse last-wins and every
  // read would link to ONE copy's view source -- a silent wrong-source link.
  // Give the 2nd+ tagged declare of each uniq_name its own ``_pv<N>`` suffix
  // ON THE OP, so every consumer that resolves an access chain to its declare
  // sees a distinct per-copy name.  The override map cannot express this (it
  // is keyed by mangled name, which the copies share).  Idempotent: renamed
  // declares form singleton groups on a re-run, and the deterministic module
  // walk order gives each op the same suffix in every extraction pass.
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

  // Entry-scope detection.  Prefer the USER-PROVIDED entry name
  // (cached via ``set_entry_symbol``) because passes may rename the
  // public ``func.func`` AFTER it was captured -- declares keep the
  // original F-scope in their uniq_name (``_QMmodFkernelE<var>``),
  // so anchoring on a post-rename name double-prefixes every entry
  // variable.  Fall back to the first non-private ``P``-named func
  // when no entry name was passed (legacy / standalone callers).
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

  // D2: run Pass 0b BEFORE the collision pre-walk so the pre-walk
  // sees the post-mutation ``_call<idx>`` names.  Without this,
  // mutated callsites would silently miss collision detection and
  // ``extractName`` would skip qualification for them.
  runMultiCallsiteDisambiguation(module);

  // Build the collision set (peels aliases + walks fir.declare too +
  // skips inlined-callee OPTIONAL dummies whose runtime value is folded
  // by ``fir.is_present``).
  buildCollisionSet(module, entryScope);
}

/// Walk a memref chain to its ROOT ``hlfir.declare`` -- the one whose memref
/// is storage (a block argument, an allocation / global, or no defining op),
/// so the lower bounds read off it describe the array being indexed rather
/// than an inlined alias dummy.  Mirrors the root-storage stop of the
/// bounds-remap trace below; peels the same wrapper ops.
static hlfir::DeclareOp rootDeclareOf(mlir::Value v) {
  hlfir::DeclareOp last;
  for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
    v = peelBoxReinterpret(v);
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      last = dc;
      mlir::Value const mem = dc.getMemref();
      bool root = mlir::isa<mlir::BlockArgument>(mem);
      if (!root) {
        auto* md = mem.getDefiningOp();
        root = !md || mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp, fir::ZeroOp>(md);
      }
      if (root) return dc;
      v = mem;
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      v = dg.getMemref();
      continue;
    }
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
      v = ld.getMemref();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      v = cv.getValue();
      continue;
    }
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
      v = eb.getMemref();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
      v = rb.getBox();
      continue;
    }
    if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
      v = ba.getVal();
      continue;
    }
    break;
  }
  return last;
}

/// Number of source DIMS a designate selects (a triplet subscript is one dim,
/// though it carries three operands).
static size_t designateDimCount(hlfir::DesignateOp dg) {
  auto const trips = dg.getIsTriplet();
  return trips.empty() ? dg.getIndices().size() : static_cast<size_t>(trips.size());
}

/// Per-flat-dim lower bounds of the ROOT declare behind ``sec``'s memref
/// (``hlfir-flatten-structs`` lb_hint, shape_shift / shift, plain shape, or
/// empty for a deferred shape).
static std::vector<std::string> sourceRootLowerBounds(hlfir::DesignateOp sec, std::vector<ValueSymbol>* valueSymbols) {
  hlfir::DeclareOp const srcDecl = rootDeclareOf(sec.getMemref());
  return srcDecl ? resolveLowerBounds(srcDecl, valueSymbols) : std::vector<std::string>{};
}

/// Per-source-dim offset terms (``offset_<src>_d<i>``, or "" when the bound is
/// proved to be the Fortran default 1) for the array ``sec`` ultimately
/// indexes into, as the uniform ``index - offset`` form every memlet uses.
///
/// Bounds come from the designate's own component shape when it selects a
/// struct member (HLFIR carries the member's shape_shift / shift there --
/// ``tobj%a(2:5)`` -> lb -3), else from the ROOT declare's resolved bounds
/// (``hlfir-flatten-structs`` lb_hint, shape_shift / shift, plain shape, or
/// empty for a deferred shape).  An empty result for a dim proves nothing --
/// a deferred-shape source is bounded by the caller's ALLOCATE -- so that dim
/// keeps its offset symbol referenced; a constant offset still specializes
/// away, a free one stays bindable (spcl/dace-fortran#26).
///
/// ``rank`` entries are returned (one per source dim of the section).
/// ``leadingDims`` shifts the source index for an AoS component, whose flat
/// companion carries the record dims ahead of the member dims.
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

// Render an ``hlfir.designate`` section's per-dim subset as 0-based DaCe
// subset strings: ``"lo-1:hi"`` (or ``"lo-1:hi:stride"`` when stride != 1)
// for a triplet dim, ``"k-1"`` for a scalar-selected dim.  Literal lower
// bounds fold to a literal ``lo-1``; symbolic ones render ``"(lo)-1"`` so
// the OFFSET stays expressible (e.g. ``"(c0)-1:c1"`` for ``a(:, c0:c1)``).
// ``sourceOffsets`` (one entry per source dim, empty for lb 1) makes the
// same render offset-aware: ``"(lo)-off:(hi)-off+1"`` / ``"(k)-off"``, the
// source's 0-based buffer form.  Returns an empty vector when any bound
// can't be rendered (the caller falls back to a whole-array link).  Mirrors
// the inline renderer in the view_alias detection below; surfaced here so
// the bounds-remap-view rebox trace can carry the source section into the
// original->view linking memlet (``access.py``).  Uses only file-scope
// trace helpers (``traceConstInt`` / ``traceExtentExpr`` / ``traceToDecl``).
// NOLINTNEXTLINE(misc-use-internal-linkage): used cross-TU (forward-declared + called in dispatch.cpp).
std::vector<std::string> renderDesignateSubsetStrings(hlfir::DesignateOp sec,
                                                      llvm::ArrayRef<std::string> sourceOffsets) {
  auto triplets = sec.getIsTriplet();
  auto secIdx = sec.getIndices();
  std::vector<std::string> subset;
  if (triplets.empty()) return subset;
  auto renderSym = [](mlir::Value v) -> std::string {
    for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
      auto* d = v.getDefiningOp();
      if (!d) return "";
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
        v = cv.getValue();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) return traceToDecl(ld.getMemref());
      if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
        if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
        return "";
      }
      return "";
    }
    return "";
  };
  auto renderBound = [&](mlir::Value v) -> std::string {
    if (auto c = traceConstInt(v)) return std::to_string(*c);
    auto s = renderSym(v);
    if (!s.empty()) return s;
    return traceExtentExpr(v);
  };
  // The section's SHAPE operand carries the per-(triplet-)dim EXTENTS, in
  // order; used to render a full ``:`` dim whose box bounds don't resolve
  // (an ALLOCATABLE / POINTER parent whose section designate reads a loaded
  // box -- ``rhoc(:, c0:c1)`` over ``fir.load %rhoc#0``).  Without this the
  // whole subset bails to ``{}`` and the bounds-remap view links the WHOLE
  // parent (element-count mismatch) instead of just the aliased slab.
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
      std::string const lo = renderBound(secIdx[cursor]);
      std::string const hi = renderBound(secIdx[cursor + 1]);
      std::string const st = renderBound(secIdx[cursor + 2]);
      auto loC = traceConstInt(secIdx[cursor]);
      auto hiC = traceConstInt(secIdx[cursor + 1]);
      auto stC = traceConstInt(secIdx[cursor + 2]);
      bool const reverse = stC && *stC < 0;
      if (lo.empty() || hi.empty()) {
        // Full ``:`` dim (offset 0) whose dynamic box bounds don't render
        // (ALLOCATABLE/POINTER parent: bounds come from ``fir.box_dims`` of a
        // loaded box).  Prefer the section's own SHAPE extent -> ``0:<ext>``;
        // if even that is a dynamic box-dims value that won't render, emit a
        // ``":"`` FULL-DIM marker -- the consumer (access.py /
        // _ensure_view_writeback_link) resolves it against the parent's
        // known SDFG shape (``0:<src_shape[d]>``).  Either way the slab's
        // element count matches the view (no whole-array fallback).
        std::string const ext =
            (tripCursor < shapeExtents.size()) ? renderBound(shapeExtents[tripCursor]) : std::string();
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
      std::string const k = renderBound(secIdx[cursor]);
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

// ---------------------------------------------------------------------------
// Main extraction
// ---------------------------------------------------------------------------

std::vector<VarInfo> extractVariables(mlir::ModuleOp module, std::vector<ValueSymbol>* value_symbols,
                                      const std::string& entry_symbol) {
  // Set up per-thread extraction state (entry scope + collision set +
  // ``_call<idx>`` disambiguation + intrinsic-name reject).
  // Same helper used by ``extractAST`` so the two paths can't drift.
  prepareExtractionState(module, entry_symbol);
  // This walk defines caller-owned storage for the extractAST that follows; prepareExtractionState is shared with
  // extractAST and must not clear it there.
  clearCallerOwnedAllocatables();

  std::vector<VarInfo> vars;

  // Build, with one module walk each, the indices the per-variable passes below
  // would otherwise rebuild by re-walking the whole module (or function) once
  // per variable -- the O(variables x module) cost that dominates extraction of
  // a fully-inlined whole-program entry.  Extraction does not mutate the IR, so
  // these stay valid for every lookup below.
  const AllocSitesIndex allocIdx = buildAllocSitesIndex(module);
  const std::set<std::string> writtenGlobals = buildWrittenGlobals(module);
  const std::set<std::string> allocatedReaderNames = buildAllocatedReaderNames(module);
  // Declares deallocated then allocated again: their extent belongs to the caller, not to the re-ALLOCATE.
  const std::set<std::string> reallocatedNames = buildReallocatedNames(module);

  // Pass 1: collect every hlfir.declare.  Skip assumed-shape alias
  // declares inserted by ``hlfir-inline-all``  --  they share storage
  // with the caller's outer declare, and downstream SDFG emission
  // routes accesses to the outer name via traceToDecl.  Registering
  // both would give DaCe two non-transient arrays over one buffer.
  std::vector<hlfir::DeclareOp> decls;
  module.walk([&](hlfir::DeclareOp op) {
    // Skip declares inside private functions.  The bridge only
    // builds an SDFG for the single public entry; callees that
    // were already inlined into it leave behind their original
    // bodies as private siblings (kept alive only by a
    // dispatch_table after ``fir-polymorphic-op`` resolved the
    // callsites).  Their dummy declares  --  typed e.g.
    // ``fir.class<T>``  --  would otherwise surface as phantom
    // top-level program args at SDFG-build time.
    auto* parentOp = op->getParentOfType<mlir::func::FuncOp>().getOperation();
    if (auto fn = mlir::dyn_cast_or_null<mlir::func::FuncOp>(parentOp))
      if (fn.isPrivate()) return;
    if (asAssumedShapeAlias(op)) return;
    // Skip Flang-synthesised array-constructor temporaries
    // (``.tmp.arrayctor`` etc.) -- those are heap-allocated buffers
    // that ``dispatch.cpp`` recognises and lowers via per-element
    // assigns to the user's destination.  Registering them here
    // would surface ``.tmp.arrayctor`` on the SDFG and downstream
    // memlet parsing rejects the dotted name.
    if (op.getUniqName().str().find(".tmp.") != std::string::npos) return;
    // Skip Flang-internal type-info metadata declares  --  these are
    // string descriptors emitted for every derived type and its
    // components (``.n.<typename>``, ``.n.<field>``, ``.b.<type>``,
    // ``.di.<type>``).  They never represent user variables and
    // their dotted names break DaCe's ``NestedDict`` (which
    // interprets dots as nested-key separators).  Filter once
    // here so the rest of the pipeline never sees them.
    {
      auto un = op.getUniqName().str();
      auto p = un.rfind('E');
      llvm::StringRef const tail =
          (p != std::string::npos) ? llvm::StringRef(un).drop_front(p + 1) : llvm::StringRef(un);
      if (tail.starts_with(".n.") || tail.starts_with(".b.") || tail.starts_with(".di.") || tail.starts_with(".dt."))
        return;
    }
    // Drop unused SCALAR dummy arguments.  A subroutine like
    // ``subroutine main(arg1, arg2, res1) ; res1 = exp(arg1)``
    // (verbatim-port test pattern) leaves ``arg2`` declared but
    // never read or written; ``hlfir-default-intent`` adds
    // ``intent_inout`` to every dummy, so a "drop only if no
    // explicit intent" guard would keep ``arg2`` and the SDFG
    // signature would break Python callers that (correctly)
    // didn't pass it.
    //
    // Restrict the filter to *scalar* dummies (and to dummies
    // whose declare result has rank 0).  Arrays are kept
    // unconditionally even when ``size(a)``-style references
    // get folded by ``hlfir-propagate-shapes``: the array dummy
    // may be the sole carrier of shape symbols for other dummies
    // (``a(n, m)`` where ``m`` is used as an SDFG symbol via
    // ``a``'s extent), and dropping ``a`` breaks the symbol
    // classification cascade.
    auto resTy = peelTypeLayers(op.getResult(0).getType());
    bool const isArrayLike = mlir::isa<fir::SequenceType>(resTy);
    if (op.getDummyScope() && !isArrayLike && op.getResult(0).use_empty() && op.getResult(1).use_empty()) {
      return;
    }
    decls.push_back(op);
  });

  // Pass 2a: loop iterators.  A Fortran DO induction variable is
  // always a symbol downstream  --  the LoopRegion uses it as
  // ``loop_var`` in its init / update / condition expressions, and
  // any ``a(i)`` body uses it as an index (which only symbols may
  // be).  Add to symbolNames directly; there's no reason to keep a
  // separate ``loop_iter`` role when every consumer wants ``symbol``
  // semantics.
  std::set<std::string> symbolNames;
  module.walk([&](fir::DoLoopOp lp) {
    auto n = traceLoopIter(lp);
    if (!n.empty()) symbolNames.insert(n);
  });

  // Pass 2b: shape symbols + do-loop bounds (both lower and upper).
  // Lower bounds are promoted symmetrically with upper bounds so
  // ``DO jk = nflatlev, nlev`` recognises ``nflatlev`` as a symbol  --
  // otherwise codegen generates an int*-vs-int64_t mismatch in the
  // loop initialiser.
  for (auto& op : decls) {
    for (auto& s : resolveShapeSyms(op)) {
      if (s == "?") continue;
      // Bare-name results (single declare name / integer literal)
      // get inserted directly.  Expression-string results (from
      // ``traceExtentExpr`` -- a dynamic gather-temp extent like
      // ``"max((endcol - startcol) + 1, 0)"``) contain operators;
      // insert the leaf scalar declares instead via the shape
      // SSA walker below.
      if (s.find_first_of("+-*/()") == std::string::npos) symbolNames.insert(s);
    }
    // Walk the shape SSA chain directly to promote every scalar
    // leaf referenced in a closed-form extent expression
    // (``traceExtentExpr`` resolves these for the descriptor; the
    // leaves must be SDFG symbols for the expression to compile).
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
  // Allocatable shape sources: every ``fir.allocmem`` site's shape
  // operands are runtime extents of the resulting array  --  promote
  // their traced declares to symbols so ``allocate(x(n))``
  // (without any surrounding do-loop) still flips ``n`` from scalar
  // to symbol.  Bug fix for Phase 5a (allocatable struct members):
  // ``s%w`` allocates only at the explicit ``allocate(s%w(n))``
  // statement and may have no other use of ``n``, so neither
  // ``resolveShapeSyms`` (declare has no shape) nor the do-loop
  // pass picks up ``n``.  Without this walk, ``n`` lands as a
  // ``scalar`` data-descriptor and collides with the symbol the
  // SDFG construction step then tries to emit for the array
  // extent.
  module.walk([&](fir::AllocMemOp am) {
    for (auto sz : am.getShape()) {
      auto n = traceToDecl(sz);
      if (!n.empty()) symbolNames.insert(n);
    }
  });

  // Snapshot the symbols collected so far -- passes 2a (loop iterators)
  // and 2b (array shapes, do-loop bounds, allocmem extents).  These are
  // the SIZE / EXTENT uses: a name here has to be an SDFG symbol because
  // it appears in a descriptor's shape or a LoopRegion bound.  The
  // later passes 2c / 2d add INDEX and CONDITION uses, which a plain
  // declared scalar can also satisfy as a symbol but a flattened struct
  // MEMBER cannot: a member used purely as a subscript (``a(g%idx)``)
  // stays a scalar and routes through the indirect-gather path (the
  // index value is materialised into a scalar temp, then used in the
  // memlet subset), so promoting it to a symbol leaves the member with
  // no readable descriptor (``KeyError: g_idx``).  Struct-member role
  // promotion (line ~2150) therefore keys on this size-only snapshot,
  // while ordinary declares keep using the full ``symbolNames``.
  std::set<std::string> shapeSymbolNames = symbolNames;

  // Pass 2c: scalars used as array indices (``a(i)``) are also symbols.
  // Catches the DO-with-EXIT / DO-WHILE shape where lift-cf-to-scf
  // removed the fir.do_loop that pass 2a would otherwise trace, plus
  // any index-only scalar the user declares by hand.  Writing to a
  // symbol then routes through the interstate-edge path in
  // _emit_assign, which is the state-change DaCe needs to keep the
  // index value live across loop iterations.
  module.walk([&](hlfir::DesignateOp dg) {
    auto operands = dg.getIndices();
    auto triplets = dg.getIsTriplet();
    if (triplets.empty()) {
      // Plain scalar-indices: recurse through each operand so every
      // declared scalar leaf is promoted, including ones hidden behind
      // index arithmetic (``a(base + jh)`` -> ``base``).  A bare
      // ``traceToDecl`` would stop at the ``arith.addi`` and miss
      // ``base``, leaving it a transient scalar that the memlet subset
      // then references by name -- which DaCe can't allocate across the
      // states that read it.
      for (auto idx : operands) collectIntegerScalarReads(idx, symbolNames);
      return;
    }
    // Triplet-aware walk: each true entry in ``triplets`` consumes
    // three operands (lb, ub, step), each false entry consumes one
    // (scalar index).  Promote the lb and ub of every triplet so
    // Flang's ``ub - lb + 1`` extent expression on a gather temp's
    // shape can resolve to a closed-form symbol expression in
    // ``resolveShapeSyms`` / ``traceExtentExpr``.  The step is
    // almost always literal-``1`` and harmless to skip.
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

  // Pass 2d: scalars read by any control-flow condition are also
  // symbols.  Principle: loop variables, while-loop counters and
  // if-branch guards all go through the symbol / interstate-edge
  // write path so DaCe's condition evaluators see every update.
  // Without this, ``DO WHILE (i < n)`` reads the scalar's initial
  // zero-init and the loop body never runs.
  module.walk([&](mlir::scf::IfOp ifOp) { collectIntegerScalarReads(ifOp.getCondition(), symbolNames); });
  module.walk([&](fir::IfOp ifOp) { collectIntegerScalarReads(ifOp.getCondition(), symbolNames); });
  module.walk([&](mlir::scf::ConditionOp condOp) { collectIntegerScalarReads(condOp.getCondition(), symbolNames); });

  // Per-function store/assign index, built lazily once per function and shared
  // across all declares (see ``funcWritesFor``); without it the lower-bound
  // inference below re-walked the whole function per loaded designate index.
  std::map<mlir::Operation*, FuncWrites> writeCache;

  // Group every designate under each declare in its root chain, once.  The
  // chain matches ``designateRootedAt`` exactly, so a declare's bucket is the
  // set of designates ``designateRootedAt`` would have matched -- but the walk
  // happens once for the whole module instead of once per declare
  // (O(declares x designates) -> O(designates) + a lookup per declare).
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

  // Pass 3: build one VarInfo per declare.
  // ``groupAllocSites`` is a pure function of (mangled_name, module); inlining
  // gives every inlined copy of an allocatable the SAME uniq_name, so a
  // fully-inlined entry has many decls sharing one multi-ALLOCATE name, each
  // otherwise re-running the whole-function reaching-set walk.  Memoise by name
  // -- O(unique names) walks instead of O(decls).
  std::map<std::string, std::vector<std::vector<fir::AllocMemOp>>> groupCache;
  // Per-designate constant-index-literal memo, shared across all declares (see
  // ``designateIndexLiterals``): kills the alias-chain re-registration blowup in
  // ``inferLowerBoundsFromLiteralAccesses``.
  llvm::DenseMap<mlir::Operation*, DesignateLiterals> dgLitCache;
  for (auto& op : decls) {
    VarInfo v;
    v.mangled_name = op.getUniqName().str();
    v.fortran_name = extractName(v.mangled_name);

    // Intent
    if (auto a = op.getFortranAttrs()) {
      auto fa = *a;
      if (bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_inout))
        v.intent = "inout";
      else if (bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_in))
        v.intent = "in";
      else if (bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::intent_out))
        v.intent = "out";
      // An OPTIONAL dummy without an explicit intent is still a
      // dummy -- treat it as ``intent(in)`` by default so
      // descriptors.py doesn't misclassify it as a transient
      // local.  The Fortran spec allows any intent for an
      // unspecified OPTIONAL; ``in`` is the common case (and
      // widens safely to ``inout`` via the caller's own buffer).
      if (v.intent.empty() && bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::optional)) v.intent = "in";
      // ``REAL(8), VALUE :: x`` is a C-interop scalar passed by
      // value -- equivalent to intent(in) since the callee gets
      // its own copy.  Mark intent so the rank-0 path doesn't
      // misclassify it as a transient.  Below (after the
      // role-classification block) we further promote VALUE
      // scalars to SDFG SYMBOLS so callers can bind them with
      // plain Python int / float instead of a 1-element numpy
      // array.
      if (v.intent.empty() && bitEnumContainsAny(fa, fir::FortranVariableFlagsEnum::value)) v.intent = "in";
    }

    // Unwrap FIR type wrappers to find element type + rank.
    //
    // Plain dummy / local arrays surface a single layer (Box, Ref,
    // Heap, or Ptr) over the SequenceType, so a single sequential
    // unwrap suffices.  Allocatable declares add two extra layers
    // (``ref<box<heap<array<...>>>>``); loop through the wrappers
    // only when the declare is allocatable so POINTER and other
    // box-typed dummies stay rank-0 (scalar passthrough).
    auto ty = op.getResult(0).getType();
    bool isAllocatableAttr = false;
    bool isPointerAttr = false;
    if (auto a = op.getFortranAttrs()) {
      if (bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::allocatable)) isAllocatableAttr = true;
      if (bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::pointer)) isPointerAttr = true;
    }
    // Pointer declares peel the same way as allocatables: their
    // declared type is ``ref<box<ptr<array<?xT>>>>`` and we want
    // the inner array's element type + rank for the SDFG
    // descriptor.  Without peeling, a top-level ``real, pointer
    // :: w(:)`` (or a Phase 5b flat companion ``s_w`` for a
    // pointer struct member) ends up classified as a scalar of
    // dtype ``!fir.box<!fir.ptr<...>>``  --  useless to the SDFG.
    //
    // Guard: only peel pointer declares whose results are
    // actually USED downstream.  Pointer declares with all-empty
    // results survive ``hlfir-rewrite-pointer-assigns`` only as
    // dangling artifacts (rebind successfully collapsed -> all
    // reads forwarded -> declare is dead but not yet erased) or
    // as cross-procedure / unsupported-target leftovers.  Peel
    // always exposes a phantom rank>0 array on the SDFG
    // signature; without the guard, even a successfully-collapsed
    // pointer demanded its own ``_d0`` symbols.
    bool peelPointer = false;
    if (isPointerAttr) {
      if (!op.getResult(0).use_empty() || !op.getResult(1).use_empty()) peelPointer = true;
    }
    // Phantom-pointer drop: a POINTER dummy whose declare has NO
    // remaining users is a dangling artifact from
    // ``hlfir-flatten-structs`` (every access was redirected to the
    // flat companion ``<base>_<member>``).  Without this skip the
    // declare lands as a phantom scalar VarInfo of dtype
    // ``!fir.box<!fir.ptr<...>>`` -- the SDFG signature then carries
    // BOTH the struct-base pointer ``arr`` AND the flat companion
    // ``arr_x`` for L3-shape ``type(t), pointer :: arr(:)``,
    // confusing the bindings layer.  L3 ``test_aor_l3_pointer_scalar_member``
    // surfaced this; the flatten companion is the only one any
    // downstream tasklet actually reads.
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
    // Capture the SequenceType's per-dim extents as a fallback for
    // ``shape_symbols``: a declare synthesised by ``hlfir-flatten-structs``
    // for a per-field array carries the shape only in the type
    // (``!fir.array<5x5x5xf32>``), not as an explicit ``fir.shape``
    // operand.  Without this, ``resolveShapeSyms`` returns empty
    // and the fallback assumed-shape ``<name>_d<i>`` synth fires  --
    // but those synth symbols would be unwired because the extent
    // is statically known.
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
    } else if (mlir::isa<mlir::ComplexType>(ty)) {
      std::string s;
      llvm::raw_string_ostream os(s);
      ty.print(os);
      v.dtype = s;
    } else if (mlir::isa<fir::RecordType>(ty)) {
      // ``fir.RecordType`` declares fall into three categories:
      //
      //   1. Flang-internal type-info metadata
      //      (``_QM__fortran_type_info...`` tables, component
      //      descriptors named ``.b.<type>.<field>``)  --  never
      //      user-visible.  Drop them.
      //   2. DUMMY-arg struct that ``hlfir-flatten-structs``
      //      already lowered to per-field declares -- this
      //      original struct declare's designates have been
      //      replaced.  Drop the leftover.
      //   3. MODULE-LEVEL struct global (``type(t) :: g`` at
      //      module scope) -- the flatten pass does NOT process
      //      these (it only walks dummy args).  Field accesses
      //      (``g % a``) reach the bridge as
      //      ``hlfir.designate %g_decl{"a"}``; ``traceToDecl``
      //      returns the flat ``g_a`` name (the bridge's
      //      ``<parent>_<member>`` convention).  Without a
      //      matching SDFG array the libcall dispatcher raises
      //      ``KeyError: 'g_a'``.
      //
      // Fix for category 3: synthesise one per-field VarInfo
      // per UNIQUE (struct, field) pair actually accessed,
      // marked as a TRANSIENT (no signature exposure -- module
      // globals are internal state).  The per-field VarInfo's
      // type and shape come from the struct's member type; the
      // bindings layer can either bake the initial-value
      // ``fir.global`` contents OR copy from the host on entry.
      //
      // Discriminator: a module-scope global declare's memref
      // traces back to ``fir.address_of @_QM<m>E<n>`` (or the
      // ``_QM<m>F<f>E<n>`` SAVE-local form, which we deliberately
      // include too -- SAVE-locals are persistent state with the
      // same access pattern).  Type-info tables (category 1) and
      // dummy structs (category 2) DON'T have the address_of
      // trace, so this branch fires only on real category-3
      // shapes.
      auto rec = mlir::cast<fir::RecordType>(ty);
      std::string globalSym = traceToGlobalSymbol(op.getMemref());
      // Aggregate field-designate uses across the WHOLE alias chain
      // that ultimately bottoms out at this module-level declare:
      // direct designates on ``op.getResult(0)`` PLUS designates on
      // any further ``hlfir.declare`` that takes our result as its
      // memref (e.g. an inlined callee's ``intent(in) :: vcut``
      // dummy whose memref is the module ``%735#0``).  QE's
      // ``vcut`` shape: the module declare ``_QMexx_baseEvcut`` has
      // ZERO direct designates -- every ``vcut % a`` / ``vcut % cutoff``
      // hits via the inlined ``vcut_get`` / ``vcut_spheric_get``
      // dummy declares (their uniq_name carries the F-scope
      // ``_QMcoulomb_vcut_moduleFvcut_getEvcut`` form).  Without
      // walking the alias chain we'd see zero designates on the
      // module declare and emit zero per-field VarInfos -- exactly
      // the original ``KeyError: 'vcut_a'`` reproducer.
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
        // Recursive emit: walk the (struct, field) chain, generating
        // one VarInfo per LEAF field whose type is a supported
        // scalar / array.  For nested records (``g % inner % a``)
        // the inner field designate's USERS include the further
        // ``a`` designate, so we recurse through ``designatesByDecl``
        // / direct users on the SSA result to discover deeper
        // levels.  Tracks ``visitedKey`` to keep recursion
        // bounded for cyclic or self-referential type structures.
        //
        // Leaf types without a DaCe dtype (CharacterType,
        // PointerType, allocatable boxes, ...) are skipped silently
        // and the downstream traceToDecl lookup will fail loudly if
        // a kernel actually reads the unsupported leaf.
        std::set<std::string> emittedFlatNames;
        std::function<void(mlir::Value, fir::RecordType, const std::string&, const std::string&, const std::string&,
                           int)>
            walkLevel = [&](mlir::Value designateResult, fir::RecordType levelRec, const std::string& flatNameBase,
                            const std::string& mangledBase, const std::string& memberPath, int depth) {
              if (depth > 8) return;  // bounded recursion
              // Collect user designates of designateResult that
              // carry a component attribute -- each one is one
              // more level of nesting.
              //
              // Also follow ALIAS DECLARES: a user that's another
              // ``hlfir.declare`` taking ``designateResult`` as its
              // memref is an inlined-callee dummy alias of the
              // module-level struct (QE's ``vcut_get`` /
              // ``vcut_spheric_get`` dummies aliasing
              // ``_QMexx_baseEvcut``).  Walk the alias's result
              // users to discover field designates one level
              // deeper.  Bounded by the same ``depth`` budget.
              std::set<std::string> componentsSeen;
              // Build a flat list of (sub)results whose users we
              // want to scan for field designates: the
              // ``designateResult`` itself plus the result of any
              // ALIAS DECLARE (an inlined-callee dummy that took
              // the module-level struct as its memref).  Skipping
              // the alias hop means the module-level declare sees
              // zero designates (QE's vcut shape) and the
              // per-field synthesis emits nothing.
              llvm::SmallVector<mlir::Value, 4> scanRoots;
              auto addScanRoot = [&](mlir::Value root) {
                if (!llvm::is_contained(scanRoots, root)) scanRoots.push_back(root);
              };
              addScanRoot(designateResult);
              for (auto ad : aliasDeclaresOf(designateResult)) addScanRoot(ad.getResult(0));
              // Follow only storage-selection hops reachable from THIS record path.  Adding every
              // component memref indexed under the module declare would also scan sibling records:
              // while visiting ``g%i2``, that made the unused ``g%i2%y`` appear used merely because
              // ``g%i1%y`` was accessed.  A worklist still reaches array-element POINTER rebinds
              // (``g(i)`` -> ``fir.convert`` -> component) without crossing into another field path.
              for (size_t rootIndex = 0; rootIndex < scanRoots.size(); ++rootIndex) {
                for (auto* u : scanRoots[rootIndex].getUsers()) {
                  // Fixed-shape array-of-records module-level case: a
                  // non-component designate selects a record element directly
                  // from the declare.  Follow it so the component designates
                  // below are discovered just like the pointer/allocatable path.
                  if (auto edg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(u))
                    if (!edg.getComponentAttr()) addScanRoot(edg.getResult());
                  // Pointer / allocatable AoR module-level case
                  // (QE's ``tabxx(ia) % box(ir)`` -- ``tabxx`` is
                  // ``type(t), pointer :: tabxx(:)`` at module scope).
                  // Access chain is ``fir.load %declare ; designate
                  // %loaded (ia) ; designate %elem {"box"}``.  Walk
                  // through the load -- then through any non-component
                  // (element) designate -- to find the component
                  // designates that name the actual struct fields.
                  if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(u)) {
                    addScanRoot(ld.getResult());
                    for (auto* lu : ld.getResult().getUsers())
                      if (auto edg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(lu))
                        if (!edg.getComponentAttr()) addScanRoot(edg.getResult());
                  }
                  // Whole-record POINTER rebind re-root (RewritePointerAssigns
                  // ``params_oce => v_params``): the re-rooted member reads/writes
                  // root on a ``fir.convert %declare : (ref<record>) -> ptr<record>``
                  // reinterpret (the ``box_addr`` retag), not the declare result
                  // directly.  Follow the convert so its component designates are
                  // discovered and each accessed field gets a VarInfo -- else the
                  // access NAME is minted (``traceToDecl`` peels the convert) but no
                  // DESCRIPTOR is registered, and the SDFG build fails with a
                  // KeyError on ``<base>_<member>``.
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
                  // Leaf -- emit a VarInfo if the dtype is
                  // supported.  Memoise on the flat name so two
                  // independent leaf-access sites collapse to one.
                  if (!emittedFlatNames.insert(newFlat).second) continue;
                  VarInfo mv;
                  mv.fortran_name = newFlat;
                  mv.mangled_name = newMangled;
                  mv.intent = "";
                  mlir::Type elemTy = childMemberTy;
                  // Unwrap Box / Heap / Ptr layers for ALLOCATABLE or
                  // POINTER struct members (``INTEGER, ALLOCATABLE :: nlm(:)``
                  // -> ``!fir.box<!fir.heap<!fir.array<?xi32>>>``).  Without
                  // peeling, the dyn_cast<SequenceType> below misses the
                  // wrapped array and the member is dropped from VarInfo
                  // emission -- QE's ``dfftt%nlm`` shape, surfacing as a
                  // nested-bracket memlet ``rhoc[dfftt_nlm[...]]`` because
                  // ``collect_indirect`` doesn't know ``dfftt_nlm`` is an
                  // array.  Unknown-extent dimensions render as ``<flat>_d<i>``
                  // symbols the caller passes alongside the array, matching
                  // the assumed-shape convention used everywhere else in the
                  // bridge.
                  if (auto b = mlir::dyn_cast<fir::BoxType>(childMemberTy)) childMemberTy = b.getEleTy();
                  // A ``fir.box<fir.ptr<...>>`` member is a Fortran POINTER; a
                  // ``fir.box<fir.heap<...>>`` is an ALLOCATABLE.  The binding
                  // guards them with ``associated()`` vs ``allocated()``.
                  bool const memberIsPointer = mlir::isa<fir::PointerType>(childMemberTy);
                  if (auto h = mlir::dyn_cast<fir::HeapType>(childMemberTy)) childMemberTy = h.getEleTy();
                  if (auto p = mlir::dyn_cast<fir::PointerType>(childMemberTy)) childMemberTy = p.getEleTy();
                  // ARRAY-OF-RECORDS record dimension(s).  When the
                  // enclosing struct variable is itself an array
                  // (``TYPE(t), ALLOCATABLE :: ke(:)``; ``POINTER ::
                  // tabxx(:)``), an access ``ke(np) % k(i,j,k,l)`` carries
                  // the RECORD index ``np`` ahead of the member's own
                  // subscripts (``expandDesignateChain`` prepends it).  The
                  // flat member array must therefore be shaped
                  // ``[record_dims..., member_dims...]`` -- otherwise the
                  // memlet has more dims than the descriptor and the
                  // higher per-dim offset symbol (``offset_ke_k_d4``,
                  // ``offset_tabxx_box_d1``) is never registered -> free
                  // symbol.  ``seqExtents`` holds the outer record-array
                  // extents captured when the struct declare's type was
                  // peeled (empty for a SCALAR struct like ``vcut``, so a
                  // scalar struct's members keep their own rank).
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
                        // Allocatable: extent only known at runtime --
                        // synthesise per-dim symbol matching the bridge's
                        // assumed-shape convention.
                        mv.shape_symbols.push_back(newFlat + "_d" + std::to_string(dimIdx));
                      } else {
                        mv.shape_symbols.push_back(std::to_string(dimd));
                      }
                      ++dimIdx;
                    }
                  }
                  mv.rank = mv.shape_symbols.size();
                  // A flattened struct member is classified by rank like a
                  // plain declare, but rank-0 members must ALSO honour the
                  // ``symbolNames`` promotion the regular-scalar branch
                  // applies below (line ~2324): a member used as an array
                  // size / loop extent / index / condition (``ALLOCATE(fac(
                  // dfftt%ngm))``, ``DO ig = 1, dfftt%ngm``) has to be a
                  // SYMBOL, not a scalar data container.  Without this the
                  // member lands in ``builder.scalars`` while the SDFG
                  // separately mints a shape symbol of the same name -- the
                  // scalar-assign emitter then wires an AccessNode against a
                  // descriptor that doesn't exist (QE ``dfftt_ngm``
                  // KeyError).  The struct-member VarInfos ``continue`` past
                  // the regular classifier, so the promotion has to happen
                  // here.
                  if (mv.rank > 0)
                    mv.role = "array";
                  else if (shapeSymbolNames.count(newFlat))
                    mv.role = "symbol";
                  else
                    mv.role = "scalar";
                  // A member dim whose EXTENT is runtime (a deferred-shape
                  // ALLOCATABLE / POINTER member -- ICON's comm-pattern
                  // ``recv_limits(0:n)``, type ``box<heap<array<?xi32>>>``) has
                  // a runtime LOWER BOUND too: it is fixed by the ``ALLOCATE``,
                  // not the type.  Leave that dim's offset symbol FREE ("?") so
                  // the bindings fill ``lbound(arr, dim)`` at call time, exactly
                  // as a deferred-shape dummy allocatable already does (see
                  // ``descriptors.py::_offset_value``).  Baking "1" here
                  // mis-lowers a 0-based member's ``arr(0)`` to ``[0 - 1] = -1``
                  // -- a negative out-of-bounds subset at ``sdfg.validate``.  A
                  // dim with a STATIC (compile-time integer) extent keeps the
                  // Fortran-default lower bound 1.
                  for (auto& ext : mv.shape_symbols) {
                    bool const staticExtent = !ext.empty() && ext.find_first_not_of("0123456789") == std::string::npos;
                    mv.lower_bounds.emplace_back(staticExtent ? "1" : "?");
                  }
                  // The RECORD dims follow the struct declare's own shape
                  // (``g(-2:1)``), not the Fortran default: a static-extent
                  // record dim would otherwise bake lb 1 and shift every
                  // element access by ``lbound-1``.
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
                  // Marshalling provenance: this flat array is the SoA image of
                  // a module-global AoS struct component.  The binding sources
                  // it from the host struct with an AoS<->SoA copy loop (not a
                  // direct ``x = x__mod`` assign).  ``aos_outer_rank`` = number
                  // of leading record-array dims (the per-element loop depth).
                  // Both a TRUE array-of-structs (``becxx(:)`` ->
                  // ``seqExtents`` non-empty, ``aos_outer_rank>=1``) and a
                  // SCALAR struct global
                  // (``vcut``/``dfftt`` -> ``seqExtents`` empty,
                  // ``aos_outer_rank
                  // == 0``) take the AoS marshalling path: the binding ``USE``-
                  // imports the host struct and copies ``<flat> <- <struct>[
                  // (elem)]%<member>``.  The scalar case is just the rank-0
                  // degenerate (no element loop).  Without tagging the scalar
                  // members the binding never DECLARES the ``vcut_a`` /
                  // ``dfftt_nl`` wrapper locals it passes ``c_loc`` of ->
                  // undeclared-symbol compile error.
                  {
                    auto org = decodeModuleGlobalSymbol(globalSym);
                    if (!org.first.empty()) {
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
                      // The enclosing struct global is itself a POINTER
                      // (``type(t), POINTER :: tabxx(:)``) vs ALLOCATABLE --
                      // the outer marshalling guard picks ``associated`` /
                      // ``allocated``.
                      mv.aos_struct_pointer = isPointerAttr;
                      // Allocation provenance (binding correctness): if the
                      // kernel ALLOCATEs the AoS global itself (``allocate(
                      // becxx(...))``), the host has no data to copy IN and the
                      // binding must allocate the host global before copy-OUT.
                      mv.global_alloc_inside = !collectAllocSites(globalSym, module, &allocIdx).empty();
                      // Write provenance (binding copy-OUT): a kernel store to
                      // ANY element of the AoS global (``becxx(i)%k(:,jb) =
                      // ...``, possibly through an inlined dummy) roots a
                      // designate at the global decl.  When written, the
                      // binding must pack the SoA buffer back into the host
                      // component on exit.
                      mv.is_written = globalIsWritten(globalSym, module);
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

    // SequenceType-extent fallback: a declare with no ``fir.shape``
    // operand (e.g. one synthesised by ``hlfir-flatten-structs`` for
    // a per-field array) still carries concrete extents in its type.
    // Use them when ``resolveShapeSyms`` came back empty so the
    // SDFG signature gets literal shape (``[5,5,5]``) instead of a
    // free symbol per dim that the caller must bind manually.
    if (v.shape_symbols.empty() && !seqExtents.empty()) {
      v.shape_symbols = seqExtents;
      if (v.lower_bounds.size() != v.shape_symbols.size()) v.lower_bounds.assign(v.shape_symbols.size(), "1");
    }

    // Allocatable: hlfir.declare has no shape; pull it from the
    // matching ``fir.allocmem`` site(s).  One ALLOCATE -> use the
    // first site for ``x``'s shape.  Multiple ALLOCATEs (re-
    // allocation across an explicit DEALLOCATE) -> register one
    // extra synthetic VarInfo per additional site, named
    // ``x_alloc1``, ``x_alloc2``, ... (allocAliasName); the bridge's
    // alias map (see extract_ast.cpp) will route per-site reads /
    // writes to the right transient at AST-build time.
    // Group allocatable + pointer here: both are descriptor-bearing and both
    // get an ``<arr>_allocated`` tracker (the emission at ast/expressions.cpp
    // and ast/control_flow.cpp returns ``<arr>_allocated`` for any
    // ``box_addr`` -- the lowering of ``ALLOCATED(arr)`` AND
    // ``ASSOCIATED(ptr)``
    // -- so a pointer member without the tracker is referenced by emission but
    // never registered, surfacing as a sdfg.arglist KeyError later).
    bool isAllocatable = false;
    if (auto a = op.getFortranAttrs())
      if (bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::allocatable) ||
          bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::pointer))
        isAllocatable = true;
    std::vector<fir::AllocMemOp> allocSites;
    if (isAllocatable && v.rank > 0) allocSites = collectAllocSites(v.mangled_name, module, &allocIdx);
    std::vector<std::string> allocLowerBounds;
    // A single allocation in the declare's own block is guaranteed to execute on every path through that block. Do
    // not let a conditional site, or the first of several sequential allocations, supply a path-independent dummy lb.
    bool const uniqueAllocInDeclBlock = allocSites.size() == 1 && allocSites.front()->getBlock() == op->getBlock();
    // Partition the ALLOCATE sites into buffer classes (one DaCe transient
    // each): a class with >1 site is a conditional (mutually-exclusive
    // branches sharing one buffer with a branch-dependent extent symbol);
    // a singleton class is a plain / sequentially-versioned buffer.  The
    // base name ``a`` is class 0 (first definition); classes 1.. become
    // ``a_alloc1``, ``a_alloc2``, ...  See ALLOC_BUFFER_SSA_DESIGN.md.
    auto gcIt = groupCache.find(v.mangled_name);
    if (gcIt == groupCache.end())
      gcIt = groupCache.emplace(v.mangled_name, groupAllocSites(v.mangled_name, module, &allocIdx)).first;
    const std::vector<std::vector<fir::AllocMemOp>>& allocClasses = gcIt->second;
    // ``baseCondAlloc``: is the base buffer (class 0) a conditional?  If so
    // skip the front-site shape (it would pin ``a`` to one branch's extent)
    // -- the synthesize-``a_d<i>`` fallback gives the branch-symbol shape,
    // and the AST builder assigns it per branch.
    bool const baseCondAlloc = !allocClasses.empty() && allocClasses.front().size() > 1;
    // Caller-provided storage: the extent belongs to the caller's buffer, so an in-kernel ALLOCATE must not become
    // the array's shape.  Falling through to the assumed-shape fallback below mints ``<name>_d<i>``, which the AST
    // keeps as the ABI extent and guards re-ALLOCATEs against (bindAllocSite).
    bool const callerStorage =
        isAllocatable && reallocatedNames.count(op.getUniqName().str()) > 0 && hasCallerStorage(op);
    if (!baseCondAlloc && !callerStorage && !allocSites.empty() &&
        (v.shape_symbols.empty() ||
         std::all_of(v.shape_symbols.begin(), v.shape_symbols.end(), [](const std::string& s) { return s == "?"; }))) {
      auto from_alloc = shapeFromAllocSite(allocSites.front());
      if (!from_alloc.empty()) {
        v.shape_symbols = std::move(from_alloc);
        if (v.lower_bounds.size() != v.shape_symbols.size()) v.lower_bounds.assign(v.shape_symbols.size(), "1");
      }
      // Authoritative lower-bound recovery: read the fir.shape_shift
      // paired with this allocmem in its consuming fir.embox.  This
      // captures the runtime ``ALLOCATE(arr(lb:ub))`` bounds even
      // when no literal index appears in the body.
      allocLowerBounds = lowerBoundsFromAllocSite(allocSites.front());
      for (size_t d = 0; d < allocLowerBounds.size() && d < v.lower_bounds.size(); ++d) {
        if (allocLowerBounds[d] != "?") v.lower_bounds[d] = allocLowerBounds[d];
      }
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

    // Assumed-shape fallback: synthesise per-dim symbol names.
    // Two entry shapes:
    //   * ``shape_symbols`` is empty entirely (no shape op on the
    //     declare)  --  synthesize all dims.
    //   * ``shape_symbols`` has per-dim ``"?"`` slots (an
    //     unknown-extent sentinel reached us, e.g. assumed-size
    //     ``arr(*)``)  --  replace just the unresolved slots, keep
    //     the resolved ones.
    if (v.shape_symbols.empty() && v.rank > 0)
      for (int dim = 0; dim < v.rank; ++dim) v.shape_symbols.push_back(v.fortran_name + "_d" + std::to_string(dim));
    else
      for (size_t dim = 0; dim < v.shape_symbols.size(); ++dim)
        if (v.shape_symbols[dim] == "?") v.shape_symbols[dim] = v.fortran_name + "_d" + std::to_string(dim);

    // No literal-index lower-bound inference (issue #26): a literal
    // subscript N proves only lbound <= N, never lbound == N. Baking the
    // per-dim min (e.g. end_block(-10) for a true -13:7 allocation) offsets
    // every access and breaks at MPI rank counts whose allocation bounds
    // differ from the deepest literal in this TU. Deferred-shape dummies /
    // members / globals without an authoritative bound (lb_hint,
    // Shape/Shift operands, in-TU ALLOCATE site) stay free ("?") and bind
    // the true lbound at call time; the dummy/global fallback below frees
    // them. Plain-ShapeOp locals keep their authoritative lb == 1 from
    // resolveLowerBounds; explicit ShapeShift bounds are never overwritten.
    (void)writeCache;
    (void)designatesByDecl;
    (void)dgLitCache;

    // Dummy-arg deferred-shape ALLOCATABLE/POINTER fallback: the
    // declare is a function block-arg, its declared type has no
    // static shape, and the body has no literal-index designate
    // for some dim (purely symbolic access).  We can't see the
    // upstream ``ALLOCATE`` that set the bound -- it lives in
    // the caller.  Leave the per-dim offset as ``"?"`` so the
    // SDFG signature carries ``offset_<arr>_d<i>`` as a free
    // symbol; the caller (or the bindings emitter via
    // ``lbound(arr, dim=...)``) binds it at call time.
    //
    // Predicate gate (all must hold):
    //   * variable is rank > 0 (array, not scalar)
    //   * Fortran attr carries ALLOCATABLE or POINTER
    //   * declare's memref is a function block argument
    //   * no fir.ShapeOp / fir.ShapeShiftOp on the declare
    //     (resolveLowerBounds returned nothing)
    //   * literal-index inference saw no literals for that dim
    bool isDummyArg = false;
    if (auto blk = mlir::dyn_cast<mlir::BlockArgument>(op.getMemref())) {
      auto* parent = blk.getOwner()->getParentOp();
      if (mlir::isa_and_nonnull<mlir::func::FuncOp>(parent)) isDummyArg = true;
    }
    bool isAllocOrPointerAttr = false;
    if (auto a = op.getFortranAttrs()) {
      if (bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::allocatable) ||
          bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::pointer))
        isAllocOrPointerAttr = true;
    }
    bool const declHasNoShape = (op.getShape() == nullptr);
    // Same situation, different provenance: a deferred-shape MODULE global whose
    // ALLOCATE is not in this TU (QE's ``eigts1(-nr:nr, nat)``, allocated by pw.x)
    // has its bounds only in the runtime descriptor, exactly like a deferred-shape
    // dummy.  Baking "1" here indexed every read ``lbound-1`` slots low -- silently
    // wrong phases, and out of bounds for a subscript <= 0.  When the ALLOCATE IS
    // in this TU, ``lowerBoundsFromAllocSite`` above already recovered the real
    // bound, so this leaves it alone.
    bool const isCallerAllocatedGlobal =
        !isDummyArg && allocSites.empty() && !traceToGlobalSymbol(op.getMemref()).empty();
    if (v.rank > 0 && isAllocOrPointerAttr && declHasNoShape && (isDummyArg || isCallerAllocatedGlobal)) {
      if (isDummyArg && op->hasAttr("hlfir_bridge.aor_flat_entry")) {
        // A value-record AoR companion (``hlfir-split-aor-dummies``,
        // ``primal_normal_cell_v1``): a SYNTHESISED SoA array, not a
        // caller-allocated one.  ``bind_c_shim`` reconstructs it 1-based
        // (``allocate(inst(d0, ...))``) and carries NO ``_lb`` slot -- an
        // EXTENT-ONLY ABI.  Its lower bound is therefore statically 1 in every
        // dim; folding it to 1 makes emit_library emit extent-only, matching
        // the callee.  Freeing it (below) would mint a spurious ``_lb`` slot
        // the inner shim never declares.  Same value-record vs
        // genuine-dynamic-member split ``bind_c_shim`` makes via
        // ``_is_value_record``.
        v.lower_bounds.assign(v.rank, "1");
        // EXCEPT a deferred record (ALLOCATABLE / POINTER box, ``heap`` /
        // ``ptr`` in the companion's type): its record lbound lives only in
        // the caller's descriptor.  Leave the leading runtime record dims
        // FREE and bindable -- never bake 1 -- like any deferred dummy.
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
        // A genuine deferred-shape ALLOCATABLE/POINTER dummy's bounds are set by
        // the caller's ALLOCATE / pointer association -- invisible here -- so a
        // dim accessed only with symbolic or NON-NEGATIVE-literal subscripts has
        // no statically-known lower bound.  A non-negative literal access
        // (``rho(jc, 1, jb)``) does NOT reveal the allocation bound: Fortran
        // ``arr(1)`` addresses index 1 whatever ``lbound`` is, so that class of
        // dim is left free ("?"); descriptors.py stamps each
        // ``offset_<arr>_d<i>`` as a free symbol the caller binds via
        // ``lbound(arr, dim=...)``.  Freeing it (vs the old ``"1"``) keeps the
        // dim's ``_lb`` slot in the marshalled callback ABI, matching the
        // callee's bind_c_shim (one ``_lb`` per dim of a dynamic member) so an
        // SDFG-to-SDFG velocity call stays slot-for-slot.
        //
        // No sub-1-literal exception (issue #26): a literal subscript N
        // proves only lbound <= N, never lbound == N. Keeping a folded
        // ``end_block(-10)`` for a true -13:7 allocation offsets every
        // access by 3 and breaks at rank counts whose allocation bounds
        // differ from this TU's deepest literal. All such dims go free
        // ("?") and bind the true lbound at call time; a direct ``sdfg()``
        // call without the offset now throws explicitly (auto_dim_symbols)
        // instead of SEGVing on a defaulted 1.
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

    // View-alias detection.  Fortran storage-association reshape  --
    // ``call cb(d(:, :, 1))`` where ``cb`` declares ``dd(16)``  --  has
    // Flang emit:
    //   %sec = hlfir.designate %d (1:4, 1:4, 1) shape <4,4>
    //   %flat = fir.convert %sec : ref<4x4xf64> -> ref<16xf64>
    //   %dd = hlfir.declare %flat ...
    // After ``hlfir-inline-all`` splices the callee's body in,
    // accesses to ``dd`` reach the bridge's AST walker with no
    // memlet linking ``dd`` to ``d``, so writes are dropped.
    // Detect the pattern here and surface the source + per-dim
    // subset; ``descriptors.py`` then stages copy-in / copy-out
    // states so writes round-trip through the alias.
    if (v.role == "array") {
      mlir::Value m = op.getMemref();
      // Set when the peel walked a runtime-present OPTIONAL select (see
      // presentBranchOfRuntimeOptional): gates the rank-preserving alias below.
      bool viaOptionalSelect = false;
      // Peel through:
      //   * ``fir.convert``   --  same-type rebox or shape-changing
      //     reinterpret (Fortran storage-association reshape).
      //   * ``fir.box_addr``  --  extract a raw ref from a box.
      //   * ``hlfir.copy_in``  --  Flang's contiguous-buffer
      //     materialisation when a non-contiguous section is
      //     passed to a callee whose dummy is declared
      //     contiguous.  Treating the buffer as a view of the
      //     underlying section skips the copy and reverses
      //     ``hlfir.copy_out`` automatically (writes propagate
      //     through the view).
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
        // The three box peels ``asAssumedShapeAlias`` (trace_utils.cpp)
        // already walks, needed when the inlined dummy binds to a BOXED
        // actual section rather than a bare ref:
        //   * ``fir.embox`` -- internal-subprogram inlining wraps the
        //     actual section in a box so the assumed-shape callee dummy
        //     sees a ``fir.box`` (FUNCTION-result inline path: ``getv_q``
        //     bound to ``q(:, ig)``).
        //   * ``fir.load`` -- the actual is a section of a POINTER/
        //     ALLOCATABLE whose descriptor is loaded from its box-slot
        //     (``deexx(:, ii)``, ``deexx`` a local allocatable -> the
        //     inlined ``add_nlxx_pot`` dummy ``deexx``).
        //   * ``fir.rebox`` -- box retype that doesn't change storage.
        // Without these the walk stops before the ``hlfir.designate``
        // below and the dummy leaks as a program arg / free symbol
        // instead of registering as a ``section_alias``.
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
        // Runtime-present OPTIONAL forwarded a POINTER/ALLOCATABLE actual: the dummy's box is a
        // fir.if(pointer-associated){present}else{absent} select.  Peel to the present branch so the
        // walk reaches the source declare; else the dummy leaks as a degenerate 0-extent program arg
        // whose box_dims read the absent seed -- a read past it SIGABRTs (k_h in solve_free_sfc).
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
            // Walk the section's per-dim spec.  For each
            // parent dim: triplet -> 3 operands (lo, hi,
            // stride) collapsed to ``"lo-1:hi"`` DaCe form
            // (or ``"lo-1:hi:stride"`` if stride != 1  --  the
            // non-contiguous slice variant Flang lowers
            // ``a(1:7:2)`` to);  scalar -> 1 operand
            // collapsed to ``"k-1"``.  When a bound is a
            // runtime value (loop iter, dummy scalar, ...)
            // fall back to a small symbol renderer so the
            // subset stays expressible.
            auto renderSym = [](mlir::Value v) -> std::string {
              for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
                auto* d = v.getDefiningOp();
                if (!d) return "";
                if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
                  v = cv.getValue();
                  continue;
                }
                if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
                  auto n = traceToDecl(ld.getMemref());
                  return n;
                }
                if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
                  if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
                  return "";
                }
                return "";
              }
              return "";
            };
            auto renderBound = [&](mlir::Value v) -> std::string {
              if (auto c = traceConstInt(v)) return std::to_string(*c);
              auto s = renderSym(v);
              if (!s.empty()) return s;
              // Runtime triplet upper bound that goes through
              // Flang's ``max(ext, 0)`` clamp (assumed-shape /
              // explicit-shape with a dummy extent).
              // ``traceExtentExpr`` already recognises this
              // shape and renders to the underlying dummy
              // scalar's short name.
              return traceExtentExpr(v);
            };
            std::vector<std::string> subset;
            // Parallel walk: build ``view_dim_map`` alongside
            // ``subset``.  dim_map[d] is either ``"_d<N>"``
            // (surviving triplet dim with N = 0-based dummy-
            // dim index) or a 0-based scalar index expression
            // (dropped scalar dim).  ``is_trivial_section``
            // tracks whether the section is just a name +
            // index-suffix alias (every triplet has lo=1,
            // stride=1)  --  for those we route accesses through
            // the source array instead of registering a view.
            std::vector<std::string> dim_map;
            bool is_trivial_section = !triplets.empty();
            unsigned surviving = 0;
            unsigned cursor = 0;
            // Whole-dimension ``:`` triplet of an ALLOCATABLE / POINTER
            // base.  Flang renders the full dim as
            // ``box_dims#0 : box_dims#0 + extent - 1 : 1`` -- the lower
            // bound is the descriptor's RUNTIME lower bound (a
            // ``fir.box_dims`` result #0), not a literal ``1``.
            // ``traceConstInt`` can't fold it, so the generic path below
            // would wrongly clear ``is_trivial_section`` AND leave ``lo``
            // empty (-> ``0:?`` -> ``allOk`` false -> the alias bails and
            // the dummy leaks as a program arg).  This is the QE
            // ``add_nlxx_pot`` case: ``deexx(:, ii)`` /
            // ``big_result(:, ibnd)`` -- full-dim sections of caller-local
            // allocatables passed to an inlined dummy.  Detect it
            // precisely (lo is a box_dims lower-bound result, stride == 1)
            // and treat it as a full, TRIVIAL dim: the section_alias maps
            // the dummy's 1-based subscript straight onto the source dim,
            // so the descriptor's runtime lower bound is immaterial (the
            // source array is itself 1-based in its own SDFG frame).
            auto isWholeBoxDim = [](mlir::Value loV, mlir::Value stV) -> bool {
              auto bd = mlir::dyn_cast_or_null<fir::BoxDimsOp>(loV.getDefiningOp());
              if (!bd || loV != bd.getResult(0)) return false;
              auto stC = traceConstInt(stV);
              return stC && *stC == 1;
            };
            // The whole-box-dim treatment is only sound for a PLAIN
            // allocatable / pointer base.  When the section reaches its
            // storage THROUGH a struct-component designate
            // (``becxx(ikq) % k(:, jbnd)``: a section of an allocatable
            // component of a MODULE-level array-of-structs), ``traceToDecl``
            // renders the source as a flattened ``<parent>_<member>`` name
            // (``becxx_k``) that is NOT a registered SDFG array, so a
            // section_alias onto it would dangle (``KeyError`` at codegen).
            // That component-member-section case is the separate
            // struct-member-section gap; leave it on its existing
            // (leak-as-arg) path until that lands.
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
            // AoS element indices on PARENT designates of a struct-component
            // section.  ``becxx(ikq) % k(:, jbnd)``: the section ``sec`` only
            // carries ``k``'s own (:, jbnd) dims, but the flattened source
            // ``becxx_k`` is shaped [element-dims..., member-dims...], so the
            // element index ``ikq`` (living on the ``becxx(ikq)`` element
            // designate above the ``%k`` component) is a DROPPED-scalar source
            // dim that must PREPEND the member's dim_map.  Walk the base chain
            // collecting every element designate's (all-scalar) indices,
            // outermost-first.  Empty for a scalar-struct component
            // (``becpsi % k`` -- no element designate) so that path is
            // unaffected.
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
                        auto s = renderBound(iv);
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
            // Offset of source dim ``d`` in the uniform ``index - offset``
            // form every memlet uses (``access.py::build_memlet_index``),
            // from the SOURCE array's real / free bounds (see
            // sourceOffsetTerms).  AoS-component flattening prepends the
            // record dims, hence the leading-dim shift.
            auto const srcOffsets = sourceOffsetTerms(sec, value_symbols, triplets.size(), aosElemIdx.size());
            auto sourceOffset = [&](size_t d) -> std::string {
              return d < srcOffsets.size() ? srcOffsets[d] : std::string();
            };
            for (bool const triplet : triplets) {
              if (triplet && cursor + 2 < secIdx.size()) {
                if (isWholeBoxDim(secIdx[cursor], secIdx[cursor + 2])) {
                  // Full dim, offset 0.  Render ``0:<extent>`` from the
                  // box_dims extent (result #1) so ``allOk`` passes; the
                  // subset is unused on the section_alias path but keeps
                  // the view_alias fallback (rank mismatch) correct.
                  auto bd = mlir::cast<fir::BoxDimsOp>(secIdx[cursor].getDefiningOp());
                  std::string const ext = traceExtentExpr(bd.getResult(1));
                  subset.push_back(ext.empty() ? std::string(":") : ("0:" + ext));
                  dim_map.push_back("_d" + std::to_string(surviving++));
                  cursor += 3;
                  continue;
                }
                std::string const lo = renderBound(secIdx[cursor]);
                std::string const hi = renderBound(secIdx[cursor + 1]);
                std::string const st = renderBound(secIdx[cursor + 2]);
                auto loC = traceConstInt(secIdx[cursor]);
                auto stC = traceConstInt(secIdx[cursor + 2]);
                bool const is_full = (loC && *loC == 1) && (stC && *stC == 1);
                if (!is_full) is_trivial_section = false;
                if (!lo.empty() && !hi.empty()) {
                  // DaCe subset uses ``lo-1:hi`` (0-based,
                  // inclusive upper).  Literal ``-1`` for
                  // constant lo; ``(lo)-1`` for symbolic.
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
                std::string const k = renderBound(secIdx[cursor]);
                if (!k.empty()) {
                  // ``subset`` stays in 0-based DaCe
                  // form for the view_alias path
                  // ("(k)-1" / literal-minus-one).
                  std::string zero_based;
                  if (auto off = sourceOffset(subset.size()); !off.empty())
                    zero_based = "(" + k + ")-" + off;
                  else if (auto c = traceConstInt(secIdx[cursor]))
                    zero_based = std::to_string(*c - 1);
                  else
                    zero_based = "(" + k + ")-1";
                  subset.push_back(zero_based);
                  // ``dim_map`` stays 1-based  --  it's
                  // spliced into index_exprs which
                  // build_memlet_index offsets uniformly.
                  dim_map.push_back(k);
                } else {
                  subset.emplace_back("?");
                  dim_map.emplace_back("");
                  is_trivial_section = false;
                }
                cursor += 1;
              }
            }
            // Prepend the AoS element indices as leading DROPPED-scalar source
            // dims so dim_map / subset cover ``becxx_k``'s element dim(s).
            // dim_map keeps the 1-based Fortran expr (spliced into index_exprs
            // and offset uniformly by ``build_memlet_index``); subset is the
            // 0-based DaCe form for the view_alias fallback.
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
            // Only mark as view_alias when every dim's subset
            // resolved to a closed-form expression; bail on
            // ``?`` entries so we don't emit broken memlets.
            bool allOk = !subset.empty();
            for (auto& s : subset)
              if (s.find('?') != std::string::npos) {
                allOk = false;
                break;
              }
            // Inlined-callee section of a struct COMPONENT whose flattened
            // source isn't a representable array (the AoS-global
            // ``becxx(ikq) % k(:, jbnd)`` case: a whole-dim section whose
            // box-dims lower bound left ``subset`` as ``0:?``).  The dummy is
            // the kernel's own internal data, not a true external input, so
            // flag it for ``descriptors.py`` to register as a read-only
            // transient rather than leak it as a required program argument.
            if (!allOk && baseIsComponent) v.unbindable_section = true;
            if (allOk) {
              // If the resolved source name collides with
              // the alias's own ``fortran_name``, rename
              // the alias so SDFG keying doesn't self-loop.
              // This is the inlined-callee shape:
              // ``_QFmainEinp`` (caller arg) and
              // ``_QFinner_loopsEinp`` (inlined callee
              // dummy) both ``extractName`` to ``"inp"``;
              // the alias gets ``inner_loops_inp``
              // (callee-scope prefix) and the linking
              // edge wires correctly.  Register the
              // override on the thread-local map so the
              // subsequent AST extraction sees the same
              // renamed short name for every reference
              // to the inlined dummy.  Confined to the
              // view-alias path (allOk + traced srcName)
              // so unrelated inlined declares (optional
              // args, exact aliases) keep their names.
              if (srcName == v.fortran_name) {
                auto eP = v.mangled_name.rfind('E');
                auto fP = v.mangled_name.rfind('F', eP);
                if (eP != std::string::npos && fP != std::string::npos && fP + 1 < eP) {
                  std::string const scope = v.mangled_name.substr(fP + 1, eP - fP - 1);
                  std::string const newName = scope + "_" + v.fortran_name;
                  setManglingOverride(v.mangled_name, newName);
                  v.fortran_name = newName;
                }
              }
              v.view_source = srcName;
              // A trivial section is also a "rank-
              // preserving" alias: the dummy's rank must
              // match the count of surviving triplet
              // dims.  Storage-association reshape
              // (``call sub(d(:, :, 1))`` with callee
              // ``dd(16)``) has dummy rank 1 but two
              // surviving triplets  --  that's an actual
              // shape change Flang inserts a
              // ``fir.convert`` to re-shape, and needs
              // the view_alias path's stride remapping.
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
                // Trivial section: name + index suffix
                // alias.  No SDFG view registration  --
                // every dummy access rewrites to a
                // source-array memlet via dim_map.
                v.role = "section_alias";
                v.view_dim_map = std::move(dim_map);
              } else {
                // A non-trivial inner section can hide scalar dims from a
                // parent, rank-reducing actual section.  Example:
                // q(:,:,:,j) -> opt_q -> opt_q(:,:,k1:k2) -> init.  The
                // inner subset is rank 3 but [k1:k2] alone is not a valid
                // subset of the rank-4 source q: the dropped j must be
                // spliced back at its original source-dim position.
                //
                // The offset terms are composed IN PARALLEL with ``subset``.
                // ``srcOffsets`` holds one entry per INNER section dim, so once a
                // parent dim is spliced in, ``subset.size()`` no longer indexes it
                // and a spliced parent scalar on a source with non-default lower
                // bounds would pick the wrong ``offset_<src>_d<i>`` -- or none at
                // all.  A kept parent triplet therefore takes the inner dim's
                // offset, and a spliced parent scalar takes the offset of ITS
                // source dim on the parent designate (``sourceOffsetTerms`` names
                // it against the same root declare the inner offsets use).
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
                      std::string const k = pcursor < pIdx.size() ? renderBound(pIdx[pcursor]) : std::string();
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
                // The ``allOk`` gate above runs BEFORE this splice, so re-apply its
                // check to the composed subset: a parent triplet with no remaining
                // inner dim synthesises ``0:?``, which is fine as the bail
                // sentinel but must never reach ``descriptors.py``'s subset
                // parser.  An unresolved splice therefore refuses lowering for an ordinary array, or preserves the
                // component-owned transient fallback, instead of emitting a mistyped view or leaking the dummy as a
                // program argument.
                bool composedOk = !subset.empty();
                for (auto const& s : subset)
                  if (s.find('?') != std::string::npos) {
                    composedOk = false;
                    break;
                  }
                // Rank invariant: every consumer indexes ``view_subset``
                // POSITIONALLY against the source's dims (descriptors.py's
                // stride derivation, access.py's linking memlet), so a subset
                // that is one entry short silently shifts every offset while
                // still parsing.  The source rank is the root declare's array
                // rank -- reliable exactly when the section reaches its storage
                // through plain (sub)array designates.  A component / AoS hop
                // prepends record dims whose count the root declare's rank does
                // not describe, so those keep the composition-only guard rather
                // than a guess that could reject valid splices.
                if (composedOk && aosElemIdx.empty() && !baseIsComponent) {
                  int expected = -1;
                  if (hlfir::DeclareOp root = rootDeclareOf(sec.getMemref()))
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
          // Whole-array RANK reinterpretation -- ssor's ``tv(N)`` 1D
          // passed unmodified to buts's ``tv(5, M, K)`` 3D dummy.
          // Same Fortran feature as the section-reshape branch above
          // (storage-association reshape) but the IR has NO designate
          // (no slicing); just a ``fir.convert`` from the source's
          // typed ref to the dummy's reinterpreted ref.  After the
          // peel loop above lands ``m`` on the source's
          // ``hlfir.declare``.
          //
          // ``asAssumedShapeAlias`` already refuses the alias collapse
          // when ranks differ (see ``trace_utils.cpp``), so this dummy
          // is now a separate VarInfo.  Mark it as a view_alias over
          // the source's flat storage; ``descriptors.py`` registers
          // the view with column-major strides over its OWN shape so
          // the source AccessNode -> view ViewAccessNode linking
          // memlet wires 1D source range -> ND view range correctly.
          // Single sentinel marker in ``view_subset`` -- one empty
          // string -- signals "whole-array rank reinterpretation"
          // to ``descriptors.py`` and ``access.py``.
          auto rankOfDeclResult = [](mlir::Value val) -> int {
            auto t = peelTypeLayers(val.getType());
            if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) return seq.getDimension();
            return 0;
          };
          int const srcRank = rankOfDeclResult(srcDecl.getResult(0));
          if (srcRank > 0 && srcRank != v.rank) {
            auto srcName = extractName(srcDecl.getUniqName().str());
            // ssor's tv was renamed to ``ssor_tv`` by Pass 0a's F-
            // scope-prefix path (own-storage + multi-procedure
            // short-name collision); buts's tv kept the bare name
            // ``tv``.  When they collide give the dummy its own
            // scope-prefix.
            if (srcName == v.fortran_name) {
              auto eP = v.mangled_name.rfind('E');
              auto fP = v.mangled_name.rfind('F', eP);
              if (eP != std::string::npos && fP != std::string::npos && fP + 1 < eP) {
                std::string const scope = v.mangled_name.substr(fP + 1, eP - fP - 1);
                std::string const newName = scope + "_" + v.fortran_name;
                setManglingOverride(v.mangled_name, newName);
                v.fortran_name = newName;
              }
            }
            if (!srcName.empty() && srcName != v.fortran_name) {
              v.view_source = srcName;
              v.role = "view_alias";
              // Single sentinel "" entry: distinct from "rank-
              // preserving section_alias" (no entries) and from
              // "section reshape" (per-source-dim entries).  The
              // descriptor / access-node wiring sees one entry and
              // routes through the rank-reinterpret stride path.
              v.view_subset.clear();
              v.view_subset.emplace_back("");
            }
          } else if (viaOptionalSelect && srcRank > 0 && srcRank == v.rank) {
            // Runtime-present OPTIONAL forwarded a WHOLE same-rank POINTER/ALLOCATABLE actual
            // (``k_h => physics_parameters%harmonicviscosity_coeff``): no reshape, the peel above
            // stepped through the present-branch select onto the source declare.  Bind it as a
            // rank-preserving section_alias (identity dim_map) so k_h's reads route to the real
            // storage instead of a leaked degenerate buffer; the ``<name>_present`` companion still
            // gates them (the dummy stays a separate VarInfo).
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

    // OPTIONAL dummy -> companion presence flag.  Fortran's
    // ``present(x)`` lowers to ``fir.is_present %x -> i1``, and the
    // bridge renders that as the name ``<x>_present``.  Register a
    // symbol VarInfo for that name here so callers see it on the
    // SDFG signature (non-zero = present, 0 = absent).  We register
    // it BEFORE pushing v, since the caller position should follow
    // the Fortran dummy order  --  the flag sits alongside its host.
    bool isOptional = false;
    if (auto a = op.getFortranAttrs()) {
      if (bitEnumContainsAny(*a, fir::FortranVariableFlagsEnum::optional)) isOptional = true;
    }
    if (isOptional) {
      VarInfo pv;
      pv.fortran_name = v.fortran_name + "_present";
      pv.mangled_name = v.mangled_name + "_present";
      pv.dtype = "int32";  // plain Fortran integer
      pv.rank = 0;
      pv.intent = "in";
      pv.role = "symbol";
      vars.push_back(std::move(pv));
    }

    // Companion ``<arr>_allocated`` int32 transient for every
    // allocatable.  The AST builder writes ``1`` at each ALLOCATE
    // site and ``0`` at each DEALLOCATE site so the Fortran
    // ``ALLOCATED(arr)`` intrinsic  --  which Flang lowers to
    // ``box_addr(load arr_box) != 0``  --  can read this scalar
    // instead of inspecting the descriptor's heap pointer (which
    // DaCe's data model doesn't surface).  Initial value is 0
    // (DaCe default for transient scalars).
    if (isAllocatable && needsAllocatedTracker(v.mangled_name, module, &allocIdx, &allocatedReaderNames)) {
      // Role ``symbol`` (not ``scalar``) so writes land on
      // interstate edges and reads see the latest value across
      // state boundaries.  A plain transient scalar would let
      // DaCe's intra-state DAG scheduler interleave the
      // ALLOCATE-time write with surrounding ``ALLOCATED(arr)``
      // reads, producing the wrong intermediate value.  Symbols
      // also auto-register on the SDFG signature, so no extra
      // ``add_symbol`` plumbing is needed.
      VarInfo av;
      av.fortran_name = v.fortran_name + "_allocated";
      av.mangled_name = v.mangled_name + "_allocated";
      av.dtype = "int32";
      av.rank = 0;
      av.intent = "";
      av.role = "symbol";
      symbolNames.insert(av.fortran_name);
      vars.push_back(std::move(av));
    }

    // Register the BASE buffer's branch-extent symbols when class 0 is a
    // conditional (``a_d<i>``).  The AST builder assigns each at its
    // branch's ALLOCATE site, so it routes through the interstate-edge
    // symbol-write path and -- defined on every branch before the join --
    // stays off the program signature (like ``a_allocated``).
    auto registerExtentSyms = [&](const std::vector<std::string>& syms) {
      for (const auto& s : syms) {
        if (s.empty() || symbolNames.count(s)) continue;
        VarInfo dv;
        dv.fortran_name = s;
        dv.mangled_name = s;
        dv.dtype = "int64";
        dv.rank = 0;
        dv.intent = "";
        dv.role = "symbol";
        symbolNames.insert(s);
        vars.push_back(std::move(dv));
      }
    };
    if (baseCondAlloc) {
      registerExtentSyms(v.shape_symbols);
    } else if (!allocSites.empty() && v.rank > 0) {
      // Concrete-shape base buffer (``allocate(a(n))``).  The shape stays
      // the concrete extent (``n``), but ``size(a)`` / ``LBOUND`` / ``UBOUND``
      // lower to ``fir.box_dims`` which the bridge renders as ``<name>_d<i>``.
      // The ALLOCATE site has the dimensions, so the AST builder binds
      // ``<name>_d<i> = <extent>`` there -- register the symbol so it
      // resolves off-signature instead of leaking as a free program argument.
      std::vector<std::string> baseExtentSyms;
      baseExtentSyms.reserve(v.rank);
      for (int d = 0; d < v.rank; ++d) baseExtentSyms.push_back(v.fortran_name + "_d" + std::to_string(d));
      registerExtentSyms(baseExtentSyms);
    }

    // Register one synthetic transient per NON-base buffer class
    // (``a_alloc1``, ``a_alloc2``, ...).  A singleton class is a
    // sequentially re-allocated buffer -> concrete per-site shape; a
    // multi-site class is a conditional buffer -> a branch-extent symbol
    // (``a_allocK_d<i>``), assigned per branch by the AST builder.
    for (unsigned g = 1; g < allocClasses.size(); ++g) {
      const auto& cls = allocClasses[g];
      fir::AllocMemOp const site0 = cls.front();
      VarInfo av;
      av.fortran_name = allocAliasName(v.fortran_name, g);
      av.mangled_name = v.mangled_name + "_alloc" + std::to_string(g);
      av.intent = "";  // local transient, no caller-side ABI
      av.dtype = v.dtype;
      av.rank = v.rank;
      av.is_dynamic = v.is_dynamic;
      av.role = "array";
      // A non-base buffer always uses a per-dim extent symbol
      // (``a_allocK_d<i>``), bound at its ALLOCATE site(s) by the AST
      // builder.  Unlike the base ``a`` (whose bare ``a_d<i>`` is bound by
      // the caller for a deferred-shape dummy), a versioned buffer is a
      // transient with no caller binding, so the symbol must be assigned
      // here -- this also lets ``size(a_allocK)`` resolve.  Works for both
      // a singleton (one site) and a conditional (branch) class.
      for (int d = 0; d < v.rank; ++d) av.shape_symbols.push_back(av.fortran_name + "_d" + std::to_string(d));
      av.lower_bounds.assign(av.shape_symbols.size(), "1");
      // Per-buffer lower-bound recovery from the embox shape_shift, so a
      // re-ALLOCATE with a non-default bound (``ALLOCATE(arr(0:10))``)
      // offsets correctly instead of defaulting to 1.
      auto lb_from_alloc = lowerBoundsFromAllocSite(site0);
      for (size_t d = 0; d < lb_from_alloc.size() && d < av.lower_bounds.size(); ++d)
        if (lb_from_alloc[d] != "?") av.lower_bounds[d] = lb_from_alloc[d];
      registerExtentSyms(av.shape_symbols);
      vars.push_back(std::move(av));
    }

    // Init-value detection.  Two shapes feed the same path:
    //   * ``parameter`` declares pointing at ``fir.global ... constant``
    //      --  the read-only constant pool Flang synthesises for array
    //     / scalar literals.
    //   * Plain module-data declares pointing at ``fir.global`` with
    //     a ``fir.has_value`` body init (Fortran's ``real :: bob = 1``
    //     at module scope, no ``parameter`` attribute).
    // ``extractGlobalInitData`` covers both.  The SDFG side treats
    // the data as the transient's initial-value vector; writes to
    // the variable still flow through normally.
    std::string sym = traceToGlobalSymbol(op.getMemref());
    if (!sym.empty()) {
      auto gop = module.lookupSymbol<fir::GlobalOp>(sym);
      v.const_data = extractGlobalInitData(gop);
      v.const_ints = extractInt64InitData(gop);
      // Only a kind without a transport (``complex(16)``) comes back empty; the builder would zero the global.
      if (v.const_data.empty() && gop && (gop.getInitVal() || !gop.getRegion().empty()) &&
          mlir::isa<mlir::ComplexType>(fir::unwrapSequenceType(gop.getType())))
        throw std::runtime_error("COMPLEX initial data of " + v.fortran_name + " is not lowered");
      const bool written = globalIsWritten(sym, module, &writtenGlobals);
      const bool isParameter = (gop && gop.getConstant().has_value() && *gop.getConstant());
      // A genuine module-scope VARIABLE is ``_QM<module>E<entity>`` -- the
      // first scope separator after the lowercase module name is ``E``.  A
      // module-PROCEDURE SAVE-local is ``_QM<module>F<proc>E<entity>`` (an
      // ``F``/``P`` scope before the ``E``); it is function-private, NOT
      // host-shared module data, so it must NOT take the inout / write-back /
      // provenance paths -- it stays a writable transient (or a baked
      // constexpr when read-only) seeded from its initialiser, like an
      // external-procedure ``_QF`` SAVE-local.
      const bool isModuleScope = isModuleScopeSymbol(sym);
      auto recordModuleOrigin = [&] {
        // ``decodeModuleGlobalSymbol`` filters non-``_QM..E..`` shapes
        // (function-scope SAVE-locals, the literal constant pool), so it
        // is a no-op for those.
        auto origin = decodeModuleGlobalSymbol(sym);
        if (!origin.first.empty()) {
          v.module_origin_mod = origin.first;
          v.module_origin_name = origin.second;
          // Storage class from the global's box kind, so the binding can guard
          // a deferred-storage host (``allocated`` / ``associated``) and leave
          // a static global's copy unconditional.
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
        v.kernel_scoped_alloc =
            isModuleScope && !isParameter && v.intent.empty() && allocatedAndFreedWithinCall(sym, module);
        if (isModuleScope && !isParameter && v.intent.empty() && !v.kernel_scoped_alloc) {
          // A WRITTEN module-scope global is host-shared INOUT state: the
          // kernel's update must be visible to the caller after the call.
          // Surface it as an inout arg with module-origin provenance -- the
          // binding ``USE``-imports the host value (copy-in) and writes the
          // final value back (copy-out) on exit.  Its initialiser is the
          // host's default, not a baked constant, so drop ``const_data`` (no
          // constant pool, no entry seed; the arg carries the value).
          v.intent = "inout";
          v.const_data.clear();
          recordModuleOrigin();
          // Allocation provenance (binding copy-IN correctness): if the kernel
          // ALLOCATEs this module global itself (``allocate(gbuf(n))``), the
          // host has NO data on entry -- the binding must skip the copy-in
          // ``gbuf = gbuf__mod`` (reading an unallocated host array is UB) and
          // rely on the kernel's own allocate.  The copy-OUT ``gbuf__mod =
          // gbuf`` still runs (allocatable assignment auto-allocates the host).
          v.global_alloc_inside = !collectAllocSites(sym, module, &allocIdx).empty();
        }
        // A WRITTEN function-scope SAVE-local (``_QF`` -- e.g. ``logical ::
        // bla = .false.`` that Fortran implicitly SAVEs) is private to its
        // function: it falls through keeping ``is_written`` + ``const_data``
        // so the builder seeds it as an internal writable transient (a
        // read-only ``constexpr`` would make the kernel's store fail to
        // compile).  No host linkage.
      } else {
        // Read-only module global.  Uninitialised (``INTEGER :: nrdmax(10)``
        // with no ``fir.has_value`` body) -> a USE-imported caller input;
        // mark ``inout`` so it surfaces as a non-transient kwarg the caller
        // fills, not a transient read from uninitialised memory.  Function-
        // scope SAVE-locals (``_QF``) are excluded -- the caller can't bind
        // them.  ``v.intent.empty()`` keeps dummy-arg shadows untouched.
        //
        // A module global that is ALSO a free SYMBOL (``v.role == "symbol"`` --
        // a dimension like ``nproma``/``n_zlev`` that appears as an array extent,
        // or an index offset ``collectIntegerScalarReads`` promoted) must NOT
        // additionally become a zero-init ``inout`` DATA descriptor: the data
        // container shadows the symbol, so the kernel's local automatic arrays
        // (``this_vort_flux(n_zlev, 2)``) size from the 0-init data instead of
        // the ``size()``-derived symbol -> 0-length transient -> OOB.  It stays a
        // pure free symbol; ``recordModuleOrigin`` below still runs so the
        // binding can populate the symbol from the module global
        // (``<sym> = <sym>__mod``) when it is not derivable from a passed array's
        // extent.
        if (v.const_data.empty() && v.intent.empty() && v.role != "symbol" && gop && !isParameter && isModuleScope)
          v.intent = "inout";
        // Record provenance for every read-only module global (initialised
        // or not), so the binding ``USE``-imports it.  An initialised
        // read-only global that took the ``const_data`` path bakes its
        // default, but still records provenance for an optional host
        // override.  PARAMETERs / the literal constant pool and
        // function-scope SAVE-locals are excluded.
        if (gop && !isParameter && isModuleScope) recordModuleOrigin();
      }
    }

    // Detect Fortran 2003 bounds-remapping pointer views tagged by
    // ``hlfir-mark-bounds-remap-views``.  When the tag is present:
    //   1. Trace the LAST rebind store (skipping any nullify) back
    //      through ``fir.rebox`` / ``fir.convert`` / ``hlfir.designate``
    //      to the underlying parent ``hlfir.declare``.
    //   2. Record the parent's Fortran name as ``bounds_remap_source``.
    //   3. Record the rebox's shape-shift extent operand (the flat
    //      1-D size) as ``bounds_remap_total_extent``, rendering it
    //      as a string the Python builder can parse / emit as a
    //      symbol or symbolic expression.
    //
    // The actual SDFG ``add_view`` + offset-symbol emission lives in
    // ``descriptors.py``; this block only surfaces the three fields.
    // A tagged declare whose rebind chain doesn't trace cleanly
    // falls through with ``bounds_remap_view = false`` so the
    // pipeline doesn't crash on an unsupported shape (the existing
    // rewriter would have rejected such a shape too).
    if (op->hasAttr("hlfir_bridge.bounds_remap_view") || op->hasAttr("hlfir_bridge.pointer_view") ||
        op->hasAttr("hlfir_bridge.pointer_view_scalar")) {
      // All three tags reach the same rebind-store trace below (find the
      // source declare + render the source-section subset).  A
      // ``bounds_remap_view`` (rank-reshape flatten) keeps the flatten
      // descriptor; a ``pointer_view`` (plain section rebind) and a
      // ``pointer_view_scalar`` (``tmp => x`` scalar rebind) are converted
      // to a ``view_alias`` right after this block (see the P3 conversion)
      // -- the scalar one as a length-1-array view.  For the scalar embox
      // (``embox(x_ref)``, no shape operand) the shape_shift block is
      // skipped and the memref walk just records the parent ``x``.
      // Find the rebind store: the LAST non-nullify ``fir.store``
      // whose memref is ``op.getResult(0)``.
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
        // The outermost ``fir.rebox`` (rebox form) or ``fir.embox``
        // (rank-changing remap form -- ``p(1:M,1:K) => arr1d``) carries
        // the shape_shift whose extent operands give the view's
        // multi-dim extents.  Trace through ``fir.convert`` to find it.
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
          // Embox path: shape carries the multi-dim shape_shift; the
          // total extent is the product of its extents (rank-change
          // means the source is 1D / different rank).  For the
          // ``p(1:M, 1:K) => arr1d`` form the renderer needs to emit
          // ``M * K`` so descriptors.py mints the right total-extent
          // size.  Reuse the same renderExtent recursion below by
          // multiplying the per-dim extent strings.
          mlir::Value const shape = topEmbox.getShape();
          if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shape ? shape.getDefiningOp() : nullptr)) {
            auto pairs = ss.getPairs();
            std::function<std::string(mlir::Value)> renderExt = [&](mlir::Value vv) -> std::string {
              for (int hops = 0; vv && hops < 8; ++hops) {
                auto* d = vv.getDefiningOp();
                if (!d) return "";
                if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
                  vv = cv.getValue();
                  continue;
                }
                if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
                  if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
                  return "";
                }
                if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) return traceToDecl(ld.getMemref());
                if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(d)) {
                  auto l = renderExt(mul.getLhs());
                  auto r = renderExt(mul.getRhs());
                  if (l.empty() || r.empty()) return "";
                  std::string prod = l;
                  prod += "*";
                  prod += r;
                  return prod;
                }
                return "";
              }
              return "";
            };
            // Multiply per-dim extents for the total; ALSO fill
            // ``v.shape_symbols`` per dim so the SDFG View carries
            // the multi-D shape directly (no synthetic ``<ptr>_d<i>``
            // fallback that would leave the View's stride symbols
            // unbound at runtime).  ``pairs`` layout: lb0, ext0,
            // lb1, ext1, ...
            std::string total;
            std::vector<std::string> perDim;
            for (size_t i = 1; i < pairs.size(); i += 2) {
              auto e = renderExt(pairs[i]);
              if (e.empty()) {
                total.clear();
                perDim.clear();
                break;
              }
              perDim.push_back(e);
              if (total.empty()) {
                total = e;
              } else {
                total += "*";
                total += e;
              }
            }
            v.bounds_remap_total_extent = total;
            if (!perDim.empty() && static_cast<int>(perDim.size()) == v.rank) v.shape_symbols = std::move(perDim);
            // The pointer's own lower bounds ride the same shape_shift:
            // see the rebox path below.
            {
              std::vector<std::string> remapLbs;
              for (size_t i = 0; i < pairs.size(); i += 2) {
                std::string e = renderExt(pairs[i]);
                // Trace a computed lb (``lo+1``) like an extent expression;
                // leaving it "?" would let the consumer bake 1.
                if (e.empty()) e = traceExtentExpr(pairs[i]);
                remapLbs.push_back(e.empty() ? std::string("?") : e);
              }
              if (!remapLbs.empty()) v.lower_bounds = std::move(remapLbs);
            }
          }
          // Walk the embox's memref back to the parent declare.
          mlir::Value parent = topEmbox.getMemref();
          for (int hops = 0; parent && hops < 16; ++hops) {
            auto* pd = parent.getDefiningOp();
            if (!pd) break;
            if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(pd)) {
              // Same inlined-dummy peel as the rebox walk below: an alias
              // declare's memref chains on to the caller's actual; stop
              // only at root storage.
              if (mlir::Value const mem = dc.getMemref()) {
                bool root = mlir::isa<mlir::BlockArgument>(mem);
                if (!root) {
                  auto* md = mem.getDefiningOp();
                  root = !md || mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp, fir::ZeroOp>(md);
                }
                if (!root) {
                  parent = mem;
                  continue;
                }
              }
              v.bounds_remap_source = extractName(dc.getUniqName().str());
              v.bounds_remap_view = !v.bounds_remap_source.empty();
              break;
            }
            if (auto ld = mlir::dyn_cast<fir::LoadOp>(pd)) {
              // A chain through an inlined dummy bound to an ALLOCATABLE /
              // POINTER actual reads the box via ``fir.load``; walk through
              // to the box's declare (mirrors the rebox walk's load arm).
              parent = ld.getMemref();
              continue;
            }
            if (auto cv = mlir::dyn_cast<fir::ConvertOp>(pd)) {
              parent = cv.getValue();
              continue;
            }
            if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(pd)) {
              // A literal-bounds section (``a(:, 1:3)``) lowers the rebind
              // through embox (not rebox); render the outermost designate
              // here too so the view links to exactly that section, not
              // all of the parent.  The rank-increasing ``=> arr1d`` form
              // has no designate on its memref, so this stays empty and
              // access.py falls back to the whole-array (strides-encoded)
              // link.
              if (v.bounds_remap_source_subset.empty())
                v.bounds_remap_source_subset =
                    renderDesignateSubsetStrings(dg, sourceOffsetTerms(dg, value_symbols, designateDimCount(dg)));
              parent = dg.getMemref();
              continue;
            }
            break;
          }
        }
        if (topRebox) {
          // Render the shape-shift's first extent operand
          // (lb0, ext0, lb1, ext1, ...) as the total extent.  For a
          // rank-1 shape_shift -- the only shape the mark pass
          // recognises -- this is the single ``ext0`` entry.
          // A plain section rebind (``pointer_view``: ``w => store(1:n)``)
          // reboxes WITHOUT a shape_shift, so ``getShape()`` is null --
          // guard before ``getDefiningOp()`` (the bounds-remap form always
          // has the shape_shift; only the pointer_view form may lack it).
          mlir::Value const rbShape = topRebox.getShape();
          if (auto ss = rbShape ? mlir::dyn_cast_or_null<fir::ShapeShiftOp>(rbShape.getDefiningOp()) : nullptr) {
            auto pairs = ss.getPairs();
            if (pairs.size() >= 2) {
              // Render the extent SSA value as a parseable string.
              // Supports: (a) constant integer, (b) load of a named
              // declare (Fortran scalar name), (c) ``arith.muli`` of
              // two loads / constants (the common ``n*k`` shape).
              // Falls back to empty string for anything more complex;
              // descriptors.py then mints a synthetic
              // ``<ptr>_total_extent_d0`` symbol the caller binds.
              std::function<std::string(mlir::Value)> renderExtent = [&](mlir::Value vv) -> std::string {
                for (int hops = 0; vv && hops < 8; ++hops) {
                  auto* d = vv.getDefiningOp();
                  if (!d) return "";
                  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
                    vv = cv.getValue();
                    continue;
                  }
                  if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(d)) {
                    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return std::to_string(ia.getInt());
                    return "";
                  }
                  if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
                    return traceToDecl(ld.getMemref());
                  }
                  // flang's extent clamp ``select(x > 0, x, 0)``: a pointer remap's extent is non-negative.
                  if (auto sel = mlir::dyn_cast<mlir::arith::SelectOp>(d)) {
                    auto cmp = sel.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
                    auto zero = traceConstInt(sel.getFalseValue());
                    if (!cmp || cmp.getPredicate() != mlir::arith::CmpIPredicate::sgt ||
                        cmp.getLhs() != sel.getTrueValue() || !zero || *zero != 0)
                      return "";
                    vv = sel.getTrueValue();
                    continue;
                  }
                  if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(d)) {
                    std::string const lhs = renderExtent(mul.getLhs());
                    std::string const rhs = renderExtent(mul.getRhs());
                    if (lhs.empty() || rhs.empty()) return "";
                    std::string prod = lhs;
                    prod += "*";
                    prod += rhs;
                    return prod;
                  }
                  return "";
                }
                return "";
              };
              v.bounds_remap_total_extent = renderExtent(pairs[1]);
              // Rank-changing remap of a 1-D target (``p(1:M,1:K) => arr1d``; recent flang emits
              // ``embox`` of the 1-D target + ``rebox`` with a rank-R shape_shift): the view carries
              // every per-dim extent (not just ext0) so its stride symbols are bound, and the total is
              // their product.  ``pairs`` layout: lb0, ext0, lb1, ext1, ...
              if (pairs.size() > 2 && pairs.size() / 2 == static_cast<size_t>(v.rank)) {
                std::vector<std::string> perDim;
                std::string total;
                bool totalOk = true;
                size_t dimI = 0;
                for (size_t i = 1; i < pairs.size(); i += 2, ++dimI) {
                  std::string e = renderExtent(pairs[i]);
                  if (e.empty()) {
                    // Keep the dim, but as the conventional free extent
                    // symbol -- a later dim whose extent IS known must not be
                    // thrown away with it.
                    e = v.fortran_name + "_d" + std::to_string(dimI);
                    totalOk = false;
                    perDim.push_back(e);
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
              // The pointer's own lower bounds ride the same shape_shift
              // (lb0, ext0, lb1, ext1, ...): surface them so descriptors
              // registers ``offset_<ptr>_d<i>`` for EVERY view dim and every
              // memlet subtracts the real remap lb (not a baked 1).
              {
                std::vector<std::string> remapLbs;
                for (size_t i = 0; i < pairs.size(); i += 2) {
                  std::string e = renderExtent(pairs[i]);
                  // Trace a computed lb (``lo+1``) like an extent
                  // expression; leaving it "?" would let the consumer
                  // bake 1.
                  if (e.empty()) e = traceExtentExpr(pairs[i]);
                  remapLbs.push_back(e.empty() ? std::string("?") : e);
                }
                if (!remapLbs.empty()) v.lower_bounds = std::move(remapLbs);
              }
            }
          }
          // Trace back to the parent declare through any
          // ``hlfir.designate`` / ``fir.convert`` chain on the
          // rebox's input box.
          mlir::Value parent = topRebox.getBox();
          for (int hops = 0; parent && hops < 16; ++hops) {
            auto* pd = parent.getDefiningOp();
            if (!pd) break;
            if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(pd)) {
              // An inlined callee DUMMY's declare is an alias: its memref
              // chains on to the caller's actual (post-flatten, the flat
              // component declare).  Recording the dummy's name would leave
              // ``view_source`` pointing at a name with no SDFG descriptor
              // (``exchange_data_r3d``'s ``recv``), so keep walking; stop
              // only at root storage -- a block argument (entry dummy),
              // alloca/heap allocation, or module global.
              if (mlir::Value const mem = dc.getMemref()) {
                bool root = mlir::isa<mlir::BlockArgument>(mem);
                if (!root) {
                  auto* md = mem.getDefiningOp();
                  root = !md || mlir::isa<fir::AllocaOp, fir::AllocMemOp, fir::AddrOfOp, fir::ZeroOp>(md);
                }
                if (!root) {
                  parent = mem;
                  continue;
                }
              }
              v.bounds_remap_source = extractName(dc.getUniqName().str());
              v.bounds_remap_view = !v.bounds_remap_source.empty();
              break;
            }
            if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(pd)) {
              // The OUTERMOST designate on the rebox's box is the source
              // section (``a(:, c0:c1)``).  Render it once so access.py
              // links the view to exactly that slab -- carrying the
              // column OFFSET -- rather than all of the parent (a
              // constant-offset read works by luck at offset 0; a
              // variable ``c0`` does not).
              if (v.bounds_remap_source_subset.empty())
                v.bounds_remap_source_subset =
                    renderDesignateSubsetStrings(dg, sourceOffsetTerms(dg, value_symbols, designateDimCount(dg)));
              parent = dg.getMemref();
              continue;
            }
            if (auto cv = mlir::dyn_cast<fir::ConvertOp>(pd)) {
              parent = cv.getValue();
              continue;
            }
            if (auto rb = mlir::dyn_cast<fir::ReboxOp>(pd)) {
              parent = rb.getBox();
              continue;
            }
            if (auto eb = mlir::dyn_cast<fir::EmboxOp>(pd)) {
              parent = eb.getMemref();
              continue;
            }
            if (auto ld = mlir::dyn_cast<fir::LoadOp>(pd)) {
              // ALLOCATABLE / POINTER parent: its section designate operates
              // on a LOADED box (``%b = fir.load %decl#0``).  Walk through
              // the load to reach the declare -- without this the trace
              // stops at the load and ``bounds_remap_source`` stays empty,
              // so ``bounds_remap_view`` is left false and the rebind is
              // mis-lowered as a scalar copy.  QE's ``prhoc_d(1 : nrxxs*jcurr)
              // => rhoc_d(:, j1:j2)`` hits this because ``rhoc_d`` is
              // ALLOCATABLE (the section designate reads ``fir.load
              // rhoc_d_box``).
              parent = ld.getMemref();
              continue;
            }
            break;
          }
        }
      }
    }

    // ----- P3: a plain SECTION rebind tagged ``pointer_view`` becomes a
    // DaCe ``view_alias`` (NOT the flatten descriptor), reusing the
    // source + section subset the trace above resolved.  The view_alias
    // descriptor path (descriptors.py) then computes the section's real
    // column-major strides -- including the NON-packed case (a 2-D view
    // of a 3-D array, ``p(:,:) => a(:, j, :)`` -> strides ``(1, d0*d1)``).
    if (op->hasAttr("hlfir_bridge.pointer_view") && !v.bounds_remap_source.empty()) {
      v.role = "view_alias";
      v.view_source = v.bounds_remap_source;
      if (!v.bounds_remap_source_subset.empty()) {
        // SECTION view (``p => a(:, j)``): the subset carries the slab +
        // offset.  View shape = the surviving (triplet) dims' extents,
        // derived from the subset: each ``lo:hi`` entry contributes
        // ``(hi)-(lo)``; a scalar (dropped) entry has no ':' and is
        // skipped.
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
        // Only take the subset-derived shape when it covers the pointer's
        // whole rank.  A rank-changing remap (``p2(-1:0,0:1) => big2(2:5)``)
        // has more pointer dims than the 1-D source slab has entries; the
        // rebox shape_shift already filled ``shape_symbols`` with the
        // pointer's per-dim extents (see the bounds-remap trace above), and
        // shrinking it to the source rank would leave offset_<p>_d<i>
        // unregistered for the higher dims.
        if (viewShape.size() == static_cast<size_t>(v.rank)) v.shape_symbols = viewShape;
      } else {
        // WHOLE-ARRAY view (``p => a`` / ``p => s%w``): no section.  The
        // ``[""]`` sentinel routes through the whole-array reinterpret
        // link (access.py / descriptors.py); the deferred ``p(:)`` has
        // no shape of its own, so descriptors.py inherits the SOURCE's
        // shape for it.
        v.view_subset = {std::string("")};
      }
      // Bounds-remap lower bound (``w(0:n-1) => src(1:n)``): the pointer's
      // explicit lb rebases its access offset.  The rewrite pass captured
      // the constant lb(s) on ``hlfir_bridge.pointer_view_lb``; surface
      // them as ``lower_bounds`` so descriptors.py stamps
      // ``offset_<w>_d<d> = lb`` (a ``w(i)`` read subtracts the lb to reach
      // the 0-based view element).  A default-lb rebind (``=> src(1:n)``)
      // carries no attr, so ``lower_bounds`` keeps its resolved default.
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

    // ----- Scalar pointer rebind (``tmp => x``) as a length-1-array View.
    // A View cannot alias a ``const`` Scalar source, so ``tmp`` is a
    // length-1 (rank-1) ``view_alias`` of ``x`` and ``x`` is re-classified
    // as a length-1 Array (descriptors.py, driven by ``x`` appearing as a
    // scalar view's ``view_source``).  ``tmp[0]`` then aliases ``x[0]``.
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

  // ---- Synthesise companion VarInfos for NESTED struct MEMBERS (scalar or
  // array) reached through a POINTER-/ALLOCATABLE-ARRAY-OF-RECORDS intermediate
  // and/or further nested records, whose flattened ``<root>_<m1>_..._<leaf>``
  // name has NO backing declare.
  //
  // ``hlfir-flatten-structs`` splits a DIRECT struct member (``d%n`` -> declare
  // ``d_n``; an array member -> a flat array declare) into a companion the
  // later passes pick up.  But a member reached through a runtime pointer-array
  // element  --  ICON-O ``patch_3d%p_patch_2d(jb)%edges%in_domain%start_block``
  // (scalar) or ``patch_3d%p_patch_1d(jb)%dolic_e(je,jk)`` (array)  --  is left
  // as a live designate chain (the flatten pass can't statically split the
  // pointer element).  ``traceToDecl`` already renders the flat name at the use
  // site, so the value / memlet flows, but with no VarInfo nothing declares it
  // and it surfaces as an ``unresolved free symbol`` at the SDFG.  Mint one
  // VarInfo per such name:
  //   * INTEGER scalar leaf -> ``role=symbol`` (a loop bound / index /
  //     condition, or the RHS of a symbol assignment).  The bindings'
  //     ``_struct_member_symbol_sources`` sources it from the caller's struct.
  //   * array leaf -> a deferred-shape ``role=array`` companion the caller
  //     binds from ``<root>%...%<member>``.
  //
  // Gate (kept narrow so the python ``unresolved free symbol`` diagnostic still
  // catches genuinely-collapsed-to-bare-root chains): the flat name is (1) the
  // multi-segment name of an actual component-designate chain, (2) rooted at a
  // struct-typed DUMMY arg (a caller-bindable descriptor -- NOT a local, which
  // ``splitLocal`` flattens, nor a module global, which the category-3 walk
  // above already backs), and (3) NOT already backed by a VarInfo.  A member
  // scalar is used either as a loop bound / index / condition (collected into
  // ``symbolNames``) OR only as the RHS of a symbol assignment
  // (``i_startidx = subset%start_index``, never collected) -- both surface the
  // same flat free symbol downstream, so we don't gate on ``symbolNames``;
  // integer member scalars are uniformly modelled as symbols (a symbol is legal
  // in both a tasklet body and a memlet subset).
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
            // Local whole-object POINTER rebound to a struct-dummy component
            // (``cells_subset => patch_3d % ... % cells % all``): follow the
            // rebind to the source chain (mirrors traceToDecl's hop) so the
            // walk reaches the struct dummy instead of the local pointer's own
            // alloca.  The source-rooted continuation (gate #12 below) still
            // requires a struct DUMMY, so a rebind onto a LOCAL stays unrooted.
            if (mlir::Value const src = traceLocalPointerRebindSource(dc)) {
              v = src;
              continue;
            }
            v = dc.getMemref();
            continue;
          }  // inlined alias (no dummy scope)
          // Inlined-call dummy aliasing another (whole-array) inlined dummy --
          // ICON-O veloc_adv's TRIPLE inlining chains ``vn_dual`` -> coriolis
          // ``p_vn_dual`` -> coriolis_3d ``p_vn_dual`` before the ``p_diag %``
          // component hop.  Resolve each dummy->dummy hop via
          // ``asAssumedShapeAlias`` (as traceToDecl does) so the walk reaches
          // the final component designate (gate #12b).
          if (auto outer = asAssumedShapeAlias(dc)) {
            v = outer.getResult(0);
            continue;
          }
          // Inlined AoR-section dummy (``vec_in`` bound to ``p_diag % p_vn(:,
          // :, blockno)``): peel the box_addr/copy_in memref to the PURE
          // section over the ``p_vn`` component and walk into its base, so the
          // access roots at the OUTER struct dummy (gate #12c-section, twin of
          // #12).  Without it the walk stops at ``vec_in`` whose own type is a
          // record ARRAY (SequenceType) and the RecordType check below fails.
          if (auto sec = asInlinedSectionOverComponent(dc)) {
            v = sec.getMemref();
            continue;
          }
          // Inlined-call dummy bound to a struct MEMBER (``inner(diag % pvd,
          // ...)``): its declare has a dummy scope but its memref is a
          // component designate of the caller's struct.  Walk THROUGH to the
          // outer struct (gate #12, mirroring gate #11 in traceToDecl) -- the
          // access is rooted at the OUTER struct dummy ``diag``, not the
          // inlined ``pvd`` dummy whose own type is a record ARRAY (a
          // SequenceType, so the RecordType check below would wrongly fail).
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
        // Every storage-transparent box reinterpret (convert/load/embox/rebox/
        // box_addr/copy_in/coord/as_expr) goes through the shared peel -- this is
        // where the ``fir.embox`` polymorphic-class-dummy case is now handled,
        // in lock-step with ``leadsToComponentDesignate`` / ``traceToDecl``.
        mlir::Value const peeled = peelBoxReinterpret(v);
        if (peeled != v) {
          v = peeled;
          continue;
        }
        return false;
      }
      return false;
    };
    // The structured component path of a nested-AoR array member, recovered by
    // walking a leaf whole-member designate's memref back to its dummy root.
    // ``names`` / ``is_pointer`` / ``record_dims`` are parallel, root->leaf;
    // ``record_dims[i]`` is the count of array (record) subscripts that index
    // segment ``i`` (the pointer-/alloc-array-of-records level whose element
    // designate ``expandDesignateChain`` prepends to the flat access).  Drives
    // the dummy-rooted AoS marshalling fields (``aos_origin_struct`` etc.) that
    // let the EXISTING ``_render_aos_copy_in`` bind the member's data.
    struct MemberChain {
      bool ok = false;
      std::string root_dummy;
      std::vector<std::string> names;
      std::vector<bool> is_pointer;
      std::vector<int> record_dims;
      // Parallel to ``record_dims``: true when EVERY record subscript on the
      // segment is a compile-time constant (``p_patch_2d(1)``).  A constant
      // record subscript is folded away by the access-memlet builders
      // (``resolveSliceSubset`` drops an outer constant record hop;
      // ``expandDesignateChain`` likewise), so a constant-only record segment
      // does NOT shape the flat companion.  Excluding it makes the descriptor
      // rank agree with the memlet on both faces: a constant-only single-record
      // member over-shapes the companion by 1 (``vertical_levels``); a constant
      // segment ALONGSIDE a real record-indexed member inflates ``recSegCount``
      // past one and collapses ``recDims`` to 0, dropping the member's real
      // varying record dims (``dual_cart_normal(je,jb) % x``).
      std::vector<bool> record_const;
      int outer_rank = 0;
    };
    // box<ptr<...>> = Fortran POINTER, box<heap<...>> = ALLOCATABLE; the
    // binding guards them with ``associated`` vs ``allocated`` (wrong one is a
    // hard type error).  Mirrors walkLevel's member-pointer classification.
    auto boxIsPointer = [](mlir::Type t) -> bool {
      if (auto rt = mlir::dyn_cast<fir::ReferenceType>(t)) t = rt.getEleTy();
      if (auto bt = mlir::dyn_cast<fir::BoxType>(t)) t = bt.getEleTy();
      return mlir::isa<fir::PointerType>(t);
    };
    // True when EVERY scalar (non-triplet) subscript of an AoR section is a
    // compile-time constant.  ``p_patch_2d(1)`` folds; ``dual_cart_normal(je,
    // jb)`` does not.  A constant record subscript is baked away (absent from
    // the access memlet -- the libcall ``resolveSliceSubset`` / the general
    // ``expandDesignateChain`` both drop an outer constant record hop), so a
    // constant-only record segment must not shape the flat companion.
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
    auto walkMemberChain = [&](hlfir::DesignateOp leaf) -> MemberChain {
      MemberChain mc;
      auto leafComp = leaf.getComponentAttr();
      if (!leafComp) return mc;
      // Collected leaf->root, reversed before return.
      std::vector<std::string> namesR{leafComp.getValue().str()};
      std::vector<bool> ptrR{boxIsPointer(leaf.getResult().getType())};
      std::vector<int> recR{0};
      std::vector<bool> recConstR{true};
      mlir::Value v = leaf.getMemref();
      int pendingRec = 0;  // record subscripts seen, awaiting their component
      // Const-ness of the pending record subscripts: true while every one seen
      // since the last component flush is a compile-time constant.  Reset at
      // each flush; cleared by any loop-varying subscript.
      bool pendingConst = true;
      auto allConstIdx = [](mlir::OperandRange idxs) -> bool {
        return std::all_of(idxs.begin(), idxs.end(), [](mlir::Value iv) { return traceConstInt(iv).has_value(); });
      };
      for (int i = 0; i < limits::kSsaBackWalkDepth && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) break;
        if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          if (!dc.getDummyScope()) {  // inlined alias -- keep walking
            // Local whole-object POINTER rebind: follow ``ptr => source`` to the
            // source chain (mirrors traceToDecl / rootedAtStructDummy) so the
            // member chain collects the SOURCE segments (``p_patch_2d % cells %
            // all``) and roots at the struct dummy ``patch_3d``.
            if (mlir::Value const src = traceLocalPointerRebindSource(dc)) {
              v = src;
              continue;
            }
            v = dc.getMemref();
            continue;
          }
          // Inlined dummy aliasing another (whole-array) inlined dummy -- the
          // veloc_adv multi-inline chain (gate #12b).  Resolve dummy->dummy
          // hops via ``asAssumedShapeAlias`` so the chain reaches the final
          // ``p_diag %`` component hop instead of stopping at an intermediate
          // inlined dummy.
          if (auto outer = asAssumedShapeAlias(dc)) {
            v = outer.getResult(0);
            continue;
          }
          // Inlined AoR-section dummy (``vec_in`` bound to ``p_diag % p_vn(:,
          // :, blockno)``): peel to the PURE section over the ``p_vn``
          // component and count its FIXED scalar dim(s) (``blockno``) as record
          // subscripts on the ``p_vn`` segment, then walk into the section base
          // (into ``load(p_vn)`` -> ``p_diag`` -> root).  The element read
          // ``vec_in(jc, jk)`` already added 2 triplet dims to ``pendingRec``;
          // +1 scalar -> pendingRec == 3 flushes onto the ``p_vn`` segment
          // (record_dims=[.., 3, ..], outer_rank 3).
          if (auto sec = asInlinedSectionOverComponent(dc)) {
            pendingRec += static_cast<int>(countScalarSectionDims(sec));
            pendingConst = pendingConst && sectionScalarsAllConst(sec);
            v = sec.getMemref();
            continue;
          }
          // Inlined-call dummy bound to a struct MEMBER (gate #12): walk
          // through to the caller's struct so the chain collects the member
          // segment (``diag % pvd``) and roots at the OUTER dummy ``diag``,
          // not the inlined ``pvd`` dummy -- the prepended pvd(i) record
          // index then attaches to the ``pvd`` segment (outer_rank == 1).
          if (leadsToComponentDesignate(dc.getMemref())) {
            v = dc.getMemref();
            continue;
          }
          mc.root_dummy = extractName(dc.getUniqName().str());
          mc.ok = !mc.root_dummy.empty();
          break;
        }
        // Storage-transparent box reinterprets go through the shared peel (the
        // ``fir.embox`` polymorphic-class-dummy case included).  Runs BEFORE the
        // designate handler: the peel returns a designate value unchanged, so a
        // component / element selector still falls through to be captured below.
        if (mlir::Value const peeled = peelBoxReinterpret(v); peeled != v) {
          v = peeled;
          continue;
        }
        if (auto dg2 = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          // A DIRECT AoR section (the worker fully inlined -- no ``vec_in``
          // copy_in declare; the section ``p_vn(:, :, blockno)`` is indexed
          // element-wise straight off the ``pvn3d`` alias).  Its triplet dims
          // are the record head the inner element read already counted, so add
          // ONLY the fixed scalar dim(s) (``blockno``) and walk into the base
          // rather than counting all raw section operands as record subscripts.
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
    // True when this component read threads an inlined AoR section (the
    // ``vec_in`` shape): only then recover the member's full array type from a
    // scalar-ELEMENT witness (below).  Guards ordinary struct chains -- where a
    // scalar integer member element must stay on the (A/C) symbol path -- from
    // being reshaped into array companions.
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
      // When the ONLY witness selects a scalar ELEMENT of a fixed-shape array
      // member (``vec_in(jc, jk) % x(k)`` -- the worker fully inlined, so no
      // whole-member ``% x`` designate exists), recover the member's declared
      // (array) type from the base record so the companion registers at the
      // full member rank (rank-4 ``[d0, d1, d2, 3]``).  Only for AoR-section
      // reads -- an ordinary ``arr(i) % code`` scalar member is untouched.
      mlir::Type memberTy = kv.second.getResult().getType();
      if (auto comp = kv.second.getComponentAttr();
          comp && !kv.second.getIndices().empty() && readsThroughAoRSection(kv.second)) {
        mlir::Type baseTy = peelTypeLayers(kv.second.getMemref().getType());
        if (auto rec = mlir::dyn_cast<fir::RecordType>(baseTy))
          if (mlir::Type const ct = rec.getType(comp.getValue().str())) memberTy = ct;
      }
      mlir::Type peeled = peelTypeLayers(memberTy);
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(peeled)) {
        // (B) Array DATA member nested under a pointer-/alloc-array-of-records
        // intermediate (``patch_3d%p_patch_1d(1)%dolic_e(je,jb)``): register a
        // deferred-shape array companion the caller binds from the host.  A
        // DIRECT struct array member is split by the flatten pass into a flat
        // declare; the nested one is left as a designate chain, so the memlet
        // names ``<flat>`` with no backing array.
        std::string const dt = dtypeName(seq.getEleTy());
        if (dt.empty()) continue;  // unsupported element type
        int const memberRank = static_cast<int>(seq.getShape().size());
        // Record dims: ``expandDesignateChain`` PREPENDS the record-array
        // index/indices, so the access is rank ``record_dims + member_rank``.
        // Recover the structured path to (a) register the companion at that
        // full rank and (b) drive the dummy-rooted AoS marshalling so
        // ``_render_aos_copy_in`` binds the data.  A SINGLE record segment may
        // carry ONE index (a pointer-array-of-records indexed once --
        // ``patch_3d % p_patch_1d(1) % dolic_e``) OR SEVERAL (a multi-dim
        // cartesian array member -- ``p_diag % p_vn_dual(i,j,k) % x``, gate
        // #12c); both are bound by the AoS gather over that segment's indices.
        // A scalar-struct-nested member (no record index) keeps its own rank,
        // and a multi-SEGMENT chain (``a % b(i) % c(j)``, no ocean case yet)
        // falls back to plain registration rather than silently mis-shaping.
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
          // ``resolveSliceSubset`` builds an AoR access memlet from the LEAF-MOST
          // record-array element access only (``dual_cart_normal(je,jb) % x`` ->
          // ``[je, jb, 0:3]``), folding away any OUTER record hop.  So a
          // constant-only record segment that is SHADOWED by a leaf-ward (inner)
          // record segment contributes no memlet dim -- excluding it here drops
          // the spurious ``p_patch_2d(1)`` leading dim that was collapsing
          // ``recSegCount`` to 2 (hence ``recDims`` to 0) and stripping
          // ``dual_cart_normal``'s real record dims.  A constant record segment
          // with NO inner record shadow (``patch_3d % p_patch_1d(1) % dolic_c``,
          // accessed directly) DOES occupy a memlet dim, so it stays counted.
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
        // Leading record dim(s): runtime extent (= ``size(<record-array>)``),
        // resolved caller-side from the allocated SoA buffer by
        // ``_sym_from_intrinsic``.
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
            // A deferred-EXTENT member dim (ALLOCATABLE / POINTER member, e.g.
            // ICON's comm-pattern ``recv_limits(0:n)`` = ``box<heap<array<?>>>``)
            // has a runtime LOWER BOUND too -- fixed by the ``ALLOCATE``, not the
            // type.  Leave its offset symbol FREE ("?") so the bindings fill
            // ``lbound(arr, dim)`` at call time (as a deferred-shape dummy
            // allocatable already does).  Baking "1" mis-lowers a 0-based
            // member's ``arr(0)`` to ``[0 - 1] = -1`` -- a negative out-of-bounds
            // subset that fails ``sdfg.validate``.
            mv.lower_bounds.emplace_back("?");
          } else {
            mv.shape_symbols.push_back(std::to_string(ext));
            mv.lower_bounds.emplace_back("1");
          }
        }
        mv.rank = static_cast<int>(mv.shape_symbols.size());
        if (recDims >= 1) {
          // The record-array segment (the one carrying the prepended
          // index/indices): ``aos_origin_struct`` is the host expression up to
          // and including it (``patch_3d % p_patch_1d`` / ``p_diag %
          // p_vn_dual``); ``aos_member_path`` is the rest (``dolic_e`` /
          // ``edges%vertex_blk`` / ``x``).  ``aos_origin_mod`` stays EMPTY -- a
          // dummy root needs no ``use`` import (unlike the QE module-global AoS
          // path).  ``aos_outer_rank`` is the segment's index count (1 for a
          // single-index record array, N for an N-dim cartesian array member).
          int const recIdx = recSeg;
          std::string originStruct = mc.root_dummy;
          for (int i = 0; i <= recIdx; ++i) {
            originStruct += " % " + mc.names[i];
            // A constant record-array hop STRICTLY BEFORE the varying record
            // segment (ICON single-patch ``p_patch_2d(1)`` shadowed by an inner
            // record like ``primal_cart_normal``) is folded from the access
            // memlet, but must KEEP its ``(1)`` subscript in the host source
            // expression.  The varying leaf segment (``recIdx``) stays bare --
            // ``_aos_loop_pieces`` appends its own element-index loop.  Emitting
            // the outer hop bare (``p_patch_2d % edges % primal_cart_normal``)
            // makes the binding reference a POINTER component to the right of a
            // nonzero-rank part reference -- an illegal Fortran designator.
            if (i < recIdx && mc.record_dims[i] > 0 && mc.record_const[i]) originStruct += "(1)";
          }
          std::string memberPath;
          for (int i = recIdx + 1; i < static_cast<int>(mc.names.size()); ++i)
            memberPath += (memberPath.empty() ? "" : "%") + mc.names[i];
          mv.aos_origin_struct = originStruct;
          mv.aos_member_path = memberPath;
          mv.aos_outer_rank = recDims;
          mv.aos_struct_pointer = mc.is_pointer[recIdx];
          mv.aos_member_pointer = mc.is_pointer.back();
        }
        vars.push_back(std::move(mv));
        existingNames.insert(s);
        continue;
      }
      // (A/C) Integer scalar member used symbolically.
      if (!mlir::isa<mlir::IntegerType>(peeled)) continue;
      VarInfo mv;
      mv.fortran_name = s;
      mv.mangled_name = s;
      unsigned const w = mlir::cast<mlir::IntegerType>(peeled).getWidth();
      mv.dtype = (w == 64) ? "int64" : (w == 16) ? "int16" : (w == 8) ? "int8" : "int32";
      mv.rank = 0;
      mv.intent = "in";  // caller-bound free symbol, not an internal transient
      mv.role = "symbol";
      symbolNames.insert(s);
      vars.push_back(std::move(mv));
      existingNames.insert(s);
    }

    // (D) Presence tracker for a nested struct-member POINTER/ALLOCATABLE the
    // kernel branches on.  ``ASSOCIATED(in_subset % vertical_levels)`` (inlined
    // ``minmaxmean``, ``in_subset`` bound to ``patch_3d % p_patch_2d(1) % cells
    // % owned``) lowers to ``cmpi ne, box_addr(...), 0``, which the AST builder
    // renders as ``<flat>_allocated``.  The (B) path above backs the member
    // ARRAY companion, but that ``_allocated`` tracker symbol has no declare and
    // leaks as an unresolved free symbol.  Mint a role=symbol int32 companion so
    // it registers on the SDFG signature; the binding's
    // ``_build_symbol_assigns`` ``_allocated`` fold sources it from the host
    // member's ``associated(...)`` via the static struct layout.  Keyed on the
    // status-read SHAPE + a struct-dummy-rooted component base -- never on a
    // member name -- mirroring the int loop-bound member scalar mint above.
    // A member of a MODULE-GLOBAL record (QE ``dfftp_exx % nsp``, reached through an inlined ``fft_type_*`` dummy)
    // gets the same tracker: the flatten plan records its host provenance (hlfir-flatten-global-scalar-reads), so
    // the binding seeds it from ``allocated(<entity>%<member>)``; the kernel's own ALLOCATE/DEALLOCATE of the
    // member then update it like any tracker.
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
    module.walk([&](mlir::arith::CmpIOp cmp) {
      bool negated = false;
      mlir::Value const src = matchAssociatedStatusBoxRef(cmp, &negated);
      if (!src) return;
      // A whole MODULE allocatable with no variable of its own -- QE's ``.NOT. ALLOCATED(comm_recv)`` on an array
      // of records the kernel never indexes.  Mint its tracker with the module provenance, so the binding seeds it
      // from ``allocated(<entity>)``.
      if (auto decl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(src.getDefiningOp())) {
        auto addr = mlir::dyn_cast_or_null<fir::AddrOfOp>(decl.getMemref().getDefiningOp());
        auto box = addr ? mlir::dyn_cast<fir::BoxType>(fir::unwrapRefType(addr.getType())) : fir::BoxType{};
        if (!box || !mlir::isa<fir::HeapType>(box.getEleTy())) return;
        std::string const name = traceToDecl(src);
        std::string const sym = name + "_allocated";
        auto origin = decodeModuleGlobalSymbol(addr.getSymbol().getRootReference().getValue().str());
        if (name.empty() || origin.first.empty() || existingNames.count(name) || existingNames.count(sym)) return;
        VarInfo av;
        av.fortran_name = sym;
        av.mangled_name = sym;
        av.dtype = "int32";
        av.rank = 0;
        av.intent = "in";  // caller-bound free symbol
        av.role = "symbol";
        av.module_origin_mod = origin.first;
        av.module_origin_name = origin.second;
        av.module_origin_allocatable = true;
        symbolNames.insert(sym);
        vars.push_back(std::move(av));
        existingNames.insert(sym);
        return;
      }
      auto* sd = src.getDefiningOp();
      auto dg = sd ? mlir::dyn_cast<hlfir::DesignateOp>(sd) : nullptr;
      if (!dg || !dg.getComponentAttr()) return;  // must be a member designate
      // rooted at a caller struct DUMMY, or at a module-global record
      if (!rootedAtStructDummy(dg) && !rootedAtModuleRecord(dg)) return;
      std::string const flat = traceToDecl(src);
      if (flat.empty() || flat.find('_') == std::string::npos) return;
      std::string const sym = flat + "_allocated";
      if (existingNames.count(sym)) return;
      VarInfo av;
      av.fortran_name = sym;
      av.mangled_name = sym;
      av.dtype = "int32";  // presence flag (matches the local-allocatable tracker)
      av.rank = 0;
      av.intent = "in";  // caller-bound free symbol, not an internal transient
      av.role = "symbol";
      symbolNames.insert(sym);
      vars.push_back(std::move(av));
      existingNames.insert(sym);
    });
  }

  // De-duplicate the collected value-symbols: the same array-element extent
  // (``__sym_nrdmax_jg``) can size several arrays, but each symbol is seeded
  // and constancy-checked once.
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

  // Demangled -> mangled map so a module-parameter array bound (a shape
  // symbol like ``N``) can be decoded back to its defining module for the
  // wrapper's ``use`` list.
  llvm::StringMap<std::string> nameToMangled;
  module.walk([&](hlfir::DeclareOp d) {
    nameToMangled.try_emplace(extractName(d.getUniqName().str()), d.getUniqName().str());
  });
  auto addUseFromMangled = [&](llvm::StringRef mangled) {
    // Only TRUE module data (``_QM<mod>E<name>`` -- the first uppercase scope
    // letter after ``_QM`` is ``E``).  A module-PROCEDURE local / dummy
    // (``_QM<mod>F<proc>E<name>``) also decodes to a non-empty (mod, name)
    // pair via ``decodeModuleGlobalSymbol``, but its "module"
    // (``<mod>F<proc>``) is bogus -- the entity is the entry's own argument
    // / shape symbol, NOT host-shared module data, and emitting a ``use`` for
    // it makes the binding reference a non-existent ``.mod``.
    {
      llvm::StringRef s = mangled;
      if (s.consume_front("_QM")) {
        bool moduleScope = false;
        for (char const ch : s)
          if (std::isupper(static_cast<unsigned char>(ch))) {
            moduleScope = (ch == 'E');
            break;
          }
        if (!moduleScope) return;
      }
    }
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

  // Recursively register every ``fir.RecordType`` reachable from
  // ``rec`` (top-level dummy struct + every nested derived-type
  // member) in ``out.struct_types``.  Each member entry carries
  // either a scalar element dtype + rank + per-dim static-shape
  // literals (box-of-array members unwrap to the underlying
  // sequence), or a populated ``struct_name`` + empty dtype for a
  // nested record member.  Unsupported leaf shapes (complex /
  // character / function pointer) keep both dtype and struct_name
  // empty so the Python side can flag them clearly.
  std::function<void(fir::RecordType, const std::string&, const std::string&)> recordStructLayoutRecursive =
      [&](fir::RecordType rec, const std::string& mod, const std::string& tname) {
        if (out.struct_types.find(tname) != out.struct_types.end()) return;
        FortranStructLayout layout;
        layout.name = tname;
        layout.module = mod;
        // Insert before recursing so a self-referential / mutually-recursive
        // type graph terminates -- the second visit hits the early-out
        // above.  The members of this entry are filled in place below.
        auto& slot = (out.struct_types[tname] = std::move(layout));
        std::vector<std::pair<fir::RecordType, std::pair<std::string, std::string>>> nested;
        for (auto& p : rec.getTypeList()) {
          // Pointer-to-record HANDLE member (``box<ptr|heap<record>>`` --
          // ICON's ``t_comm_pattern_orig, POINTER :: comm_pat_c``): a
          // linked-structure reference with no SoA image.  The marshal
          // pass (``MarshalExternalStructs.cpp::isPointerToRecordHandle``)
          // and ``FlattenStructs`` (``pointerToRecordMember``) both SKIP
          // it; the binding shim consumes THIS snapshot, so it must skip
          // it too -- otherwise the shim would reconstruct the handle's
          // whole pointee record (its own members become C slots) while
          // the marshaller forwards none, desyncing the per-member-SoA
          // C ABI.  Skipping keeps all three walkers aligned on ONE
          // predicate.  (A box-of-record-ARRAY member -- a value-record
          // array like ``primal_normal_cell`` -- is ``box<...<seq<
          // record>>>``, for which ``pointerToRecordMember`` returns
          // null, so it is NOT skipped here and marshals per record
          // field as before.)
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
          // v2 box-of-array member: unwrap ``fir.box<fir.heap|fir.ptr<
          // seq<...>>>`` to expose the underlying sequence -- the
          // data buffer the post-marshal-expansion external sees via
          // ``fir.box_addr``.  Rank + shape come from the sequence;
          // dtype from its element type.
          if (auto box = mlir::dyn_cast<fir::BoxType>(mt)) {
            mlir::Type inner = box.getEleTy();
            // Record the deferred-storage class before unwrapping: the
            // binding emitter must guard every marshal of such a member
            // with ``allocated()`` / ``associated()`` (an unallocated /
            // disassociated member's descriptor bounds are undefined --
            // ``c_loc``/``size`` on it read garbage, and gfortran's
            // ``internal_pack`` at the alias site then smashes the stack).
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
    hlfir::DeclareOp decl;
    for (auto* u : barg.getUsers())
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        decl = d;
        break;
      }
    if (!decl) continue;

    FortranArgInfo a;
    a.name = extractName(decl.getUniqName().str());
    if (auto fa = decl.getFortranAttrs()) {
      auto f = *fa;
      if (bitEnumContainsAny(f, fir::FortranVariableFlagsEnum::intent_inout))
        a.intent = "inout";
      else if (bitEnumContainsAny(f, fir::FortranVariableFlagsEnum::intent_in))
        a.intent = "in";
      else if (bitEnumContainsAny(f, fir::FortranVariableFlagsEnum::intent_out))
        a.intent = "out";
      if (bitEnumContainsAny(f, fir::FortranVariableFlagsEnum::optional)) a.optional = true;
    }

    // Peel box / ref / heap / pointer wrappers, then a SequenceType for
    // the rank, leaving the element (scalar or RecordType).
    mlir::Type ty = decl.getResult(0).getType();
    for (bool changed = true; changed;) {
      changed = true;
      if (auto b = mlir::dyn_cast<fir::BoxType>(ty))
        ty = b.getEleTy();
      else if (auto r = mlir::dyn_cast<fir::ReferenceType>(ty))
        ty = r.getEleTy();
      else if (auto h = mlir::dyn_cast<fir::HeapType>(ty))
        ty = h.getEleTy();
      else if (auto p = mlir::dyn_cast<fir::PointerType>(ty))
        ty = p.getEleTy();
      else
        changed = false;
    }
    if (auto seq = mlir::dyn_cast<fir::SequenceType>(ty)) {
      a.rank = static_cast<int>(seq.getShape().size());
      ty = seq.getEleTy();
    }

    if (auto rec = mlir::dyn_cast<fir::RecordType>(ty)) {
      a.is_struct = true;
      parseRecordName(rec.getName(), a.struct_module, a.struct_name);
      if (!a.struct_module.empty() && !a.struct_name.empty()) out.used_modules[a.struct_module].insert(a.struct_name);
      // Record the struct's member layout once per distinct type so
      // the Python ``build_auto_interface`` can populate
      // ``OriginalInterface.struct_types`` without the caller
      // hand-authoring it.  Walk recursively: each nested record
      // member's type is enqueued so it lands in ``struct_types``
      // too, keyed by its own name -- the Python side then looks
      // each nested struct up by ``FortranMemberInfo.struct_name``.
      // Box-of-array members unwrap to the underlying sequence's
      // dtype + rank + shape (the data buffer the post-marshal
      // ``fir.box_addr`` exposes); nested record members carry a
      // populated ``struct_name`` + empty dtype.  Other
      // unsupported leaf shapes (complex / character / function
      // pointer) keep empty dtype + empty struct_name so the
      // Python side can flag them clearly.
      if (!a.struct_name.empty()) recordStructLayoutRecursive(rec, a.struct_module, a.struct_name);
    } else if (std::string const dt = dtypeName(ty); !dt.empty()) {
      a.dtype = dt;
    } else {
      // Unknown element (e.g. character) -- leave dtype empty so the
      // Python side can fall back / raise rather than mis-bind.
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
