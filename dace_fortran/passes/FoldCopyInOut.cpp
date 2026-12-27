// Copyright 2026 ETH Zurich and the dace-fortran authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// FoldCopyInOut.cpp  --  fold ``hlfir.copy_in`` / ``hlfir.copy_out`` pairs.
// ============================================================================
//
// Motivation:
//     Flang materialises a non-contiguous slice argument (e.g.
//     ``call inner_loops(INP(I, :), OUT(I, :))`` where ``INP`` is column-
//     major) into a heap-allocated copy via:
//
//         %src   = hlfir.designate %parent (i, lo:hi:1) shape ...
//                : -> !fir.box<!fir.array<NxT>>
//         %cpy:2 = hlfir.copy_in %src to %tempBox
//                : (!fir.box<!fir.array<NxT>>, !fir.ref<!fir.box<...>>)
//                  -> (!fir.box<!fir.array<NxT>>, i1)
//         %addr  = fir.box_addr %cpy#0 : ... -> !fir.ref<!fir.array<NxT>>
//         %alias:2 = hlfir.declare %addr ... { uniq_name = "_QFcalleeEarg" }
//                                              : ...
//         ... uses of %alias#0 / %alias#1 ...
//         hlfir.copy_out %tempBox, %cpy#1 to %src : ...
//
//     The bridge does not model ``hlfir.copy_in`` / ``hlfir.copy_out``  --
//     ``%alias`` becomes an uninitialised transient and writes via the
//     callee never propagate back to ``%parent``.  Tests with this
//     pattern (``memlet_in_map_test``, ``type_array_slice``, the
//     ``noncontiguous_*`` cluster) silently produce wrong values.
//
// What the pass does (stride-1 section scope):
//     For each ``hlfir.copy_in`` whose source is a ``hlfir.designate``
//     section with ANY NUMBER of stride-1 triplets and any number of
//     scalar dims, fold the alias-side accesses back to the parent.
//     The alias carries one dimension per SOURCE TRIPLET (scalar source
//     dims are collapsed away), so the rebuild walks source dims in
//     order and consumes one alias dim per triplet:
//
//         arr(i, lo:hi)  ->  %alias(j)     -> %parent(i, j + lo - 1)
//         arr(:, :, blk) ->  %alias(j, k)  -> %parent(j, k, blk)
//         arr(:, 1, :)   ->  %alias(j, k)  -> %parent(j, 1, k)
//
//     The last one is why dims are walked in order rather than as a
//     scalar prefix plus a trailing triplet: the scalar sits in the
//     MIDDLE of the rebuilt index list.
//
//     ``copy_in`` / ``copy_out`` and the heap buffer alloca then erase
//     because nothing references them.  The chain below the alias
//     declare reads / writes ``%parent`` directly.
//
// Unfoldable pairs are REJECTED, not left alone (``rejectSurvivors``):
//     the bridge does not model copy_in / copy_out, so a surviving pair
//     becomes a zero-filled phantom SDFG argument whose writes are
//     dropped.  Emitting that is a silent wrong answer, so the pass
//     fails the pipeline instead -- EXCEPT a record-element section (see
//     below), which only warns: it is a known-unfoldable case that
//     lowers as a phantom argument, and failing it would block
//     programs that never depend on it.
//
// Out of scope (left for follow-ups):
//     * Non-stride-1 triplets (``arr(1:N:2)``).  Would need an index
//       multiply ``+ (j-1)*stride`` instead of the current ``+ (lo-1)``.
//     * Record-element sections (``p_diag%p_vn(:,:,blk)`` where p_vn is a
//       ``t_cartesian_coordinates`` array).  Reparenting emits a record-level
//       ``offset_p_vn_d*`` that struct-flatten later leaves unresolved (it
//       renames the data to the leaf submember ``p_vn_x``).  The fold would
//       need to emit leaf-submember accesses; until then it bails and warns.
//     * Non-section sources are handled separately: a POINTER *variable*
//       view alias-folds (``tryFoldViewSource``); a POINTER / ALLOCATABLE
//       *component* reparents its alias accesses onto the member box
//       (``reparentMemberCopy``) -- designate reads the box strides, so it is
//       correct even when the component target is non-contiguous.  A bare
//       assumed-shape dummy box (a local forwarded to a deeper explicit-shape
//       callee) reparents onto the source box itself.  A copy whose address is
//       handed straight to a CALL argument has no alias declare for any of those
//       to reparent onto, so it alias-folds to the source box
//       (``tryFoldCallArgument``) -- scoped to whole boxes, since a bare address
//       cannot carry strides to the callee anyway.  The one section it takes is
//       an MPI point-to-point buffer: the bridge lowers the section itself and
//       the emitter does the copy-in / copy-out (``emit_library.emit_mpi_op``).
// ============================================================================

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// One dimension of a source designate: either a scalar index (``lo`` holds it)
/// or a ``lo:hi:stride`` triplet.
struct DimIdx {
  bool triplet;
  mlir::Value lo;
  mlir::Value hi;
  mlir::Value stride;
};

/// A section source, one entry per source dimension in declaration order.
/// Dimension order is what makes ``arr(:, 1, :)`` work: the scalar has to stay
/// in the middle of the rebuilt index list, so the dims cannot be split into a
/// "scalar prefix" plus a trailing triplet.
struct SectionShape {
  llvm::SmallVector<DimIdx, 4> dims;
  unsigned tripletCount = 0;
};

/// Walk a designate's per-dim ``isTriplet`` flags + flat index list (3 operands
/// per triplet dim, 1 per scalar dim).  Returns false when the operand layout
/// disagrees with the flags, or when the source is not a section at all.
bool parseSection(hlfir::DesignateOp dg, SectionShape& out) {
  auto trip = dg.getIsTripletAttr();
  if (!trip) return false;
  auto tripFlags = trip.asArrayRef();
  if (tripFlags.empty()) return false;

  auto idxRange = dg.getIndices();
  unsigned cursor = 0;
  for (bool const isT : tripFlags) {
    if (isT) {
      if (cursor + 3 > idxRange.size()) return false;
      out.dims.push_back({true, idxRange[cursor], idxRange[cursor + 1], idxRange[cursor + 2]});
      cursor += 3;
      out.tripletCount++;
    } else {
      if (cursor + 1 > idxRange.size()) return false;
      out.dims.push_back({false, idxRange[cursor], {}, {}});
      cursor += 1;
    }
  }
  if (cursor != idxRange.size()) return false;
  return out.tripletCount > 0;
}

/// Trace ``v`` to a constant ``index``-typed integer if possible.
/// Walks ``arith.constant`` and ``fir.convert`` shims.  Returns
/// ``std::nullopt`` if the value isn't a constant.
std::optional<int64_t> traceConstIndex(mlir::Value v) {
  if (!v) return std::nullopt;
  auto* def = v.getDefiningOp();
  if (!def) return std::nullopt;
  if (auto cst = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue())) return ia.getInt();
    return std::nullopt;
  }
  if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) return traceConstIndex(cv.getValue());
  return std::nullopt;
}

/// True when ``v`` is the integer constant ``1`` (any int width / index).
bool isConstOne(mlir::Value v) {
  auto c = traceConstIndex(v);
  return c.has_value() && *c == 1;
}

/// One entry per dim of a designate, scalar or triplet.  False when the operands disagree with the flags.
bool splitDims(hlfir::DesignateOp dg, llvm::SmallVectorImpl<DimIdx>& out) {
  auto idx = dg.getIndices();
  auto flags = dg.getIsTripletAttr();
  if (!flags || flags.asArrayRef().empty()) {
    for (auto i : idx) out.push_back({false, i, {}, {}});
    return true;
  }
  unsigned cursor = 0;
  for (bool const isT : flags.asArrayRef()) {
    unsigned const n = isT ? 3 : 1;
    if (cursor + n > idx.size()) return false;
    if (isT)
      out.push_back({true, idx[cursor], idx[cursor + 1], idx[cursor + 2]});
    else
      out.push_back({false, idx[cursor], {}, {}});
    cursor += n;
  }
  return cursor == idx.size();
}

/// ``v - from + to``, a null bound meaning 1.
mlir::Value rebaseIndex(mlir::OpBuilder& b, mlir::Location loc, mlir::Value v, mlir::Value from, mlir::Value to) {
  auto const f = from ? traceConstInt(from) : std::optional<int64_t>(1);
  auto const t = to ? traceConstInt(to) : std::optional<int64_t>(1);
  if (f && t && *f == *t) return v;
  auto value = [&](mlir::Value bound) -> mlir::Value {
    if (bound) return toIndexValue(b, loc, bound);
    return b.create<mlir::arith::ConstantIndexOp>(loc, 1);
  };
  mlir::Value const by = b.create<mlir::arith::SubIOp>(loc, value(to), value(from));
  return b.create<mlir::arith::AddIOp>(loc, toIndexValue(b, loc, v), by);
}

/// Move dim ``d`` of an access through the alias dummy ``alias`` from the dummy's lower bound to ``lb``.
DimIdx rebaseDim(mlir::OpBuilder& b, mlir::Location loc, DimIdx a, mlir::Value alias, unsigned d, mlir::Value lb) {
  auto decl = alias.getDefiningOp<hlfir::DeclareOp>();
  auto const lbs = decl ? shiftLowerBounds(decl.getShape()) : std::nullopt;
  mlir::Value const from = lbs && d < lbs->size() ? (*lbs)[d] : mlir::Value();
  a.lo = rebaseIndex(b, loc, a.lo, from, lb);
  if (a.triplet) a.hi = rebaseIndex(b, loc, a.hi, from, lb);
  return a;
}

/// Point ``dg`` at ``memref`` with the indices ``dims``.  Component, complex part and substring stay.
void retarget(hlfir::DesignateOp dg, mlir::Value memref, llvm::ArrayRef<DimIdx> dims) {
  dg.getMemrefMutable().assign(memref);
  if (dims.empty()) return;
  llvm::SmallVector<mlir::Value, 6> indices;
  llvm::SmallVector<bool, 4> flags;
  for (auto const& d : dims) {
    indices.push_back(d.lo);
    if (d.triplet) indices.append({d.hi, d.stride});
    flags.push_back(d.triplet);
  }
  dg.getIndicesMutable().assign(indices);
  dg.setIsTripletAttr(mlir::DenseBoolArrayAttr::get(dg.getContext(), flags));
}

/// The shape operand of the array behind the box ``v``, null when no whole-array ``fir.embox`` is found.
mlir::Value emboxShape(mlir::Value v) {
  while (v) {
    if (auto decl = v.getDefiningOp<hlfir::DeclareOp>()) {
      v = decl.getMemref();
    } else if (auto cv = v.getDefiningOp<fir::ConvertOp>()) {
      v = cv.getValue();
    } else {
      auto eb = v.getDefiningOp<fir::EmboxOp>();
      return eb && !eb.getSlice() ? eb.getShape() : mlir::Value();
    }
  }
  return {};
}

/// True when an alias dummy's constant extent differs from the source's in a dimension other than the last.  Sequence
/// association then renumbers the elements, which per-dimension indices cannot express.  Extents that are not both
/// constants are taken as equal: ``a(nproma, nlev)`` receiving an actual of that shape is the common case.
bool reshapes(llvm::ArrayRef<hlfir::DeclareOp> aliases, mlir::Value sourceShape) {
  auto const source = extractExtents(sourceShape);
  for (hlfir::DeclareOp alias : aliases) {
    auto const dummy = extractExtents(alias.getShape());
    for (size_t d = 0; d + 1 < std::min(source.size(), dummy.size()); ++d) {
      auto const s = traceConstInt(source[d]);
      auto const a = traceConstInt(dummy[d]);
      if (s && a && *s != *a) return true;
    }
  }
  return false;
}

/// True when ``t`` (a box / ref / array of) has a derived-type element.  Folding
/// a record-element section reparents onto the member box, but struct-flatten
/// then renames the data to its leaf submember (``p_vn`` -> ``p_vn_x``) with a
/// submember offset symbol, leaving the record-level ``offset_p_vn_d*`` the
/// reparented designate emitted unresolved.  Out of scope until the fold emits
/// leaf-submember accesses; bail so the pair is left for the survivor policy.
bool isRecordElement(mlir::Type t) {
  if (auto bx = mlir::dyn_cast<fir::BaseBoxType>(t)) t = bx.getEleTy();
  if (auto rt = mlir::dyn_cast<fir::ReferenceType>(t)) t = rt.getEleTy();
  if (auto heap = mlir::dyn_cast<fir::HeapType>(t)) t = heap.getEleTy();
  if (auto ptr = mlir::dyn_cast<fir::PointerType>(t)) t = ptr.getEleTy();
  if (auto sq = mlir::dyn_cast<fir::SequenceType>(t)) t = sq.getEleTy();
  return mlir::isa<fir::RecordType>(t);
}

/// The value a member box hangs off: the block argument for a member of a dummy, else the declared storage.  Null when
/// ``memberBox`` is not ``load(root%component...)``.  ``path`` receives the component names.
mlir::Value memberRoot(mlir::Value memberRef, llvm::SmallVectorImpl<mlir::StringAttr>& path) {
  while (auto dg = memberRef.getDefiningOp<hlfir::DesignateOp>()) {
    if (!dg.getComponentAttr()) return {};
    path.push_back(dg.getComponentAttr());
    memberRef = dg.getMemref();
  }
  while (auto decl = memberRef.getDefiningOp<hlfir::DeclareOp>()) memberRef = decl.getMemref();
  return path.empty() ? mlir::Value() : memberRef;
}

/// True when ``hlfir-split-aor-dummies`` replaces the record box of a dummy's member by one array per field, which also
/// gives its run-time lower bounds a name: every access reads a whole field.
bool isSplitIntoLeaves(llvm::ArrayRef<hlfir::DesignateOp> uses) {
  return llvm::all_of(uses, [](hlfir::DesignateOp elem) {
    auto refTy = mlir::dyn_cast<fir::ReferenceType>(elem.getResult().getType());
    auto rec = refTy ? mlir::dyn_cast<fir::RecordType>(refTy.getEleTy()) : fir::RecordType();
    return rec && isStaticFlatRecord(rec) && !elem.getComponentAttr() &&
           llvm::all_of(elem.getResult().getUsers(), [](mlir::Operation* user) {
             auto field = mlir::dyn_cast<hlfir::DesignateOp>(user);
             return field && field.getComponentAttr() && field.getIndices().empty();
           });
  });
}

/// True when ``shape`` gives no lower bound other than 1.
bool startsAtOne(mlir::Value shape) {
  auto const lbs = shiftLowerBounds(shape);
  return !lbs || llvm::all_of(*lbs, [](mlir::Value lb) { return traceConstInt(lb) == 1; });
}

/// True when every bound the local ``root`` gives its member ``root%path`` (``path`` innermost first) is visible and
/// starts at 1.  A write of the whole struct, or of one holding the member, brings bounds from elsewhere, as does a
/// pointer assignment from another descriptor.  Default initialization only nullifies.
bool isBoundFromOne(mlir::Value root, llvm::ArrayRef<mlir::StringAttr> path) {
  llvm::SmallVector<std::pair<mlir::Value, size_t>, 8> refs{{root, 0}};  // reference, components of ``path`` applied
  for (size_t i = 0; i < refs.size(); ++i) {
    auto const [ref, depth] = refs[i];
    bool const isMember = depth == path.size();
    for (mlir::Operation* user : ref.getUsers()) {
      if (mlir::isa<hlfir::DeclareOp, fir::ConvertOp, fir::EmboxOp, fir::ReboxOp>(user)) {
        for (mlir::Value const result : user->getResults()) refs.push_back({result, depth});
      } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user)) {
        if (!isMember && dg.getComponentAttr() == path[path.size() - 1 - depth])
          refs.push_back({dg.getResult(), depth + 1});
      } else if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(user)) {
        if (!isMember && assign.getLhs() == ref) return false;
      } else if (auto copy = mlir::dyn_cast<fir::CopyOp>(user)) {
        auto source = copy.getSource().getDefiningOp<fir::AddrOfOp>();
        bool const isDefault = source && source.getSymbol().getRootReference().getValue().contains(".DerivedInit");
        if (copy.getDestination() == ref && !isDefault) return false;
      } else if (auto save = mlir::dyn_cast<fir::SaveResultOp>(user)) {
        if (save.getMemref() == ref) return false;
      } else if (auto store = mlir::dyn_cast<fir::StoreOp>(user)) {
        if (store.getMemref() != ref) continue;
        auto embox = store.getValue().getDefiningOp<fir::EmboxOp>();
        if (!isMember || !embox || embox.getSlice() || !startsAtOne(embox.getShape())) return false;
      } else if (auto call = mlir::dyn_cast<fir::CallOp>(user)) {
        auto const callee = call.getCallee();
        llvm::StringRef const name = callee ? callee->getRootReference().getValue() : llvm::StringRef();
        if (isMember) {
          if (name.contains("Associate")) return false;
          if (name.ends_with("SetBounds") && traceConstInt(call.getArgs()[2]) != 1) return false;
        } else if (name.starts_with("_FortranAAssign")) {
          if (call.getArgs()[0] == ref) return false;
        } else if (name != "_FortranAInitialize" && name != "_FortranADestroy") {
          return false;
        }
      }
    }
  }
  return true;
}

struct FoldCopyInOutPass : public mlir::PassWrapper<FoldCopyInOutPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldCopyInOutPass)

  llvm::StringRef getArgument() const final { return "hlfir-fold-copy-in-out"; }
  llvm::StringRef getDescription() const final {
    return "Fold hlfir.copy_in / hlfir.copy_out pairs around inlined-callee "
           "alias declares (stride-1 sections); reject pairs that cannot fold.";
  }

  void runOnOperation() override {
    llvm::SmallVector<hlfir::CopyInOp, 16> copies;
    getOperation().walk([&](hlfir::CopyInOp op) { copies.push_back(op); });
    for (auto cin : copies) tryFold(cin);
    rejectSurvivors();
  }

  // A pair the fold could not match is NOT benign.  The bridge does not model
  // copy_in / copy_out, so the temporary surfaces as an SDFG argument that the
  // binding shim allocates and zero-fills: writes through it are dropped and
  // reads see zeros.  That is a silent wrong answer, so refuse the program
  // instead of emitting it -- same contract as ``hlfir-reject-polymorphism``.
  void rejectSurvivors() {
    bool failed = false;
    getOperation().walk([&](hlfir::CopyInOp op) {
      // Record-element sections are a known-unfoldable case (isRecordElement):
      // the reparent would emit an unresolved record-level offset.  These
      // lower as a phantom argument the compared outputs do not depend on,
      // so WARN rather than fail the whole pipeline --
      // downgrading loudly, not silently.  Non-record survivors are a genuine
      // silent miscompile (dropped writes / zero reads), so those still fail.
      if (isRecordElement(op.getVar().getType())) {
        op.emitWarning("hlfir-fold-copy-in-out: record-element ``hlfir.copy_in`` for ")
            << sourceName(op)
            << " left unfolded (out of scope: reparent would emit an unresolved record offset). "
               "It lowers as a phantom SDFG argument -- reads see zeros -- so any result that "
               "depends on it is wrong.  Fold needs leaf-submember accesses for record sections.";
        return;
      }
      auto* srcDef = op.getVar().getDefiningOp();
      if (mlir::isa_and_nonnull<hlfir::DesignateOp>(srcDef) && feedsWaitallRequests(op.getResult(0))) {
        op.emitError(
            "MPI request: only unit-stride one-dimensional request sections of a contiguous array are "
            "supported, ")
            << sourceName(op)
            << " reaches MPI_Waitall as a section that has to be copied. Copy the requests into a contiguous array "
               "first.";
        failed = true;
        return;
      }
      op.emitError("hlfir-fold-copy-in-out: ``hlfir.copy_in`` survived the fold for ")
          << sourceName(op) << " [source is "
          << (srcDef ? srcDef->getName().getStringRef() : llvm::StringRef("a block argument"))
          << "; call-argument fold declined: "
          << (fcaBail.contains(op.getOperation()) ? fcaBail[op.getOperation()] : std::string("not attempted")) << "]"
          << ".  The bridge cannot model a copy-in/copy-out pair: the temporary "
             "would become an uninitialised SDFG argument, so writes through it "
             "are dropped and reads see zeros.  Pass a contiguous whole array (or "
             "a stride-1 section the fold covers) instead of this actual argument.";
      failed = true;
    });
    if (failed) signalPassFailure();
  }

  /// True when ``v`` reaches (through ``fir.box_addr`` / ``fir.convert``) the request array of ``MPI_Waitall``.
  static bool feedsWaitallRequests(mlir::Value v) {
    for (auto& use : v.getUses()) {
      auto* user = use.getOwner();
      if (mlir::isa<fir::BoxAddrOp, fir::ConvertOp>(user)) {
        if (feedsWaitallRequests(user->getResult(0))) return true;
        continue;
      }
      auto call = mlir::dyn_cast<fir::CallOp>(user);
      if (!call || !call.getCallee() || use.getOperandNumber() != 1) continue;
      llvm::StringRef name = call.getCallee()->getRootReference().getValue();
      name.consume_front("_QP");
      if (name.equals_insensitive("mpi_waitall")) return true;
    }
    return false;
  }

  // Best-effort Fortran name behind a copy_in source, for the diagnostic.
  static std::string sourceName(hlfir::CopyInOp cin) {
    mlir::Value v = cin.getVar();
    if (auto dg = v.getDefiningOp<hlfir::DesignateOp>()) v = dg.getMemref();
    if (auto ld = v.getDefiningOp<fir::LoadOp>()) v = ld.getMemref();
    if (auto decl = v.getDefiningOp<hlfir::DeclareOp>())
      return (llvm::Twine("``") + decl.getUniqName().getValue() + "``").str();
    return "<unnamed actual argument>";
  }

  // Collect the terminal designate uses of an alias declare, transparently
  // following the ladder of per-level dummy re-declares (``%inner =
  // hlfir.declare %outer#1``) that inlining a forwarding chain leaves -- the
  // section source, like the member source, can be forwarded through a deeper
  // inlined callee (``z_vn_ab(:,1,:)`` -> map_edges2edges -> inner) before it is
  // used.  ``chain`` is filled with the whole ladder so the caller erases it
  // innermost-first.  Returns false (bail, leave the fold undone) on any foreign
  // use -- a non-review declare, a whole-array assign, or a surviving call.
  /// ``dims`` collects ``fir.box_dims`` reads of the alias (``SIZE(arr, d)`` in the
  /// callee -- every ICON halo body starts with them).  They are only reparentable
  /// where the alias and the reparent target agree on the queried value, so the
  /// caller decides: the member/whole-box path can take them, the section path
  /// cannot (a section's extents are not the parent's).
  static bool collectAliasUses(hlfir::DeclareOp aliasDecl, llvm::SmallVectorImpl<hlfir::DeclareOp>& chain,
                               llvm::SmallVectorImpl<hlfir::DesignateOp>& uses,
                               llvm::SmallVectorImpl<fir::BoxDimsOp>& dims, std::string& why) {
    chain.push_back(aliasDecl);
    for (size_t ci = 0; ci < chain.size(); ++ci)
      for (mlir::Value const res : {chain[ci].getResult(0), chain[ci].getResult(1)})
        for (auto* u : res.getUsers()) {
          if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
            uses.push_back(dg);
          } else if (auto bd = mlir::dyn_cast<fir::BoxDimsOp>(u)) {
            dims.push_back(bd);
          } else if (auto rd = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
            if (rd.getMemref() != res) {
              why = "alias re-declared as a non-memref operand";
              return false;
            }
            chain.push_back(rd);
          } else {
            why = ("alias is used by " + u->getName().getStringRef()).str();
            return false;
          }
        }
    return true;
  }

  void tryFold(hlfir::CopyInOp cin) {
    // 1) Source must be a section ``hlfir.designate``.
    auto srcDg = cin.getVar().getDefiningOp<hlfir::DesignateOp>();
    if (!srcDg) {
      dispatchNonSectionSource(cin);
      return;
    }
    // A section handed straight to an MPI point-to-point call (no alias declare).
    if (tryFoldCallArgument(cin)) return;
    SectionShape sec;
    if (!parseSection(srcDg, sec)) return;
    // Stride-1 only: a strided triplet needs ``+ (j-1)*stride``, not ``+ (lo-1)``.
    for (auto const& d : sec.dims)
      if (d.triplet && !isConstOne(d.stride)) return;
    // Record-element sections are out of scope (see isRecordElement): folding one
    // emits a record-level offset that struct-flatten later leaves unresolved.
    if (isRecordElement(srcDg.getResult().getType())) return;
    if (srcDg.getComplexPartAttr() || !srcDg.getSubstring().empty()) {
      noteBail(cin, "section reparent: the section selects a complex part or a substring");
      return;
    }

    // 2) Walk users of ``cin#0`` (the box copy) for the
    // ``fir.box_addr`` and from there for the alias declare.
    fir::BoxAddrOp boxAddr;
    for (auto* u : cin.getResult(0).getUsers()) {
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(u)) {
        boxAddr = ba;
        break;
      }
    }
    if (!boxAddr) return;

    hlfir::DeclareOp aliasDecl;
    for (auto* u : boxAddr.getResult().getUsers()) {
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        aliasDecl = d;
        break;
      }
    }
    if (!aliasDecl) return;

    // 3) Rewrite uses of the alias declare's results onto the source's parent.  Each designate
    // ``%alias #X (j)`` becomes ``%parent (scalars..., j - lb + lo)``, ``lb`` being the dummy's lower bound.  The alias
    // may be re-declared through a deeper inlined callee, so walk the ladder;
    // each level re-views the SAME storage with the SAME index frame, so the
    // section shift maps identically at every depth.  Bail on a whole-result use
    // (``hlfir.assign %v to %alias`` or a surviving call) -- out of this scope.
    llvm::SmallVector<hlfir::DeclareOp, 4> chain;
    llvm::SmallVector<hlfir::DesignateOp, 8> aliasUseDgs;
    std::string why;
    llvm::SmallVector<fir::BoxDimsOp, 4> aliasDims;
    if (!collectAliasUses(aliasDecl, chain, aliasUseDgs, aliasDims, why)) {
      noteBail(cin, "section reparent: " + why);
      return;
    }
    // A section's extents are not the parent's, so a box_dims read cannot be
    // reparented onto the parent box.
    if (!aliasDims.empty()) {
      noteBail(cin, "section reparent: alias extents are queried via fir.box_dims");
      return;
    }

    for (auto useDg : aliasUseDgs) {
      llvm::SmallVector<DimIdx, 4> use;
      if (!splitDims(useDg, use) || use.size() != sec.tripletCount) {
        noteBail(cin, "section reparent: an alias access does not index every section dimension");
        return;
      }
    }
    for (auto useDg : aliasUseDgs) rewriteAccess(useDg, srcDg, sec);

    // 4) Erase the chain: re-declare ladder (innermost-first), box_addr,
    // copy_in, any copy_out targeting this copy_in, the alloca for the temp box.
    // Order matters  --  erase users first, defs last.
    // copy_out has the form ``copy_out %tempBox, %cin#1 to %var``.
    llvm::SmallVector<hlfir::CopyOutOp, 2> copyOuts;
    getOperation().walk([&](hlfir::CopyOutOp op) {
      if (op.getOperand(1) == cin.getResult(1)) copyOuts.push_back(op);
    });

    for (auto it = chain.rbegin(); it != chain.rend(); ++it)
      if (it->getResult(0).use_empty() && it->getResult(1).use_empty()) it->erase();

    if (boxAddr.getResult().use_empty()) boxAddr.erase();

    for (auto co : copyOuts) co.erase();

    if (cin.getResult(0).use_empty() && cin.getResult(1).use_empty()) {
      mlir::Value const temp = cin.getTempBox();
      cin.erase();
      // The temp box is typically a ``fir.alloca`` whose only
      // users were the copy_in / copy_out pair.  Erase if dead.
      if (auto* def = temp.getDefiningOp())
        if (def->use_empty()) def->erase();
    }
  }

  /// Route a non-section ``copy_in`` (source is a load of a POINTER /
  /// ALLOCATABLE box) to the right handler:
  ///   * ``load(declare)``   -- a POINTER *variable* (bounds-remap view or
  ///     plain rebind).  Its target is contiguous, so the copy is element-
  ///     wise-equivalent to the view: alias-fold it (``tryFoldViewSource``).
  ///   * ``load(designate)`` -- a POINTER / ALLOCATABLE *component*
  ///     (``st%p_diag%vort``).  The component target may be strided, so
  ///     box_addr aliasing would let the contiguous explicit-shape callee
  ///     stride-walk a frame it never got = heap OOB.  Reparent the alias
  ///     accesses onto the member box (``reparentMemberCopy``) -- designate
  ///     reads the box strides, so it is correct for a strided target.
  ///   * ``declare(rebox(load(designate)))`` -- the same component forwarded
  ///     through an assumed-shape dummy (``e(:,:,:)``) before the explicit-shape
  ///     callee.  Trace past the rebox to the member and reparent identically.
  static bool isPtrOrAllocDesignate(hlfir::DesignateOp dg) {
    auto attrs = dg.getFortranAttrs();
    return attrs && bitEnumContainsAny(
                        *attrs, fir::FortranVariableFlagsEnum::pointer | fir::FortranVariableFlagsEnum::allocatable);
  }

  /// True when ``v`` is defined by a POINTER / ALLOCATABLE component designate or
  /// by a POINTER / ALLOCATABLE variable declare -- the two shapes that put a
  /// stride-carrying box behind a ``fir.load``.
  static bool isPtrOrAllocSource(mlir::Value v) {
    if (auto dg = v.getDefiningOp<hlfir::DesignateOp>()) return isPtrOrAllocDesignate(dg);
    if (auto decl = v.getDefiningOp<hlfir::DeclareOp>()) {
      auto attrs = decl.getFortranAttrs();
      return attrs && bitEnumContainsAny(
                          *attrs, fir::FortranVariableFlagsEnum::pointer | fir::FortranVariableFlagsEnum::allocatable);
    }
    return false;
  }

  /// True when ``v`` is consumed only as a CALL argument (possibly through
  /// ``fir.convert`` pointer/reference casts).  ``false`` for an empty use list:
  /// a dead address is not a call-argument shape and must not fold on that basis.
  static bool onlyFeedsCalls(mlir::Value v) {
    if (v.getUsers().empty()) return false;
    for (auto* u : v.getUsers()) {
      if (mlir::isa<fir::CallOp>(u)) continue;
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u))
        if (onlyFeedsCalls(cv.getResult())) continue;
      return false;
    }
    return true;
  }

  /// True when every call ``v`` reaches (through ``fir.convert``) is an MPI point-to-point routine.  The bridge
  /// lowers those from the section itself: the emitter packs a strided Send / Recv buffer into a contiguous
  /// transient (the copy-in / copy-out this pair did) and rejects a strided Isend / Irecv, whose temporary would
  /// die before the request completes.
  static bool onlyFeedsMpiPointToPoint(mlir::Value v) {
    for (auto* u : v.getUsers()) {
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
        if (!onlyFeedsMpiPointToPoint(cv.getResult())) return false;
        continue;
      }
      auto call = mlir::dyn_cast<fir::CallOp>(u);
      if (!call || !call.getCallee()) return false;
      llvm::StringRef name = call.getCallee()->getRootReference().getValue();
      name.consume_front("_QP");
      std::string const low = name.lower();
      if (low != "mpi_send" && low != "mpi_recv" && low != "mpi_isend" && low != "mpi_irecv") return false;
    }
    return true;
  }

  /// Why ``tryFoldCallArgument`` declined a pair, surfaced in the reject
  /// diagnostic: without it the error only says the fold failed, not what shape
  /// it actually saw, which is the one thing needed to extend the fold.
  llvm::DenseMap<mlir::Operation*, std::string> fcaBail;
  void noteBail(hlfir::CopyInOp cin, const std::string& why) {
    auto& slot = fcaBail[cin.getOperation()];
    if (!slot.empty()) slot += "; ";
    slot += why;
  }

  /// Fold a ``copy_in`` whose copy is handed STRAIGHT TO A CALL:
  ///
  ///     %c:2 = hlfir.copy_in %src to %tmp
  ///     %a   = fir.box_addr %c#0
  ///     fir.call @callee(..., %a, ...)          // optionally via fir.convert
  ///     hlfir.copy_out %tmp, %c#1 to %src
  ///
  /// Flang emits this when an actual whose contiguity it cannot prove reaches an
  /// explicit-shape dummy or an implicit-interface callee -- every raw
  /// ``mpi_isend(buf, ...)``, and any callee inline-all left standing (an ICON
  /// halo exchange leaves both).  There is no alias ``hlfir.declare`` here, so
  /// the reparent paths have nothing to reparent onto and the section path does
  /// not apply, and every such pair would otherwise reach ``rejectSurvivors`` and
  /// fail the pipeline.
  ///
  /// Alias the argument to the SOURCE box and drop the pair.  Unlike a reparent
  /// this cannot preserve strides -- the callee is receiving a bare address and
  /// will walk it contiguously whatever we do -- so it is scoped to a WHOLE box:
  /// a bare dummy box, or a loaded POINTER / ALLOCATABLE box or component.  Those
  /// are contiguous by construction here (bridge arrays are SDFG buffers), the
  /// same assumption ``tryFoldViewSource`` already makes for pointer views.  A
  /// ``hlfir.designate`` SECTION can genuinely carry strides, so those are left
  /// to the section path and, failing that, to the reject.
  bool tryFoldCallArgument(hlfir::CopyInOp cin) {
    mlir::Value const src = cin.getVar();
    // A section source may be strided; only a whole box is contiguous by
    // construction (an MPI point-to-point call lowers the section itself).
    // Same for a rebox that slices one.
    bool const section = static_cast<bool>(src.getDefiningOp<hlfir::DesignateOp>());
    if (auto rb = src.getDefiningOp<fir::ReboxOp>())
      if (rb.getSlice()) {
        noteBail(cin, "source is a sliced rebox");
        return false;
      }
    // Replacing cin#0 with the source is only type-safe when the copy kept the
    // source's box type (it does -- copy_in returns the same box).
    if (cin.getResult(0).getType() != src.getType()) {
      noteBail(cin, "copy box type differs from source box type");
      return false;
    }

    // cin#0 must be consumed by exactly one box_addr and nothing else, and that
    // address must reach calls only -- if a declare also reads it, a reparent
    // path can do better and this must not steal the case.
    fir::BoxAddrOp boxAddr;
    for (auto* u : cin.getResult(0).getUsers()) {
      auto ba = mlir::dyn_cast<fir::BoxAddrOp>(u);
      if (!ba || boxAddr) {
        noteBail(cin, ba ? "a second fir.box_addr reads the copy"
                         : ("copy is read by " + u->getName().getStringRef()).str());
        return false;
      }
      boxAddr = ba;
    }
    if (!boxAddr) {
      noteBail(cin, "no fir.box_addr reads the copy");
      return false;
    }
    if (section && !onlyFeedsMpiPointToPoint(boxAddr.getResult())) {
      noteBail(cin, "source is a designate section");
      return false;
    }
    if (!onlyFeedsCalls(boxAddr.getResult())) {
      std::string names;
      for (auto* u : boxAddr.getResult().getUsers()) names += (u->getName().getStringRef() + " ").str();
      noteBail(cin, "the address does not only feed calls; it reaches: " + names);
      return false;
    }

    cin.getResult(0).replaceAllUsesWith(src);
    eraseCopyPair(cin);
    return true;
  }

  /// Erase a folded pair: its ``copy_out``(s), the ``copy_in``, and the temp box
  /// alloca once nothing references them.
  void eraseCopyPair(hlfir::CopyInOp cin) {
    llvm::SmallVector<hlfir::CopyOutOp, 2> copyOuts;
    getOperation().walk([&](hlfir::CopyOutOp op) {
      if (op.getOperand(1) == cin.getResult(1)) copyOuts.push_back(op);
    });
    for (auto co : copyOuts) co.erase();
    if (cin.getResult(0).use_empty() && cin.getResult(1).use_empty()) {
      mlir::Value const temp = cin.getTempBox();
      cin.erase();
      if (auto* def = temp.getDefiningOp())
        if (def->use_empty()) def->erase();
    }
  }

  void dispatchNonSectionSource(hlfir::CopyInOp cin) {
    // Handled first: a copy whose address only feeds call arguments has no alias
    // declare, which every reparent path below needs.  The guard inside is exact
    // (a declare reading the same address makes it bail), so this cannot take a
    // case one of those would have folded better.
    if (tryFoldCallArgument(cin)) return;
    mlir::Value const src = cin.getVar();
    if (auto ld = src.getDefiningOp<fir::LoadOp>()) {
      mlir::Value const memref = ld.getMemref();
      if (memref.getDefiningOp<hlfir::DeclareOp>()) {
        tryFoldViewSource(cin);
        return;
      }
      if (auto memDg = memref.getDefiningOp<hlfir::DesignateOp>())
        if (isPtrOrAllocDesignate(memDg)) reparentMemberCopy(cin);
      return;
    }
    // Assumed-shape forward: an explicit-shape callee reached through an
    // assumed-shape dummy (veloc_adv_vert: p_diag%veloc_adv_vert -> dispatch
    // e(:,:,:) -> writer e(n1,n2,nb)).  Flang reboxes the pointer member into an
    // assumed-shape box, re-declares it, and copy_in's THAT -- so the source is a
    // declare, not a load.  Trace declare -> rebox -> load -> member designate;
    // reparent onto the rebox's input, the member pointer box that carries the
    // component strides (same box the direct path uses).
    if (auto decl = src.getDefiningOp<hlfir::DeclareOp>()) {
      if (auto rb = decl.getMemref().getDefiningOp<fir::ReboxOp>()) {
        if (auto ld = rb.getBox().getDefiningOp<fir::LoadOp>())
          // Under the load sits either the pointer/allocatable COMPONENT
          // (``st%p_diag%vort``) or -- once alias collapse has hoisted that
          // component to a top-level pointer dummy -- the pointer VARIABLE
          // declare for it.  Either way ``ld`` is the stride-carrying box that
          // names the real destination, so both reparent identically.
          if (isPtrOrAllocSource(ld.getMemref())) {
            reparentMemberCopy(cin, ld.getResult());
            // The reboxed assumed-shape dummy declare + rebox are now dead
            // (their only uses were the folded copy_in/out); drop them so they
            // don't leak as a phantom array.  Users already gone via reparent.
            if (decl.getResult(0).use_empty() && decl.getResult(1).use_empty()) decl.erase();
            if (rb.getResult().use_empty()) rb.erase();
          }
        return;
      }
      // Bare assumed-shape dummy box forwarded to a deeper explicit-shape callee:
      // a local array (or any array) passed to grad_fd_norm_oce_3d's assumed-shape
      // psi_c, which forwards it to grad_..._onblock via copy_in.  The source is
      // just ``%box`` = declare (no rebox, no load).  ``%box`` itself carries the
      // strides, so reparent the alias designates onto it -- designate reads the
      // strides, so it is sound whether the source is contiguous or not.
      if (mlir::isa<fir::BaseBoxType>(src.getType())) reparentMemberCopy(cin);
    }
  }

  /// The lower bound of dim ``d`` of ``box``, null for 1.  A POINTER / ALLOCATABLE gets its bounds at run time, an
  /// assumed-shape dummy from its declare.
  static mlir::Value sourceLowerBound(mlir::OpBuilder& b, mlir::Location loc, mlir::Value box, unsigned d) {
    auto boxTy = mlir::cast<fir::BaseBoxType>(box.getType());
    if (mlir::isa<fir::PointerType, fir::HeapType>(boxTy.getEleTy())) {
      auto idxTy = b.getIndexType();
      mlir::Value const dim = b.create<mlir::arith::ConstantIndexOp>(loc, d);
      return b.create<fir::BoxDimsOp>(loc, idxTy, idxTy, idxTy, box, dim).getResult(0);
    }
    auto decl = box.getDefiningOp<hlfir::DeclareOp>();
    auto const lbs = decl ? shiftLowerBounds(decl.getShape()) : std::nullopt;
    return lbs && d < lbs->size() ? (*lbs)[d] : mlir::Value();
  }

  /// Fold ``copy_in`` / ``copy_out`` around an inlined-callee dummy bound to a
  /// POINTER / ALLOCATABLE struct component (``st%p_diag%vort``).  The bridge
  /// surfaces the copy_in temp as a phantom argument ``v`` and drops the copies,
  /// so writes through the dummy never reach the component.  Rewrite every alias
  /// access ``%v (idx...)`` to designate the MEMBER BOX directly:
  ///
  ///     %e = hlfir.designate %memberBox (idx...)
  ///
  /// The member box carries the component's strides, so designate hits the right
  /// element even when the target is non-contiguous (box_addr aliasing would
  /// lose the strides = heap OOB).  Erasing the alias declare also drops the
  /// phantom ``v`` from the signature.  Follows the ladder of per-level dummy
  /// re-declares that inlining a forwarding chain leaves (the actual reaches the
  /// stores through one ``hlfir.declare`` re-view per callee level), reparenting
  /// the terminal designates and erasing the whole ladder.  Every level shares one index frame,
  /// so this holds at any depth.  Bails on a
  /// non-review declare or any other non-designate use (whole-array assign /
  /// surviving call), leaving the drop in place rather than risk a wrong rewrite.
  void reparentMemberCopy(hlfir::CopyInOp cin) { reparentMemberCopy(cin, cin.getVar()); }

  /// ``memberBox`` is the stride-carrying box the alias accesses reparent onto:
  /// the loaded pointer/allocatable box.  Usually ``cin.getVar()`` (member passed
  /// straight to the explicit-shape callee), but for an assumed-shape forward it
  /// is the member box UNDER the rebox that produced the assumed-shape dummy.
  void reparentMemberCopy(hlfir::CopyInOp cin, mlir::Value memberBox) {  // box<ptr<array>> -- carries strides

    // copy_in#0 -> fir.box_addr -> (fir.convert)? -> hlfir.declare (alias ``v``).
    fir::BoxAddrOp boxAddr;
    for (auto* u : cin.getResult(0).getUsers())
      if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(u)) {
        boxAddr = ba;
        break;
      }
    if (!boxAddr) return;

    fir::ConvertOp convert;
    hlfir::DeclareOp aliasDecl;
    for (auto* u : boxAddr.getResult().getUsers()) {
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
        aliasDecl = d;
        break;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(u)) {
        for (auto* uu : cv.getResult().getUsers())
          if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(uu)) {
            aliasDecl = d;
            convert = cv;
            break;
          }
        if (aliasDecl) break;
      }
    }
    if (!aliasDecl) return;

    // Collect alias-use designates, following the ladder of per-level dummy
    // re-declares that inlining leaves.  An actual forwarded through N callee
    // levels (veloc_adv_vert -> _mimetic -> _rot) reaches the element
    // designates through N chained ``%inner = hlfir.declare %outer#1`` re-views
    // of the SAME copy_in storage, so the terminal stores sit under the
    // innermost declare, not aliasDecl.
    llvm::SmallVector<hlfir::DesignateOp, 8> uses;
    llvm::SmallVector<hlfir::DeclareOp, 4> chain;
    std::string why;
    llvm::SmallVector<fir::BoxDimsOp, 4> dims;
    if (!collectAliasUses(aliasDecl, chain, uses, dims, why)) {
      noteBail(cin, "member reparent: " + why);
      return;
    }
    // A box_dims on the alias reads the COPY's shape.  Its lower bound and stride
    // are not the source's (a 1-based contiguous temp vs a member box that may be
    // neither), so refuse if either is live rather than silently changing what
    // LBOUND returns.  Its extent is the alias's: an explicit-shape dummy
    // (``a(n, k)``) declares its own through ``fir.shape`` (sequence association),
    // otherwise it is the source's.
    auto declaredShape = aliasDecl.getShape() ? aliasDecl.getShape().getDefiningOp<fir::ShapeOp>() : fir::ShapeOp();
    for (auto bd : dims) {
      if (!bd.getResult(0).use_empty() || !bd.getResult(2).use_empty()) {
        noteBail(cin, "member reparent: fir.box_dims reads the alias lower bound or stride");
        return;
      }
      if (declaredShape) {
        auto dim = traceConstInt(bd.getDim());
        if (!dim || *dim < 0 || *dim >= static_cast<int64_t>(declaredShape.getExtents().size())) {
          noteBail(cin, "member reparent: fir.box_dims dimension of the explicit-shape alias is not constant");
          return;
        }
      }
    }

    if (reshapes(chain, emboxShape(memberBox))) {
      noteBail(cin, "member reparent: the dummy's shape differs from the actual's in more than the last dimension");
      return;
    }
    // Reparent each ``%alias (idx...)`` onto the member box.  The alias is indexed from the dummy's lower bound, the
    // member box from its own.
    auto const seq = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(memberBox.getType()));
    llvm::SmallVector<llvm::SmallVector<DimIdx, 4>, 8> useDims;
    for (auto useDg : uses) {
      auto& use = useDims.emplace_back();
      if (!splitDims(useDg, use) || !seq || (!use.empty() && use.size() != seq.getDimension())) {
        noteBail(cin, "member reparent: the alias rank differs from the source rank");
        return;
      }
    }
    // Flattening renames a record box without naming its run-time bounds, unless it splits it into leaves.  Such a
    // POINTER / ALLOCATABLE member keeps the dummy's indices, which is right when both start at 1.  A struct this code
    // owns has to show that.  A dummy's member is checked by the bindings where they gather it.
    bool const deferred =
        mlir::isa<fir::PointerType, fir::HeapType>(mlir::cast<fir::BaseBoxType>(memberBox.getType()).getEleTy());
    auto load = memberBox.getDefiningOp<fir::LoadOp>();
    llvm::SmallVector<mlir::StringAttr, 4> path;
    mlir::Value const root = load ? memberRoot(load.getMemref(), path) : mlir::Value();
    bool const ofDummy = root && mlir::isa<mlir::BlockArgument>(root);
    bool const keepIndices = deferred && isRecordElement(memberBox.getType()) && !(ofDummy && isSplitIntoLeaves(uses));
    if (keepIndices) {
      bool const dummyFromOne = llvm::all_of(uses, [](hlfir::DesignateOp use) {
        auto alias = use.getMemref().getDefiningOp<hlfir::DeclareOp>();
        return !alias || startsAtOne(alias.getShape());
      });
      mlir::Value storage = load ? load.getMemref() : mlir::Value();
      while (storage) {
        if (auto dg = storage.getDefiningOp<hlfir::DesignateOp>())
          storage = dg.getMemref();
        else if (auto decl = storage.getDefiningOp<hlfir::DeclareOp>())
          storage = decl.getMemref();
        else
          break;
      }
      bool const owned =
          storage && storage.getDefiningOp() && mlir::isa<fir::AllocaOp, fir::AddrOfOp>(storage.getDefiningOp());
      bool const proven = root && root.getDefiningOp<fir::AllocaOp>() && isBoundFromOne(root, path);
      if (!dummyFromOne || (owned && !proven)) {
        cin.emitError(
            "a POINTER or ALLOCATABLE member of derived type passed to a dummy is unsupported unless the "
            "member and the dummy start at 1: its run-time lower bounds cannot be named");
        signalPassFailure();
        return;
      }
    }
    for (auto [useDg, use] : llvm::zip(uses, useDims)) {
      mlir::OpBuilder b(useDg);
      for (unsigned d = 0; !keepIndices && d < use.size(); ++d)
        use[d] = rebaseDim(b, useDg.getLoc(), use[d], useDg.getMemref(), d,
                           sourceLowerBound(b, useDg.getLoc(), memberBox, d));
      retarget(useDg, memberBox, use);
    }

    // Extent queries read the alias's declared extent, or move to the same box the designates now read.
    for (auto bd : dims) {
      if (declaredShape) {
        bd.getExtent().replaceAllUsesWith(declaredShape.getExtents()[*traceConstInt(bd.getDim())]);
        bd.erase();
      } else {
        bd.getValMutable().assign(memberBox);
      }
    }

    // Erase the now-dead chain: re-declare ladder, convert, box_addr,
    // copy_out(s), copy_in, temp box.  Users first, defs last.
    llvm::SmallVector<hlfir::CopyOutOp, 2> copyOuts;
    getOperation().walk([&](hlfir::CopyOutOp op) {
      if (op.getOperand(1) == cin.getResult(1)) copyOuts.push_back(op);
    });
    // Erase the re-declare ladder innermost-first: the terminal designates are
    // gone, so the inner declare is dead, which frees the outer, up to aliasDecl.
    for (auto it = chain.rbegin(); it != chain.rend(); ++it)
      if (it->getResult(0).use_empty() && it->getResult(1).use_empty()) it->erase();
    if (convert && convert.getResult().use_empty()) convert.erase();
    if (boxAddr.getResult().use_empty()) boxAddr.erase();
    for (auto co : copyOuts) co.erase();
    if (cin.getResult(0).use_empty() && cin.getResult(1).use_empty()) {
      mlir::Value const temp = cin.getTempBox();
      cin.erase();
      if (auto* def = temp.getDefiningOp())
        if (def->use_empty()) def->erase();
    }
  }

  /// Fold ``copy_in`` whose source is a load of a POINTER / VIEW box.
  /// Replaces the copy box (``cin#0``) with the source box (``load(p_box)``)
  /// so the inlined alias declare reads ``box_addr(load(p_box))`` directly,
  /// then erases the now-dead copy_in / copy_out pair + temp buffer.
  /// ``asAssumedShapeAlias`` (box_addr peel) resolves the alias to ``p``,
  /// and ``p``'s bounds-remap view folds every ``v(i)`` to the parent.
  void tryFoldViewSource(hlfir::CopyInOp cin) {
    auto ld = cin.getVar().getDefiningOp<fir::LoadOp>();
    if (!ld) return;
    auto srcDecl = ld.getMemref().getDefiningOp<hlfir::DeclareOp>();
    if (!srcDecl) return;
    // Scope to POINTER actuals (covers bounds-remap views + plain pointer
    // rebinds).  A copy_in of a plain contiguous array is left to the
    // section path / untouched.
    auto attrs = srcDecl.getFortranAttrs();
    if (!attrs || !bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) return;
    // The copy box and the source box share the same type
    // (``box<ptr<array<?>>>``), so the replacement is type-safe and the
    // downstream ``fir.box_addr`` now extracts the source view's data.
    if (cin.getResult(0).getType() != cin.getVar().getType()) return;
    cin.getResult(0).replaceAllUsesWith(cin.getVar());
    eraseCopyPair(cin);
  }

  /// Rewrite ``designate %alias (j...)`` to a designate on the section's parent: each source triplet dim consumes one
  /// alias dim, moved from the dummy's lower bound to the triplet's, and scalar source dims stay in place.
  static void rewriteAccess(hlfir::DesignateOp useDg, hlfir::DesignateOp srcDg, const SectionShape& sec) {
    mlir::OpBuilder b(useDg);
    llvm::SmallVector<DimIdx, 4> aliasDims;
    splitDims(useDg, aliasDims);

    llvm::SmallVector<DimIdx, 4> dims;
    unsigned aliasCursor = 0;
    for (auto const& d : sec.dims) {
      if (!d.triplet) {
        dims.push_back(d);
        continue;
      }
      dims.push_back(rebaseDim(b, useDg.getLoc(), aliasDims[aliasCursor], useDg.getMemref(), aliasCursor, d.lo));
      ++aliasCursor;
    }

    // For a member section (``conf%fraction(1,:)``) the parent is the STRUCT, so re-attach the component.  The result
    // type and shape stay the access's own.
    if (auto comp = srcDg.getComponentAttr()) {
      useDg.setComponentAttr(comp);
      if (srcDg.getComponentShape()) useDg.getComponentShapeMutable().assign(srcDg.getComponentShape());
    }
    retarget(useDg, srcDg.getMemref(), dims);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createFoldCopyInOutPass() { return std::make_unique<FoldCopyInOutPass>(); }

}  // namespace hlfir_bridge
