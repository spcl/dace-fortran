// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Folds hlfir.copy_in / hlfir.copy_out pairs into accesses on the original section.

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

/// One dimension of a designate: a scalar index (in ``lo``) or a ``lo:hi:stride`` triplet.
struct DimIdx {
  bool triplet;
  mlir::Value lo;
  mlir::Value hi;
  mlir::Value stride;
};

/// Split a designate's flat index list (3 operands per triplet dim, 1 per scalar dim) into one entry per dim, in
/// declaration order.  Order matters for ``arr(:, 1, :)``.  False when the operands disagree with the flags.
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

bool isConstOne(mlir::Value v) { return traceConstInt(v) == 1; }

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

/// Record-element sections are not folded: struct-flatten later renames the data to leaf submembers and leaves the
/// record-level offset of the reparented designate unresolved.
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

bool isPtrOrAlloc(std::optional<fir::FortranVariableFlagsEnum> attrs) {
  return attrs && bitEnumContainsAny(
                      *attrs, fir::FortranVariableFlagsEnum::pointer | fir::FortranVariableFlagsEnum::allocatable);
}

/// Erase a re-declare ladder innermost-first, which frees each outer declare in turn.
void eraseDeadDeclares(llvm::ArrayRef<hlfir::DeclareOp> chain) {
  for (auto decl : llvm::reverse(chain))
    if (decl.getResult(0).use_empty() && decl.getResult(1).use_empty()) decl.erase();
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

  // A surviving pair is not benign: the bridge does not model it, so the temporary becomes a zero-filled SDFG
  // argument, writes through it are dropped and reads see zeros.  Refuse the program.
  void rejectSurvivors() {
    bool failed = false;
    getOperation().walk([&](hlfir::CopyInOp op) {
      // Known unfoldable, and compared outputs do not depend on these phantom arguments: warn instead of failing.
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
          << (bailReasons.contains(op.getOperation()) ? bailReasons[op.getOperation()] : std::string("not attempted"))
          << "]"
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

  /// Collect the designate and ``fir.box_dims`` uses of an alias declare, following the dummy re-declares that
  /// inlining a forwarding chain leaves (``%inner = hlfir.declare %outer#1``, same storage and index frame).  ``chain``
  /// receives the declares, outermost first.  False (reason in ``why``) on any other use.  The caller decides whether
  /// the ``dims`` queries can be moved to the reparent target.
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
    auto srcDg = cin.getVar().getDefiningOp<hlfir::DesignateOp>();
    if (!srcDg) {
      dispatchNonSectionSource(cin);
      return;
    }
    // A section handed straight to an MPI point-to-point call (no alias declare).
    if (tryFoldCallArgument(cin)) return;
    llvm::SmallVector<DimIdx, 4> sec;
    if (!splitDims(srcDg, sec) || llvm::none_of(sec, [](const DimIdx& d) { return d.triplet; })) return;
    // Stride-1 only: a strided triplet needs ``+ (j-1)*stride``, not ``+ (lo-1)``.
    for (auto const& d : sec)
      if (d.triplet && !isConstOne(d.stride)) return;
    if (isRecordElement(srcDg.getResult().getType())) return;
    if (srcDg.getComplexPartAttr() || !srcDg.getSubstring().empty()) {
      noteBail(cin, "section reparent: the section selects a complex part or a substring");
      return;
    }

    // copy_in#0 -> fir.box_addr -> alias declare.
    auto boxAddr = firstUser<fir::BoxAddrOp>(cin.getResult(0));
    if (!boxAddr) return;
    auto aliasDecl = firstUser<hlfir::DeclareOp>(boxAddr.getResult());
    if (!aliasDecl) return;

    llvm::SmallVector<hlfir::DeclareOp, 4> chain;
    llvm::SmallVector<hlfir::DesignateOp, 8> aliasUseDgs;
    std::string why;
    llvm::SmallVector<fir::BoxDimsOp, 4> aliasDims;
    if (!collectAliasUses(aliasDecl, chain, aliasUseDgs, aliasDims, why)) {
      noteBail(cin, "section reparent: " + why);
      return;
    }
    // A section's extents are not the parent's, so a box_dims read cannot move onto the parent box.
    if (!aliasDims.empty()) {
      noteBail(cin, "section reparent: alias extents are queried via fir.box_dims");
      return;
    }

    auto const rank = static_cast<size_t>(llvm::count_if(sec, [](const DimIdx& d) { return d.triplet; }));
    for (auto useDg : aliasUseDgs) {
      llvm::SmallVector<DimIdx, 4> use;
      if (!splitDims(useDg, use) || use.size() != rank) {
        noteBail(cin, "section reparent: an alias access does not index every section dimension");
        return;
      }
    }
    for (auto useDg : aliasUseDgs) rewriteAccess(useDg, srcDg, sec);

    // Users first, defs last.
    eraseDeadDeclares(chain);
    if (boxAddr.getResult().use_empty()) boxAddr.erase();
    eraseCopyPair(cin);
  }

  /// True when ``v`` has uses and all are calls, possibly through ``fir.convert``.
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

  /// True when every call ``v`` reaches is MPI point-to-point.  The bridge lowers those from the section itself (it
  /// packs a strided Send / Recv buffer and rejects a strided Isend / Irecv).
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

  /// Why a fold declined a pair, shown in the reject diagnostic.
  llvm::DenseMap<mlir::Operation*, std::string> bailReasons;
  void noteBail(hlfir::CopyInOp cin, const std::string& why) {
    auto& slot = bailReasons[cin.getOperation()];
    if (!slot.empty()) slot += "; ";
    slot += why;
  }

  /// Fold a ``copy_in`` whose copy goes STRAIGHT TO A CALL (no alias declare to reparent onto), as flang emits for
  /// ``mpi_isend(buf, ...)`` and other callees inline-all left standing: pass the source box and drop the pair.  The
  /// callee walks a bare address contiguously, so only a WHOLE box qualifies (contiguous by construction, bridge
  /// arrays are SDFG buffers).  A ``hlfir.designate`` section may be strided.
  bool tryFoldCallArgument(hlfir::CopyInOp cin) {
    mlir::Value const src = cin.getVar();
    // A section source is accepted for MPI point-to-point only.
    bool const section = static_cast<bool>(src.getDefiningOp<hlfir::DesignateOp>());
    if (auto rb = src.getDefiningOp<fir::ReboxOp>())
      if (rb.getSlice()) {
        noteBail(cin, "source is a sliced rebox");
        return false;
      }
    if (cin.getResult(0).getType() != src.getType()) {
      noteBail(cin, "copy box type differs from source box type");
      return false;
    }

    // Exactly one box_addr, feeding calls only.  A declare reading it is better served by a reparent path.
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

  /// Route a non-section ``copy_in``:
  ///   * ``load(declare)``: a POINTER variable, contiguous target, so alias it to the source box.
  ///   * ``load(designate)``: a POINTER / ALLOCATABLE component.  Its target may be strided, so box_addr aliasing
  ///     would be a heap OOB.  Reparent the alias accesses onto the member box, which carries the strides.
  ///   * ``declare(rebox(load(...)))``: the same, forwarded through an assumed-shape dummy.
  void dispatchNonSectionSource(hlfir::CopyInOp cin) {
    // First: its guard is exact (it bails when a declare reads the address).
    if (tryFoldCallArgument(cin)) return;
    mlir::Value const src = cin.getVar();
    if (auto ld = src.getDefiningOp<fir::LoadOp>()) {
      mlir::Value const memref = ld.getMemref();
      if (auto decl = memref.getDefiningOp<hlfir::DeclareOp>()) {
        tryFoldViewSource(cin, decl);
        return;
      }
      if (auto memDg = memref.getDefiningOp<hlfir::DesignateOp>())
        if (isPtrOrAlloc(memDg.getFortranAttrs())) reparentMemberCopy(cin, src);
      return;
    }
    if (auto decl = src.getDefiningOp<hlfir::DeclareOp>()) {
      if (auto rb = decl.getMemref().getDefiningOp<fir::ReboxOp>()) {
        if (auto ld = rb.getBox().getDefiningOp<fir::LoadOp>())
          // Under the load: the component designate, or the pointer variable alias collapse hoisted it to.
          if (isPtrOrAllocSource(ld.getMemref())) {
            reparentMemberCopy(cin, ld.getResult());
            // Drop the dead assumed-shape declare + rebox, else they surface as a phantom array.
            if (decl.getResult(0).use_empty() && decl.getResult(1).use_empty()) decl.erase();
            if (rb.getResult().use_empty()) rb.erase();
          }
        return;
      }
      // A bare assumed-shape box forwarded on: the box itself carries the strides.
      if (mlir::isa<fir::BaseBoxType>(src.getType())) reparentMemberCopy(cin, src);
    }
  }

  static bool isPtrOrAllocSource(mlir::Value v) {
    if (auto dg = v.getDefiningOp<hlfir::DesignateOp>()) return isPtrOrAlloc(dg.getFortranAttrs());
    if (auto decl = v.getDefiningOp<hlfir::DeclareOp>()) return isPtrOrAlloc(decl.getFortranAttrs());
    return false;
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

  /// Rewrite every alias access to designate ``memberBox`` (the stride-carrying box), then erase
  /// the pair and the alias, which would otherwise be a phantom argument.  Leaves the pair in place on any other use.
  void reparentMemberCopy(hlfir::CopyInOp cin, mlir::Value memberBox) {
    // copy_in#0 -> fir.box_addr -> (fir.convert)? -> hlfir.declare (the alias).
    auto boxAddr = firstUser<fir::BoxAddrOp>(cin.getResult(0));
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

    llvm::SmallVector<hlfir::DesignateOp, 8> uses;
    llvm::SmallVector<hlfir::DeclareOp, 4> chain;
    std::string why;
    llvm::SmallVector<fir::BoxDimsOp, 4> dims;
    if (!collectAliasUses(aliasDecl, chain, uses, dims, why)) {
      noteBail(cin, "member reparent: " + why);
      return;
    }
    // fir.box_dims on the alias reads the COPY's shape.  Lower bound and stride differ from the source's, so refuse if
    // either is used.  The extent is the alias's: its own ``fir.shape`` under sequence association, else the source's.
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
    // The alias is indexed from the dummy's lower bound, the member box from its own.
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

    for (auto bd : dims) {
      if (declaredShape) {
        bd.getExtent().replaceAllUsesWith(declaredShape.getExtents()[*traceConstInt(bd.getDim())]);
        bd.erase();
      } else {
        bd.getValMutable().assign(memberBox);
      }
    }

    // Users first, defs last.
    eraseDeadDeclares(chain);
    if (convert && convert.getResult().use_empty()) convert.erase();
    if (boxAddr.getResult().use_empty()) boxAddr.erase();
    eraseCopyPair(cin);
  }

  /// Fold ``copy_in`` of a loaded POINTER variable (bounds-remap view or plain rebind): the alias reads the source
  /// box directly.  A plain contiguous array is left untouched.
  void tryFoldViewSource(hlfir::CopyInOp cin, hlfir::DeclareOp srcDecl) {
    auto attrs = srcDecl.getFortranAttrs();
    if (!attrs || !bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) return;
    if (cin.getResult(0).getType() != cin.getVar().getType()) return;
    cin.getResult(0).replaceAllUsesWith(cin.getVar());
    eraseCopyPair(cin);
  }

  /// Rewrite ``designate %alias (j...)`` to a designate on the section's parent: each source triplet dim consumes one
  /// alias dim, moved from the dummy's lower bound to the triplet's, and scalar source dims stay in place.
  static void rewriteAccess(hlfir::DesignateOp useDg, hlfir::DesignateOp srcDg, llvm::ArrayRef<DimIdx> sec) {
    mlir::OpBuilder b(useDg);
    llvm::SmallVector<DimIdx, 4> aliasDims;
    splitDims(useDg, aliasDims);

    llvm::SmallVector<DimIdx, 4> dims;
    unsigned aliasCursor = 0;
    for (auto const& d : sec) {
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
