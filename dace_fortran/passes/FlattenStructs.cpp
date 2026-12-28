// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Rewrites derived-type (struct and array-of-struct) accesses into flat per-member arrays.

#include <algorithm>

#include "bridge/trace_utils.h"  // traceConstInt for AoS+allocatable size resolution
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"
#include "passes/ragged_aos.h"
#include "passes/shallow_alias.h"

namespace hlfir_bridge {

namespace {

// ---------------------------------------------------------------------------
// Type helpers
// ---------------------------------------------------------------------------

bool isSimpleScalar(mlir::Type t) {
  if (t.isF32() || t.isF64()) return true;
  // Match every integer width that ``extract_vars.cpp`` knows how
  // to map to a DaCe dtype (int8/16/32/64) so the predicates agree.
  if (t.isInteger(8) || t.isInteger(16) || t.isInteger(32) || t.isInteger(64)) return true;
  // Fortran ``LOGICAL(KIND=N)`` lowers to ``fir.logical<N>``  --  a
  // distinct MLIR type from IntegerType.  Storage is N bytes (1, 2,
  // 4, 8); ``extract_vars.cpp`` maps each kind to the matching
  // ``int<N*8>`` dtype.  The kind-preserving mapping is required at
  // the SDFG layer because the flat companion's array stride /
  // total_size depend on element bytes; the bindings wrapper does
  // ``.TRUE.``/``.FALSE.`` <-> ``1``/``0`` conversion at the Fortran
  // caller boundary.
  if (mlir::isa<fir::LogicalType>(t)) return true;
  // Fortran ``COMPLEX(KIND=N)`` lowers to ``mlir::ComplexType`` over
  // an ``f32`` / ``f64`` element.  DaCe has native ``complex64`` /
  // ``complex128``; ``extract_vars.cpp`` maps each kind to the
  // matching DaCe complex dtype, so a struct's ``complex(c_double)``
  // member can flatten to a flat ``complex128`` companion (NOT split
  // into re/im flats -- DaCe handles complex arithmetic on the
  // single complex array natively).  The bindings emitter aliases
  // the complex flat with a normal ``c_f_pointer(c_loc(<outer>%z),
  // <outer>_z, [...])``  --  ABI between ``complex(c_double)`` and
  // ``complex128`` is bit-identical (16 bytes, two contiguous f64).
  if (auto ct = mlir::dyn_cast<mlir::ComplexType>(t)) {
    auto et = ct.getElementType();
    return et.isF32() || et.isF64();
  }
  return false;
}

/// ``T`` of ``fir.box<fir.heap<T>>`` / ``fir.box<fir.ptr<T>>``, else null.
mlir::Type boxTarget(mlir::Type t) {
  auto box = mlir::dyn_cast<fir::BoxType>(t);
  if (!box) return {};
  if (auto heap = mlir::dyn_cast<fir::HeapType>(box.getEleTy())) return heap.getEleTy();
  if (auto ptr = mlir::dyn_cast<fir::PointerType>(box.getEleTy())) return ptr.getEleTy();
  return {};
}

/// Allocatable or pointer array member. The two are interchangeable here (the bridge assumes no aliasing).
bool isAllocatableArrayMember(mlir::Type t) {
  auto seq = mlir::dyn_cast_or_null<fir::SequenceType>(boxTarget(t));
  return seq && isSimpleScalar(seq.getEleTy());
}

/// Rank-0 sibling of ``isAllocatableArrayMember``.
bool isAllocatableScalarMember(mlir::Type t) {
  auto inner = boxTarget(t);
  return inner && !mlir::isa<fir::SequenceType>(inner) && isSimpleScalar(inner);
}

/// ``pointer`` / ``allocatable`` flag of a ``box<ptr|heap<...>>`` member. ``extract_vars`` needs it to peel the box.
fir::FortranVariableFlagsAttr descriptorAttr(fir::BoxType box) {
  bool const isPointer = mlir::isa<fir::PointerType>(box.getEleTy());
  return fir::FortranVariableFlagsAttr::get(box.getContext(), isPointer ? fir::FortranVariableFlagsEnum::pointer
                                                                        : fir::FortranVariableFlagsEnum::allocatable);
}

/// A scalar or a static-shape array of scalars.
bool isStaticFlatType(mlir::Type t) {
  if (isSimpleScalar(t)) return true;
  auto seq = mlir::dyn_cast<fir::SequenceType>(t);
  return seq && isSimpleScalar(seq.getEleTy()) &&
         !llvm::is_contained(seq.getShape(), fir::SequenceType::getUnknownExtent());
}

/// both for struct members (when the enclosing struct is a scalar)
/// and for the final companion pointee type.
bool isFlatMemberType(mlir::Type t) {
  if (isSimpleScalar(t)) return true;
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) return isSimpleScalar(seq.getEleTy());
  if (isAllocatableArrayMember(t)) return true;
  return false;
}

/// Pull the enclosed RecordType out of a declared HLFIR type and report
/// whether it is wrapped in an outer fir.array (array-of-struct case).
/// Returns null if the peeled type is not a record.
fir::RecordType peelToRecord(mlir::Type declaredTy, bool& outerIsArray, llvm::SmallVectorImpl<int64_t>& outerShape) {
  outerIsArray = false;
  outerShape.clear();
  auto peeled = unwrapFIRWrappers(declaredTy);
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(peeled)) {
    outerIsArray = true;
    for (auto d : seq.getShape()) outerShape.push_back(d);
    peeled = seq.getEleTy();
  }
  return mlir::dyn_cast<fir::RecordType>(peeled);
}

/// Compute the companion pointee for a given (outer, member) pairing.
/// Returns null if unsupported.
///
/// Outer-is-array AND member-is-array case (``s(N)%w(M1, M2, ...)``):
/// concatenate the two shape vectors into a single fir.array<N, M1, M2,
/// ...>.  Fortran derived types have a SINGLE declared shape per member
/// that applies to every instance, so per-instance offset uniformity is
/// automatic  --  no per-element check needed.
mlir::Type companionPointee(bool outerIsArray, llvm::ArrayRef<int64_t> outerShape, mlir::Type memberTy) {
  bool const memberIsArray = mlir::isa<fir::SequenceType>(memberTy);
  if (outerIsArray && memberIsArray) {
    auto memSeq = mlir::cast<fir::SequenceType>(memberTy);
    llvm::SmallVector<int64_t, 6> concat(outerShape.begin(), outerShape.end());
    for (auto d : memSeq.getShape()) concat.push_back(d);
    return fir::SequenceType::get(concat, memSeq.getEleTy());
  }
  if (outerIsArray) return fir::SequenceType::get(outerShape, memberTy);
  return memberTy;  // scalar struct: pass the member through verbatim
}

/// Rebuild `shell`'s wrappers around a new inner type.  Used when we need
/// to mirror the original declare's result-0 wrapping (e.g.
/// fir.box<array<...>>) with the element type replaced.  ``fir.class<T>``
/// rebuilds as
/// ``fir.class<newT>`` to preserve the polymorphic tag (degrades
/// gracefully to ``fir.box`` only if explicit).
mlir::Type rewrapWith(mlir::Type shell, mlir::Type newInner) {
  if (auto x = mlir::dyn_cast<fir::ClassType>(shell)) return fir::ClassType::get(rewrapWith(x.getEleTy(), newInner));
  if (auto x = mlir::dyn_cast<fir::BoxType>(shell)) return fir::BoxType::get(rewrapWith(x.getEleTy(), newInner));
  if (auto x = mlir::dyn_cast<fir::ReferenceType>(shell))
    return fir::ReferenceType::get(rewrapWith(x.getEleTy(), newInner));
  if (auto x = mlir::dyn_cast<fir::HeapType>(shell)) return fir::HeapType::get(rewrapWith(x.getEleTy(), newInner));
  if (auto x = mlir::dyn_cast<fir::PointerType>(shell))
    return fir::PointerType::get(rewrapWith(x.getEleTy(), newInner));
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(shell)) return fir::SequenceType::get(seq.getShape(), newInner);
  return newInner;
}

/// True when a struct-typed LOCAL declare is a rebindable runtime
/// DESCRIPTOR rather than OWNED storage.
///
/// An owned local struct lowers to plain storage: ``type(t) :: s`` ->
/// ``ref<record>`` and ``type(t) :: s(N)`` -> ``ref<array<record>>``.  A
/// ``POINTER`` / ``ALLOCATABLE`` derived-type local lowers to a box
/// descriptor: ``type(t), pointer :: p`` -> ``ref<box<ptr<record>>>``
/// (``allocatable`` -> ``ref<box<heap<record>>>``).  Its data aliases
/// another object's storage (set by ``p => x`` / ``allocate(p)``), so its
/// member reads run THROUGH the descriptor (a ``fir.load`` of the box,
/// then designate), not off the declare.  Splitting it into static
/// per-member companions is unsound -- the companions are disconnected
/// from the live pointee, and ``splitLocal``'s scalar path would even
/// mistype them (alloca ``i32`` vs ``rewrapWith``-ed ``box<ptr<i32>>``
/// declare).  ``hlfir-rewrite-pointer-assigns`` + the bridge's view path
/// own these; ``isLocallyFlattenable`` skips them.
///
/// Note: this gates on the OUTER indirection only.  A plain owned local
/// whose MEMBERS are pointer/allocatable arrays (``ref<record>`` outer)
/// still flattens via the Phase 5a/5b member companions -- those are
/// reached after peeling just ``ref`` (+ optional outer array), so the
/// remaining type is the record itself, not a box.
bool isIndirectStructLocal(mlir::Type declaredTy) {
  mlir::Type inner = declaredTy;
  if (auto ref = mlir::dyn_cast<fir::ReferenceType>(inner)) inner = ref.getEleTy();
  // A runtime-sized PLAIN local array's ``hlfir.declare`` result #0 is a
  // ``fir.box<array<record>>`` -- still OWNED storage whose descriptor merely
  // carries the runtime extents, NOT a rebindable pointer/allocatable.  Peel
  // the box and judge by what is INSIDE it: only a ``ptr`` / ``heap`` (set by
  // ``p => x`` / ``allocate``) is a genuinely indirect, rebindable local.  A
  // static local keeps its ``ref<array<record>>`` shape and never hits the box
  // peel, so its classification is unchanged.
  if (auto box = mlir::dyn_cast<fir::BaseBoxType>(inner)) inner = box.getEleTy();
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(inner)) inner = seq.getEleTy();
  return mlir::isa<fir::PointerType, fir::HeapType>(inner);
}

/// Emit a fir.shape for a static extent list, inserting arith.constant ops
/// for each extent.  Returns the shape SSA value.  Empty extents -> null
/// (scalar  --  no shape needed).
mlir::Value emitStaticShape(mlir::OpBuilder& b, mlir::Location loc, llvm::ArrayRef<int64_t> extents) {
  if (extents.empty()) return {};
  auto idxTy = b.getIndexType();
  llvm::SmallVector<mlir::Value, 4> dims;
  for (auto e : extents) {
    dims.push_back(b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(e)));
  }
  auto shapeTy = fir::ShapeType::get(b.getContext(), extents.size());
  return b.create<fir::ShapeOp>(loc, shapeTy, dims);
}

/// Recover the outer array's per-dim extent SSA values from a LOCAL declare's
/// ``fir.shape`` operand -- one Value per outer dim (a literal for a static
/// dim, the live runtime extent for a dynamic dim).  Empty when the declare
/// has no shape, or its shape isn't a plain ``fir.shape`` (a ``fir.shapeshift``
/// with non-default lower bounds is not threaded here).  This is what lets a
/// runtime-sized local AoS flatten: the companion alloca / shape reuse these
/// live extents instead of baking static literals.
llvm::SmallVector<mlir::Value, 4> outerExtentValues(hlfir::DeclareOp decl) {
  llvm::SmallVector<mlir::Value, 4> out;
  auto sh = decl.getShape();
  if (!sh) return out;
  if (auto so = sh.getDefiningOp<fir::ShapeOp>()) out.assign(so.getExtents().begin(), so.getExtents().end());
  return out;
}

/// Build the companion ``fir.alloca`` for ``pointee``, threading a live extent
/// operand for every dim the type marks unknown (``fullExtVals`` is one Value
/// per pointee dim, leading-outer then trailing-member).  A fully-static
/// pointee gets a plain no-operand alloca -- byte-identical to the prior
/// behavior, so static locals are unaffected.
fir::AllocaOp makeCompanionAlloca(mlir::OpBuilder& b, mlir::Location loc, mlir::Type pointee,
                                  llvm::ArrayRef<mlir::Value> fullExtVals) {
  auto seq = mlir::dyn_cast<fir::SequenceType>(pointee);
  if (!seq) return b.create<fir::AllocaOp>(loc, pointee);
  llvm::SmallVector<mlir::Value, 4> dynOps;
  auto shp = seq.getShape();
  for (unsigned i = 0; i < shp.size() && i < fullExtVals.size(); ++i)
    if (shp[i] == fir::SequenceType::getUnknownExtent()) dynOps.push_back(fullExtVals[i]);
  if (dynOps.empty()) return b.create<fir::AllocaOp>(loc, pointee);
  return b.create<fir::AllocaOp>(loc, pointee, /*typeparams=*/mlir::ValueRange{},
                                 /*shape=*/dynOps);
}

/// Extract the extents if `t` peels to a fir.array with all-static dims,
/// else return an empty vector.
llvm::SmallVector<int64_t, 4> staticArrayExtents(mlir::Type t) {
  llvm::SmallVector<int64_t, 4> out;
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
    for (auto d : seq.getShape()) {
      if (d == fir::SequenceType::getUnknownExtent()) return {};
      out.push_back(d);
    }
  }
  return out;
}

/// True if every member is flat (scalar or array-of-scalar) and we can
/// synthesise a companion pointee for every (outer, member) pair.  AoS
/// outers concatenate outer x inner extents in ``companionPointee``.
bool allMembersFlattenable(fir::RecordType rec) {
  auto typeList = rec.getTypeList();
  return std::all_of(typeList.begin(), typeList.end(), [](const auto& pair) { return isFlatMemberType(pair.second); });
}

/// Cap recursion through nested record members (both the shallow-alias
/// analysis and ``collectFlatLeaves``); Fortran nesting is realistically ~10.
constexpr int kFlattenMaxDepth = 12;

/// Outcome of the shallow-alias analysis.  ``ok`` means the record is one
/// contiguous run of ``count`` elements of a single ``elem`` type, so it can
/// be represented as a ``(count)`` array that pointer-aliases the
/// array-of-structs layout an external call expects  --  no deep gather /
/// scatter.
struct ShallowAlias {
  bool ok = false;
  int64_t count = 0;
  mlir::Type elem;
};

/// Decide whether ``rec`` is shallow-aliasable: every member is INLINE
/// contiguous storage of one uniform scalar type, recursively  --
///   * a simple scalar contributes one element;
///   * a static-shape array-of-scalar contributes ``product(extents)``;
///   * a nested record contributes its own shallow-alias elements;
/// and every leaf shares the SAME element type.  An allocatable / pointer
/// member (a runtime descriptor, not inline bytes), a dynamic-extent array, a
/// non-scalar leaf, or a type mismatch fails the analysis: the record's storage
/// would then not be the contiguous uniform ``(count)`` block an array-of
/// -structs pointer addresses, so a shallow alias would be unsound and the
/// caller must deep-copy instead.
///
/// Deliberately stricter than :func:`allMembersFlattenable` (which admits
/// allocatable-array members and mixed member types for the SoA split): the
/// shallow path aliases raw storage, so it demands true inline contiguity and
/// a single element type.  The uniform-type requirement is what lets the whole
/// record fold to one typed ``(count)`` array; a member that is not itself
/// shallow-aliasable poisons the whole record (hence the recursion returns
/// failure up the chain).
ShallowAlias analyzeShallowAlias(fir::RecordType rec, int depth = 0) {
  if (depth > kFlattenMaxDepth) return {};
  int64_t total = 0;
  mlir::Type elem;
  for (auto& pair : rec.getTypeList()) {
    mlir::Type mt = pair.second;
    mlir::Type leaf;
    int64_t n = 1;
    if (isSimpleScalar(mt)) {
      leaf = mt;
    } else if (mlir::isa<fir::SequenceType>(mt)) {
      auto ext = staticArrayExtents(mt);  // empty iff any extent is dynamic
      auto seq = mlir::cast<fir::SequenceType>(mt);
      if (ext.empty() || !isSimpleScalar(seq.getEleTy())) return {};
      for (int64_t const d : ext) n *= d;
      leaf = seq.getEleTy();
    } else if (auto nrec = mlir::dyn_cast<fir::RecordType>(mt)) {
      ShallowAlias const sub = analyzeShallowAlias(nrec, depth + 1);
      if (!sub.ok) return {};
      n = sub.count;
      leaf = sub.elem;
    } else {
      return {};  // box (allocatable / pointer), char, etc. -- not inline
    }
    if (!elem)
      elem = leaf;
    else if (elem != leaf)
      return {};  // non-uniform element type
    total += n;
  }
  if (!elem || total <= 0) return {};
  ShallowAlias r;
  r.ok = true;
  r.count = total;
  r.elem = elem;
  return r;
}

// ---------------------------------------------------------------------------
// IR helpers
// ---------------------------------------------------------------------------

/// The first ``hlfir.declare`` of a block argument.
hlfir::DeclareOp argumentDeclare(mlir::BlockArgument arg) {
  for (auto* u : arg.getUsers())
    if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) return d;
  return {};
}

/// Result #0 of every declare of a block argument: the roots of the dummy (not local) access chains.
llvm::DenseSet<mlir::Value> argumentDeclareResults(mlir::func::FuncOp func) {
  llvm::DenseSet<mlir::Value> out;
  for (auto arg : func.front().getArguments())
    for (auto* u : arg.getUsers())
      if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) out.insert(d.getResult(0));
  return out;
}

/// Walks component designates up from ``v`` and returns the chain's root. ``path`` receives the component names,
/// outermost first; ``hops`` the designates walked.
mlir::Value memberChainRoot(mlir::Value v, std::vector<std::string>* path = nullptr,
                            llvm::SmallPtrSetImpl<mlir::Operation*>* hops = nullptr) {
  while (auto md = mlir::dyn_cast_or_null<hlfir::DesignateOp>(v.getDefiningOp())) {
    auto comp = md.getComponentAttr();
    if (!comp) break;
    if (path) path->insert(path->begin(), comp.getValue().str());
    if (hops) hops->insert(md);
    v = md.getMemref();
  }
  return v;
}

/// The ``fir.allocmem`` behind a stored box, through ``embox`` / ``convert``.
fir::AllocMemOp allocmemBehind(mlir::Value v) {
  for (int i = 0; i < kFlattenMaxDepth && v; ++i) {
    auto* d = v.getDefiningOp();
    if (!d) break;
    if (auto am = mlir::dyn_cast<fir::AllocMemOp>(d)) return am;
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d))
      v = eb.getMemref();
    else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d))
      v = cv.getValue();
    else
      break;
  }
  return {};
}

/// The record element ``decl(i...)`` that ``memDg`` selects ``memName`` of, or null.
hlfir::DesignateOp memberElement(hlfir::DesignateOp memDg, hlfir::DeclareOp decl, llvm::StringRef memName) {
  auto comp = memDg.getComponentAttr();
  if (!comp || comp.getValue() != memName) return {};
  auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memDg.getMemref().getDefiningOp());
  if (!parent || (parent.getMemref() != decl.getResult(0) && parent.getMemref() != decl.getResult(1))) return {};
  return parent;
}

bool hasTriplet(hlfir::DesignateOp dg) { return llvm::is_contained(dg.getIsTriplet(), true); }

/// Number of dimensions a designate subscripts (a triplet is three operands but one dimension).
unsigned designateRank(hlfir::DesignateOp dg) {
  auto const trips = dg.getIsTriplet();
  return trips.empty() ? dg.getIndices().size() : static_cast<unsigned>(trips.size());
}

/// Whether ``v`` is the variable of ``decl`` or an inlined-callee alias of it.
bool isDeclOrAlias(mlir::Value v, hlfir::DeclareOp decl) {
  for (int i = 0; i < kFlattenMaxDepth && v; ++i) {
    if (v == decl.getResult(0) || v == decl.getResult(1)) return true;
    auto* d = v.getDefiningOp();
    if (!d) return false;
    if (auto inner = mlir::dyn_cast<hlfir::DeclareOp>(d))
      v = inner.getMemref();
    else if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d))
      v = eb.getMemref();
    else if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d))
      v = cv.getValue();
    else
      return false;
  }
  return false;
}

/// ``hlfir.designate`` with explicit triplet flags. ``is_triplet`` is required by the verifier even when empty.
hlfir::DesignateOp createDesignate(mlir::OpBuilder& b, mlir::Location loc, mlir::Type resultTy, mlir::Value memref,
                                   mlir::ValueRange indices, llvm::ArrayRef<bool> triplets, mlir::Value shape,
                                   mlir::StringAttr component = {}, mlir::Value componentShape = {},
                                   mlir::BoolAttr complexPart = {}) {
  return b.create<hlfir::DesignateOp>(loc, resultTy, memref, component, componentShape, indices,
                                      b.getDenseBoolArrayAttr(triplets), /*substring=*/mlir::ValueRange{}, complexPart,
                                      shape, /*typeparams=*/mlir::ValueRange{},
                                      /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});
}

/// Appends a full ``1:extent:1`` triplet per dimension and returns the extent constants.
llvm::SmallVector<mlir::Value, 4> appendFullDims(mlir::OpBuilder& b, mlir::Location loc,
                                                 llvm::ArrayRef<int64_t> extents,
                                                 llvm::SmallVectorImpl<mlir::Value>& indices,
                                                 llvm::SmallVectorImpl<bool>& triplets) {
  auto idxTy = b.getIndexType();
  mlir::Value const c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));
  llvm::SmallVector<mlir::Value, 4> dims;
  for (auto d : extents) {
    mlir::Value const cN = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(d));
    indices.append({c1, cN, c1});
    triplets.push_back(true);
    dims.push_back(cN);
  }
  return dims;
}

/// Erases use-less ops of the given kinds until none is left.
template <typename... Ops>
void eraseDeadOps(mlir::func::FuncOp func) {
  bool progress = true;
  while (progress) {
    progress = false;
    llvm::SmallVector<mlir::Operation*, 16> nowDead;
    func.walk([&](mlir::Operation* op) {
      if (mlir::isa<Ops...>(op) && op->use_empty()) nowDead.push_back(op);
    });
    for (auto* op : nowDead) {
      op->erase();
      progress = true;
    }
  }
}

/// The ``_QF<func>E`` scope prefix of a declare's uniq_name, empty if it has none.
std::string scopePrefix(hlfir::DeclareOp decl) {
  llvm::StringRef const uniq = decl.getUniqName();
  auto ePos = uniq.rfind('E');
  return ePos == llvm::StringRef::npos ? std::string() : uniq.substr(0, ePos + 1).str();
}

/// A local allocatable of ``arrTy`` (all extents unknown): a null-initialised descriptor and its declare, placed
/// right after ``root``.
hlfir::DeclareOp createLocalAllocatable(hlfir::DeclareOp root, fir::SequenceType arrTy, llvm::StringRef uniqName) {
  mlir::OpBuilder b(root);
  b.setInsertionPointAfter(root);
  auto* ctx = b.getContext();
  auto loc = root.getLoc();
  auto heapTy = fir::HeapType::get(arrTy);
  auto boxTy = fir::BoxType::get(heapTy);
  auto refBoxTy = fir::ReferenceType::get(boxTy);
  unsigned const rank = arrTy.getDimension();
  auto boxAlloca = b.create<fir::AllocaOp>(loc, boxTy);
  auto zero = b.create<fir::ZeroOp>(loc, heapTy);
  llvm::SmallVector<mlir::Value, 6> const zeroDims(
      rank, b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(0)));
  auto shape0 = b.create<fir::ShapeOp>(loc, fir::ShapeType::get(ctx, rank), zeroDims);
  auto embox0 = b.create<fir::EmboxOp>(loc, boxTy, zero, shape0);
  b.create<fir::StoreOp>(loc, embox0, boxAlloca);
  mlir::NamedAttrList attrs;
  attrs.append("uniq_name", mlir::StringAttr::get(ctx, uniqName));
  attrs.append("fortran_attrs", fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::allocatable));
  attrs.append(declareSegments(b, /*hasShape=*/false));
  return b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refBoxTy, refBoxTy}, mlir::ValueRange{boxAlloca}, attrs);
}

/// One lower bound as an ``lb_hint`` entry: literal, else scalar name or extent expression, else "?". An unknown
/// bound stays free and bindable, it must never default to 1.
std::string renderLowerBound(mlir::Value v) {
  if (auto c = traceConstInt(v)) return std::to_string(*c);
  std::string s = traceToDecl(v);
  if (s.empty()) s = traceExtentExpr(v);
  return s.empty() ? std::string("?") : s;
}

void setLbHint(mlir::Operation* decl, llvm::ArrayRef<std::string> lbs) {
  llvm::SmallVector<mlir::Attribute, 4> hint;
  for (auto& s : lbs) hint.push_back(mlir::StringAttr::get(decl->getContext(), s));
  decl->setAttr(hlfir_bridge::kLbHintAttr, mlir::ArrayAttr::get(decl->getContext(), hint));
}

// ---------------------------------------------------------------------------
// Nested struct flattening helpers
// ---------------------------------------------------------------------------
//
// A nested record type (``type(outer_t) :: o`` whose member ``inner`` is
// itself ``type(inner_t)``) flattens by walking ALL paths from root to a
// flat leaf and synthesising one ``hlfir.declare`` per leaf.  Naming
// follows the path: ``o_inner_x``, ``o_inner_y``, etc.  The original
// member-by-member rewrite at the top level still works because each
// nested ``hlfir.designate`` chain unwinds through a sequence of
// component selectors that we walk in ``rewriteDesignateChain``.
//
// FlatLeaf records one such leaf:
//   * ``path``     --  successive component names from the outermost
//                   record down to the leaf.  Joined with ``_`` for
//                   the synthesised declare's uniq_name suffix.
//   * ``leafTy``   --  the leaf's type (scalar or fir.array<scalar>).
struct FlatLeaf {
  llvm::SmallVector<std::string, 4> path;
  mlir::Type leafTy;
};

/// A flat companion of a struct local: the component path it replaces and its
/// declare's variable result.
struct CompanionLeaf {
  llvm::SmallVector<std::string, 4> path;
  mlir::Value base;
};

/// True for a component token flang qualified with its defining type's mangled name
/// (``_QM<mod>T<type>.<base>``), its spelling for components under a type-level ``PRIVATE``. A '.' cannot occur in a
/// Fortran component name, so the test is exact. Generated binding Fortran cannot name such a component.
bool privateQualifiedComponent(llvm::StringRef comp) { return comp.contains('.'); }

/// Appends one leaf per flat member reachable from ``rec``: scalars and static arrays, through nested records and
/// static arrays of records (their extents become leading leaf dims). Pointers and allocatables to records
/// contribute nothing, which also ends recursive types. Returns false on an unsupported member, unless ``partial``
/// skips it (struct dummies only: a skipped member that is accessed keeps the dummy alive).
bool walkFlatLeaves(fir::RecordType rec, llvm::SmallVectorImpl<std::string>& prefix,
                    llvm::SmallVectorImpl<int64_t>& outerDims, llvm::SmallVectorImpl<FlatLeaf>& out, int depth,
                    bool partial, const llvm::StringSet<>* liveComps) {
  if (depth > kFlattenMaxDepth) return false;
  for (auto& pair : rec.getTypeList()) {
    prefix.push_back(pair.first);
    if (pointerToRecordMember(pair.second)) {
      prefix.pop_back();
      continue;
    }
    // A private component this function never designates cannot be named by the bindings and is unused here. The
    // test is per function (a module-wide one keeps components only initialisers touch) and requires both
    // conditions, since an in-module kernel may legitimately read a private component.
    if (liveComps && privateQualifiedComponent(pair.first) && !liveComps->contains(pair.first)) {
      prefix.pop_back();
      continue;
    }
    if (isFlatMemberType(pair.second) || isAllocatableScalarMember(pair.second)) {
      FlatLeaf leaf;
      leaf.path.assign(prefix.begin(), prefix.end());
      mlir::Type leafEle = pair.second;
      llvm::SmallVector<int64_t, 4> memberDims;
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(leafEle)) {
        for (auto d : seq.getShape()) {
          if (d == fir::SequenceType::getUnknownExtent()) {
            prefix.pop_back();
            return false;  // dynamic extents in the
                           // leaf require a runtime
                           // shape we don't synthesise
                           // in this path.
          }
          memberDims.push_back(d);
        }
        leafEle = seq.getEleTy();
      }
      if (outerDims.empty() && memberDims.empty()) {
        // Pure scalar leaf  --  no array wrapper.
        leaf.leafTy = leafEle;
      } else {
        llvm::SmallVector<int64_t, 6> shape(outerDims.begin(), outerDims.end());
        shape.append(memberDims.begin(), memberDims.end());
        leaf.leafTy = fir::SequenceType::get(shape, leafEle);
      }
      out.push_back(std::move(leaf));
    } else if (auto innerRec = mlir::dyn_cast<fir::RecordType>(pair.second)) {
      if (!walkFlatLeaves(innerRec, prefix, outerDims, out, depth + 1, partial, liveComps)) {
        prefix.pop_back();
        return false;
      }
    } else if (auto seq = mlir::dyn_cast<fir::SequenceType>(pair.second)) {
      auto innerRec = mlir::dyn_cast<fir::RecordType>(seq.getEleTy());
      if (!innerRec) {
        prefix.pop_back();
        return false;
      }
      llvm::SmallVector<int64_t, 4> theseDims;
      for (auto d : seq.getShape()) {
        if (d == fir::SequenceType::getUnknownExtent()) {
          prefix.pop_back();
          return false;
        }
        theseDims.push_back(d);
      }
      for (auto d : theseDims) outerDims.push_back(d);
      bool const ok = walkFlatLeaves(innerRec, prefix, outerDims, out, depth + 1, partial, liveComps);
      for (size_t i = 0; i < theseDims.size(); ++i) outerDims.pop_back();
      if (!ok) {
        prefix.pop_back();
        return false;
      }
    } else {
      prefix.pop_back();
      if (partial) continue;  // skip this member, keep flattening siblings
      return false;
    }
    prefix.pop_back();
  }
  return true;
}

/// ``walkFlatLeaves`` from the record root; ``outerShape`` seeds the leading dims of every leaf.
bool collectFlatLeaves(fir::RecordType rec, llvm::SmallVectorImpl<FlatLeaf>& out,
                       llvm::ArrayRef<int64_t> outerShape = {}, bool partial = false,
                       const llvm::StringSet<>* liveComps = nullptr) {
  llvm::SmallVector<std::string, 4> prefix;
  llvm::SmallVector<int64_t, 4> outerDims(outerShape.begin(), outerShape.end());
  return walkFlatLeaves(rec, prefix, outerDims, out, /*depth=*/0, partial, liveComps);
}

/// Detect a "jagged" scalar-struct: every member is a 1-D array of the same
/// scalar element type, and at least two members have different extents.
///
/// When true, the struct is packed into a single 2-D companion of shape
/// ``[numMembers x max(extents)]``  --  an ELLPACK-style padded representation
/// used when per-member flattening would produce differently-shaped siblings.
/// Scalar and non-1-D members are reported unsupported, so the caller falls
/// back to the per-member path.
bool isJaggedScalarStruct(fir::RecordType rec, mlir::Type& eleTy, llvm::SmallVectorImpl<int64_t>& extents) {
  eleTy = nullptr;
  extents.clear();

  for (auto& pair : rec.getTypeList()) {
    auto seq = mlir::dyn_cast<fir::SequenceType>(pair.second);
    if (!seq) return false;
    auto shape = seq.getShape();
    if (shape.size() != 1) return false;
    if (shape[0] == fir::SequenceType::getUnknownExtent()) return false;
    auto se = seq.getEleTy();
    if (!isSimpleScalar(se)) return false;
    if (!eleTy)
      eleTy = se;
    else if (eleTy != se)
      return false;
    extents.push_back(shape[0]);
  }
  if (extents.size() < 2) return false;

  for (size_t i = 1; i < extents.size(); ++i)
    if (extents[i] != extents[0]) return true;
  return false;  // all uniform  --  per-member path handles it cleanly
}

// ---------------------------------------------------------------------------
// Fortran-name helpers  --  drive FlattenPlan construction in the pass
// ---------------------------------------------------------------------------

/// The declared Fortran name of a Flang uniq_name (``_QM<mod>F<sub>E<var>``): everything after the last ``E``.
std::string demangleVarName(llvm::StringRef uniqName) {
  auto epos = uniqName.rfind('E');
  if (epos == llvm::StringRef::npos) return uniqName.str();
  return uniqName.substr(epos + 1).str();
}

/// Map a Flang intent flag to the writeback_intent string the binding
/// emitter expects (``in`` / ``out`` / ``inout`` / ``""``).  Empty is a
/// dummy without INTENT, which the emitter copies back like ``inout``.
std::string extractIntent(std::optional<fir::FortranVariableFlagsEnum> flagsOpt) {
  if (!flagsOpt) return "";
  auto flags = *flagsOpt;
  auto has = [&](fir::FortranVariableFlagsEnum f) {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(f)) != 0;
  };
  if (has(fir::FortranVariableFlagsEnum::intent_inout)) return "inout";
  if (has(fir::FortranVariableFlagsEnum::intent_out)) return "out";
  if (has(fir::FortranVariableFlagsEnum::intent_in)) return "in";
  return "";
}

/// Element type of a member  --  unwraps any descriptor wrappers and
/// fir.array to its element, or returns the scalar itself.  Used to
/// pick the recipe dtype.
mlir::Type memberElementType(mlir::Type memTy) {
  mlir::Type core = unwrapFIRWrappers(memTy);
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(core)) return seq.getEleTy();
  return core;
}

/// Rank of a member type (0 for scalars), through descriptor wrappers.
int memberRank(mlir::Type memTy) {
  mlir::Type core = unwrapFIRWrappers(memTy);
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(core)) return seq.getShape().size();
  return 0;
}

// ---------------------------------------------------------------------------
// FlattenPlan entries
// ---------------------------------------------------------------------------

std::string typeToString(mlir::Type t) {
  std::string out;
  llvm::raw_string_ostream os(out);
  t.print(os);
  return out;
}

/// ``($i<first>, ...)`` with ``count`` placeholders, empty for a scalar.
std::string placeholderSubscript(unsigned first, unsigned count) {
  std::string out;
  for (unsigned i = 0; i < count; ++i) out += (i ? ", $i" : "($i") + std::to_string(first + i);
  if (count) out += ")";
  return out;
}

/// The first element ``base(1, ...)`` of a rank-``rank`` array.
std::string firstElement(std::string base, unsigned rank) {
  for (unsigned i = 0; i < rank; ++i) base += i ? ", 1" : "(1";
  if (rank) base += ")";
  return base;
}

void appendSizeExprs(mlir::Builder& b, llvm::StringRef base, unsigned rank,
                     llvm::SmallVectorImpl<mlir::Attribute>& out) {
  for (unsigned i = 1; i <= rank; ++i)
    out.push_back(b.getStringAttr("size(" + base.str() + ", dim=" + std::to_string(i) + ")"));
}

/// One ``hlfir.flatten_plan`` entry with a single flat companion.
mlir::DictionaryAttr flattenEntry(mlir::MLIRContext* ctx, llvm::StringRef flat, llvm::StringRef read, int64_t rank,
                                  llvm::ArrayRef<mlir::Attribute> shapeExprs, bool aliasable, llvm::StringRef dtype,
                                  llvm::StringRef outerExpr, llvm::StringRef outerType, llvm::StringRef intent,
                                  llvm::StringRef capSymbol = "") {
  mlir::Builder b(ctx);
  auto str = [&](llvm::StringRef s) -> mlir::Attribute { return b.getStringAttr(s); };
  auto recipe = b.getDictionaryAttr({
      b.getNamedAttr("flat_names", b.getArrayAttr({str(flat)})),
      b.getNamedAttr("read_exprs", b.getArrayAttr({str(read)})),
      b.getNamedAttr("write_expr", str("")),
      b.getNamedAttr("rank", b.getI64IntegerAttr(rank)),
      b.getNamedAttr("shape_exprs", b.getArrayAttr(shapeExprs)),
      b.getNamedAttr("aliasable", b.getBoolAttr(aliasable)),
      b.getNamedAttr("scratch_dtype", str(dtype)),
      // Only the padded AoS-allocatable form has a cap symbol.
      b.getNamedAttr("aos_alloc", b.getBoolAttr(!capSymbol.empty())),
      b.getNamedAttr("cap_symbol", str(capSymbol)),
  });
  return b.getDictionaryAttr({
      b.getNamedAttr("outer_expr", str(outerExpr)),
      b.getNamedAttr("outer_type", str(outerType)),
      b.getNamedAttr("writeback_intent", str(intent)),
      b.getNamedAttr("recipe", recipe),
  });
}

// ---------------------------------------------------------------------------
// Shared designate rewrite
// ---------------------------------------------------------------------------

/// The ``a_b_c`` component path of the designate chain ending at ``leaf``, matching ``FlatLeaf::path``. The indices
/// of non-leaf designates (``p%pprog(i)%w(j)``) are returned outermost first. Empty if the chain has no component or
/// takes a section below the leaf.
std::string walkDesignateChain(hlfir::DesignateOp leaf, llvm::SmallVectorImpl<mlir::Value>& intermediateIndices) {
  llvm::SmallVector<std::string, 4> compsRev;
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 4>, 4> intermediateIdxGroupsRev;
  hlfir::DesignateOp cur = leaf;
  for (int i = 0; i < kFlattenMaxDepth && cur; ++i) {
    if (auto comp = cur.getComponentAttr()) compsRev.push_back(comp.getValue().str());
    if (cur != leaf) {
      if (hasTriplet(cur)) return "";
      llvm::SmallVector<mlir::Value, 4> these(cur.getIndices().begin(), cur.getIndices().end());
      intermediateIdxGroupsRev.push_back(std::move(these));
    }
    // Walk to parent.
    auto memref = cur.getMemref();
    cur = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memref.getDefiningOp());
  }
  if (compsRev.empty()) return "";
  std::string joined = llvm::join(compsRev.rbegin(), compsRev.rend(), "_");
  for (auto it = intermediateIdxGroupsRev.rbegin(); it != intermediateIdxGroupsRev.rend(); ++it)
    intermediateIndices.append(it->begin(), it->end());
  return joined;
}

/// Per-dim lower bounds of the indexed designates in ``leaf``'s chain, outermost first (the flat companion's dim
/// order), empty without a component step. A nested member's non-default bound (``inner%v(0:3)``) lives only on
/// these shape operands and is lost once the chain is rewritten.
llvm::SmallVector<std::string, 4> collectChainLowerBounds(hlfir::DesignateOp leaf) {
  // Per-designate lb groups, leaf-first (reversed at the end).
  llvm::SmallVector<llvm::SmallVector<std::string, 4>, 4> groupsRev;
  // Parallel to ``groupsRev``: did the designate carry a component selector
  // (its shape is then the member's, authoritative for that group)?
  llvm::SmallVector<bool, 4> groupsCompRev;
  bool sawComponent = false;
  hlfir::DesignateOp cur = leaf;
  mlir::Value rootMemref;
  for (int i = 0; i < kFlattenMaxDepth && cur; ++i) {
    bool const hasComponent = static_cast<bool>(cur.getComponentAttr());
    if (hasComponent) sawComponent = true;

    if (!cur.getIndices().empty()) {
      unsigned const nDims = designateRank(cur);
      llvm::SmallVector<std::string, 4> lbs;
      // An array component's bounds are on ``component_shape``; ``shape`` is only the result's own section.
      mlir::Value const shp = hasComponent ? cur.getComponentShape() : cur.getShape();
      auto* sd = shp ? shp.getDefiningOp() : nullptr;
      if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(sd)) {
        auto ops = ss->getOperands();
        for (unsigned k = 0; k + 1 < ops.size(); k += 2) {
          auto c = traceConstInt(ops[k]);
          lbs.push_back(c ? std::to_string(*c) : "?");
        }
      } else if (auto sf = mlir::dyn_cast_or_null<fir::ShiftOp>(sd)) {
        for (auto lb : sf->getOperands()) {
          auto c = traceConstInt(lb);
          lbs.push_back(c ? std::to_string(*c) : "?");
        }
      } else {
        // fir.shape or no shape operand: default lb 1.
        lbs.assign(nDims, "1");
      }
      // Keep one entry per dim even if the shape op's rank disagrees.
      if (lbs.size() != nDims) lbs.assign(nDims, "1");
      groupsRev.push_back(std::move(lbs));
      groupsCompRev.push_back(hasComponent);
    }
    rootMemref = cur.getMemref();
    cur = mlir::dyn_cast_or_null<hlfir::DesignateOp>(rootMemref.getDefiningOp());
  }
  // Dims of the root-most designate without its own shape (a record element, or an extents-only section) take the
  // base declare's lower bounds, else a shifted record dim (``arr(-2:1)``) defaults to 1.
  if (!groupsRev.empty() && !groupsCompRev.back()) {
    if (auto rootDecl =
            rootMemref ? mlir::dyn_cast_or_null<hlfir::DeclareOp>(rootMemref.getDefiningOp()) : hlfir::DeclareOp{}) {
      auto& outer = groupsRev.back();
      auto fillFrom = [&](mlir::OperandRange ops, size_t stride) {
        for (size_t k = 0; k < outer.size() && k * stride < ops.size(); ++k) {
          if (outer[k] == "1") outer[k] = renderLowerBound(ops[k * stride]);
        }
      };
      // A single record (or a deferred-shape box) is declared without a shape.
      auto* shapeDef = rootDecl.getShape() ? rootDecl.getShape().getDefiningOp() : nullptr;
      if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef))
        fillFrom(ss->getOperands(), 2);  // lb,ext pairs
      else if (auto sf = mlir::dyn_cast_or_null<fir::ShiftOp>(shapeDef))
        fillFrom(sf->getOperands(), 1);  // lbs only
    }
  }
  llvm::SmallVector<std::string, 4> flat;
  if (!sawComponent) return flat;
  for (auto it = groupsRev.rbegin(); it != groupsRev.rend(); ++it) flat.append(it->begin(), it->end());
  return flat;
}

/// The component path and indices an inlined-callee alias of a declare buries, outermost first.
struct AliasPrefix {
  llvm::SmallVector<std::string, 4> path;
  llvm::SmallVector<mlir::Value, 4> indices;
};

/// An inlined-callee dummy bound to a member section (``member(:, :, blk)``): merge the section's scalar subscripts
/// back into the leaf's (``companion(i, j, blk)``). The path walkers bail on triplets and would drop ``blk``.
/// Returns false, leaving the IR unchanged, for any other shape.
bool rewriteSectionedAliasLeaf(hlfir::DesignateOp leaf, const llvm::StringMap<mlir::Value>& leafBase,
                               const llvm::DenseMap<mlir::Value, AliasPrefix>& aliasPrefixes) {
  auto section = mlir::dyn_cast_or_null<hlfir::DesignateOp>(leaf.getMemref().getDefiningOp());
  if (!section || !hasTriplet(section)) return false;
  auto trips = section.getIsTriplet();

  // The section's base must resolve to a flat companion via a WHOLE-member
  // alias prefix (the inlined-callee dummy declare bound to the whole member,
  // no extra scalar selectors) so the section dims map 1:1 onto the companion.
  auto pit = aliasPrefixes.find(section.getMemref());
  if (pit == aliasPrefixes.end()) return false;
  const AliasPrefix& pref = pit->second;
  if (!pref.indices.empty()) return false;
  std::string const path = llvm::join(pref.path, "_");
  if (path.empty()) return false;
  auto lbIt = leafBase.find(path);
  if (lbIt == leafBase.end()) return false;
  mlir::Value const newBase = lbIt->second;

  // The leaf supplies one selector per section triplet dim, in order.
  auto secIdx = section.getIndices();
  auto leafIdx = leaf.getIndices();
  auto leafTrips = leaf.getIsTriplet();

  llvm::SmallVector<mlir::Value, 8> outIdx;
  llvm::SmallVector<bool, 4> outTrip;
  unsigned si = 0;
  unsigned li = 0;
  unsigned leafDim = 0;
  for (bool const t : trips) {
    if (!t) {
      // Scalar section selector (``blk``): kept verbatim.
      if (si >= secIdx.size()) return false;
      outIdx.push_back(secIdx[si++]);
      outTrip.push_back(false);
      continue;
    }
    // Only unit lower bound and stride map the leaf index straight onto the companion dim.
    if (si + 2 >= secIdx.size()) return false;
    auto lbC = traceConstInt(secIdx[si]);
    auto stepC = traceConstInt(secIdx[si + 2]);
    si += 3;
    if (!lbC || *lbC != 1 || !stepC || *stepC != 1) return false;
    bool const leafIsTrip = leafDim < leafTrips.size() && leafTrips[leafDim];
    if (leafIsTrip) {
      if (li + 2 >= leafIdx.size()) return false;
      outIdx.push_back(leafIdx[li]);
      outIdx.push_back(leafIdx[li + 1]);
      outIdx.push_back(leafIdx[li + 2]);
      outTrip.push_back(true);
      li += 3;
    } else {
      if (li >= leafIdx.size()) return false;
      outIdx.push_back(leafIdx[li++]);
      outTrip.push_back(false);
    }
    ++leafDim;
  }
  // Every leaf selector must have been consumed (one per section triplet dim).
  if (li != leafIdx.size()) return false;

  mlir::OpBuilder rb(leaf);
  auto newOp = createDesignate(rb, leaf.getLoc(), leaf.getResult().getType(), newBase, outIdx, outTrip,
                               llvm::is_contained(outTrip, true) ? leaf.getShape() : mlir::Value{}, /*component=*/{},
                               /*componentShape=*/{}, leaf.getComplexPartAttr());
  leaf.getResult().replaceAllUsesWith(newOp.getResult());
  leaf.erase();
  return true;
}

/// Redirect the designate chain ending at ``leaf`` (``o%inner%x``) to the flat companion named in ``leafBase``,
/// keeping the leaf's own subscripts. ``aliasPrefixes`` supplies the path buried by an inlined-callee alias at the
/// chain's root. Returns true if rewritten.
bool rewriteDesignateChain(hlfir::DesignateOp leaf, const llvm::StringMap<mlir::Value>& leafBase,
                           const llvm::DenseMap<mlir::Value, AliasPrefix>* aliasPrefixes = nullptr) {
  if (aliasPrefixes && rewriteSectionedAliasLeaf(leaf, leafBase, *aliasPrefixes)) return true;

  llvm::SmallVector<mlir::Value, 4> intermediateIndices;
  std::string path = walkDesignateChain(leaf, intermediateIndices);

  // Prepend the alias prefix of the declare the chain bottoms out at.
  if (aliasPrefixes) {
    hlfir::DesignateOp cur = leaf;
    for (int i = 0; i < kFlattenMaxDepth && cur; ++i) {
      auto memref = cur.getMemref();
      auto nextDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memref.getDefiningOp());
      if (!nextDg) {
        auto pit = aliasPrefixes->find(memref);
        if (pit != aliasPrefixes->end()) {
          const auto& pref = pit->second;
          std::string joined = llvm::join(pref.path, "_");
          if (!path.empty()) {
            if (!joined.empty()) joined += "_";
            joined += path;
          }
          path = std::move(joined);
          llvm::SmallVector<mlir::Value, 4> merged(pref.indices.begin(), pref.indices.end());
          merged.append(intermediateIndices.begin(), intermediateIndices.end());
          intermediateIndices = std::move(merged);
        }
        break;
      }
      cur = nextDg;
    }
  }

  if (path.empty()) return false;
  auto it = leafBase.find(path);
  if (it == leafBase.end()) return false;
  auto newBase = it->second;
  // Leaf-only indices: clone, so triplets, shape and complex_part survive.
  if (intermediateIndices.empty()) {
    if (leaf.getIndices().empty() && !leaf.getComplexPartAttr()) {
      leaf.getResult().replaceAllUsesWith(newBase);
      leaf.erase();
      return true;
    }
    mlir::OpBuilder rb(leaf);
    auto* clone = rb.clone(*leaf.getOperation());
    clone->setOperand(0, newBase);
    clone->removeAttr("component");
    leaf.getResult().replaceAllUsesWith(clone->getResult(0));
    leaf.erase();
    return true;
  }

  // Intermediate indices: build a designate with the merged indices. A sectioned leaf is not handled here.
  if (hasTriplet(leaf)) return false;

  // A whole-array member (``p%pprog(i)%w``) needs a section over the member dims to keep its rank.
  mlir::OpBuilder rb(leaf);
  auto loc = leaf.getLoc();
  if (leaf.getIndices().empty()) {
    if (auto memberSeqTy = mlir::dyn_cast<fir::SequenceType>(fir::unwrapRefType(leaf.getResult().getType()))) {
      if (llvm::is_contained(memberSeqTy.getShape(), fir::SequenceType::getUnknownExtent())) return false;
      llvm::SmallVector<mlir::Value, 8> sliceIndices(intermediateIndices.begin(), intermediateIndices.end());
      llvm::SmallVector<bool, 4> isTriplet(intermediateIndices.size(), false);
      appendFullDims(rb, loc, memberSeqTy.getShape(), sliceIndices, isTriplet);
      auto newOp = createDesignate(rb, loc, leaf.getResult().getType(), newBase, sliceIndices, isTriplet,
                                   leaf.getShape(), /*component=*/{}, /*componentShape=*/{}, leaf.getComplexPartAttr());
      leaf.getResult().replaceAllUsesWith(newOp.getResult());
      leaf.erase();
      return true;
    }
  }

  llvm::SmallVector<mlir::Value, 6> merged(intermediateIndices.begin(), intermediateIndices.end());
  for (auto v : leaf.getIndices()) merged.push_back(v);
  llvm::SmallVector<bool, 6> const elements(merged.size(), false);
  auto newOp = createDesignate(rb, loc, leaf.getResult().getType(), newBase, merged, elements, /*shape=*/{},
                               /*component=*/{}, /*componentShape=*/{}, leaf.getComplexPartAttr());
  leaf.getResult().replaceAllUsesWith(newOp.getResult());
  leaf.erase();
  return true;
}

/// The prefix ``other`` buries if its memref chain leads back to ``decl``. Sections on the way are not supported.
std::optional<AliasPrefix> traceAliasPrefixToDecl(hlfir::DeclareOp other, hlfir::DeclareOp decl) {
  llvm::SmallVector<std::string, 4> pathRev;
  llvm::SmallVector<llvm::SmallVector<mlir::Value, 4>, 4> indexGroupsRev;
  mlir::Value mr = other.getMemref();
  for (int i = 0; i < kFlattenMaxDepth && mr; ++i) {
    auto* d = mr.getDefiningOp();
    if (!d) return std::nullopt;
    if (auto outer = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
      if (outer == decl) {
        AliasPrefix info;
        for (auto it = pathRev.rbegin(); it != pathRev.rend(); ++it) info.path.push_back(*it);
        for (auto it = indexGroupsRev.rbegin(); it != indexGroupsRev.rend(); ++it)
          info.indices.append(it->begin(), it->end());
        return info;
      }
      mr = outer.getMemref();
      continue;
    }
    if (auto cv = mlir::dyn_cast<fir::ConvertOp>(d)) {
      mr = cv.getValue();
      continue;
    }
    if (auto eb = mlir::dyn_cast<fir::EmboxOp>(d)) {
      mr = eb.getMemref();
      continue;
    }
    // An alias may read through a load of the parent's box and a rebox (CLASS and POINTER dummies).
    if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
      mr = ld.getMemref();
      continue;
    }
    if (auto rb = mlir::dyn_cast<fir::ReboxOp>(d)) {
      mr = rb.getBox();
      continue;
    }
    if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
      if (auto comp = dg.getComponentAttr()) pathRev.push_back(comp.getValue().str());
      if (hasTriplet(dg)) return std::nullopt;
      llvm::SmallVector<mlir::Value, 4> these(dg.getIndices().begin(), dg.getIndices().end());
      indexGroupsRev.push_back(std::move(these));
      mr = dg.getMemref();
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

/// Rewrite every designate chain rooted at ``decl`` or an inlined-callee alias of it onto ``leafBase``.
void rewriteChainsRootedAt(hlfir::DeclareOp decl, const llvm::StringMap<mlir::Value>& leafBase) {
  auto func = decl->getParentOfType<mlir::func::FuncOp>();
  if (!func) return;

  llvm::DenseSet<mlir::Value> equivalentRoots;
  llvm::DenseMap<mlir::Value, AliasPrefix> aliasPrefixes;
  equivalentRoots.insert(decl.getResult(0));
  equivalentRoots.insert(decl.getResult(1));
  func.walk([&](hlfir::DeclareOp other) {
    if (other == decl) return;
    if (auto info = traceAliasPrefixToDecl(other, decl)) {
      equivalentRoots.insert(other.getResult(0));
      equivalentRoots.insert(other.getResult(1));
      if (!info->path.empty()) {
        aliasPrefixes[other.getResult(0)] = *info;
        aliasPrefixes[other.getResult(1)] = *info;
      }
    }
  });

  // Rewrite from each chain's leaf (a designate no other designate uses), else the inner part of a chain is lost.
  llvm::SmallVector<hlfir::DesignateOp, 16> chainLeaves;
  func.walk([&](hlfir::DesignateOp dg) {
    bool hasDesignateUser = false;
    for (auto* u : dg.getResult().getUsers())
      if (mlir::isa<hlfir::DesignateOp>(u)) {
        hasDesignateUser = true;
        break;
      }
    if (hasDesignateUser) return;
    // Load and rebox occur on direct reads of an allocatable or CLASS struct.
    mlir::Value v = dg.getMemref();
    for (int i = 0; i < kFlattenMaxDepth && v; ++i) {
      if (equivalentRoots.contains(v)) {
        chainLeaves.push_back(dg);
        return;
      }
      auto* def = v.getDefiningOp();
      if (!def) break;
      if (auto dg2 = mlir::dyn_cast<hlfir::DesignateOp>(def)) {
        v = dg2.getMemref();
        continue;
      }
      if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
        v = ld.getMemref();
        continue;
      }
      if (auto rb = mlir::dyn_cast<fir::ReboxOp>(def)) {
        v = rb.getBox();
        continue;
      }
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        v = cv.getValue();
        continue;
      }
      break;
    }
  });
  // Stamp nested members' lower bounds on the companions while the chains still carry them.
  for (auto dg : chainLeaves) {
    llvm::SmallVector<mlir::Value, 4> ignored;
    std::string const key = walkDesignateChain(dg, ignored);
    if (key.empty()) continue;
    auto it = leafBase.find(key);
    if (it == leafBase.end()) continue;
    auto lbs = collectChainLowerBounds(dg);
    if (lbs.empty()) continue;
    if (llvm::all_of(lbs, [](const std::string& s) { return s == "1"; })) continue;
    if (auto companion = it->second.getDefiningOp<hlfir::DeclareOp>()) setLbHint(companion, lbs);
  }

  for (auto dg : chainLeaves) rewriteDesignateChain(dg, leafBase, &aliasPrefixes);
}

/// Stamp the record dims' lower bounds (``arr(-2:1)``) of ``records`` on a companion, else they default to 1 and every
/// record index shifts.
void stampOuterLowerBounds(hlfir::DeclareOp records, size_t rank, hlfir::DeclareOp companion) {
  std::vector<std::string> lbs;
  auto* sdef = records.getShape() ? records.getShape().getDefiningOp() : nullptr;
  if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(sdef)) {
    auto ops = ss->getOperands();
    for (size_t k = 0; k < rank && 2 * k < ops.size(); ++k) lbs.push_back(renderLowerBound(ops[2 * k]));
  } else if (auto sf = mlir::dyn_cast_or_null<fir::ShiftOp>(sdef)) {
    auto ops = sf->getOperands();
    for (size_t k = 0; k < rank && k < ops.size(); ++k) lbs.push_back(renderLowerBound(ops[k]));
  } else if (mlir::isa_and_nonnull<fir::ShapeOp>(sdef)) {
    // HLFIR uses a plain ``fir.shape`` only when every lb is 1.
    lbs.assign(rank, "1");
  } else {
    // Deferred-shape box: the bounds live in the descriptor, the caller binds them.
    lbs.assign(rank, "?");
  }
  if (llvm::all_of(lbs, [](const std::string& s) { return s == "1"; })) return;
  setLbHint(companion, lbs);
}

/// Append ``dg``'s subscripts, keeping triplet structure (three operands, one ``true`` flag).
void appendDesignateSubscripts(hlfir::DesignateOp dg, llvm::SmallVectorImpl<mlir::Value>& outIdx,
                               llvm::SmallVectorImpl<bool>& outTrip) {
  auto idx = dg.getIndices();
  auto tripAttr = dg.getIsTripletAttr();
  if (!tripAttr) {
    for (auto v : idx) {
      outIdx.push_back(v);
      outTrip.push_back(false);
    }
    return;
  }
  unsigned o = 0;
  for (bool const t : tripAttr.asArrayRef()) {
    outIdx.push_back(idx[o++]);
    if (t) {
      outIdx.push_back(idx[o++]);
      outIdx.push_back(idx[o++]);
    }
    outTrip.push_back(t);
  }
}

/// Merge a member designate's component-shape lower bounds into the companion's ``lb_hint`` from dim ``at``.
/// Without it a shifted member (``k(-3:5)``) falls back to 1.
void mergeMemberLowerBounds(hlfir::DeclareOp flatDecl, hlfir::DesignateOp memberDg, size_t at) {
  if (!flatDecl) return;
  auto const si = classifyShapeOperand(hlfir_bridge::componentBoundsShape(memberDg));
  if (si.kind == ShapeOperandInfo::None) return;
  std::vector<std::string> memberLbs;
  if (si.kind == ShapeOperandInfo::Shape) {
    memberLbs.assign(si.rank, "1");
  } else {
    for (auto lbv : si.lbs) memberLbs.push_back(renderLowerBound(lbv));
  }
  // Default member bounds still extend an existing record-only hint; skipping them leaves the member dims unknown.
  if (!flatDecl->hasAttr(hlfir_bridge::kLbHintAttr) &&
      llvm::all_of(memberLbs, [](const std::string& s) { return s == "1"; }))
    return;
  std::vector<std::string> lbs;
  if (auto hint = flatDecl->getAttrOfType<mlir::ArrayAttr>(hlfir_bridge::kLbHintAttr))
    for (auto a : hint) lbs.push_back(mlir::cast<mlir::StringAttr>(a).str());
  if (lbs.size() < at + memberLbs.size()) lbs.resize(at + memberLbs.size(), "1");
  for (size_t k = 0; k < memberLbs.size(); ++k) lbs[at + k] = memberLbs[k];
  setLbHint(flatDecl, lbs);
}

/// Replace ``parentDg`` (``A(i)``) plus the member designate ``dg`` by one designate over the companion.
void mergeIntoCompanion(hlfir::DesignateOp parentDg, hlfir::DesignateOp dg, mlir::Value newBase) {
  mlir::OpBuilder rb(dg);
  llvm::SmallVector<mlir::Value, 12> indices;
  llvm::SmallVector<bool, 6> triplets;
  appendDesignateSubscripts(parentDg, indices, triplets);
  appendDesignateSubscripts(dg, indices, triplets);
  // A sectioned access yields an array and needs ``is_triplet`` and the result ``shape``.
  auto newOp = createDesignate(rb, dg.getLoc(), dg.getResult().getType(), newBase, indices, triplets,
                               llvm::is_contained(triplets, true) ? dg.getShape() : mlir::Value{}, /*component=*/{},
                               /*componentShape=*/{}, dg.getComplexPartAttr());
  mergeMemberLowerBounds(newBase.getDefiningOp<hlfir::DeclareOp>(), dg, designateRank(parentDg));
  dg.getResult().replaceAllUsesWith(newOp.getResult());
  dg.erase();
  if (parentDg.getResult().use_empty()) parentDg.erase();
}

/// Erases the users of ``v`` that only compute unused values.
void eraseDeadUsers(mlir::Value v) {
  llvm::SmallSetVector<mlir::Operation*, 4> const users(v.getUsers().begin(), v.getUsers().end());
  for (auto* u : users) {
    for (auto result : u->getResults()) eraseDeadUsers(result);
    if (u->getNumResults() && u->use_empty() && (mlir::isMemoryEffectFree(u) || mlir::isa<fir::LoadOp>(u))) u->erase();
  }
}

/// Redirect a member designate onto its per-member companion.
///
/// :returns: false, with an error, for a use that would lose the element index.
bool rewriteDesignate(hlfir::DesignateOp dg, const llvm::StringMap<mlir::Value>& memberBase,
                      const llvm::StringSet<>& concatMembers = {}) {
  auto compAttr = dg.getComponentAttr();
  if (!compAttr) return true;

  auto it = memberBase.find(compAttr.getValue());
  if (it == memberBase.end()) return true;
  auto newBase = it->second;

  // The indexed element access on an array of struct the member is selected from, if any.
  auto parentDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(dg.getMemref().getDefiningOp());
  if (parentDg && (parentDg.getComponentAttr() || parentDg.getIndices().empty())) parentDg = {};

  // Concat case (``s(N)%w(M)``): merge the outer indices with the member indices.
  if (parentDg && concatMembers.contains(compAttr.getValue())) {
    if (!dg.getIndices().empty()) {
      mergeIntoCompanion(parentDg, dg, newBase);
      return true;
    }
    // Whole member ``A(i)%w``: section ``A_w(i, 1:M:1, ...)``.
    auto memberSeqTy = mlir::dyn_cast<fir::SequenceType>(fir::unwrapRefType(dg.getResult().getType()));
    if (!memberSeqTy) {
      // A descriptor, so an allocatable member used whole: the element index has nowhere to go.
      eraseDeadUsers(dg.getResult());
      if (!dg.getResult().use_empty()) {
        dg.emitError() << "hlfir-flatten-structs: whole use of the allocatable member '" << compAttr.getValue()
                       << "' of one element of an array of records is unsupported: the element's length is unknown, "
                          "so access its elements";
        return false;
      }
      dg.erase();
      if (parentDg.getResult().use_empty()) parentDg.erase();
      return true;
    }
    // No static triplet bounds for a dynamic member: leave the access alone.
    if (llvm::is_contained(memberSeqTy.getShape(), fir::SequenceType::getUnknownExtent())) return true;
    mlir::OpBuilder rb(dg);
    llvm::SmallVector<mlir::Value, 8> sliceIndices;
    llvm::SmallVector<bool, 4> isTriplet;
    appendDesignateSubscripts(parentDg, sliceIndices, isTriplet);
    appendFullDims(rb, dg.getLoc(), memberSeqTy.getShape(), sliceIndices, isTriplet);
    auto newOp = createDesignate(rb, dg.getLoc(), dg.getResult().getType(), newBase, sliceIndices, isTriplet,
                                 dg.getShape(), /*component=*/{}, /*componentShape=*/{}, dg.getComplexPartAttr());
    mergeMemberLowerBounds(newBase.getDefiningOp<hlfir::DeclareOp>(), dg, designateRank(parentDg));
    dg.getResult().replaceAllUsesWith(newOp.getResult());
    dg.erase();
    if (parentDg.getResult().use_empty()) parentDg.erase();
    return true;
  }

  if (dg.getIndices().empty()) {
    // Scalar ``X(i)%m`` is ``X_m(i)``: the bare companion would drop the index. Only when the companion's rank matches
    // the parent's (not for the packed aos_alloc form). A runtime-sized companion is a box, so peel it too.
    if (parentDg) {
      mlir::Type compInner = fir::unwrapRefType(newBase.getType());
      if (auto box = mlir::dyn_cast<fir::BaseBoxType>(compInner)) compInner = box.getEleTy();
      auto compSeq = mlir::dyn_cast<fir::SequenceType>(compInner);
      if (compSeq && compSeq.getShape().size() == designateRank(parentDg)) {
        mergeIntoCompanion(parentDg, dg, newBase);
        return true;
      }
    }
    mergeMemberLowerBounds(newBase.getDefiningOp<hlfir::DeclareOp>(), dg, 0);
    // ``%re`` / ``%im`` keeps a designate of its own, on the companion.
    mlir::Value whole = newBase;
    if (dg.getComplexPartAttr()) {
      mlir::OpBuilder rb(dg);
      whole = createDesignate(rb, dg.getLoc(), dg.getResult().getType(), newBase, /*indices=*/{}, /*triplets=*/{},
                              dg.getShape(), /*component=*/{}, /*componentShape=*/{}, dg.getComplexPartAttr());
    }
    dg.getResult().replaceAllUsesWith(whole);
    dg.erase();
    return true;
  }

  mlir::OpBuilder rb(dg);
  auto* clone = rb.clone(*dg.getOperation());
  clone->setOperand(0, newBase);
  clone->removeAttr("component");
  mergeMemberLowerBounds(newBase.getDefiningOp<hlfir::DeclareOp>(), dg, 0);
  dg.getResult().replaceAllUsesWith(clone->getResult(0));
  dg.erase();
  return true;
}

// ---------------------------------------------------------------------------
// Component default initialisation
// ---------------------------------------------------------------------------

/// The initialiser of one component: a constant value, or the dense attribute of its global.
struct ComponentDefault {
  mlir::Value value;
  mlir::Attribute dense;
  fir::GlobalOp table;  // the global holding ``dense``
};

/// The default of the component at ``path`` below ``rec``, nullopt for none. A pointer or allocatable component
/// starts disassociated, which needs no value.
std::optional<ComponentDefault> componentDefault(mlir::ModuleOp module, fir::RecordType rec,
                                                 llvm::ArrayRef<std::string> path) {
  mlir::Type fieldTy = rec.getType(path.front());
  if (!fieldTy || mlir::isa<fir::BaseBoxType>(fieldTy)) return std::nullopt;
  if (auto info = module.lookupSymbol<fir::TypeInfoOp>(rec.getName()); info && !info.getComponentInfo().empty())
    for (auto comp : info.getComponentInfo().front().getOps<fir::DTComponentOp>()) {
      if (comp.getName() != path.front() || !comp.getInitValAttr()) continue;
      auto global = module.lookupSymbol<fir::GlobalOp>(comp.getInitValAttr().getValue());
      if (!global) return std::nullopt;
      ComponentDefault def;
      if (path.size() > 1)
        def.value = componentInitValue(global, path.drop_front());
      else if (auto dense = global.getInitVal()) {
        def.dense = *dense;
        def.table = global;
      } else
        def.value = globalInitValue(global);
      if (!def.dense && (!def.value || def.value.getDefiningOp<fir::UndefOp>())) return std::nullopt;
      return def;
    }
  // No initialiser on this component itself: the nested type's own defaults apply.
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(fieldTy)) fieldTy = seq.getEleTy();
  auto nested = mlir::dyn_cast<fir::RecordType>(fieldTy);
  if (!nested || path.size() == 1) return std::nullopt;
  return componentDefault(module, nested, path.drop_front());
}

/// A copy at ``b`` of the value ``v``, null when ``v`` is not built from constants alone.
mlir::Value cloneConstant(mlir::OpBuilder& b, mlir::Value v) {
  auto* def = v.getDefiningOp();
  if (!def || !mlir::isa<mlir::arith::ConstantOp, fir::ConvertOp, fir::UndefOp, fir::InsertValueOp>(def)) return {};
  mlir::IRMapping map;
  for (mlir::Value const operand : def->getOperands()) {
    mlir::Value const copy = cloneConstant(b, operand);
    if (!copy) return {};
    map.map(operand, copy);
  }
  return b.clone(*def, map)->getResult(0);
}

/// The one value every element of ``def`` holds, as a new ``eleTy`` constant at ``b``. Null when the elements differ.
mlir::Value uniformDefault(mlir::OpBuilder& b, mlir::Location loc, const ComponentDefault& def, mlir::Type eleTy) {
  mlir::Value value;
  if (def.dense) {
    auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(def.dense);
    if (!dense || !dense.isSplat() || !dense.getElementType().isIntOrFloat()) return {};
    value = b.create<mlir::arith::ConstantOp>(loc, mlir::cast<mlir::TypedAttr>(dense.getSplatValue<mlir::Attribute>()));
  } else {
    mlir::Value source = def.value;
    if (auto range = source.getDefiningOp<fir::InsertOnRangeOp>()) {
      auto seq = mlir::cast<fir::SequenceType>(range.getType());
      llvm::SmallVector<llvm::APInt, 8> const bounds(range.getCoor().getValues<llvm::APInt>());
      for (size_t dim = 0; dim < seq.getShape().size(); ++dim)
        if (bounds[2 * dim].getSExtValue() != 0 || bounds[(2 * dim) + 1].getSExtValue() != seq.getShape()[dim] - 1)
          return {};
      source = range.getVal();
    }
    if (mlir::isa<fir::SequenceType>(source.getType())) return {};
    value = cloneConstant(b, source);
  }
  if (value && value.getType() != eleTy) value = b.create<fir::ConvertOp>(loc, eleTy, value);
  return value;
}

/// ``global``, a component's initialiser table, declared at ``b`` as flang declares a PARAMETER array.
mlir::Value declareTable(mlir::OpBuilder& b, mlir::Location loc, fir::GlobalOp global) {
  auto addr = b.create<fir::AddrOfOp>(loc, fir::ReferenceType::get(global.getType()), global.getSymbol()).getResult();
  auto flags = fir::FortranVariableFlagsAttr::get(b.getContext(), fir::FortranVariableFlagsEnum::parameter);
  mlir::Value const shape = emitStaticShape(b, loc, mlir::cast<fir::SequenceType>(global.getType()).getShape());
  // The bridge drops flang's ``.di.`` names, so the table is declared as a PARAMETER of the type's scope. The scope is
  // part of the name too: two scopes may each have a type ``t``.
  auto const [scope, component] = global.getSymName().split("E.di.");
  std::string name = (scope.drop_front(2) + "_" + component).str();
  std::replace(name.begin(), name.end(), '.', '_');
  return hlfir_bridge::createDeclare(b, loc, addr.getType(), addr.getType(), addr, shape, {},
                                     b.getStringAttr(scope + "EC_default_" + name), flags)
      .getResult(0);
}

/// Assign every leaf's declared default to its whole companion at ``b``. ``unseen``: nothing else uses the record, so
/// a companion nothing uses needs none. A companion of an array of records holds one row per record, so only an array
/// default with equal elements can be broadcast; the companion of a single record has the member's shape and takes any
/// table. False, with an error, otherwise.
bool assignDefaults(mlir::OpBuilder& b, mlir::Location loc, mlir::ModuleOp module, fir::RecordType rec,
                    llvm::ArrayRef<CompanionLeaf> leaves, bool unseen = false) {
  for (auto& leaf : leaves) {
    auto def = componentDefault(module, rec, leaf.path);
    if (!def || (unseen && leaf.base.getDefiningOp()->use_empty())) continue;
    mlir::Value value = uniformDefault(b, loc, *def, memberElementType(leaf.base.getType()));
    if (!value && def->table && fir::unwrapRefType(leaf.base.getType()) == def->table.getType())
      value = declareTable(b, loc, def->table);
    if (!value) {
      mlir::emitError(loc) << "hlfir-flatten-structs: the default of component '" << llvm::join(leaf.path, "%")
                           << "' of type '" << rec.getName()
                           << "' has differing elements, which is unsupported: assign it in the kernel";
      return false;
    }
    b.create<hlfir::AssignOp>(loc, value, leaf.base);
  }
  return true;
}

bool isInitializeCall(fir::CallOp call) {
  auto callee = call.getCallee();
  return callee && callee->getRootReference().getValue() == "_FortranAInitialize" && !call.getArgs().empty();
}

/// The default initialisations of the record ``decl``: flang's ``fir.copy`` from ``<type>.DerivedInit`` for a scalar,
/// a ``_FortranAInitialize`` call for an array.
llvm::SmallVector<mlir::Operation*, 2> initialisationsOf(hlfir::DeclareOp decl) {
  llvm::SmallVector<mlir::Operation*, 2> out;
  llvm::SmallVector<mlir::Value, 8> work(decl->result_begin(), decl->result_end());
  llvm::SmallPtrSet<mlir::Operation*, 8> seen;
  while (!work.empty()) {
    mlir::Value const v = work.pop_back_val();
    for (auto* u : v.getUsers()) {
      if (!seen.insert(u).second) continue;
      if (auto copy = mlir::dyn_cast<fir::CopyOp>(u)) {
        auto addr = copy.getSource().getDefiningOp<fir::AddrOfOp>();
        if (copy.getDestination() == v && addr &&
            addr.getSymbol().getRootReference().getValue().ends_with(".DerivedInit"))
          out.push_back(copy);
      } else if (auto call = mlir::dyn_cast<fir::CallOp>(u)) {
        if (isInitializeCall(call)) out.push_back(call);
      } else if (mlir::isa<fir::EmboxOp, fir::ReboxOp, fir::ConvertOp>(u)) {
        work.push_back(u->getResult(0));
      } else if (auto alias = mlir::dyn_cast<hlfir::DeclareOp>(u); alias && alias.getMemref() == v) {
        // The ``INTENT(OUT)`` dummy of an inlined callee.
        work.append(alias->result_begin(), alias->result_end());
      }
    }
  }
  return out;
}

/// The companions of the members of ``rec`` that ``memberBase`` holds.
llvm::SmallVector<CompanionLeaf, 8> companionsOf(fir::RecordType rec, const llvm::StringMap<mlir::Value>& memberBase) {
  llvm::SmallVector<CompanionLeaf, 8> out;
  for (auto& pair : rec.getTypeList())
    if (auto it = memberBase.find(pair.first); it != memberBase.end()) out.push_back({{pair.first}, it->second});
  return out;
}

/// Whether nothing but ``inits`` uses ``v``, through the boxing and aliases that feed them.
bool onlyInitialised(mlir::Value v, llvm::ArrayRef<mlir::Operation*> inits) {
  return llvm::all_of(v.getUsers(), [&](mlir::Operation* u) {
    if (llvm::is_contained(inits, u)) return true;
    return mlir::isa<fir::EmboxOp, fir::ReboxOp, fir::ConvertOp, hlfir::DeclareOp>(u) &&
           llvm::all_of(u->getResults(), [&](mlir::Value r) { return onlyInitialised(r, inits); });
  });
}

/// Move the default initialisation of ``decl`` onto the companions that replaced its members.
bool seedDefaults(hlfir::DeclareOp decl, fir::RecordType rec, llvm::ArrayRef<CompanionLeaf> leaves) {
  if (leaves.empty()) return true;
  // The nested rewrite leaves the intermediate record designates (``q%c``) dead.
  for (auto res : decl->getResults())
    for (auto* u : llvm::make_early_inc_range(res.getUsers()))
      if (mlir::isa<hlfir::DesignateOp>(u) && u->use_empty()) u->erase();
  auto module = decl->getParentOfType<mlir::ModuleOp>();
  auto const inits = initialisationsOf(decl);
  bool const unseen = !decl.getDummyScope() &&
                      mlir::isa_and_nonnull<fir::AllocaOp, fir::AllocMemOp>(decl.getMemref().getDefiningOp()) &&
                      llvm::all_of(decl->getResults(), [&](mlir::Value r) { return onlyInitialised(r, inits); });
  for (auto* init : inits) {
    mlir::OpBuilder b(init);
    if (!assignDefaults(b, init->getLoc(), module, rec, leaves, unseen)) return false;
    mlir::Value source = init->getOperand(0);
    mlir::Value defaults;  // the ``.DerivedInit`` address the copy reads
    if (auto copy = mlir::dyn_cast<fir::CopyOp>(init)) {
      source = copy.getDestination();
      defaults = copy.getSource();
    }
    init->erase();
    if (defaults && defaults.use_empty()) defaults.getDefiningOp()->erase();
    // Drop the now dead boxing and aliases of the variable.
    while (source) {
      auto* def = source.getDefiningOp();
      if (!def || def == decl.getOperation() || !def->use_empty() ||
          !mlir::isa<fir::EmboxOp, fir::ReboxOp, fir::ConvertOp, hlfir::DeclareOp>(def))
        break;
      source = def->getOperand(0);
      def->erase();
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Pointer associations of locals
// ---------------------------------------------------------------------------

/// Whether ``ref`` is the descriptor of a POINTER.
bool isPointerDescriptorRef(mlir::Type ref) {
  auto outer = mlir::dyn_cast<fir::ReferenceType>(ref);
  auto box = outer ? mlir::dyn_cast<fir::BaseBoxType>(outer.getEleTy()) : fir::BaseBoxType();
  return box && mlir::isa<fir::PointerType>(box.getEleTy());
}

/// Whether ``store`` disassociates its pointer, as ``NULLIFY``, ``=> null()`` and the default initialisation do.
bool storesNullBox(fir::StoreOp store) {
  auto embox = store.getValue().getDefiningOp<fir::EmboxOp>();
  return embox && embox.getMemref().getDefiningOp<fir::ZeroOp>();
}

/// Whether a pointer associated with the record ``decl``, an element or a section of it as a whole is associated with
/// another target too. The builder follows one association for every access through a pointer, so after the split it
/// would read one record's members for the other.
bool sharesPointerWithAnotherTarget(mlir::func::FuncOp func, hlfir::DeclareOp decl) {
  llvm::SmallVector<fir::StoreOp, 2> associations;
  llvm::SmallVector<mlir::Value, 8> work(decl->result_begin(), decl->result_end());
  llvm::SmallPtrSet<mlir::Operation*, 8> seen;
  while (!work.empty()) {
    mlir::Value const v = work.pop_back_val();
    for (auto* u : v.getUsers()) {
      if (auto store = mlir::dyn_cast<fir::StoreOp>(u)) {
        if (store.getValue() == v && isPointerDescriptorRef(store.getMemref().getType())) associations.push_back(store);
        continue;
      }
      auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u);
      bool const passesOn =
          (dg && !dg.getComponentAttr()) || mlir::isa<fir::EmboxOp, fir::ReboxOp, fir::ConvertOp, hlfir::DeclareOp>(u);
      if (passesOn && seen.insert(u).second) work.append(u->result_begin(), u->result_end());
    }
  }
  return llvm::any_of(associations, [&](fir::StoreOp association) {
    std::vector<std::string> path;
    mlir::Value const root = memberChainRoot(association.getMemref(), &path);
    mlir::Value const target = peelBoxReinterpret(association.getValue());
    mlir::WalkResult const found = func.walk([&](fir::StoreOp other) {
      std::vector<std::string> otherPath;
      if (storesNullBox(other) || memberChainRoot(other.getMemref(), &otherPath) != root || otherPath != path ||
          peelBoxReinterpret(other.getValue()) == target)
        return mlir::WalkResult::advance();
      return mlir::WalkResult::interrupt();
    });
    return found.wasInterrupted();
  });
}

/// Whether a POINTER component on the member chain down to ``box`` is associated somewhere in ``func``.
bool throughAssociatedPointerMember(mlir::func::FuncOp func, mlir::Value box) {
  std::vector<std::string> path;
  mlir::Value const root = memberChainRoot(box, &path);
  for (auto hop = box.getDefiningOp<hlfir::DesignateOp>(); hop && hop.getComponentAttr();
       hop = hop.getMemref().getDefiningOp<hlfir::DesignateOp>()) {
    if (!isPointerDescriptorRef(hop.getResult().getType())) continue;
    std::vector<std::string> hopPath;
    memberChainRoot(hop.getResult(), &hopPath);
    mlir::WalkResult const found = func.walk([&](fir::StoreOp store) {
      std::vector<std::string> storePath;
      if (memberChainRoot(store.getMemref(), &storePath) != root || storePath != hopPath)
        return mlir::WalkResult::advance();
      return storesNullBox(store) ? mlir::WalkResult::advance() : mlir::WalkResult::interrupt();
    });
    if (found.wasInterrupted()) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

struct FlattenStructsPass : public mlir::PassWrapper<FlattenStructsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FlattenStructsPass)

  /// Only run the array-of-records dummy splits, so that ``hlfir-marshal-external-structs`` sees the new struct
  /// dummies. The later full run finds them already split.
  bool splitOnly = false;

  llvm::StringRef getArgument() const final { return splitOnly ? "hlfir-split-aor-dummies" : "hlfir-flatten-structs"; }
  llvm::StringRef getDescription() const final {
    if (splitOnly)
      return "Run only the alloc-array-of-records dummy splits "
             "(splitMultiDimAoRScalarMembers + splitDoubleBufferMembers); "
             "skip the scalar-struct flatten.  Pre-stage for marshal-"
             "external-structs.";
    return "Flatten derived types with flat members into per-member "
           "companions (AoS -> SoA), rewriting struct-typed dummy "
           "arguments, renaming the function, and splitting local "
           "allocations.";
  }

  /// Collected FlattenEntry dicts  --  stamped on the module at the end
  /// of ``runOnOperation`` as the ``hlfir.flatten_plan`` attribute.
  llvm::SmallVector<mlir::Attribute, 4> planEntries;

  void runOnOperation() override {
    planEntries.clear();
    getOperation().walk([this](mlir::func::FuncOp f) { flattenFunc(f); });

    // Entries the array-of-records split stamped on its companion declares (see ``splitMultiDimAoRScalarMembers``).
    // Several functions can carry the same companion, so keep one entry per flat name or the bindings declare it
    // twice.
    llvm::DenseSet<mlir::Attribute> seenAorFlat;
    getOperation().walk([&](hlfir::DeclareOp d) {
      auto e = d->getAttrOfType<mlir::DictionaryAttr>("hlfir_bridge.aor_flat_entry");
      if (!e) return;
      mlir::Attribute key = e;
      if (auto recipe = e.getAs<mlir::DictionaryAttr>("recipe"))
        if (auto flatNames = recipe.getAs<mlir::ArrayAttr>("flat_names"))
          if (!flatNames.empty()) key = flatNames[0];
      if (seenAorFlat.insert(key).second) planEntries.push_back(e);
    });

    if (planEntries.empty()) return;

    // Read back by the bridge to rebuild the Python FlattenPlan.
    auto* ctx = getOperation().getContext();
    mlir::Builder b(ctx);
    auto entries = b.getArrayAttr(planEntries);
    auto plan = b.getDictionaryAttr({b.getNamedAttr("entries", entries)});
    getOperation()->setAttr("hlfir.flatten_plan", plan);
  }

  /// The SDFG dtype of ``memTy``'s element. An element type without one fails the pass.
  std::string recipeDtype(mlir::Type memTy, mlir::Location loc) {
    mlir::Type const elem = memberElementType(memTy);
    std::string dtype = dtypeName(elem);
    if (dtype.empty()) {
      mlir::emitError(loc) << "hlfir-flatten-structs: no SDFG dtype for element type " << elem
                           << " (an ALLOCATABLE or POINTER member below an array of derived type is unsupported)";
      signalPassFailure();
    }
    return dtype;
  }

  /// Append one entry per member of a split struct dummy (the jagged form has no plan entry). Separate entries keep
  /// each member's own dtype. ``excludeMembers`` are covered by ``recordAosAllocEntry``.
  void recordStructArgEntry(hlfir::DeclareOp argDecl, fir::RecordType rec, llvm::StringRef intentStr,
                            bool outerIsArray = false, llvm::ArrayRef<int64_t> outerShape = {},
                            const llvm::StringSet<>& excludeMembers = {}) {
    auto* ctx = argDecl.getContext();
    mlir::Builder b(ctx);

    // The flat companions are named after ``outerName``. A double-buffer dummy (``p_prog_nnow``) is no Fortran
    // variable, so the bindings read from the source path it stands for (``p%prog(nnow)``).
    std::string const outerName = demangleVarName(argDecl.getUniqName());
    std::string sourceBase = outerName;
    if (auto srcAttr = argDecl->getAttrOfType<mlir::StringAttr>("hlfir_bridge.dbuf_source"))
      sourceBase = srcAttr.getValue().str();
    std::string const outerType = typeToString(argDecl.getResult(0).getType());

    // For an array of struct the outer dims precede the member dims: ``A($i1)%w($i2, $i3)``.
    unsigned const outerRank = outerIsArray ? static_cast<unsigned>(outerShape.size()) : 0U;

    for (auto& pair : rec.getTypeList()) {
      llvm::StringRef const memName = pair.first;
      if (excludeMembers.contains(memName)) continue;
      mlir::Type const memTy = pair.second;
      unsigned const memRank = memberRank(memTy);
      std::string const flat = (outerName + "_" + memName).str();
      std::string const read = sourceBase + placeholderSubscript(1, outerRank) + "%" + memName.str() +
                               placeholderSubscript(outerRank + 1, memRank);

      llvm::SmallVector<mlir::Attribute, 4> shapeExprs;
      appendSizeExprs(b, sourceBase, outerRank, shapeExprs);
      appendSizeExprs(b, firstElement(sourceBase, outerRank) + "%" + memName.str(), memRank, shapeExprs);

      // Zero-copy alias only for a rank-0 struct. For an array of struct the memory is member-first while the
      // companion is member-last, so aliasing would transpose the data: deep-copy.
      planEntries.push_back(flattenEntry(ctx, flat, read, outerRank + memRank, shapeExprs,
                                         /*aliasable=*/outerRank == 0, recipeDtype(memTy, argDecl.getLoc()),
                                         sourceBase + "%" + memName.str(), outerType, intentStr));
    }
  }

  /// One entry per leaf of a nested struct dummy, each aliasing its own ``%`` path (``st%a%v``). A leaf below a
  /// static array of records is no contiguous section (``st%recs%x``), so it is copied record by record.
  void recordNestedStructArgEntry(hlfir::DeclareOp argDecl, fir::RecordType rec, llvm::ArrayRef<FlatLeaf> leaves,
                                  llvm::StringRef intentStr) {
    auto* ctx = argDecl.getContext();
    mlir::Builder b(ctx);
    std::string const outerName = demangleVarName(argDecl.getUniqName());
    std::string const outerType = typeToString(argDecl.getResult(0).getType());

    for (auto& leaf : leaves) {
      std::string const flat = outerName + "_" + llvm::join(leaf.path, "_");
      int const leafRank = memberRank(leaf.leafTy);
      std::string const dotted = outerName + "%" + llvm::join(leaf.path, "%");
      // ``read`` subscripts each record array on the path, ``first`` names its first record for the size queries.
      std::string read = outerName;
      std::string first = outerName;
      llvm::SmallVector<mlir::Attribute, 4> shapeExprs;
      unsigned recordRank = 0;
      fir::RecordType level = rec;
      for (size_t i = 0; i < leaf.path.size(); ++i) {
        read += "%" + leaf.path[i];
        first += "%" + leaf.path[i];
        if (i + 1 == leaf.path.size()) break;
        mlir::Type const hop = level.getType(leaf.path[i]);
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(hop)) {
          auto const hopRank = static_cast<unsigned>(seq.getShape().size());
          appendSizeExprs(b, first, hopRank, shapeExprs);
          // The kernel counts each dim from its declared lower bound, so the copy does too.
          std::string subscripts;
          for (unsigned k = 0; k < hopRank; ++k)
            subscripts += (k ? ", lbound(" : "(lbound(") + read + ", " + std::to_string(k + 1) + ") + $i" +
                          std::to_string(recordRank + k + 1) + " - 1";
          read += subscripts + ")";
          first = firstElement(first, hopRank);
          recordRank += hopRank;
          level = mlir::cast<fir::RecordType>(seq.getEleTy());
        } else {
          level = mlir::cast<fir::RecordType>(hop);
        }
      }
      appendSizeExprs(b, first, leafRank - recordRank, shapeExprs);
      read += placeholderSubscript(recordRank + 1, leafRank - recordRank);
      planEntries.push_back(flattenEntry(ctx, flat, read, leafRank, shapeExprs, /*aliasable=*/recordRank == 0,
                                         recipeDtype(leaf.leafTy, argDecl.getLoc()), dotted, outerType, intentStr));
    }
  }

  /// Entry for an allocatable member of an array of struct: the bindings pad to the largest per-instance size
  /// ``cap_<base>_<member>`` and pack a ``(N, cap)`` buffer. An accessed member is 1-D.
  void recordAosAllocEntry(hlfir::DeclareOp argDecl, fir::RecordType rec, llvm::StringRef memName,
                           llvm::StringRef intentStr, llvm::ArrayRef<int64_t> outerShape) {
    auto* ctx = argDecl.getContext();
    mlir::Builder b(ctx);

    std::string const outerName = demangleVarName(argDecl.getUniqName());
    mlir::Type const memTy = rec.getType(memName);
    std::string const flatName = outerName + "_" + memName.str();
    std::string const capName = "cap_" + flatName;
    auto const outerRank = static_cast<unsigned>(outerShape.size());
    std::string const read =
        outerName + placeholderSubscript(1, outerRank) + "%" + memName.str() + placeholderSubscript(outerRank + 1, 1);

    // The bindings' pack-in loop computes the cap symbol itself.
    llvm::SmallVector<mlir::Attribute, 2> shapeExprs;
    appendSizeExprs(b, outerName, outerRank, shapeExprs);
    shapeExprs.push_back(b.getStringAttr(capName));

    planEntries.push_back(flattenEntry(ctx, flatName, read, outerRank + 1, shapeExprs, /*aliasable=*/false,
                                       recipeDtype(memTy, argDecl.getLoc()), outerName,
                                       typeToString(argDecl.getResult(0).getType()), intentStr, capName));
  }

  // -------------------------------------------------------------------
  // Function-level orchestration
  // -------------------------------------------------------------------

  /// Runs ``flattenRaggedAosMember`` on every allocatable member allocated per element of an array of records that
  /// lives in a module variable or behind an ALLOCATABLE local, once per array.
  static void flattenRaggedMembersOfIndirectArrays(mlir::func::FuncOp func) {
    llvm::SmallVector<hlfir::DeclareOp, 8> arrays;
    llvm::DenseSet<const void*> seen;
    func.walk([&](hlfir::DeclareOp decl) {
      mlir::Operation* root = decl.getMemref().getDefiningOp();
      const void* key = nullptr;
      if (auto global = mlir::dyn_cast_or_null<fir::AddrOfOp>(root)) {
        key = global.getSymbol().getAsOpaquePointer();
      } else if (auto local = mlir::dyn_cast_or_null<fir::AllocaOp>(root);
                 local && mlir::isa<fir::BaseBoxType>(local.getInType())) {
        key = local.getOperation();
      }
      bool outerIsArray = false;
      llvm::SmallVector<int64_t, 4> outerShape;
      if (key && peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape) && outerIsArray &&
          seen.insert(key).second)
        arrays.push_back(decl);
    });
    for (hlfir::DeclareOp decl : arrays) {
      bool outerIsArray = false;
      llvm::SmallVector<int64_t, 4> outerShape;
      auto rec = peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape);
      bool flattened = false;
      for (auto& [memName, memTy] : rec.getTypeList())
        if (isAllocatableArrayMember(memTy) && raggedAosMemberFlattenable(decl, memName)) {
          flattenRaggedAosMember(decl, memName, decl.getUniqName().str() + "_" + memName);
          flattened = true;
        }
      if (flattened) dropUnusedRecordArray(decl);
    }
  }

  void flattenFunc(mlir::func::FuncOp func) {
    if (func.isExternal()) return;
    // Callees are already inlined. Leftover private siblings would add phantom dummies to the plan.
    if (func.isPrivate()) return;

    // Step 0: per-leaf struct assigns, before the declares are rewritten. Not in split-only mode: running it twice
    // can leave designates the inter-pass verifier rejects.
    if (!splitOnly) decomposeStructAssigns(func);

    // Step 0.1: ragged members of allocatable or module arrays of records (local arrays: ``splitLocal``).
    if (!splitOnly) flattenRaggedMembersOfIndirectArrays(func);

    // Step 0.4: split array-of-records members with scalar inner members (dummy-rooted).
    bool const splitMD = splitMultiDimAoRScalarMembers(func);
    // Local-rooted counterparts: allocated ones, then never-allocated ones. Report what neither handled.
    splitLocalAoRScalarMembers(func);
    splitLocalNoAllocAoRMembers(func);
    diagnoseLocalAoRScalarInnerMembers(func);

    // Step 0.5: double-buffer split, before Step 1 sees the new dummies.
    bool const splitArgs = splitDoubleBufferMembers(func);

    if (splitOnly) {
      // Update the function type for the new block arguments, but leave the ``_soa`` rename to the full run.
      if (splitMD || splitArgs) {
        auto& block = func.front();
        auto newInputs = llvm::to_vector(block.getArgumentTypes());
        func.setType(mlir::FunctionType::get(func.getContext(), newInputs, func.getFunctionType().getResults()));
      }
      return;
    }

    // Step 1: struct-typed dummy arguments.
    bool const rewroteArgs = planAndReplaceStructArgs(func);

    if (splitMD || splitArgs || rewroteArgs) {
      auto& block = func.front();
      auto newInputs = llvm::to_vector(block.getArgumentTypes());
      func.setType(mlir::FunctionType::get(func.getContext(), newInputs, func.getFunctionType().getResults()));
      mlir::SymbolTable::setSymbolName(func, (func.getName() + "_soa").str());
    }

    // Step 2: local allocations of struct types.
    llvm::SmallVector<hlfir::DeclareOp, 8> work;
    func.walk([&](hlfir::DeclareOp d) {
      if (!isLocallyFlattenable(d)) {
        diagnoseRaggedLocals(d);
        diagnoseUnsplitRuntimeRecords(d);
      } else if (sharesPointerWithAnotherTarget(func, d)) {
        d.emitError()
            << "hlfir-flatten-structs: a pointer is associated with the local record '"
            << demangleVarName(d.getUniqName())
            << "' and with another target, which is unsupported: every access through it would read one of them";
        signalPassFailure();
      } else {
        work.push_back(d);
      }
    });
    for (auto d : work)
      if (!splitLocal(d)) signalPassFailure();

    diagnoseLostDefaults(func);
  }

  /// The builder drops ``_FortranAInitialize``, so a value default still behind one of them would be lost.
  void diagnoseLostDefaults(mlir::func::FuncOp func) {
    auto module = func->getParentOfType<mlir::ModuleOp>();
    func.walk([&](fir::CallOp call) {
      auto callee = call.getCallee();
      if (!callee || call.getArgs().empty()) return;
      llvm::StringRef const name = callee->getRootReference().getValue();
      // ``ALLOCATE(s)`` of a scalar record applies its defaults inside the runtime call, which the builder drops.
      bool const allocates = name == "_FortranAAllocatableAllocate" || name == "_FortranAPointerAllocate";
      if (!allocates && !isInitializeCall(call)) return;
      mlir::Value const boxed = peelFirConverts(call.getArgs()[0]);
      mlir::Type type = unwrapFIRWrappers(boxed.getType());
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(type)) {
        if (allocates) return;  // arrays of records get their defaults where they are split
        type = seq.getEleTy();
      }
      auto rec = mlir::dyn_cast<fir::RecordType>(type);
      if (!rec) return;
      llvm::SmallVector<FlatLeaf, 8> leaves;
      collectFlatLeaves(rec, leaves, /*outerShape=*/{}, /*partial=*/true);
      for (auto& leaf : leaves) {
        if (!componentDefault(module, rec, leaf.path)) continue;
        std::string variable = "?";
        mlir::Value root = boxed;
        if (auto embox = root.getDefiningOp<fir::EmboxOp>()) root = embox.getMemref();
        if (auto decl = root.getDefiningOp<hlfir::DeclareOp>())
          variable = demangleVarName(decl.getUniqName());
        else if (auto member = root.getDefiningOp<hlfir::DesignateOp>(); member && member.getComponentAttr())
          variable = member.getComponentAttr().getValue().str();
        call.emitError() << "hlfir-flatten-structs: the default of component '" << llvm::join(leaf.path, "%")
                         << "' of variable '" << variable << "' (type '" << rec.getName() << "') is not applied"
                         << (allocates ? " by ALLOCATE of a scalar record" : ": the record could not be flattened")
                         << (allocates ? ". Remove the default and assign the component in the kernel"
                                       : ". Assign the component in the kernel");
        signalPassFailure();
        return;
      }
    });
  }

  /// Split every whole-struct ``hlfir.assign`` into per-leaf assigns. Array-of-struct copies are not supported.
  static void decomposeStructAssigns(mlir::func::FuncOp func) {
    llvm::SmallVector<hlfir::AssignOp, 16> targets;
    func.walk([&](hlfir::AssignOp op) {
      auto src = op.getRhs();
      auto dst = op.getLhs();
      bool const srcIsRec = mlir::isa<fir::RecordType>(unwrapFIRWrappers(src.getType()));
      bool const dstIsRec = mlir::isa<fir::RecordType>(unwrapFIRWrappers(dst.getType()));
      if (srcIsRec || dstIsRec) targets.push_back(op);
    });
    for (auto op : targets) decomposeStructAssign(op);
  }

  static void decomposeStructAssign(hlfir::AssignOp op) {
    auto src = op.getRhs();
    auto dst = op.getLhs();

    bool outerIsArray = false;
    llvm::SmallVector<int64_t, 4> outerShape;
    auto rec = peelToRecord(dst.getType(), outerIsArray, outerShape);
    if (!rec) {
      // Try src side instead.
      rec = peelToRecord(src.getType(), outerIsArray, outerShape);
      if (!rec) return;
    }
    // An AoS copy would need a loop around the leaf assigns. Left for downstream gates to flag.
    if (outerIsArray) return;

    llvm::SmallVector<FlatLeaf, 8> leaves;
    if (!collectFlatLeaves(rec, leaves)) return;

    mlir::OpBuilder b(op);
    auto loc = op.getLoc();

    // The designate chain over ``base`` along ``leaf.path``.
    auto buildLeafDesignate = [&](mlir::Value base, const FlatLeaf& leaf) -> mlir::Value {
      mlir::Value cur = base;
      for (auto& component : leaf.path) {
        auto curRec = mlir::dyn_cast<fir::RecordType>(unwrapFIRWrappers(cur.getType()));
        if (!curRec) return {};
        mlir::Type const fieldTy = curRec.getType(component);
        if (!fieldTy) return {};
        auto refFieldTy = fir::ReferenceType::get(fieldTy);
        auto componentAttr = mlir::StringAttr::get(b.getContext(), component);
        // The verifier requires a shape for an array result.
        mlir::Value fieldShape;
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(fieldTy)) {
          auto exts = staticArrayExtents(seq);
          if (exts.empty()) return {};
          fieldShape = emitStaticShape(b, loc, exts);
        }
        cur = createDesignate(b, loc, refFieldTy, cur, /*indices=*/{}, /*triplets=*/{}, fieldShape, componentAttr,
                              fieldShape)
                  .getResult();
      }
      return cur;
    };

    for (auto& leaf : leaves) {
      mlir::Value const lhsLeaf = buildLeafDesignate(dst, leaf);
      mlir::Value const rhsLeaf = buildLeafDesignate(src, leaf);
      if (!lhsLeaf || !rhsLeaf) {
        // Unresolved component: keep the assign for downstream gates to flag.
        return;
      }
      // Scalar assigns take a value RHS, the shape extract_ast recognises.
      mlir::Value rhsValue = rhsLeaf;
      if (isSimpleScalar(leaf.leafTy)) {
        rhsValue = b.create<fir::LoadOp>(loc, rhsLeaf).getResult();
      }
      b.create<hlfir::AssignOp>(loc, rhsValue, lhsLeaf);
    }
    op.erase();
  }

  /// Split a dummy-rooted allocatable / pointer array of records with flat inner members, accessed as
  /// ``<chain>(<idx>...)%<inner>`` (ICON ``primal_normal_cell(i,j,k)%v1``), into one assumed-shape companion dummy
  /// ``<base>[_<path>]_<inner>`` per inner member. The bindings gather from and scatter to the AoS.
  ///
  /// :param func: the function whose dummies to split.
  /// :returns: true if a companion was inserted.
  bool splitMultiDimAoRScalarMembers(mlir::func::FuncOp func) {
    auto& block = func.front();
    auto* ctx = func.getContext();

    // Declare result #0 -> demangled base name and declare.
    llvm::DenseMap<mlir::Value, std::pair<std::string, hlfir::DeclareOp>> argDecls;
    for (auto arg : block.getArguments())
      if (auto argDecl = argumentDeclare(arg))
        argDecls.try_emplace(argDecl.getResult(0), demangleVarName(argDecl.getUniqName()), argDecl);
    if (argDecls.empty()) return false;

    // After inlining, an access roots at the callee's alias of the block-arg declare.
    auto dummyOf = [&](mlir::Value v) {
      while (!argDecls.contains(v)) {
        auto adcl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(v.getDefiningOp());
        if (!adcl) break;
        v = adcl.getMemref();
      }
      return v;
    };

    // Key: (root, access-order member path, inner-member name).
    struct Key {
      void* root;
      std::vector<std::string> path;
      std::string inner;
      bool operator<(const Key& o) const {
        if (root != o.root) return root < o.root;
        if (path != o.path) return path < o.path;
        return inner < o.inner;
      }
    };
    struct Site {
      hlfir::DesignateOp innerDg;  // the inner-member designate to replace
      hlfir::DesignateOp elemDg;   // the multi-dim element designate
    };
    std::map<Key, llvm::SmallVector<Site, 4>> sites;
    llvm::SmallPtrSet<mlir::Operation*, 32> deadOps;
    // Track per-Key inner-member scalar type (must be uniform across sites).
    std::map<Key, mlir::Type> innerScalarTy;

    func.walk([&](hlfir::DesignateOp innerDg) {
      // Inner-member designate on an element designate on a loaded box.
      auto innerComp = innerDg.getComponentAttr();
      if (!innerComp) return;
      if (!innerDg.getIndices().empty()) return;
      auto innerName = innerComp.getValue().str();

      auto elemDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(innerDg.getMemref().getDefiningOp());
      if (!elemDg) return;
      if (elemDg.getComponentAttr()) return;
      if (elemDg.getIndices().empty()) return;

      auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(elemDg.getMemref().getDefiningOp());
      if (!ld) return;

      std::vector<std::string> path;
      llvm::SmallPtrSet<mlir::Operation*, 8> chainDead;
      chainDead.insert(ld);
      chainDead.insert(elemDg);
      // ``innerDg`` must not be in ``chainDead``: the rewrite loop erases it and the dead sweep would touch freed
      // memory.
      mlir::Value v = memberChainRoot(ld.getMemref(), &path, &chainDead);
      v = dummyOf(v);
      auto it = argDecls.find(v);
      if (it == argDecls.end()) return;

      auto refTy = mlir::dyn_cast<fir::ReferenceType>(elemDg.getResult().getType());
      if (!refTy) return;
      auto elemRec = mlir::dyn_cast<fir::RecordType>(refTy.getEleTy());
      if (!elemRec) return;

      // Every member must be flat. Others belong to other passes (e.g. ``LiftAllocArrayOfRecords``).
      if (!isStaticFlatRecord(elemRec)) return;
      mlir::Type const matchedInnerTy = elemRec.getType(innerName);
      if (!matchedInnerTy) return;

      Key key;
      key.root = v.getAsOpaquePointer();
      key.path = std::move(path);
      key.inner = innerName;

      sites[key].push_back({innerDg, elemDg});
      innerScalarTy[key] = matchedInnerTy;
      deadOps.insert(chainDead.begin(), chainDead.end());
    });
    if (sites.empty()) return false;

    bool changed = false;
    for (auto& kv : sites) {
      auto root = mlir::Value::getFromOpaquePointer(kv.first.root);
      auto rootIt = argDecls.find(root);
      if (rootIt == argDecls.end()) continue;
      auto& [demangledBase, argDecl] = rootIt->second;
      auto innerTy = innerScalarTy[kv.first];

      unsigned const outerRank = kv.second[0].elemDg.getIndices().size();

      // Assumed-shape companion. A static-array leaf adds its extents as trailing dims.
      llvm::SmallVector<int64_t, 4> dynShape(outerRank, fir::SequenceType::getUnknownExtent());
      mlir::Type leafEleTy = innerTy;
      if (auto memSeq = mlir::dyn_cast<fir::SequenceType>(innerTy)) {
        for (auto d : memSeq.getShape()) dynShape.push_back(d);
        leafEleTy = memSeq.getEleTy();
      }
      auto arrTy = fir::SequenceType::get(dynShape, leafEleTy);
      auto heapTy = fir::HeapType::get(arrTy);
      auto boxTy = fir::BoxType::get(heapTy);
      auto refBoxTy = fir::ReferenceType::get(boxTy);

      mlir::OpBuilder b(argDecl);
      b.setInsertionPointAfter(argDecl);
      unsigned const newIdx = block.getNumArguments();
      block.insertArgument(newIdx, refBoxTy, argDecl.getLoc());
      auto newArg = block.getArgument(newIdx);

      std::string name = demangledBase;
      for (auto& p : kv.first.path) name += "_" + p;
      name += "_" + kv.first.inner;

      mlir::NamedAttrList attrs;
      attrs.append("uniq_name", mlir::StringAttr::get(ctx, name));
      attrs.append("fortran_attrs",
                   fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::allocatable));
      attrs.append(declareSegments(b, /*hasShape=*/false));
      auto decl = b.create<hlfir::DeclareOp>(argDecl.getLoc(), mlir::TypeRange{refBoxTy, refBoxTy},
                                             mlir::ValueRange{newArg}, attrs);

      // Without this entry the bindings have no data source and pass a zeroed size-1 array.
      {
        mlir::Builder pb(ctx);
        std::string aorPath = demangledBase;
        for (auto& seg : kv.first.path) aorPath += "%" + seg;
        unsigned const memRank = memberRank(innerTy);
        std::string const read = aorPath + placeholderSubscript(1, outerRank) + "%" + kv.first.inner +
                                 placeholderSubscript(outerRank + 1, memRank);
        llvm::SmallVector<mlir::Attribute, 4> shapeExprs;
        appendSizeExprs(pb, aorPath, outerRank, shapeExprs);
        appendSizeExprs(pb, firstElement(aorPath, outerRank) + "%" + kv.first.inner, memRank, shapeExprs);
        // Stamped on the declare, not pushed to ``planEntries``: this runs in the split pre-pass, and the full pass
        // rewrites the plan from scratch. ``runOnOperation`` collects the stamps.
        decl->setAttr(
            "hlfir_bridge.aor_flat_entry",
            flattenEntry(ctx, name, read, outerRank + memRank, shapeExprs, /*aliasable=*/false,
                         recipeDtype(innerTy, argDecl.getLoc()), aorPath + "%" + kv.first.inner,
                         typeToString(argDecl.getResult(0).getType()), extractIntent(argDecl.getFortranAttrs())));
      }

      // The record box goes away with the flattening, so its lower bounds are those of a leaf, which all leaves share.
      llvm::SmallVector<fir::BoxDimsOp, 4> boundReads;
      func.walk([&](fir::BoxDimsOp bd) {
        auto ld = bd.getVal().getDefiningOp<fir::LoadOp>();
        if (!ld) return;
        std::vector<std::string> path;
        mlir::Value const v = dummyOf(memberChainRoot(ld.getMemref(), &path));
        if (v == root && path == kv.first.path) boundReads.push_back(bd);
      });
      for (auto bd : boundReads) {
        mlir::OpBuilder bb(bd);
        if (!bd.getResult(0).use_empty()) {
          auto leafBox = bb.create<fir::LoadOp>(bd.getLoc(), decl.getResult(0));
          auto leafDims = bb.create<fir::BoxDimsOp>(bd.getLoc(), bd.getResult(0).getType(), bd.getResult(1).getType(),
                                                    bd.getResult(2).getType(), leafBox.getResult(), bd.getDim());
          bd.getResult(0).replaceAllUsesWith(leafDims.getResult(0));
        }
        if (bd->use_empty()) bd.erase();
      }

      for (auto& site : kv.second) {
        mlir::OpBuilder sb(site.innerDg);
        auto loc = site.innerDg.getLoc();
        auto loadedBox = sb.create<fir::LoadOp>(loc, decl.getResult(0));
        mlir::Value repl;
        if (auto memSeq = mlir::dyn_cast<fir::SequenceType>(innerTy)) {
          // Array leaf: the whole-member read is a trailing section of the companion.
          llvm::SmallVector<mlir::Value, 8> indices;
          llvm::SmallVector<bool, 4> trip;
          for (auto v : site.elemDg.getIndices()) {
            indices.push_back(toIndexValue(sb, loc, v));
            trip.push_back(false);
          }
          auto shapeDims = appendFullDims(sb, loc, memSeq.getShape(), indices, trip);
          auto shp = sb.create<fir::ShapeOp>(loc, mlir::ValueRange{shapeDims}).getResult();
          repl = createDesignate(sb, loc, site.innerDg.getResult().getType(), loadedBox.getResult(), indices, trip, shp)
                     .getResult();
        } else {
          auto elemRefTy = fir::ReferenceType::get(innerTy);
          llvm::SmallVector<mlir::Value, 4> const idxs(site.elemDg.getIndices().begin(),
                                                       site.elemDg.getIndices().end());
          auto newDg = sb.create<hlfir::DesignateOp>(loc, elemRefTy, loadedBox.getResult(),
                                                     /*indices=*/idxs,
                                                     /*typeparams=*/mlir::ValueRange{},
                                                     /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});
          repl = newDg.getResult();
        }
        site.innerDg.getResult().replaceAllUsesWith(repl);
        site.innerDg.erase();
      }
      changed = true;
    }
    for (auto* op : deadOps)
      if (op->use_empty()) op->erase();
    return changed;
  }

  /// Local-rooted counterpart of ``splitMultiDimAoRScalarMembers``: one local allocatable per scalar inner member,
  /// with inline ``allocmem`` / ``freemem`` sized from the ``SetBounds`` calls. The runtime calls on the derived-type
  /// element are dropped.
  ///
  /// :returns: true if a member was rewritten.
  bool splitLocalAoRScalarMembers(mlir::func::FuncOp func) {
    auto* ctx = func.getContext();
    auto idxTy = mlir::IndexType::get(ctx);
    auto i64Ty = mlir::IntegerType::get(ctx, 64);

    auto argDeclResults = argumentDeclareResults(func);

    // (root declare result, member path ending at the array member).
    using RPKey = std::pair<void*, std::vector<std::string>>;
    struct Site {
      hlfir::DesignateOp innerDg, elemDg;
    };
    struct PathInfo {
      hlfir::DeclareOp rootDecl;
      fir::RecordType elemRec;
      unsigned rank = 0;
      // inner member name -> (scalar type, access sites).
      std::map<std::string, std::pair<mlir::Type, llvm::SmallVector<Site, 8>>> members;
    };
    std::map<RPKey, PathInfo> byPath;

    func.walk([&](hlfir::DesignateOp innerDg) {
      auto innerComp = innerDg.getComponentAttr();
      if (!innerComp || !innerDg.getIndices().empty()) return;
      auto innerName = innerComp.getValue().str();
      auto elemDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(innerDg.getMemref().getDefiningOp());
      if (!elemDg || elemDg.getComponentAttr() || elemDg.getIndices().empty()) return;
      auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(elemDg.getMemref().getDefiningOp());
      if (!ld) return;
      std::vector<std::string> path;
      mlir::Value const v = memberChainRoot(ld.getMemref(), &path);
      if (argDeclResults.contains(v)) return;  // dummy case
      auto rootDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(v.getDefiningOp());
      if (!rootDecl || !mlir::isa_and_nonnull<fir::AllocaOp>(rootDecl.getMemref().getDefiningOp())) return;
      auto refTy = mlir::dyn_cast<fir::ReferenceType>(elemDg.getResult().getType());
      if (!refTy) return;
      auto elemRec = mlir::dyn_cast<fir::RecordType>(refTy.getEleTy());
      if (!elemRec) return;
      mlir::Type matchedTy;
      for (auto& p : elemRec.getTypeList()) {
        if (mlir::isa<fir::SequenceType, fir::BoxType, fir::ReferenceType, fir::HeapType, fir::PointerType,
                      fir::RecordType, fir::CharacterType>(p.second))
          return;  // not a pure-scalar element record
        if (p.first == innerName) matchedTy = p.second;
      }
      if (!matchedTy) return;
      RPKey const k{v.getAsOpaquePointer(), std::move(path)};
      auto& pi = byPath[k];
      pi.rootDecl = rootDecl;
      pi.elemRec = elemRec;
      pi.rank = elemDg.getIndices().size();
      auto& mem = pi.members[innerName];
      mem.first = matchedTy;
      mem.second.push_back({innerDg, elemDg});
    });
    if (byPath.empty()) return false;

    auto boxPathRoot = [&](mlir::Value boxOperand) -> RPKey {
      std::vector<std::string> p;
      mlir::Value const v = memberChainRoot(peelFirConverts(boxOperand), &p);
      return {v.getAsOpaquePointer(), p};
    };

    // Collect the SetBounds / Allocate / Deallocate runtime calls per path.
    struct RTCalls {
      // dim -> (lo, hi) i64 values from SetBounds.
      std::map<unsigned, std::pair<mlir::Value, mlir::Value>> bounds;
      fir::CallOp allocate, deallocate;
      llvm::SmallVector<fir::CallOp, 6> setBounds;
    };
    std::map<RPKey, RTCalls> rtByPath;
    func.walk([&](fir::CallOp call) {
      auto callee = call.getCallee();
      if (!callee) return;
      llvm::StringRef const name = callee->getRootReference().getValue();
      bool const isSB = name == "_FortranAAllocatableSetBounds";
      // Only the exact entry points modelled here: ``AllocateSource`` carries a source copy a bare allocmem would drop.
      bool const isAl = name == "_FortranAAllocatableAllocate";
      bool const isDe = name == "_FortranAAllocatableDeallocate";
      if (!isSB && !isAl && !isDe) return;
      if (call.getArgs().empty()) return;
      auto pr = boxPathRoot(call.getArgs()[0]);
      auto it = byPath.find(pr);
      if (it == byPath.end()) return;
      auto& rt = rtByPath[pr];
      if (isSB) {
        // SetBounds(box, dim_i32, lo_i64, hi_i64).
        if (call.getArgs().size() >= 4) {
          if (auto dimC = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(call.getArgs()[1].getDefiningOp())) {
            auto dimAttr = mlir::dyn_cast<mlir::IntegerAttr>(dimC.getValue());
            if (dimAttr) rt.bounds[dimAttr.getInt()] = {call.getArgs()[2], call.getArgs()[3]};
          }
        }
        rt.setBounds.push_back(call);
      } else if (isAl) {
        rt.allocate = call;
      } else {
        rt.deallocate = call;
      }
    });

    llvm::SmallPtrSet<mlir::Operation*, 32> deadOps;
    bool changed = false;

    for (auto& kv : byPath) {
      auto& pi = kv.second;
      auto rtIt = rtByPath.find(kv.first);
      if (rtIt == rtByPath.end() || !rtIt->second.allocate) continue;
      auto& rt = rtIt->second;
      unsigned const rank = pi.rank;
      // Need every dim's bounds to size the companions.
      bool haveAllBounds = rt.bounds.size() >= rank;
      for (unsigned d = 0; d < rank && haveAllBounds; ++d)
        if (!rt.bounds.count(d)) haveAllBounds = false;
      if (!haveAllBounds) continue;

      auto demangledBase = demangleVarName(pi.rootDecl.getUniqName());

      for (auto& m : pi.members) {
        const std::string& innerName = m.first;
        mlir::Type const innerTy = m.second.first;
        auto& siteList = m.second.second;

        llvm::SmallVector<int64_t, 4> const dynShape(rank, fir::SequenceType::getUnknownExtent());
        auto arrTy = fir::SequenceType::get(dynShape, innerTy);
        auto heapTy = fir::HeapType::get(arrTy);
        auto boxTy = fir::BoxType::get(heapTy);
        auto shapeTy = fir::ShapeType::get(ctx, rank);

        std::string name = demangledBase;
        for (auto& p : kv.first.second) name += "_" + p;
        name += "_" + innerName;
        // Carry the root's ``_QF<func>E`` prefix: extract_vars keys local-vs-argument off it.
        std::string const uniqName = scopePrefix(pi.rootDecl) + name;

        // (a) descriptor init right after the root declare.
        auto decl = createLocalAllocatable(pi.rootDecl, arrTy, uniqName);

        // (b) inline allocmem just before the original Allocate call.
        mlir::OpBuilder ab(rt.allocate);
        auto aloc = rt.allocate.getLoc();
        auto one64 = ab.create<mlir::arith::ConstantOp>(aloc, i64Ty, ab.getI64IntegerAttr(1));
        auto zeroIdx = ab.create<mlir::arith::ConstantOp>(aloc, idxTy, ab.getIndexAttr(0));
        llvm::SmallVector<mlir::Value, 4> extents;
        llvm::SmallVector<mlir::Value, 8> pairs;  // (lower bound, extent) per dim
        bool shifted = false;
        for (unsigned d = 0; d < rank; ++d) {
          auto [lo, hi] = rt.bounds[d];
          auto diff = ab.create<mlir::arith::SubIOp>(aloc, hi, lo);
          auto ext64 = ab.create<mlir::arith::AddIOp>(aloc, diff, one64);
          auto extIdx = ab.create<fir::ConvertOp>(aloc, idxTy, ext64);
          auto cmp = ab.create<mlir::arith::CmpIOp>(aloc, mlir::arith::CmpIPredicate::sgt, extIdx, zeroIdx);
          extents.push_back(ab.create<mlir::arith::SelectOp>(aloc, cmp, extIdx, zeroIdx));
          shifted |= traceConstInt(lo) != 1;
          pairs.append({ab.create<fir::ConvertOp>(aloc, idxTy, lo), extents.back()});
        }
        // The bridge finds an allocatable's storage by the allocmem named ``<uniq_name>.alloc``.
        std::string const allocName = uniqName + ".alloc";
        auto am = ab.create<fir::AllocMemOp>(aloc, arrTy, /*uniq_name=*/llvm::StringRef(allocName), mlir::ValueRange{},
                                             extents);
        am->setAttr("fir.must_be_heap", ab.getBoolAttr(true));
        mlir::Value shapeA;
        if (shifted)
          shapeA = ab.create<fir::ShapeShiftOp>(aloc, fir::ShapeShiftType::get(ctx, rank), pairs);
        else
          shapeA = ab.create<fir::ShapeOp>(aloc, shapeTy, extents);
        auto eboxA = ab.create<fir::EmboxOp>(aloc, boxTy, am, shapeA);
        ab.create<fir::StoreOp>(aloc, eboxA, decl.getResult(0));
        // ``ALLOCATE`` applies the component defaults.
        auto fresh = ab.create<fir::LoadOp>(aloc, decl.getResult(0));
        if (!assignDefaults(ab, aloc, func->getParentOfType<mlir::ModuleOp>(), pi.elemRec,
                            {CompanionLeaf{{innerName}, fresh}}))
          signalPassFailure();

        // (c) inline freemem before the Deallocate call, if any.
        if (rt.deallocate) {
          mlir::OpBuilder db(rt.deallocate);
          auto dloc = rt.deallocate.getLoc();
          auto ldBox = db.create<fir::LoadOp>(dloc, decl.getResult(0));
          auto heapVal = db.create<fir::BoxAddrOp>(dloc, heapTy, ldBox);
          db.create<fir::FreeMemOp>(dloc, heapVal);
        }

        // (d) redirect every access to the companion at the same indices.
        for (auto& site : siteList) {
          mlir::OpBuilder sb(site.innerDg);
          auto loadedBox = sb.create<fir::LoadOp>(site.innerDg.getLoc(), decl.getResult(0));
          auto elemRefTy = fir::ReferenceType::get(innerTy);
          llvm::SmallVector<mlir::Value, 4> const idxs(site.elemDg.getIndices().begin(),
                                                       site.elemDg.getIndices().end());
          auto newDg = sb.create<hlfir::DesignateOp>(site.innerDg.getLoc(), elemRefTy, loadedBox.getResult(), idxs,
                                                     /*typeparams=*/mlir::ValueRange{},
                                                     /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});
          site.innerDg.getResult().replaceAllUsesWith(newDg.getResult());
          deadOps.insert(site.innerDg);
          if (site.elemDg) deadOps.insert(site.elemDg);
        }
        changed = true;
      }

      for (auto sb : rt.setBounds) deadOps.insert(sb);
      deadOps.insert(rt.allocate);
      if (rt.deallocate) deadOps.insert(rt.deallocate);
    }

    if (!changed) return false;
    // ``allocate(stat=)`` may read the calls' status: feed it 0 (success) so they can be erased.
    for (auto* op : deadOps)
      for (auto res : op->getResults())
        if (!res.use_empty())
          if (auto it = mlir::dyn_cast<mlir::IntegerType>(res.getType())) {
            mlir::OpBuilder pb(op);
            res.replaceAllUsesWith(pb.create<mlir::arith::ConstantOp>(op->getLoc(), it, mlir::IntegerAttr::get(it, 0)));
          }
    for (auto* op : deadOps)
      if (op->use_empty()) op->erase();
    eraseDeadOps<hlfir::DesignateOp, fir::ConvertOp, fir::LoadOp, fir::EmboxOp, fir::ShapeOp, fir::ShapeShiftOp,
                 fir::ZeroOp>(func);
    return true;
  }

  /// Local-rooted array-of-records members that are never allocated (structural access only), with any flat leaf
  /// including pointer / allocatable arrays. Each becomes a local allocatable ``<root>_<path>_<member>`` of shape
  /// ``[record dims..., member dims...]`` with no ``allocmem``: the caller supplies the extents. A pointer /
  /// allocatable leaf has its box ``load`` replaced by a box section of the companion, so inlined aliases follow.
  ///
  /// :returns: true if a member was rewritten.
  bool splitLocalNoAllocAoRMembers(mlir::func::FuncOp func) {
    auto* ctx = func.getContext();
    auto idxTy = mlir::IndexType::get(ctx);

    auto argDeclResults = argumentDeclareResults(func);

    // (element type, extents) of a flat leaf, null otherwise. ``isBox`` marks a pointer / allocatable leaf.
    auto leafEle = [](mlir::Type t, llvm::SmallVectorImpl<int64_t>& dims, bool& isBox) -> mlir::Type {
      isBox = false;
      if (isSimpleScalar(t)) return t;
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
        if (!isSimpleScalar(seq.getEleTy())) return nullptr;
        for (auto d : seq.getShape())
          if (d == fir::SequenceType::getUnknownExtent())
            return nullptr;
          else
            dims.push_back(d);
        return seq.getEleTy();
      }
      if (auto box = mlir::dyn_cast<fir::BaseBoxType>(t)) {
        mlir::Type inner = box.getEleTy();
        if (auto h = mlir::dyn_cast<fir::HeapType>(inner))
          inner = h.getEleTy();
        else if (auto p = mlir::dyn_cast<fir::PointerType>(inner))
          inner = p.getEleTy();
        else
          return nullptr;
        isBox = true;
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(inner)) {
          if (!isSimpleScalar(seq.getEleTy())) return nullptr;
          for (auto d : seq.getShape()) dims.push_back(d);  // ? allowed
          return seq.getEleTy();
        }
        if (isSimpleScalar(inner)) return inner;
      }
      return nullptr;
    };

    using RPKey = std::pair<void*, std::vector<std::string>>;
    struct Site {
      hlfir::DesignateOp innerDg, elemDg;
    };
    struct PathInfo {
      hlfir::DeclareOp rootDecl;
      unsigned rank = 0;
      std::map<std::string, std::pair<mlir::Type, llvm::SmallVector<Site, 8>>> members;
    };
    std::map<RPKey, PathInfo> byPath;

    func.walk([&](hlfir::DesignateOp innerDg) {
      auto innerComp = innerDg.getComponentAttr();
      if (!innerComp || !innerDg.getIndices().empty()) return;
      auto innerName = innerComp.getValue().str();
      auto* mdef = innerDg.getMemref().getDefiningOp();
      hlfir::DesignateOp elemDg;  // null in the rank-0 scalar-struct case.
      fir::LoadOp ld;
      fir::RecordType elemRec;
      if (auto ed = mlir::dyn_cast_or_null<hlfir::DesignateOp>(mdef)) {
        // (a) element designate of an alloc-array-of-records.
        if (ed.getComponentAttr() || ed.getIndices().empty()) return;
        elemDg = ed;
        ld = mlir::dyn_cast_or_null<fir::LoadOp>(ed.getMemref().getDefiningOp());
        if (auto refTy = mlir::dyn_cast<fir::ReferenceType>(ed.getResult().getType()))
          elemRec = mlir::dyn_cast<fir::RecordType>(refTy.getEleTy());
      } else if (auto l = mlir::dyn_cast_or_null<fir::LoadOp>(mdef)) {
        // (b) direct load of a SCALAR allocatable / class struct box
        // (``class(t),allocatable :: p`` -> ``p%n``): rank 0, no element index.
        ld = l;
        elemRec = mlir::dyn_cast<fir::RecordType>(unwrapFIRWrappers(l.getResult().getType()));
      } else {
        return;
      }
      if (!ld || !elemRec) return;
      std::vector<std::string> path;
      mlir::Value const v = memberChainRoot(ld.getMemref(), &path);
      if (argDeclResults.contains(v)) return;  // dummy case
      auto rootDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(v.getDefiningOp());
      if (!rootDecl || !mlir::isa_and_nonnull<fir::AllocaOp>(rootDecl.getMemref().getDefiningOp())) return;
      // A POINTER root is a rebindable descriptor, not owned storage. A companion for it is never allocated, its
      // extents stay unbound and DaCe folds the reads to 0.0. Leave it to ``hlfir-rewrite-pointer-assigns``.
      if (auto attrs = rootDecl.getFortranAttrs())
        if (bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) return;
      // An associated POINTER member shares its target's storage, which a companion of its own would not.
      if (throughAssociatedPointerMember(func, ld.getMemref())) {
        innerDg.emitError() << "hlfir-flatten-structs: '" << demangleVarName(rootDecl.getUniqName()) << "%"
                            << llvm::join(path, "%") << "%" << innerName
                            << "' goes through an associated POINTER member of a local record, which is unsupported: "
                               "access the target directly";
        signalPassFailure();
        return;
      }
      // Only the accessed member needs to be a flat leaf.
      mlir::Type const matchedTy = elemRec.getType(innerName);
      llvm::SmallVector<int64_t, 4> probeDims;
      bool probeBox;
      if (!matchedTy || !leafEle(matchedTy, probeDims, probeBox)) return;
      RPKey const k{v.getAsOpaquePointer(), std::move(path)};
      auto& pi = byPath[k];
      pi.rootDecl = rootDecl;
      pi.rank = elemDg ? elemDg.getIndices().size() : 0;
      auto& mem = pi.members[innerName];
      mem.first = matchedTy;
      mem.second.push_back({innerDg, elemDg});
    });
    if (byPath.empty()) return false;

    llvm::SmallPtrSet<mlir::Operation*, 32> deadOps;
    bool changed = false;
    for (auto& kv : byPath) {
      auto& pi = kv.second;
      unsigned const rank = pi.rank;
      auto demangledBase = demangleVarName(pi.rootDecl.getUniqName());
      std::string const prefix = scopePrefix(pi.rootDecl);

      for (auto& m : pi.members) {
        const std::string& innerName = m.first;
        mlir::Type innerTy = m.second.first;
        auto& siteList = m.second.second;
        llvm::SmallVector<int64_t, 4> leafDims;
        bool leafIsBox = false;
        mlir::Type const leafEleTy = leafEle(innerTy, leafDims, leafIsBox);
        if (!leafEleTy) continue;
        // Allocated per element after all: ``flattenRaggedAosMember`` owns it.
        if (leafIsBox && llvm::any_of(siteList, [](const Site& site) {
              return llvm::any_of(site.innerDg->getUsers(),
                                  [](mlir::Operation* u) { return mlir::isa<fir::StoreOp>(u); });
            }))
          continue;

        // Scalar leaf of a rank-0 struct (``class(t), allocatable :: p`` then ``p%n``): a plain local.
        if (rank == 0 && leafDims.empty() && !leafIsBox) {
          std::string name0 = demangledBase;
          for (auto& p : kv.first.second) name0 += "_" + p;
          name0 += "_" + innerName;
          auto loc0 = pi.rootDecl.getLoc();
          mlir::OpBuilder b0(pi.rootDecl);
          b0.setInsertionPointAfter(pi.rootDecl);
          auto refEle = fir::ReferenceType::get(leafEleTy);
          auto sAlloca = b0.create<fir::AllocaOp>(loc0, leafEleTy);
          mlir::NamedAttrList attrs0;
          attrs0.append("uniq_name", mlir::StringAttr::get(ctx, prefix + name0));
          attrs0.append(declareSegments(b0, /*hasShape=*/false));
          auto sDecl =
              b0.create<hlfir::DeclareOp>(loc0, mlir::TypeRange{refEle, refEle}, mlir::ValueRange{sAlloca}, attrs0);
          for (auto& site : siteList) {
            site.innerDg.getResult().replaceAllUsesWith(sDecl.getResult(0));
            deadOps.insert(site.innerDg);
          }
          changed = true;
          continue;
        }

        // Companion shape: record dims (runtime) then leaf dims.
        llvm::SmallVector<int64_t, 6> compShape(rank, fir::SequenceType::getUnknownExtent());
        for (auto d : leafDims) compShape.push_back(d);
        auto arrTy = fir::SequenceType::get(compShape, leafEleTy);

        std::string name = demangledBase;
        for (auto& p : kv.first.second) name += "_" + p;
        name += "_" + innerName;
        auto decl = createLocalAllocatable(pi.rootDecl, arrTy, prefix + name);

        for (auto& site : siteList) {
          auto sloc = site.innerDg.getLoc();
          llvm::SmallVector<mlir::Value, 4> elemIdx;
          if (site.elemDg)  // null for a rank-0 scalar-struct member
            elemIdx.assign(site.elemDg.getIndices().begin(), site.elemDg.getIndices().end());
          if (!leafIsBox) {
            mlir::OpBuilder sb(site.innerDg);
            auto loadedBox = sb.create<fir::LoadOp>(sloc, decl.getResult(0));
            mlir::Value repl;
            if (auto memSeq = mlir::dyn_cast<fir::SequenceType>(innerTy)) {
              llvm::SmallVector<mlir::Value, 8> indices;
              llvm::SmallVector<bool, 4> trip;
              for (auto vv : elemIdx) {
                indices.push_back(toIndexValue(sb, sloc, vv));
                trip.push_back(false);
              }
              auto shapeDims = appendFullDims(sb, sloc, memSeq.getShape(), indices, trip);
              auto shp = sb.create<fir::ShapeOp>(sloc, mlir::ValueRange{shapeDims});
              repl = createDesignate(sb, sloc, site.innerDg.getResult().getType(), loadedBox.getResult(), indices, trip,
                                     shp)
                         .getResult();
            } else {
              auto elemRefTy = fir::ReferenceType::get(innerTy);
              repl = sb.create<hlfir::DesignateOp>(sloc, elemRefTy, loadedBox.getResult(), elemIdx, mlir::ValueRange{},
                                                   fir::FortranVariableFlagsAttr{})
                         .getResult();
            }
            site.innerDg.getResult().replaceAllUsesWith(repl);
            deadOps.insert(site.innerDg);
            if (site.elemDg) deadOps.insert(site.elemDg);
            changed = true;
            continue;
          }
          // Pointer / allocatable leaf: replace the box load by the element's slab of the companion.
          for (auto* u : llvm::to_vector(site.innerDg.getResult().getUsers())) {
            auto ldBox = mlir::dyn_cast<fir::LoadOp>(u);
            if (!ldBox) continue;
            mlir::OpBuilder sb(ldBox);
            auto loadedComp = sb.create<fir::LoadOp>(sloc, decl.getResult(0));
            llvm::SmallVector<mlir::Value, 8> indices;
            llvm::SmallVector<bool, 4> trip;
            for (auto vv : elemIdx) {
              indices.push_back(toIndexValue(sb, sloc, vv));
              trip.push_back(false);
            }
            auto c1 = sb.create<mlir::arith::ConstantOp>(sloc, idxTy, sb.getIndexAttr(1));
            llvm::SmallVector<mlir::Value, 2> shapeDims;
            for (unsigned d = 0; d < leafDims.size(); ++d) {
              auto cd = sb.create<mlir::arith::ConstantOp>(sloc, idxTy, sb.getIndexAttr(rank + d));
              auto bd = sb.create<fir::BoxDimsOp>(sloc, idxTy, idxTy, idxTy, loadedComp.getResult(), cd);
              indices.push_back(c1);
              indices.push_back(bd.getResult(1));  // extent
              indices.push_back(c1);
              trip.push_back(true);
              shapeDims.push_back(bd.getResult(1));
            }
            auto shp = sb.create<fir::ShapeOp>(sloc, mlir::ValueRange{shapeDims});
            // Typed as the loaded pointer box so users and aliases keep their type.
            auto sectionDg =
                createDesignate(sb, sloc, ldBox.getResult().getType(), loadedComp.getResult(), indices, trip, shp);
            ldBox.getResult().replaceAllUsesWith(sectionDg.getResult());
            deadOps.insert(ldBox);
          }
          deadOps.insert(site.innerDg);
          if (site.elemDg) deadOps.insert(site.elemDg);
          changed = true;
        }
      }
    }
    if (!changed) return false;
    for (auto* op : deadOps)
      if (op->use_empty()) op->erase();
    eraseDeadOps<hlfir::DesignateOp, fir::ConvertOp, fir::LoadOp>(func);
    return true;
  }

  /// Fail loudly on a local-rooted array of records with scalar inner members that
  /// ``splitLocalAoRScalarMembers`` could not rewrite: the emitter would otherwise die with an opaque ``KeyError``.
  void diagnoseLocalAoRScalarInnerMembers(mlir::func::FuncOp func) {
    auto argDeclResults = argumentDeclareResults(func);

    llvm::SmallVector<hlfir::DesignateOp, 4> hits;
    func.walk([&](hlfir::DesignateOp innerDg) {
      auto innerComp = innerDg.getComponentAttr();
      if (!innerComp) return;
      if (!innerDg.getIndices().empty()) return;
      auto elemDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(innerDg.getMemref().getDefiningOp());
      if (!elemDg) return;
      if (elemDg.getComponentAttr()) return;
      if (elemDg.getIndices().empty()) return;
      auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(elemDg.getMemref().getDefiningOp());
      if (!ld) return;
      mlir::Value const v = memberChainRoot(ld.getMemref());
      if (argDeclResults.contains(v)) return;  // dummy case
      auto rootDecl = mlir::dyn_cast_or_null<hlfir::DeclareOp>(v.getDefiningOp());
      if (!rootDecl) return;
      if (!mlir::isa_and_nonnull<fir::AllocaOp>(rootDecl.getMemref().getDefiningOp())) return;
      // A POINTER root is left to ``hlfir-rewrite-pointer-assigns``, which lowers it correctly.
      if (auto attrs = rootDecl.getFortranAttrs())
        if (bitEnumContainsAny(*attrs, fir::FortranVariableFlagsEnum::pointer)) return;
      auto refTy = mlir::dyn_cast<fir::ReferenceType>(elemDg.getResult().getType());
      if (!refTy) return;
      auto elemRec = mlir::dyn_cast<fir::RecordType>(refTy.getEleTy());
      if (!elemRec) return;
      for (auto& p : elemRec.getTypeList()) {
        mlir::Type const mt = p.second;
        if (mlir::isa<fir::SequenceType, fir::BoxType, fir::ReferenceType, fir::HeapType, fir::PointerType,
                      fir::RecordType>(mt))
          return;
      }
      hits.push_back(innerDg);
    });

    if (hits.empty()) return;

    // One location is enough to find the pattern.
    auto first = hits.front();
    first.emitError() << "hlfir-flatten-structs: LOCAL alloc-array-of-records with "
                      << "SCALAR inner members not yet supported.  "
                      << "Detected on inner-member designate of ``" << first.getComponentAttr().getValue()
                      << "``.  The dummy-case rewrite "
                      << "(``splitMultiDimAoRScalarMembers``) synthesises per-inner-"
                      << "member function-argument companions and relies on the "
                      << "caller-side bindings to marshal strided views; the local "
                      << "case additionally requires rewriting the synthesised "
                      << "``_FortranAAllocatable{SetBounds,Allocate,Deallocate}`` "
                      << "runtime calls to drive per-member companion allocations "
                      << "(different element types -> different strides, no shared "
                      << "heap).  "
                      << "TODO[project_alloc_array_of_records_scalar_inner]: extend "
                      << "splitMultiDimAoRScalarMembers to accept local-declare "
                      << "roots and rewrite the ``_FortranAAllocatable*`` runtime "
                      << "calls per-companion.  "
                      << "Workaround: hoist the local struct + its allocate/deallocate "
                      << "out to a caller (becomes the dummy case, which IS supported), "
                      << "or split the AoR field out of the struct into a top-level "
                      << "allocatable of the inner-member scalar type.";
    signalPassFailure();
  }

  /// Double-buffer split. A dummy-rooted allocatable / pointer array of records accessed as ``<chain>(<idx>)`` with
  /// two or more distinct named index variables (ICON time levels ``prog(nnow)`` / ``prog(nnew)``) becomes one
  /// record dummy ``<base>[_<path>]_<sym>`` per index, which the scalar-struct flatten then handles. The pattern is
  /// purely structural.
  ///
  /// Caller contract: at each call the caller binds every dummy to the element its index selects at that time, the
  /// selected elements are distinct, and the rotation stays in the driver. Any index that does not trace to a declared
  /// variable disables the whole function.
  ///
  /// :param func: the function whose dummies to split.
  /// :returns: true if a per-index dummy was inserted.
  bool splitDoubleBufferMembers(mlir::func::FuncOp func) {
    auto& block = func.front();
    auto* ctx = func.getContext();

    // Declare result #0 -> demangled base name and declare.
    llvm::DenseMap<mlir::Value, std::pair<std::string, hlfir::DeclareOp>> argDecls;
    for (auto arg : block.getArguments())
      if (auto argDecl = argumentDeclare(arg))
        argDecls.try_emplace(argDecl.getResult(0), demangleVarName(argDecl.getUniqName()), argDecl);
    if (argDecls.empty()) return false;

    // Follow ``hlfir-inline-all``'s (possibly nested) callee aliases back to the block-arg declare in ``argDecls``.
    auto resolveInlineAlias = [&argDecls](mlir::Value v) -> mlir::Value {
      for (int hop = 0; hop < limits::kAliasMemrefWalkDepth && v; ++hop) {
        if (argDecls.contains(v)) return v;
        auto dc = mlir::dyn_cast_or_null<hlfir::DeclareOp>(v.getDefiningOp());
        if (!dc) break;  // genuine non-alias root
        // An assumed-shape alias may re-declare either result.
        if (mlir::isa<mlir::BlockArgument>(dc.getMemref()) && argDecls.contains(dc.getResult(0)))
          return dc.getResult(0);
        v = dc.getMemref();
      }
      return {};
    };

    // The Fortran text of an index the bindings can bind a dummy to: a variable or a constant element of an array
    // (``nold(1)``). Empty for anything else, which would name no one element.
    auto bufferIndexExpr = [](mlir::Value idx) -> std::string {
      auto load = peelFirConverts(idx).getDefiningOp<fir::LoadOp>();
      if (!load) return {};
      auto dg = load.getMemref().getDefiningOp<hlfir::DesignateOp>();
      if (!dg || dg.getComponentAttr() || dg.getIndices().empty()) return traceToDecl(idx);
      std::string subs;
      for (auto sub : dg.getIndices()) {
        std::optional<int64_t> const c = traceConstInt(sub);
        if (!c) return {};
        subs += (subs.empty() ? "" : ", ") + std::to_string(*c);
      }
      std::string const base = traceToDecl(dg.getMemref());
      return base.empty() ? base : base + "(" + subs + ")";
    };

    // Key: (root, access-order member path, index expression).
    struct Key {
      void* root;
      std::vector<std::string> path;
      std::string expr;
      bool operator<(const Key& o) const {
        if (root != o.root) return root < o.root;
        if (path != o.path) return path < o.path;
        return expr < o.expr;
      }
    };
    // The index variable behind each expression: two distinct ones on a path make it a double buffer.
    std::map<std::string, std::string> symOf;
    // Paths also indexed by an expression that names no one element.
    std::map<std::pair<void*, std::vector<std::string>>, std::set<std::string>> opaque;
    std::map<Key, llvm::SmallVector<hlfir::DesignateOp, 4>> sites;
    llvm::SmallPtrSet<mlir::Operation*, 32> deadOps;
    // Base address (declared-variable memref) of each buffer-index symbol, for
    // the in-kernel-mutation reject below.
    std::map<std::string, mlir::Value> symAddr;
    bool bail = false;

    func.walk([&](hlfir::DesignateOp elemDg) {
      if (bail) return;
      if (elemDg.getComponentAttr()) return;        // member access, not subscript
      if (elemDg.getIndices().size() != 1) return;  // 1-D AoR only
      auto* defOp = elemDg.getMemref().getDefiningOp();
      auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(defOp);
      if (!ld) return;  // not a box-load -> not an alloc / ptr AoR access
      std::vector<std::string> path;
      llvm::SmallPtrSet<mlir::Operation*, 8> chainDead;
      chainDead.insert(ld);
      mlir::Value const v = resolveInlineAlias(memberChainRoot(ld.getMemref(), &path, &chainDead));
      if (!v) return;  // chain doesn't terminate at a func arg
      auto it = argDecls.find(v);
      if (it == argDecls.end()) return;  // chain doesn't terminate at a func arg
      auto refTy = mlir::dyn_cast<fir::ReferenceType>(elemDg.getResult().getType());
      if (!refTy || !mlir::isa<fir::RecordType>(refTy.getEleTy())) return;
      std::string sym = traceToDecl(elemDg.getIndices()[0]);
      if (sym.empty()) {
        bail = true;
        return;
      }
      // The index variable's address, to detect writes to it below.
      if (!symAddr.count(sym)) {
        mlir::Value const idxVal = peelFirConverts(elemDg.getIndices()[0]);
        if (auto ld = mlir::dyn_cast_or_null<fir::LoadOp>(idxVal.getDefiningOp())) {
          mlir::Value m = ld.getMemref();
          while (auto dg2 = mlir::dyn_cast_or_null<hlfir::DesignateOp>(m.getDefiningOp())) m = dg2.getMemref();
          symAddr[sym] = m;
        }
      }
      std::string expr = bufferIndexExpr(elemDg.getIndices()[0]);
      if (expr.empty()) {
        opaque[{v.getAsOpaquePointer(), std::move(path)}].insert(sym);
        return;
      }
      symOf[expr] = sym;
      Key key;
      key.root = v.getAsOpaquePointer();
      key.path = std::move(path);
      key.expr = std::move(expr);
      sites[std::move(key)].push_back(elemDg);
      deadOps.insert(chainDead.begin(), chainDead.end());
    });
    if (bail || sites.empty()) return false;

    // Only two or more index symbols on one (root, path) make a double buffer. One symbol is a plain AoS access
    // (``tabxx(ia)%box(ir)``), left to ``planAndReplaceStructArgs``.
    std::map<std::pair<void*, std::vector<std::string>>, std::set<std::string>> symsPerPath;
    for (auto& kv : sites) symsPerPath[{kv.first.root, kv.first.path}].insert(symOf[kv.first.expr]);
    for (auto& [path, syms] : opaque) {
      auto it = symsPerPath.find(path);
      if (it == symsPerPath.end()) continue;
      std::set<std::string> all = it->second;
      all.insert(syms.begin(), syms.end());
      if (all.size() < 2) continue;
      func.emitError("double-buffer time levels of `" + llvm::join(path.second, "%") +
                     "` are also indexed by an expression of `" + *syms.begin() +
                     "`: each time-level dummy is bound to one element, so index it by a variable or a constant "
                     "element of an index array");
      signalPassFailure();
      return false;
    }

    // Each dummy is bound to one element at call time, so an index reassigned inside the kernel (in-kernel swap)
    // would silently miscompile: reject it.
    std::function<bool(mlir::Value)> addressIsStored = [&](mlir::Value addr) -> bool {
      if (!addr) return false;
      for (auto* u : addr.getUsers()) {
        if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) {
          if (st.getMemref() == addr) return true;
        } else if (auto as = mlir::dyn_cast<hlfir::AssignOp>(u)) {
          if (as.getLhs() == addr) return true;
        } else if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
          if (dg.getMemref() == addr && addressIsStored(dg.getResult())) return true;
        }
      }
      return false;
    };
    for (auto& [path, syms] : symsPerPath) {
      if (syms.size() < 2) continue;  // not a double buffer -- regular AoR path
      for (auto& s : syms) {
        auto it = symAddr.find(s);
        if (it != symAddr.end() && addressIsStored(it->second)) {
          func.emitError("double-buffer time-level index `" + s +
                         "` is reassigned inside the kernel (an in-kernel swap "
                         "/ time-level "
                         "rotation): the static per-symbol buffer split binds "
                         "each lane to "
                         "one buffer at call time and cannot re-point it "
                         "mid-kernel.  Keep "
                         "the rotation (e.g. `swap(nnow, nnew)`) in the "
                         "driver, outside the "
                         "extracted kernel.");
          signalPassFailure();
          return false;
        }
      }
    }

    bool changed = false;
    for (auto& kv : sites) {
      auto root = mlir::Value::getFromOpaquePointer(kv.first.root);
      auto rootIt = argDecls.find(root);
      if (rootIt == argDecls.end()) continue;
      auto& symSet = symsPerPath[{kv.first.root, kv.first.path}];
      if (symSet.size() < 2) {
        continue;
      }
      auto& [demangledBase, argDecl] = rootIt->second;
      auto refTy = mlir::cast<fir::ReferenceType>(kv.second[0].getResult().getType());
      auto elemRec = mlir::cast<fir::RecordType>(refTy.getEleTy());
      auto refElem = fir::ReferenceType::get(elemRec);

      mlir::OpBuilder b(argDecl);
      b.setInsertionPointAfter(argDecl);
      unsigned const newIdx = block.getNumArguments();
      block.insertArgument(newIdx, refElem, argDecl.getLoc());
      auto newArg = block.getArgument(newIdx);

      // Named after the index variable, or after the whole expression where one array holds several (``n(1)``,
      // ``n(2)``).
      std::string const& expr = kv.first.expr;
      std::string suffix = symOf[expr];
      if (llvm::count_if(sites, [&](const auto& other) {
            return other.first.root == kv.first.root && other.first.path == kv.first.path &&
                   symOf[other.first.expr] == suffix;
          }) > 1) {
        suffix.clear();
        for (char const ch : expr)
          if (std::isalnum(static_cast<unsigned char>(ch)))
            suffix += ch;
          else if (!suffix.empty() && suffix.back() != '_')
            suffix += '_';
        while (!suffix.empty() && suffix.back() == '_') suffix.pop_back();
      }
      std::string name = demangledBase;
      for (auto& p : kv.first.path) name += "_" + p;
      name += "_" + suffix;

      // The caller-side source of this dummy is ``<base>%<path>(<idx>)``.
      std::string sourceExpr = demangledBase;
      for (size_t i = 0; i < kv.first.path.size(); ++i) {
        sourceExpr += "%" + kv.first.path[i];
        if (i + 1 == kv.first.path.size()) sourceExpr += "(" + expr + ")";
      }

      mlir::NamedAttrList attrs;
      attrs.append("uniq_name", mlir::StringAttr::get(ctx, name));
      attrs.append(declareSegments(b, /*hasShape=*/false));
      auto decl = b.create<hlfir::DeclareOp>(argDecl.getLoc(), mlir::TypeRange{refElem, refElem},
                                             mlir::ValueRange{newArg}, attrs);
      decl->setAttr("hlfir_bridge.dbuf_source", mlir::StringAttr::get(ctx, sourceExpr));

      for (auto elemDg : kv.second) elemDg.getResult().replaceAllUsesWith(decl.getResult(0));
      for (auto elemDg : kv.second) elemDg.erase();
      changed = true;
    }
    // So that the original dummy can be erased later.
    for (auto* op : deadOps)
      if (op->use_empty()) op->erase();
    return changed;
  }

  /// Returns true if any struct-typed dummy argument was rewritten.
  bool planAndReplaceStructArgs(mlir::func::FuncOp func) {
    auto& block = func.front();

    // Component names this function uses, for the private-component gate of ``walkFlatLeaves``. A superset is safe.
    llvm::StringSet<> liveComps;
    func.walk([&](hlfir::DesignateOp dg) {
      if (auto comp = dg.getComponentAttr()) liveComps.insert(comp.getValue());
    });
    func.walk([&](fir::FieldIndexOp fi) { liveComps.insert(fi.getFieldName()); });
    // Also any private-qualified token in another string attribute, so that a new flang spelling keeps the member.
    func.walk([&](mlir::Operation* op) {
      for (auto named : op->getAttrs())
        if (auto s = mlir::dyn_cast<mlir::StringAttr>(named.getValue()))
          if (privateQualifiedComponent(s.getValue())) liveComps.insert(s.getValue());
    });

    struct Plan {
      hlfir::DeclareOp argDecl;
      fir::RecordType rec;
      bool jagged = false;
      mlir::Type jaggedEleTy;
      llvm::SmallVector<int64_t, 4> jaggedExtents;
      bool outerIsArray = false;
      llvm::SmallVector<int64_t, 4> outerShape;
      // Allocatable members of an array of struct (cap and data block arguments).
      llvm::SmallVector<std::string, 2> aosAllocMembers;
      // Nested records: one block argument per leaf.
      bool nested = false;
      llvm::SmallVector<FlatLeaf, 8> leaves;
    };

    // Keep plans sorted by ORIGINAL argument index.
    llvm::SmallVector<std::pair<unsigned, Plan>, 4> plans;
    for (unsigned i = 0, n = block.getNumArguments(); i < n; ++i) {
      auto argDecl = argumentDeclare(block.getArgument(i));
      if (!argDecl) continue;

      bool outerIsArray = false;
      llvm::SmallVector<int64_t, 4> outerShape;
      auto rec = peelToRecord(argDecl.getResult(0).getType(), outerIsArray, outerShape);
      if (!rec) continue;
      // Skip an array-of-struct dummy the double-buffer split already consumed (no component access left), else a
      // conflicting companion is minted. Accesses may go through loads (pointer / allocatable dummies) and inlined
      // alias declares.
      if (outerIsArray) {
        std::function<bool(mlir::Value)> hasComponentReachable = [&](mlir::Value v) -> bool {
          for (auto* u : v.getUsers()) {
            if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
              if (dg.getComponentAttr()) return true;
              if (hasComponentReachable(dg.getResult())) return true;
            }
            if (auto ld = mlir::dyn_cast<fir::LoadOp>(u)) {
              if (hasComponentReachable(ld.getResult())) return true;
            }
            if (auto dcl = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
              if (hasComponentReachable(dcl.getResult(0))) return true;
            }
          }
          return false;
        };
        // A static alias re-declares result #0, a dynamic-extent one result #1.
        if (!hasComponentReachable(argDecl.getResult(0)) && !hasComponentReachable(argDecl.getResult(1))) continue;
      }

      Plan p;
      p.argDecl = argDecl;
      p.rec = rec;
      p.outerIsArray = outerIsArray;
      p.outerShape.assign(outerShape.begin(), outerShape.end());
      if (!outerIsArray && isJaggedScalarStruct(rec, p.jaggedEleTy, p.jaggedExtents)) {
        p.jagged = true;
      } else if (!allMembersFlattenable(rec)) {
        // ``partial`` skips unsupported members (scalar struct only: an array of struct must flatten completely).
        llvm::SmallVector<FlatLeaf, 8> leaves;
        if (!collectFlatLeaves(rec, leaves,
                               outerIsArray ? llvm::ArrayRef<int64_t>(outerShape) : llvm::ArrayRef<int64_t>{},
                               /*partial=*/!outerIsArray, &liveComps))
          continue;
        p.nested = true;
        p.leaves = std::move(leaves);
      }
      if (outerIsArray) {
        for (auto& pair : rec.getTypeList())
          if (isAllocatableArrayMember(pair.second)) p.aosAllocMembers.push_back(pair.first);
      }
      plans.push_back({i, p});
    }

    if (plans.empty()) return false;

    // In reverse, so that erases don't shift the pending indices.
    for (auto& entry : llvm::reverse(plans)) {
      auto idx = entry.first;
      auto& p = entry.second;
      if (p.jagged) {
        if (!replaceStructArgJagged(func, idx, p.argDecl, p.rec, p.jaggedEleTy, p.jaggedExtents)) signalPassFailure();
        // The jagged form has no plan entry.
        continue;
      }
      if (p.nested) {
        std::string const intentStrNested = extractIntent(p.argDecl.getFortranAttrs());
        recordNestedStructArgEntry(p.argDecl, p.rec, p.leaves, intentStrNested);
        if (!replaceStructArgNested(func, idx, p.argDecl, p.rec, p.leaves)) signalPassFailure();
        continue;
      }
      // Record before the declare is erased.
      std::string const intentStr = extractIntent(p.argDecl.getFortranAttrs());
      llvm::StringSet<> aosAllocSet;
      for (auto& m : p.aosAllocMembers) aosAllocSet.insert(m);
      // An intent(out) dummy's members arrive deallocated, so there is no caller data to size the padded companion
      // and the kernel's writes would be truncated.
      if (!p.aosAllocMembers.empty() && intentStr == "out") {
        p.argDecl->emitError(
            "AoS-allocatable member on an intent(out) struct dummy needs a "
            "kernel-internal first allocate, which is unsupported: no caller "
            "data to size the padded companion.  Pass the struct as "
            "intent(inout) with pre-allocated members.");
        signalPassFailure();
        continue;
      }
      // The padded companion is ``(N, cap)``, so an accessed member of another rank would be indexed wrongly.
      auto const badRank = llvm::find_if(p.aosAllocMembers, [&](const std::string& m) {
        return liveComps.contains(m) && memberRank(p.rec.getType(m)) != 1;
      });
      if (badRank != p.aosAllocMembers.end()) {
        p.argDecl->emitError("allocatable or pointer member '" + *badRank + "' of rank " +
                             std::to_string(memberRank(p.rec.getType(*badRank))) +
                             " in an array-of-struct dummy is unsupported: only rank 1 can be padded");
        signalPassFailure();
        continue;
      }
      // The padded companion has one length for all records.
      auto const sized = llvm::find_if(p.aosAllocMembers,
                                       [&](const std::string& m) { return queriesRecordExtent(func, p.argDecl, m); });
      if (sized != p.aosAllocMembers.end()) {
        p.argDecl->emitError("SIZE, or an array expression, of the allocatable or pointer member '" + *sized +
                             "' of a record of dummy '" + demangleVarName(p.argDecl.getUniqName()) +
                             "' is unsupported as a value: the records are padded to the longest one. It may only "
                             "bound a DO over that member's elements. Pass the lengths as an argument");
        signalPassFailure();
        continue;
      }
      for (auto& m : p.aosAllocMembers) recordAosAllocEntry(p.argDecl, p.rec, m, intentStr, p.outerShape);
      recordStructArgEntry(p.argDecl, p.rec, intentStr, p.outerIsArray, p.outerShape, aosAllocSet);
      if (!replaceStructArg(func, idx, p.argDecl, p.rec, p.outerIsArray, p.outerShape, aosAllocSet))
        signalPassFailure();
    }
    return true;
  }

  // -------------------------------------------------------------------
  // Struct dummy arguments
  // -------------------------------------------------------------------

  static bool replaceStructArg(mlir::func::FuncOp func, unsigned argIdx, hlfir::DeclareOp argDecl, fir::RecordType rec,
                               bool outerIsArray = false, llvm::ArrayRef<int64_t> outerShape = {},
                               const llvm::StringSet<>& aosAllocMembers = {}) {
    auto& block = func.front();
    auto loc = argDecl.getLoc();
    auto* ctx = func.getContext();
    auto baseName = argDecl.getUniqName().str();
    auto demangledBase = demangleVarName(baseName);

    // New block arguments go after the old one, in member order.
    llvm::StringMap<mlir::Value> memberBase;
    llvm::StringMap<mlir::Value> aosAllocFlatBase;
    llvm::StringMap<mlir::Value> aosAllocCap;
    llvm::StringSet<> concatMembers;
    unsigned memberCount = 0;
    for (auto& pair : rec.getTypeList()) {
      auto memName = pair.first;
      auto memTy = pair.second;

      // Allocatable member of an array of struct: a runtime cap argument (``cap_<base>_<m>``, so ``traceToDecl``
      // names the inner extent) and a ``(N, cap)`` data argument.
      if (aosAllocMembers.contains(memName)) {
        mlir::Type const eleTy = memberElementType(memTy);

        llvm::SmallVector<int64_t, 4> exts(outerShape.begin(), outerShape.end());
        exts.push_back(fir::SequenceType::getUnknownExtent());
        auto pointee = fir::SequenceType::get(exts, eleTy);
        auto refTy = fir::ReferenceType::get(pointee);
        // The verifier wants a box as result #0 for a dynamic-extent array.
        auto boxTy = fir::BoxType::get(pointee);

        auto idxTy = mlir::IndexType::get(ctx);
        auto idxRefTy = fir::ReferenceType::get(idxTy);

        std::string flatName = demangledBase;
        flatName += "_";
        flatName += memName;
        std::string const capName = "cap_" + flatName;

        unsigned const capArgIdx = argIdx + 1 + memberCount;
        block.insertArgument(capArgIdx, idxRefTy, loc);
        auto capArg = block.getArgument(capArgIdx);
        ++memberCount;

        unsigned const dataArgIdx = argIdx + 1 + memberCount;
        block.insertArgument(dataArgIdx, refTy, loc);
        auto dataArg = block.getArgument(dataArgIdx);
        ++memberCount;

        mlir::OpBuilder b(argDecl);

        mlir::NamedAttrList capAttrs;
        capAttrs.append("uniq_name", mlir::StringAttr::get(ctx, capName));
        capAttrs.append(declareSegments(b, /*hasShape=*/false));
        auto capDecl =
            b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{idxRefTy, idxRefTy}, mlir::ValueRange{capArg}, capAttrs);

        auto capVal = b.create<fir::LoadOp>(loc, capDecl.getResult(0)).getResult();

        llvm::SmallVector<mlir::Value, 4> dims;
        for (auto e : outerShape)
          dims.push_back(b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(e)).getResult());
        dims.push_back(capVal);
        auto shapeTy = fir::ShapeType::get(ctx, dims.size());
        auto shape = b.create<fir::ShapeOp>(loc, shapeTy, dims).getResult();

        mlir::NamedAttrList attrs;
        attrs.append("uniq_name", mlir::StringAttr::get(ctx, flatName));
        attrs.append(declareSegments(b, /*hasShape=*/true));

        auto newDecl =
            b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{boxTy, refTy}, mlir::ValueRange{dataArg, shape}, attrs);
        stampOuterLowerBounds(argDecl, outerShape.size(), newDecl);

        aosAllocFlatBase[memName] = newDecl.getResult(0);
        aosAllocCap[memName] = capVal;
        concatMembers.insert(memName);
        continue;
      }

      auto pointee = companionPointee(outerIsArray, outerShape, memTy);
      auto refTy = fir::ReferenceType::get(pointee);

      auto extentsForShape = staticArrayExtents(pointee);
      bool const hasDynExtent = mlir::isa<fir::SequenceType>(pointee) && extentsForShape.empty();

      bool const memberIsArray = mlir::isa<fir::SequenceType>(memTy);
      bool const concat = outerIsArray && memberIsArray;
      if (concat) concatMembers.insert(memName);

      unsigned const newArgIdx = argIdx + 1 + memberCount;
      block.insertArgument(newArgIdx, refTy, loc);
      auto newArg = block.getArgument(newArgIdx);

      mlir::OpBuilder b(argDecl);

      // A dynamic dim is read from a fresh ``index`` slot the bindings populate from the descriptor.
      mlir::Value shape;
      if (!hasDynExtent) {
        shape = emitStaticShape(b, loc, extentsForShape);
      } else {
        auto seq = mlir::cast<fir::SequenceType>(pointee);
        auto idxTy = mlir::IndexType::get(ctx);
        llvm::SmallVector<mlir::Value, 4> dims;
        for (auto d : seq.getShape()) {
          if (d == fir::SequenceType::getUnknownExtent()) {
            auto al = b.create<fir::AllocaOp>(loc, idxTy);
            auto ld = b.create<fir::LoadOp>(loc, al.getResult());
            dims.push_back(ld.getResult());
          } else {
            dims.push_back(b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(d)).getResult());
          }
        }
        auto shapeTy = fir::ShapeType::get(ctx, dims.size());
        shape = b.create<fir::ShapeOp>(loc, shapeTy, dims).getResult();
      }

      llvm::SmallVector<mlir::Value, 2> operands;
      operands.push_back(newArg);
      if (shape) operands.push_back(shape);

      mlir::NamedAttrList attrs;
      std::string uniqName = baseName;
      uniqName += "_";
      uniqName += memName;
      attrs.append("uniq_name", mlir::StringAttr::get(ctx, uniqName));
      if (auto box = mlir::dyn_cast<fir::BoxType>(memTy)) {
        if (mlir::isa<fir::PointerType, fir::HeapType>(box.getEleTy()))
          attrs.append("fortran_attrs", descriptorAttr(box));
      } else if (auto parent = argDecl.getFortranAttrs();
                 !memberIsArray && parent && bitEnumContainsAny(*parent, fir::FortranVariableFlagsEnum::intent_in)) {
        attrs.append("fortran_attrs",
                     fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::intent_in));
      }
      attrs.append(declareSegments(b, /*hasShape=*/shape != nullptr));

      mlir::Type const firstResultTy = hasDynExtent ? mlir::Type(fir::BoxType::get(pointee)) : refTy;
      auto newDecl =
          b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{firstResultTy, refTy}, mlir::ValueRange(operands), attrs);
      stampOuterLowerBounds(argDecl, outerShape.size(), newDecl);

      memberBase[memName] = newDecl.getResult(0);
      ++memberCount;
    }

    // Before the plain-member sweep, while the parent designates ``A(i)`` are alive.
    for (auto& kv : aosAllocFlatBase) {
      stripReallocOnAosMember(argDecl, kv.first());
      rewriteAosWholeMemberAssign(argDecl, kv.first(), kv.second, /*M=*/0, aosAllocCap[kv.first()]);
      collapseAosAllocReads(argDecl, kv.first(), kv.second);
    }

    // An array of struct reaches members through an element designate. A scalar struct through component chains.
    if (outerIsArray) {
      llvm::SmallVector<hlfir::DesignateOp, 16> designates;
      // Follow inlined-callee aliases of ``argDecl`` too (of either result), else their accesses keep the struct
      // designate and lose the element indices.
      llvm::SmallVector<mlir::Value, 4> roots{argDecl.getResult(0), argDecl.getResult(1)};
      llvm::SmallVector<hlfir::DeclareOp, 4> aliasDecls;
      llvm::SmallPtrSet<mlir::Operation*, 8> seen;
      for (unsigned ri = 0; ri < roots.size(); ++ri) {
        for (auto* u : roots[ri].getUsers()) {
          if (auto adcl = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
            if (adcl != argDecl && seen.insert(adcl).second) {
              aliasDecls.push_back(adcl);
              roots.push_back(adcl.getResult(0));
            }
            continue;
          }
          auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u);
          if (!dg) continue;
          if (dg.getComponentAttr()) {
            designates.push_back(dg);
            continue;
          }
          for (auto* cu : dg.getResult().getUsers())
            if (auto cdg = mlir::dyn_cast<hlfir::DesignateOp>(cu)) designates.push_back(cdg);
        }
      }
      for (auto& kv : aosAllocFlatBase) memberBase[kv.first()] = kv.second;
      for (auto dg : designates)
        if (!rewriteDesignate(dg, memberBase, concatMembers)) return false;
      // Dead aliases would keep ``argDecl`` alive.
      for (auto adcl : aliasDecls)
        if (adcl.getResult(0).use_empty() && adcl.getResult(1).use_empty()) adcl.erase();
    } else {
      rewriteChainsRootedAt(argDecl, memberBase);
    }

    // ``INTENT(OUT)`` applies the component defaults on entry.
    if (!seedDefaults(argDecl, rec, companionsOf(rec, memberBase))) return false;

    // Keep the dummy if anything still uses it.
    if (!argDecl.getResult(0).use_empty() || !argDecl.getResult(1).use_empty()) return true;
    argDecl.erase();
    if (!block.getArgument(argIdx).use_empty()) return true;
    block.eraseArgument(argIdx);
    return true;
  }

  /// Replace a nested struct dummy by one block argument and declare ``<base>_<path>`` per flat leaf.
  static bool replaceStructArgNested(mlir::func::FuncOp func, unsigned argIdx, hlfir::DeclareOp argDecl,
                                     fir::RecordType rec, llvm::ArrayRef<FlatLeaf> leaves) {
    auto& block = func.front();
    auto loc = argDecl.getLoc();
    auto* ctx = func.getContext();
    auto baseName = argDecl.getUniqName().str();
    auto demangledBase = demangleVarName(baseName);

    llvm::StringMap<mlir::Value> leafBase;
    unsigned leafCount = 0;
    for (auto& leaf : leaves) {
      std::string const joinedKey = llvm::join(leaf.path, "_");

      auto leafTy = leaf.leafTy;
      auto refTy = fir::ReferenceType::get(leafTy);

      unsigned const newArgIdx = argIdx + 1 + leafCount;
      block.insertArgument(newArgIdx, refTy, loc);
      auto newArg = block.getArgument(newArgIdx);
      ++leafCount;

      mlir::OpBuilder b(argDecl);

      // A box leaf has its shape in the descriptor and needs the pointer / allocatable flag instead.
      mlir::Value leafShape;
      fir::FortranVariableFlagsAttr fortranAttrs;
      if (auto seq = mlir::dyn_cast<fir::SequenceType>(leafTy)) {
        if (llvm::is_contained(seq.getShape(), fir::SequenceType::getUnknownExtent())) return true;
        leafShape = emitStaticShape(b, loc, seq.getShape());
      } else if (auto box = mlir::dyn_cast<fir::BoxType>(leafTy)) {
        fortranAttrs = descriptorAttr(box);
      } else if (auto parent = argDecl.getFortranAttrs();
                 parent && bitEnumContainsAny(*parent, fir::FortranVariableFlagsEnum::intent_in)) {
        fortranAttrs = fir::FortranVariableFlagsAttr::get(ctx, fir::FortranVariableFlagsEnum::intent_in);
      }

      llvm::SmallVector<mlir::Value, 2> operands{newArg};
      if (leafShape) operands.push_back(leafShape);
      mlir::NamedAttrList attrs;
      std::string uniqName = demangledBase;
      uniqName += "_";
      uniqName += joinedKey;
      attrs.append("uniq_name", mlir::StringAttr::get(ctx, uniqName));
      if (fortranAttrs) attrs.append("fortran_attrs", fortranAttrs);
      attrs.append(declareSegments(b, /*hasShape=*/leafShape != nullptr));

      auto newDecl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy}, mlir::ValueRange(operands), attrs);

      leafBase[joinedKey] = newDecl.getResult(0);
    }

    rewriteChainsRootedAt(argDecl, leafBase);

    llvm::SmallVector<CompanionLeaf, 8> companions;
    for (auto& leaf : leaves) companions.push_back({leaf.path, leafBase[llvm::join(leaf.path, "_")]});
    // ``INTENT(OUT)`` applies the component defaults on entry.
    if (!seedDefaults(argDecl, rec, companions)) return false;

    // Keep the dummy if anything still uses it.
    if (!argDecl.getResult(0).use_empty() || !argDecl.getResult(1).use_empty()) return true;
    argDecl.erase();
    if (!block.getArgument(argIdx).use_empty()) return true;
    block.eraseArgument(argIdx);
    return true;
  }

  /// Pack a jagged scalar-struct argument (1-D array members of same scalar
  /// type with differing extents) into a single 2-D companion of shape
  /// ``[numMembers x max(extents)]``.  Access to member `m` at index `j`
  /// becomes ``combined(rowIdx(m), j)``  --  an ELLPACK-style padded view.
  static bool replaceStructArgJagged(mlir::func::FuncOp func, unsigned argIdx, hlfir::DeclareOp argDecl,
                                     fir::RecordType rec, mlir::Type eleTy, llvm::ArrayRef<int64_t> extents) {
    auto& block = func.front();
    auto loc = argDecl.getLoc();
    auto* ctx = func.getContext();
    auto baseName = argDecl.getUniqName().str();

    int64_t maxExt = 0;
    for (auto e : extents) maxExt = std::max(e, maxExt);
    int64_t const rows = extents.size();

    auto combinedTy = fir::SequenceType::get({rows, maxExt}, eleTy);
    auto combinedRef = fir::ReferenceType::get(combinedTy);

    // New block argument right after the old struct arg.
    block.insertArgument(argIdx + 1, combinedRef, loc);
    auto combinedArg = block.getArgument(argIdx + 1);

    mlir::OpBuilder b(argDecl);
    llvm::SmallVector<int64_t, 2> const combinedExtents{rows, maxExt};
    mlir::Value const combinedShape = emitStaticShape(b, loc, combinedExtents);
    mlir::NamedAttrList attrs;
    attrs.append("uniq_name", mlir::StringAttr::get(ctx, baseName + "_packed"));
    attrs.append(declareSegments(b, /*hasShape=*/true));
    auto combinedDecl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{combinedRef, combinedRef},
                                                   mlir::ValueRange{combinedArg, combinedShape}, attrs);

    // Each member views one row, converted back to its own extent so designates type-check.
    llvm::StringMap<mlir::Value> memberBase;
    int64_t rowIdx = 0;
    auto idxTy = b.getIndexType();
    for (auto& pair : rec.getTypeList()) {
      auto memName = pair.first;
      auto memSeq = mlir::cast<fir::SequenceType>(pair.second);
      int64_t const ext = memSeq.getShape()[0];

      auto rowConst = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(rowIdx));

      auto rowRefTy = fir::ReferenceType::get(fir::SequenceType::get({maxExt}, eleTy));
      auto rowPtr = b.create<fir::CoordinateOp>(loc, rowRefTy, combinedDecl.getResult(0), mlir::ValueRange{rowConst});

      auto memberRefTy = fir::ReferenceType::get(fir::SequenceType::get({ext}, eleTy));
      auto casted = b.create<fir::ConvertOp>(loc, memberRefTy, rowPtr.getResult());

      // Its own declare stops ``traceToDecl`` here. Reaching the 2-D array would fail memlet-dim validation.
      auto memberShape = emitStaticShape(b, loc, llvm::ArrayRef<int64_t>{ext});
      mlir::NamedAttrList memberAttrs;
      std::string uniqName = baseName;
      uniqName += "_";
      uniqName += memName;
      memberAttrs.append("uniq_name", mlir::StringAttr::get(ctx, uniqName));
      memberAttrs.append(declareSegments(b, /*hasShape=*/true));
      auto memberDecl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{memberRefTy, memberRefTy},
                                                   mlir::ValueRange{casted.getResult(), memberShape}, memberAttrs);

      memberBase[memName] = memberDecl.getResult(0);
      ++rowIdx;
    }

    // Rewrite each component-selecting designate to the member's view.
    llvm::SmallVector<hlfir::DesignateOp, 8> designates;
    for (auto* u : argDecl.getResult(0).getUsers())
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) designates.push_back(dg);
    for (auto dg : designates) rewriteDesignate(dg, memberBase);

    // ``INTENT(OUT)`` applies the component defaults on entry.
    if (!seedDefaults(argDecl, rec, companionsOf(rec, memberBase))) return false;

    if (!argDecl.getResult(0).use_empty() || !argDecl.getResult(1).use_empty()) return true;
    argDecl.erase();
    if (!block.getArgument(argIdx).use_empty()) return true;
    block.eraseArgument(argIdx);
    return true;
  }

  // -------------------------------------------------------------------
  // Local struct allocations
  // -------------------------------------------------------------------

  /// Flang names an ``allocate(s%w(n))`` allocmem after the member's type scope, while the bridge looks for
  /// ``<declUniqName>.alloc``: rename it, else the extent symbol stays unbound. Aliases of ``decl`` are included.
  static void renameMemberAllocmems(hlfir::DeclareOp decl, llvm::StringRef memName, llvm::StringRef flatName) {
    auto* ctx = decl.getContext();
    std::string const newAlloc = (flatName + ".alloc").str();

    llvm::SmallVector<hlfir::DeclareOp, 8> roots{decl};
    llvm::DenseSet<mlir::Operation*> seen{decl.getOperation()};
    std::function<bool(mlir::Value)> resolvesTo = [&](mlir::Value v) -> bool {
      for (int i = 0; i < kFlattenMaxDepth && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) return false;
        if (auto outer = mlir::dyn_cast<hlfir::DeclareOp>(d)) {
          if (outer == decl) return true;
          v = outer.getMemref();  // a dummy of a dummy, one level per inlined call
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
        return false;
      }
      return false;
    };
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      func.walk([&](hlfir::DeclareOp other) {
        if (other == decl) return;
        if (seen.contains(other.getOperation())) return;
        if (resolvesTo(other.getMemref())) {
          seen.insert(other.getOperation());
          roots.push_back(other);
        }
      });
    }

    for (auto root : roots) {
      for (auto* u : root.getResult(0).getUsers()) {
        auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u);
        if (!dg) continue;
        auto comp = dg.getComponentAttr();
        if (!comp || comp.getValue() != memName) continue;
        for (auto* du : dg.getResult().getUsers()) {
          auto store = mlir::dyn_cast<fir::StoreOp>(du);
          if (!store) continue;
          if (auto am = allocmemBehind(store.getValue()))
            am->setAttr("uniq_name", mlir::StringAttr::get(ctx, newAlloc));
        }
      }
    }
  }

  // -------------------------------------------------------------------
  // AoS + allocatable helpers, for allocate sites of constant size
  // -------------------------------------------------------------------

  /// The variable a subscript or a stored value reads: the ref behind its converts and load, null otherwise.
  static mlir::Value loadedVariable(mlir::Value v) {
    v = peelFirConverts(v);
    auto load = v.getDefiningOp<fir::LoadOp>();
    return load ? load.getMemref() : mlir::Value();
  }

  /// Whether ``extent`` only bounds ``do j = .., size(A(i)%member)`` loops whose bodies write nothing but
  /// ``A(i)%member(j)`` and read nothing else at a subscript that depends on ``j``.  Then the padded iterations only
  /// touch padding, which is never copied back.
  static bool boundsOnlyItsOwnElements(mlir::Value extent, hlfir::DesignateOp member) {
    auto record = member.getMemref().getDefiningOp<hlfir::DesignateOp>();
    llvm::SmallVector<mlir::Value, 4> work{extent};
    while (!work.empty()) {
      mlir::Value const value = work.pop_back_val();
      for (mlir::OpOperand& use : value.getUses()) {
        if (auto convert = mlir::dyn_cast<fir::ConvertOp>(use.getOwner())) {
          work.push_back(convert.getResult());
          continue;
        }
        auto loop = mlir::dyn_cast<fir::DoLoopOp>(use.getOwner());
        if (!loop || use.getOperandNumber() != 1) return false;
        mlir::Value const counter = doVariable(loop);
        // After the loop the variable holds the padded length, until another DO over it stores its own.
        auto const seesPaddedValue = [&](mlir::Operation* user) {
          if (!mlir::isa<fir::LoadOp>(user) || loop->isAncestor(user)) return false;
          for (auto other = user->getParentOfType<fir::DoLoopOp>(); other;
               other = other->getParentOfType<fir::DoLoopOp>())
            if (doVariable(other) == counter && !other->isAncestor(loop)) return false;
          return true;
        };
        if (!counter || llvm::any_of(counter.getUsers(), seesPaddedValue)) return false;
        bool const harmless =
            !loop.getBody()
                 ->getParentOp()
                 ->walk([&](mlir::Operation* op) {
                   if (mlir::isa<fir::CallOp>(op)) return mlir::WalkResult::interrupt();
                   if (auto store = mlir::dyn_cast<fir::StoreOp>(op))
                     return store.getMemref() == counter ? mlir::WalkResult::advance() : mlir::WalkResult::interrupt();
                   // Another array may be no longer than this record's member.
                   if (auto element = mlir::dyn_cast<hlfir::DesignateOp>(op);
                       element &&
                       llvm::any_of(element.getIndices(),
                                    [&](mlir::Value v) { return dependsOnCounter(v, loop, counter); }) &&
                       !isOwnElement(element, member, record, counter))
                     return mlir::WalkResult::interrupt();
                   auto assign = mlir::dyn_cast<hlfir::AssignOp>(op);
                   if (!assign) return mlir::WalkResult::advance();
                   auto element = assign.getLhs().getDefiningOp<hlfir::DesignateOp>();
                   bool const own = element && element.getIndices().size() == 1 &&
                                    loadedVariable(element.getIndices().front()) == counter &&
                                    isOwnElement(element, member, record, counter);
                   return own ? mlir::WalkResult::advance() : mlir::WalkResult::interrupt();
                 })
                 .wasInterrupted();
        if (!harmless) return false;
      }
    }
    return true;
  }

  /// The DO variable of ``loop``: flang stores the iteration argument into it first.  Null when it stores nothing.
  static mlir::Value doVariable(fir::DoLoopOp loop) {
    for (auto& op : *loop.getBody())
      if (auto store = mlir::dyn_cast<fir::StoreOp>(op)) return store.getMemref();
    return {};
  }

  /// Whether ``value`` changes with the iterations of ``loop``, over the DO variable ``counter``.
  static bool dependsOnCounter(mlir::Value value, fir::DoLoopOp loop, mlir::Value counter) {
    if (value == loop.getInductionVar() || loadedVariable(value) == counter) return true;
    auto* const def = value.getDefiningOp();
    return def && llvm::any_of(def->getOperands(), [&](mlir::Value v) { return dependsOnCounter(v, loop, counter); });
  }

  /// Whether ``value`` is the DO variable ``counter``, plus or minus a constant.
  static bool isCounterOffset(mlir::Value value, mlir::Value counter) {
    value = peelFirConverts(value);
    if (loadedVariable(value) == counter) return true;
    if (auto add = value.getDefiningOp<mlir::arith::AddIOp>())
      return (traceConstInt(add.getRhs()) && isCounterOffset(add.getLhs(), counter)) ||
             (traceConstInt(add.getLhs()) && isCounterOffset(add.getRhs(), counter));
    auto sub = value.getDefiningOp<mlir::arith::SubIOp>();
    return sub && traceConstInt(sub.getRhs()) && isCounterOffset(sub.getLhs(), counter);
  }

  /// Whether ``element`` is of ``A(i)%member``, the member and record of ``member``, at the DO variable ``counter``
  /// shifted by a constant.
  static bool isOwnElement(hlfir::DesignateOp element, hlfir::DesignateOp member, hlfir::DesignateOp record,
                           mlir::Value counter) {
    if (element.getIndices().size() != 1 || !isCounterOffset(element.getIndices().front(), counter)) return false;
    auto load = element.getMemref().getDefiningOp<fir::LoadOp>();
    auto other = load ? load.getMemref().getDefiningOp<hlfir::DesignateOp>() : hlfir::DesignateOp();
    if (!other || other.getComponentAttr() != member.getComponentAttr()) return false;
    auto otherRecord = other.getMemref().getDefiningOp<hlfir::DesignateOp>();
    if (!otherRecord || otherRecord.getMemref() != record.getMemref() ||
        otherRecord.getIndices().size() != record.getIndices().size())
      return false;
    return llvm::all_of(llvm::zip(otherRecord.getIndices(), record.getIndices()), [](auto pair) {
      mlir::Value const a = loadedVariable(std::get<0>(pair));
      return a && a == loadedVariable(std::get<1>(pair));
    });
  }

  /// Whether the body asks for the size of the member of a record of ``decl`` and takes it as a value: the padded
  /// companion would answer with the longest record.
  static bool queriesRecordExtent(mlir::func::FuncOp func, hlfir::DeclareOp decl, llvm::StringRef memName) {
    return func
        .walk([&](fir::BoxDimsOp dims) {
          auto load = dims.getVal().getDefiningOp<fir::LoadOp>();
          auto member = load ? load.getMemref().getDefiningOp<hlfir::DesignateOp>() : hlfir::DesignateOp();
          auto comp = member ? member.getComponentAttr() : mlir::StringAttr();
          if (!comp || comp.getValue() != memName || dims.getResult(1).use_empty()) return mlir::WalkResult::advance();
          auto record = member.getMemref().getDefiningOp<hlfir::DesignateOp>();
          if (!record || record.getIndices().empty() || !isDeclOrAlias(record.getMemref(), decl) ||
              boundsOnlyItsOwnElements(dims.getResult(1), member))
            return mlir::WalkResult::advance();
          return mlir::WalkResult::interrupt();
        })
        .wasInterrupted();
  }

  static void collapseAosAllocReads(hlfir::DeclareOp decl, llvm::StringRef memName, mlir::Value flatBase) {
    // The companion's extent of ``dim``, for ``size(A(i)%member)`` queries.
    auto companionExtent = [](mlir::Value base, unsigned dim) -> mlir::Value {
      auto declOp = mlir::dyn_cast_or_null<hlfir::DeclareOp>(base.getDefiningOp());
      if (!declOp || !declOp.getShape()) return {};
      auto* shapeDef = declOp.getShape().getDefiningOp();
      if (auto sh = mlir::dyn_cast_or_null<fir::ShapeOp>(shapeDef)) {
        if (dim < sh.getExtents().size()) return sh.getExtents()[dim];
      }
      if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shapeDef)) {
        unsigned const extIdx = (2 * dim) + 1;
        if (extIdx < ss->getNumOperands()) return ss->getOperand(extIdx);
      }
      return {};
    };
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      // Inner users are erased first so that the load and designates become dead.
      llvm::SmallVector<mlir::Operation*, 16> eraseInner;
      llvm::SmallVector<mlir::Operation*, 16> eraseRest;
      func.walk([&](fir::LoadOp load) {
        auto memDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(load.getMemref().getDefiningOp());
        if (!memDg) return;
        auto comp = memDg.getComponentAttr();
        if (!comp || comp.getValue() != memName) return;
        auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memDg.getMemref().getDefiningOp());
        if (!parent) return;
        if (!isDeclOrAlias(parent.getMemref(), decl)) return;
        if (hasTriplet(parent) || parent.getIndices().empty()) return;

        llvm::SmallVector<mlir::Value, 4> const outerIdx(parent.getIndices().begin(), parent.getIndices().end());

        for (auto* u : load.getResult().getUsers()) {
          // ``size(A(i)%member)``: the extent comes from the companion. Lb and stride are 1 in a packed row.
          if (auto bd = mlir::dyn_cast<fir::BoxDimsOp>(u)) {
            auto memberDimC = traceConstInt(bd.getDim());
            if (!memberDimC) continue;
            mlir::Value const ext = companionExtent(flatBase, outerIdx.size() + static_cast<unsigned>(*memberDimC));
            if (!ext) continue;
            mlir::OpBuilder b(bd);
            bd.getResult(1).replaceAllUsesWith(ext);
            auto one = [&]() {
              return b.create<mlir::arith::ConstantOp>(bd.getLoc(), b.getIndexType(), b.getIndexAttr(1)).getResult();
            };
            if (!bd.getResult(0).use_empty()) bd.getResult(0).replaceAllUsesWith(one());
            if (!bd.getResult(2).use_empty()) bd.getResult(2).replaceAllUsesWith(one());
            eraseInner.push_back(bd);
            continue;
          }
          auto inner = mlir::dyn_cast<hlfir::DesignateOp>(u);
          if (!inner || inner.getIndices().empty()) continue;

          mlir::OpBuilder b(inner);
          llvm::SmallVector<mlir::Value, 8> mergedIdx(outerIdx.begin(), outerIdx.end());
          llvm::SmallVector<bool, 6> triplets(outerIdx.size(), false);
          appendDesignateSubscripts(inner, mergedIdx, triplets);
          for (auto& v : mergedIdx) v = toIndexValue(b, inner.getLoc(), v);

          auto newDg =
              createDesignate(b, inner.getLoc(), inner.getResult().getType(), flatBase, mergedIdx, triplets,
                              inner.getShape(), /*component=*/{}, /*componentShape=*/{}, inner.getComplexPartAttr());
          inner.getResult().replaceAllUsesWith(newDg.getResult());
          eraseInner.push_back(inner);
        }
        eraseRest.push_back(load);
        eraseRest.push_back(memDg);
        eraseRest.push_back(parent);
      });
      for (auto* op : eraseInner)
        if (op->use_empty()) op->erase();
      for (auto* op : eraseRest)
        if (op->use_empty()) op->erase();
    }
  }

  /// The constant size of ``allocate(A(targetIdx)%<member>(n))``, nullopt if not found or not constant.
  static std::optional<int64_t> aosAllocSizeAt(hlfir::DeclareOp decl, llvm::StringRef memName, int64_t targetIdx) {
    std::optional<int64_t> found;
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      func.walk([&](hlfir::DesignateOp memDg) -> mlir::WalkResult {
        auto parent = memberElement(memDg, decl, memName);
        if (!parent || hasTriplet(parent) || parent.getIndices().size() != 1) return mlir::WalkResult::advance();
        auto pi = traceConstInt(parent.getIndices().front());
        if (!pi || *pi != targetIdx) return mlir::WalkResult::advance();
        for (auto* u : memDg.getResult().getUsers()) {
          auto store = mlir::dyn_cast<fir::StoreOp>(u);
          if (!store) continue;
          auto am = allocmemBehind(store.getValue());
          if (!am) continue;
          auto sizes = am.getShape();
          if (sizes.size() == 1)
            if (auto sz = traceConstInt(sizes.front())) found = sz;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
    }
    return found;
  }

  /// Rewrite whole-member assigns ``A(i)%w = ...`` into row sections ``A_w(i, 1:n:1) = ...``. The bare 2-D companion
  /// would broadcast over all rows. ``n`` is that row's own allocate size when ``i`` is constant, else the cap ``M``.
  /// A dummy's rows have unknown lengths below ``runtimeCap``, so only a scalar, whose excess lands in padding the
  /// caller never reads, is rewritten there.
  static void rewriteAosWholeMemberAssign(hlfir::DeclareOp decl, llvm::StringRef memName, mlir::Value flatBase,
                                          int64_t M, mlir::Value runtimeCap = {}) {
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      llvm::SmallVector<hlfir::AssignOp, 4> dead;
      func.walk([&](hlfir::AssignOp op) {
        auto memDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(op.getLhs().getDefiningOp());
        if (!memDg || !memDg.getComponentAttr() || memDg.getComponentAttr().getValue() != memName) return;
        auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memDg.getMemref().getDefiningOp());
        if (!parent || !isDeclOrAlias(parent.getMemref(), decl)) return;
        if (hasTriplet(parent) || parent.getIndices().empty()) return;
        if (runtimeCap && !isSimpleScalar(fir::unwrapRefType(op.getRhs().getType()))) return;

        int64_t sectionBound = M;
        if (!runtimeCap && parent.getIndices().size() == 1) {
          if (auto pi = traceConstInt(parent.getIndices().front())) {
            if (auto specific = aosAllocSizeAt(decl, memName, *pi)) sectionBound = *specific;
          }
        }

        mlir::OpBuilder b(op);
        auto loc = op.getLoc();
        auto idxTy = b.getIndexType();
        mlir::Value const c1 = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(1));
        mlir::Value bound = runtimeCap;
        if (!bound) bound = b.create<mlir::arith::ConstantOp>(loc, idxTy, b.getIndexAttr(sectionBound));

        llvm::SmallVector<mlir::Value, 6> indices;
        llvm::SmallVector<bool, 4> tripletFlags;
        for (auto v : parent.getIndices()) {
          indices.push_back(toIndexValue(b, loc, v));
          tripletFlags.push_back(false);
        }
        indices.append({c1, bound, c1});
        tripletFlags.push_back(true);

        auto eleTy = memberElementType(flatBase.getType());
        auto rowSeqTy =
            fir::SequenceType::get({runtimeCap ? fir::SequenceType::getUnknownExtent() : sectionBound}, eleTy);
        auto boxTy = fir::BoxType::get(rowSeqTy);

        auto newShape = b.create<fir::ShapeOp>(loc, mlir::ValueRange{bound}).getResult();

        auto sectionDg = createDesignate(b, loc, boxTy, flatBase, indices, tripletFlags, newShape);
        b.create<hlfir::AssignOp>(loc, op.getRhs(), sectionDg.getResult());
        dead.push_back(op);
      });
      for (auto op : dead) op.erase();
    }
  }

  /// The member is a static array section after flattening, where the verifier rejects ``realloc``.
  static void stripReallocOnAosMember(hlfir::DeclareOp decl, llvm::StringRef memName) {
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      func.walk([&](hlfir::AssignOp op) {
        auto memDg = mlir::dyn_cast_or_null<hlfir::DesignateOp>(op.getLhs().getDefiningOp());
        if (!memDg || !memberElement(memDg, decl, memName)) return;
        op.setRealloc(false);
      });
    }
  }

  /// The companion is pre-allocated: drop the stores and freemems of the per-instance allocate / deallocate.
  static void eraseAosAllocDeallocChain(hlfir::DeclareOp decl, llvm::StringRef memName) {
    llvm::SmallVector<mlir::Operation*, 16> deadOps;
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      func.walk([&](hlfir::DesignateOp memDg) {
        if (!memberElement(memDg, decl, memName)) return;
        for (auto* u : memDg.getResult().getUsers())
          if (auto st = mlir::dyn_cast<fir::StoreOp>(u)) deadOps.push_back(st);
      });
      func.walk([&](fir::FreeMemOp fm) {
        mlir::Value v = fm.getHeapref();
        for (int i = 0; i < kFlattenMaxDepth && v; ++i) {
          auto* d = v.getDefiningOp();
          if (!d) break;
          if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
            v = ba.getVal();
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
          if (auto memDg = mlir::dyn_cast<hlfir::DesignateOp>(d))
            if (memberElement(memDg, decl, memName)) deadOps.push_back(fm);
          break;
        }
      });
    }
    // Canonicalisation sweeps the dead embox / allocmem. Emptied loops stay: the SDFG builder handles them.
    for (auto* op : deadOps) op->erase();
  }

  /// The largest size over all ``allocate(A(i)%<member>(n))`` sites, the padded companion's width (jagged rows leave
  /// the padding unread). nullopt if there is no site or a size is not a constant.
  static std::optional<int64_t> aosAllocMaxConstSize(hlfir::DeclareOp decl, llvm::StringRef memName) {
    std::optional<int64_t> maxSeen;
    if (auto func = decl->getParentOfType<mlir::func::FuncOp>()) {
      mlir::WalkResult const result = func.walk([&](hlfir::DesignateOp memDg) -> mlir::WalkResult {
        auto parent = memberElement(memDg, decl, memName);
        if (!parent || hasTriplet(parent)) return mlir::WalkResult::advance();
        for (auto* u : memDg.getResult().getUsers()) {
          auto store = mlir::dyn_cast<fir::StoreOp>(u);
          if (!store) continue;
          auto am = allocmemBehind(store.getValue());
          if (!am) continue;
          auto sizes = am.getShape();
          if (sizes.size() != 1) return mlir::WalkResult::interrupt();
          auto sz = traceConstInt(sizes.front());
          if (!sz) return mlir::WalkResult::interrupt();
          if (!maxSeen || *sz > *maxSeen) maxSeen = sz;
        }
        return mlir::WalkResult::advance();
      });
      if (result.wasInterrupted()) return std::nullopt;
    }
    return maxSeen;
  }

  /// The constant size ``M`` when the static ``(N, M)`` companion stands for every access to ``decl(i...) % memName``:
  /// lower bound 1, element accesses only, and no length query unless every row is ``M`` long. The runtime-sized
  /// flattening handles the rest.
  static std::optional<int64_t> staticAosSize(hlfir::DeclareOp decl, llvm::StringRef memName) {
    auto const maxSize = aosAllocMaxConstSize(decl, memName);
    auto func = decl->getParentOfType<mlir::func::FuncOp>();
    if (!maxSize || !func) return std::nullopt;
    bool sameSize = true;
    bool needsLength = false;
    auto const onlyFreed = [](mlir::Operation* u) { return mlir::isa<fir::FreeMemOp>(u); };
    mlir::WalkResult const result = func.walk([&](hlfir::DesignateOp memDg) -> mlir::WalkResult {
      auto comp = memDg.getComponentAttr();
      if (!comp || comp.getValue() != memName) return mlir::WalkResult::advance();
      auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(memDg.getMemref().getDefiningOp());
      if (!parent || !isDeclOrAlias(parent.getMemref(), decl)) return mlir::WalkResult::advance();
      for (auto* u : memDg.getResult().getUsers()) {
        if (auto store = mlir::dyn_cast<fir::StoreOp>(u)) {
          auto am = allocmemBehind(store.getValue());
          if (!am) continue;  // descriptor reset after ``DEALLOCATE``
          sameSize &= traceConstInt(am.getShape().front()) == maxSize;
          auto embox = store.getValue().getDefiningOp<fir::EmboxOp>();
          if (!embox) return mlir::WalkResult::interrupt();
          if (auto lbs = shiftLowerBounds(embox.getShape()))
            if (llvm::any_of(*lbs, [](mlir::Value lb) { return traceConstInt(lb) != 1; }))
              return mlir::WalkResult::interrupt();
        } else if (auto load = mlir::dyn_cast<fir::LoadOp>(u)) {
          for (auto* lu : load->getUsers()) {
            if (mlir::isa<hlfir::DesignateOp>(lu)) continue;
            if (mlir::isa<fir::BoxDimsOp>(lu)) {
              needsLength = true;
              continue;
            }
            // Anything but ``DEALLOCATE`` reads the member whole, asks ``ALLOCATED`` or passes it on.
            auto addr = mlir::dyn_cast<fir::BoxAddrOp>(lu);
            if (!addr || !llvm::all_of(addr->getUsers(), onlyFreed)) return mlir::WalkResult::interrupt();
          }
        } else if (auto assign = mlir::dyn_cast<hlfir::AssignOp>(u); assign && assign.getLhs() == memDg.getResult()) {
          if (parent.getIndices().size() != 1 || !traceConstInt(parent.getIndices().front())) needsLength = true;
        } else {
          return mlir::WalkResult::interrupt();
        }
      }
      return mlir::WalkResult::advance();
    });
    if (result.wasInterrupted() || (needsLength && !sameSize)) return std::nullopt;
    return maxSize;
  }

  /// A local array of records that neither companion form can represent would fail later without naming the member.
  void diagnoseRaggedLocals(hlfir::DeclareOp decl) {
    if (!mlir::isa_and_nonnull<fir::AllocaOp>(decl.getMemref().getDefiningOp())) return;
    bool outerIsArray = false;
    llvm::SmallVector<int64_t, 4> outerShape;
    auto rec = peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape);
    if (!rec || !outerIsArray) return;
    for (auto& pair : rec.getTypeList()) {
      if (!isAllocatableArrayMember(pair.second) || !aosAllocMaxConstSize(decl, pair.first) ||
          staticAosSize(decl, pair.first) || raggedAosMemberFlattenable(decl, pair.first))
        continue;
      decl.emitError() << "hlfir-flatten-structs: member '" << pair.first << "' of the array of records '"
                       << demangleVarName(decl.getUniqName())
                       << "' is used whole, asked for its length or allocated with a lower bound other than 1, which "
                          "needs ALLOCATE bounds known before the first ALLOCATE and the same lower bound at every one";
      signalPassFailure();
      return;
    }
  }

  /// A runtime-sized array of records that stays whole has no storage in the SDFG, so writes through its members
  /// would be lost.
  void diagnoseUnsplitRuntimeRecords(hlfir::DeclareOp decl) {
    auto alloca = mlir::dyn_cast_or_null<fir::AllocaOp>(decl.getMemref().getDefiningOp());
    if (!alloca) return;
    bool outerIsArray = false;
    llvm::SmallVector<int64_t, 4> outerShape;
    if (!peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape)) return;
    if (isIndirectStructLocal(decl.getResult(0).getType())) return;
    if (alloca.getNumOperands() == 0 && !llvm::is_contained(outerShape, fir::SequenceType::getUnknownExtent())) return;
    llvm::SmallVector<mlir::Value, 8> values{decl.getResult(0), decl.getResult(1)};
    for (size_t i = 0; i < values.size(); ++i)
      for (auto* user : values[i].getUsers()) {
        auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user);
        if (!dg) continue;
        if (auto member = dg.getComponentAttr()) {
          dg.emitError() << "hlfir-flatten-structs: member '" << member.getValue() << "' of the runtime-sized record "
                         << "array '" << demangleVarName(decl.getUniqName())
                         << "' cannot be flattened, so writes to it would be lost";
          signalPassFailure();
          return;
        }
        values.push_back(dg.getResult());
      }
  }

  static bool isLocallyFlattenable(hlfir::DeclareOp decl) {
    auto* def = decl.getMemref().getDefiningOp();
    auto alloca = mlir::dyn_cast_or_null<fir::AllocaOp>(def);
    if (!alloca) return false;

    bool outerIsArray = false;
    llvm::SmallVector<int64_t, 4> outerShape;
    auto rec = peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape);
    if (!rec) return false;
    // Only owned storage flattens (see ``isIndirectStructLocal``).
    if (isIndirectStructLocal(decl.getResult(0).getType())) return false;
    // A runtime-sized array needs recoverable extents (a plain ``fir.shape``) and no allocatable member, whose padded
    // companion needs a static outer extent. Member extents stay static: ``collectFlatLeaves`` rejects others.
    bool const runtimeSized =
        alloca.getNumOperands() != 0 || llvm::is_contained(outerShape, fir::SequenceType::getUnknownExtent());
    if (runtimeSized) {
      for (auto& pair : rec.getTypeList())
        if (isAllocatableArrayMember(pair.second)) return false;
      if (!decl.getShape() || !decl.getShape().getDefiningOp<fir::ShapeOp>()) return false;
    }
    // Allocatable members of an array of struct need constant allocate sizes or the ragged flattening.
    if (outerIsArray) {
      for (auto& pair : rec.getTypeList()) {
        if (!isAllocatableArrayMember(pair.second)) continue;
        if (!staticAosSize(decl, pair.first) && !raggedAosMemberFlattenable(decl, pair.first)) return false;
      }
    }
    if (allMembersFlattenable(rec)) return true;
    llvm::SmallVector<FlatLeaf, 8> leaves;
    if (!collectFlatLeaves(rec, leaves, outerShape)) return false;
    // A local has nothing to fill or allocate a box leaf, so flattening one would silently miscompile: leave the
    // struct to the downstream error.
    // Under runtime outer extents a box leaf is an array of descriptors, which must be refused here so that the caller
    // names the member.
    return std::all_of(leaves.begin(), leaves.end(), [&](const auto& leaf) {
      return !mlir::isa<fir::BaseBoxType>(runtimeSized ? fir::unwrapSequenceType(leaf.leafTy) : leaf.leafTy);
    });
  }

  /// :returns: false if a component default could not be moved onto the companions.
  static bool splitLocal(hlfir::DeclareOp decl) {
    mlir::OpBuilder b(decl);
    auto* ctx = b.getContext();
    auto loc = decl.getLoc();

    bool outerIsArray = false;
    llvm::SmallVector<int64_t, 4> outerShape;
    auto rec = peelToRecord(decl.getResult(0).getType(), outerIsArray, outerShape);
    auto shape = decl.getShape();
    auto baseName = decl.getUniqName().str();

    // A companion ``<base>_<m>`` may collide with a real local of that name, and the access would bind to the wrong
    // descriptor: such names get a ``_cc`` suffix.
    llvm::StringSet<> takenDemangled;
    if (auto parentFunc = decl->getParentOfType<mlir::func::FuncOp>())
      parentFunc.walk([&](hlfir::DeclareOp d) { takenDemangled.insert(demangleVarName(d.getUniqName())); });
    auto mintCompanionName = [&](std::string cand) -> std::string {
      if (takenDemangled.contains(demangleVarName(cand))) {
        std::string const base = cand;
        for (int n = 1; takenDemangled.contains(demangleVarName(cand)); ++n) {
          std::string suffix = "_cc";
          if (n > 1) suffix += std::to_string(n);
          cand = base + suffix;
        }
      }
      takenDemangled.insert(demangleVarName(cand));
      return cand;
    };

    // Nested records: one companion per leaf, outer extents as leading dims.
    if (!allMembersFlattenable(rec)) {
      llvm::SmallVector<FlatLeaf, 8> leaves;
      auto refuse = [&]() {
        decl.emitError() << "hlfir-flatten-structs: a member of the local record '"
                         << demangleVarName(decl.getUniqName())
                         << "' has a shape that cannot be flattened, so writes to it would be lost";
        return false;
      };
      if (!collectFlatLeaves(rec, leaves, outerShape)) return refuse();

      llvm::StringMap<mlir::Value> leafBase;
      llvm::SmallVector<CompanionLeaf, 8> companions;
      bool const outerDynamic = llvm::is_contained(outerShape, fir::SequenceType::getUnknownExtent());

      // Check every leaf before creating anything: the struct is split completely or left untouched.
      struct LeafPlan {
        mlir::Type memTy;
        // Static member dims (trailing, after the outer dims) that a runtime-sized companion threads as live extents.
        llvm::SmallVector<int64_t, 4> staticMemberExts;
      };
      llvm::SmallVector<mlir::Value, 4> outerExtVals;
      if (outerDynamic) {
        outerExtVals = outerExtentValues(decl);
        if (outerExtVals.size() != outerShape.size()) return refuse();
      }
      llvm::SmallVector<LeafPlan, 8> plans;
      plans.reserve(leaves.size());
      for (auto& leaf : leaves) {
        LeafPlan plan{leaf.leafTy, {}};
        if (outerDynamic) {
          auto seq = mlir::dyn_cast<fir::SequenceType>(leaf.leafTy);
          if (!seq || seq.getShape().size() < outerShape.size()) return refuse();
          for (auto d : seq.getShape().drop_front(outerShape.size())) {
            if (d == fir::SequenceType::getUnknownExtent()) return refuse();
            plan.staticMemberExts.push_back(d);
          }
        } else if (auto seq = mlir::dyn_cast<fir::SequenceType>(leaf.leafTy)) {
          for (auto d : seq.getShape())
            if (d == fir::SequenceType::getUnknownExtent()) return refuse();
        }
        plans.push_back(std::move(plan));
      }

      for (size_t leafIdx = 0; leafIdx < leaves.size(); ++leafIdx) {
        auto& leaf = leaves[leafIdx];
        auto& plan = plans[leafIdx];
        auto memTy = plan.memTy;
        auto declTy = fir::ReferenceType::get(memTy);
        // A runtime-sized outer array needs a box result and live extents on the alloca and declare.
        mlir::Type res0Ty = declTy;
        llvm::SmallVector<mlir::Value, 6> fullExtVals;
        if (outerDynamic) {
          fullExtVals.assign(outerExtVals.begin(), outerExtVals.end());
          for (int64_t d : plan.staticMemberExts)
            fullExtVals.push_back(b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(d)));
          // Not ``rewrapWith``: the original declare's nesting is over the record, this companion is flat.
          res0Ty = fir::BoxType::get(memTy);
        }
        auto newAlloca =
            outerDynamic ? makeCompanionAlloca(b, loc, memTy, fullExtVals) : b.create<fir::AllocaOp>(loc, memTy);
        std::string const joinedKey = llvm::join(leaf.path, "_");

        mlir::Value leafShape;
        if (auto seq = mlir::dyn_cast<fir::SequenceType>(memTy)) {
          if (outerDynamic) {
            auto shapeTy = fir::ShapeType::get(ctx, fullExtVals.size());
            leafShape = b.create<fir::ShapeOp>(loc, shapeTy, fullExtVals);
          } else {
            leafShape = emitStaticShape(b, loc, seq.getShape());
          }
        }

        llvm::SmallVector<mlir::Value, 2> operands{newAlloca};
        if (leafShape) operands.push_back(leafShape);
        mlir::NamedAttrList attrs;
        std::string companionName = baseName;
        companionName += "_";
        companionName += joinedKey;
        attrs.append("uniq_name", mlir::StringAttr::get(ctx, mintCompanionName(companionName)));
        attrs.append(declareSegments(b, /*hasShape=*/leafShape != nullptr));
        auto newDecl =
            b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{res0Ty, declTy}, mlir::ValueRange(operands), attrs);
        leafBase[joinedKey] = newDecl.getResult(0);
        companions.push_back({leaf.path, newDecl.getResult(0)});
      }

      rewriteChainsRootedAt(decl, leafBase);
      if (!seedDefaults(decl, rec, companions)) return false;

      if (decl.getResult(0).use_empty() && decl.getResult(1).use_empty()) {
        auto* allocaOp = decl.getMemref().getDefiningOp();
        decl.erase();
        if (allocaOp && allocaOp->use_empty()) allocaOp->erase();
      }
      return true;
    }

    // Single-level path. ``concatMembers`` are the array members of an array of struct.
    llvm::StringMap<mlir::Value> memberBase;
    llvm::StringSet<> concatMembers;
    for (auto& pair : rec.getTypeList()) {
      auto memName = pair.first;
      auto memTy = pair.second;

      // Allocatable member of an array of struct with constant sizes: a static ``(N, M)`` companion.
      if (isAllocatableArrayMember(memTy) && outerIsArray) {
        auto sizeOpt = staticAosSize(decl, memName);
        if (!sizeOpt) {
          // Runtime or multi-dimensional extents, or a use that needs each row's bounds: the ELLPACK companion sized
          // before the first ALLOCATE.
          flattenRaggedAosMember(decl, memName, mintCompanionName(baseName + "_" + memName));
          continue;
        }
        int64_t const M = *sizeOpt;
        mlir::Type const eleTy = memberElementType(memTy);

        llvm::SmallVector<int64_t, 4> exts(outerShape.begin(), outerShape.end());
        exts.push_back(M);
        auto pointee = fir::SequenceType::get(exts, eleTy);
        auto refTy = fir::ReferenceType::get(pointee);

        auto newAlloca = b.create<fir::AllocaOp>(loc, pointee);
        mlir::Value const memberShape = emitStaticShape(b, loc, exts);

        std::string flatName = baseName;
        flatName += "_";
        flatName += memName;
        mlir::NamedAttrList attrs;
        attrs.append("uniq_name", mlir::StringAttr::get(ctx, flatName));
        attrs.append(declareSegments(b, /*hasShape=*/true));

        llvm::SmallVector<mlir::Value, 2> const ops{newAlloca.getResult(), memberShape};
        auto newDecl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy}, mlir::ValueRange{ops}, attrs);
        stampOuterLowerBounds(decl, outerShape.size(), newDecl);
        memberBase[memName] = newDecl.getResult(0);
        concatMembers.insert(memName);

        // These run before ``rewriteDesignate`` sweeps the parent designate chains.
        stripReallocOnAosMember(decl, memName);

        rewriteAosWholeMemberAssign(decl, memName, newDecl.getResult(0), M);

        collapseAosAllocReads(decl, memName, newDecl.getResult(0));

        eraseAosAllocDeallocChain(decl, memName);
        continue;
      }

      // Allocatable / pointer member of a scalar struct: a top-level allocatable / pointer companion.
      if (isAllocatableArrayMember(memTy) && !outerIsArray) {
        auto allocaTy = memTy;  // box<heap|ptr<array<?xT>>>
        auto refTy = fir::ReferenceType::get(allocaTy);
        auto newAlloca = b.create<fir::AllocaOp>(loc, allocaTy);

        std::string flatName = baseName;
        flatName += "_";
        flatName += memName;
        mlir::NamedAttrList attrs;
        attrs.append("uniq_name", mlir::StringAttr::get(ctx, flatName));
        attrs.append("fortran_attrs", descriptorAttr(mlir::cast<fir::BoxType>(memTy)));
        attrs.append(declareSegments(b, /*hasShape=*/false));

        auto newDecl = b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{refTy, refTy},
                                                  mlir::ValueRange{newAlloca.getResult()}, attrs);
        memberBase[memName] = newDecl.getResult(0);

        // Before the rewrite, while the member designates still exist.
        renameMemberAllocmems(decl, memName, flatName);
        continue;
      }

      auto pointee = companionPointee(outerIsArray, outerShape, memTy);

      bool const memberIsArray = mlir::isa<fir::SequenceType>(memTy);
      bool const concat = outerIsArray && memberIsArray;
      mlir::Type const res1Ty = fir::ReferenceType::get(pointee);

      bool const outerDynamic = llvm::is_contained(outerShape, fir::SequenceType::getUnknownExtent());

      // Result #0 of the concat case must be the flat type (``rewrapWith`` would nest it). Runtime-sized ones are
      // boxes. Otherwise keep the outer declare's wrapping.
      mlir::Type res0Ty;
      if (concat)
        res0Ty = outerDynamic ? mlir::Type(fir::BoxType::get(pointee)) : res1Ty;
      else
        res0Ty = rewrapWith(decl.getResult(0).getType(), memTy);

      // Dynamic member extents are unsupported on the local path.
      llvm::SmallVector<int64_t, 4> memExts;
      if (memberIsArray) {
        auto shp = mlir::cast<fir::SequenceType>(memTy).getShape();
        if (llvm::is_contained(shp, fir::SequenceType::getUnknownExtent())) continue;
        memExts.assign(shp.begin(), shp.end());
      }

      mlir::Value newAlloca;
      mlir::Value memberShape = shape;
      if (outerDynamic) {
        // One live extent per pointee dim: outer, then (concat only) member.
        llvm::SmallVector<mlir::Value, 6> fullExtVals = outerExtentValues(decl);
        if (concat)
          for (auto e : memExts)
            fullExtVals.push_back(b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(e)));
        newAlloca = makeCompanionAlloca(b, loc, pointee, fullExtVals);
        if (concat) {
          auto shTy = fir::ShapeType::get(ctx, fullExtVals.size());
          memberShape = b.create<fir::ShapeOp>(loc, shTy, fullExtVals);
          concatMembers.insert(memName);
        }
      } else {
        newAlloca = b.create<fir::AllocaOp>(loc, pointee);
        if (concat) {
          llvm::SmallVector<int64_t, 6> exts(outerShape.begin(), outerShape.end());
          for (auto e : memExts) exts.push_back(e);
          memberShape = emitStaticShape(b, loc, exts);
          concatMembers.insert(memName);
        } else if (!outerIsArray && memberIsArray) {
          // The outer declare has no shape for a scalar struct, and the verifier requires one.
          memberShape = emitStaticShape(b, loc, memExts);
        }
      }

      llvm::SmallVector<mlir::Value, 2> operands;
      operands.push_back(newAlloca);
      if (memberShape) operands.push_back(memberShape);

      mlir::NamedAttrList attrs;
      std::string companionName = baseName;
      companionName += "_";
      companionName += memName;
      attrs.append("uniq_name", mlir::StringAttr::get(ctx, mintCompanionName(companionName)));
      attrs.append(declareSegments(b, /*hasShape=*/memberShape != nullptr));

      auto newDecl =
          b.create<hlfir::DeclareOp>(loc, mlir::TypeRange{res0Ty, res1Ty}, mlir::ValueRange(operands), attrs);
      // A concat companion has a shape of its own. The others reuse the record array's.
      if (concat) stampOuterLowerBounds(decl, outerShape.size(), newDecl);

      memberBase[memName] = newDecl.getResult(0);
    }

    // Designates to rewrite, also through alias declares and the embox / convert wrapping of inlined CLASS dummies.
    llvm::SmallVector<hlfir::DesignateOp, 16> designates;
    llvm::SmallVector<hlfir::DeclareOp, 8> aliasDecls;
    llvm::SmallVector<mlir::Operation*, 4> wrapperOps;
    std::function<void(mlir::Value)> collectFrom = [&](mlir::Value root) {
      for (auto* u : root.getUsers()) {
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(u)) {
          if (dg.getComponentAttr()) {
            designates.push_back(dg);
          } else {
            for (auto* cu : dg.getResult().getUsers())
              if (auto cdg = mlir::dyn_cast<hlfir::DesignateOp>(cu)) designates.push_back(cdg);
          }
        } else if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(u)) {
          aliasDecls.push_back(dc);
          collectFrom(dc.getResult(0));
          if (dc.getResult(1) != dc.getResult(0)) collectFrom(dc.getResult(1));
        } else if (mlir::isa<fir::EmboxOp>(u) || mlir::isa<fir::ConvertOp>(u)) {
          wrapperOps.push_back(u);
          for (auto v : u->getResults()) collectFrom(v);
        }
      }
    };
    // Both results: some designates of a runtime-sized array root at the raw ref (#1).
    collectFrom(decl.getResult(0));
    if (decl.getResult(1) != decl.getResult(0)) collectFrom(decl.getResult(1));
    for (auto dg : designates)
      if (!rewriteDesignate(dg, memberBase, concatMembers)) return false;
    for (auto a : aliasDecls)
      if (a.getResult(0).use_empty() && a.getResult(1).use_empty()) a.erase();
    // In reverse, so users go before their source.
    for (auto* w : llvm::reverse(wrapperOps))
      if (llvm::all_of(w->getResults(), [](mlir::Value v) { return v.use_empty(); })) w->erase();
    if (!seedDefaults(decl, rec, companionsOf(rec, memberBase))) return false;

    if (decl.getResult(0).use_empty() && decl.getResult(1).use_empty()) {
      auto* allocaOp = decl.getMemref().getDefiningOp();
      decl.erase();
      if (allocaOp && allocaOp->use_empty()) allocaOp->erase();
    }
    return true;
  }
};

}  // anonymous namespace

std::vector<ShallowAliasInfo> computeShallowAliasReport(mlir::ModuleOp module) {
  std::vector<ShallowAliasInfo> out;
  llvm::StringSet<> seen;
  auto consider = [&](mlir::Type t) {
    mlir::Type p = unwrapFIRWrappers(t);
    while (auto seq = mlir::dyn_cast<fir::SequenceType>(p))
      p = unwrapFIRWrappers(seq.getEleTy());  // peel array-of-record to the record
    auto rec = mlir::dyn_cast<fir::RecordType>(p);
    if (!rec || !seen.insert(rec.getName()).second) return;
    ShallowAlias const sa = analyzeShallowAlias(rec);
    out.push_back({rec.getName().str(), sa.ok, sa.ok ? sa.count : 0, sa.ok ? dtypeName(sa.elem) : std::string()});
  };
  module.walk([&](mlir::Operation* op) {
    for (auto t : op->getResultTypes()) consider(t);
    for (auto t : op->getOperandTypes()) consider(t);
  });
  module.walk([&](mlir::func::FuncOp f) {
    for (auto t : f.getArgumentTypes()) consider(t);
  });
  return out;
}

bool isStaticFlatRecord(fir::RecordType rec) {
  return llvm::all_of(rec.getTypeList(), [](const auto& p) { return isStaticFlatType(p.second); });
}

std::unique_ptr<mlir::Pass> createFlattenStructsPass() { return std::make_unique<FlattenStructsPass>(); }

std::unique_ptr<mlir::Pass> createSplitAoRDummiesPass() {
  auto p = std::make_unique<FlattenStructsPass>();
  p->splitOnly = true;
  return p;
}

}  // namespace hlfir_bridge
