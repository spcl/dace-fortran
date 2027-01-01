// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// trace_utils.h -- shared SSA tracing utilities. Walks Flang's def-use chains
// (fir.convert/fir.load/arith.select/hlfir.declare) to recover Fortran names and constants from SSA values; used by
// bridge extraction and MLIR passes.

#pragma once

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"

namespace hlfir_bridge {

/// Integer floor division ``int_floor(a, b)``. Every integer division in a symbolic expression (index, extent,
/// condition, interstate) goes through ``int_floor``, never ``//``. Tasklets keep C++ ``/`` on integer connectors.
inline std::string floorDivision(const std::string& a, const std::string& b) {
  return "int_floor(" + a + ", " + b + ")";
}

/// Fortran ``a / b`` truncates toward zero: ``(a - FtnMod(a, b))`` divides exactly. Symbolic expressions only, a
/// tasklet would get a second connector for the repeated operand.
inline std::string truncatedDivision(const std::string& a, const std::string& b) {
  return floorDivision("(" + a + " - FtnMod(" + a + ", " + b + "))", b);
}

/// Recursion/walk-length budgets for SSA tracing; defensive guards against pathological IR -- bumping them never
/// changes semantics, only reduces false-``?`` fallbacks.
namespace limits {

/// Max recursion depth for buildExpr/buildExprWithSubscripts/buildBoolExpr; real ICON kernels nest 40+ deep, so keep
/// generous -- unused depth costs nothing.
inline constexpr int kBuildExprDepth = 1024;

/// Max recursion depth for buildIndexExpr; shallower than general expressions but inherits the same budget.
inline constexpr int kBuildIndexExprDepth = 1024;

/// Max fir.convert chain length walked in resolveIndex (Flang stacks several for kind coercions).
inline constexpr int kConvertChainDepth = 32;

/// Max wrapper-peel depth for type unwrapping (fir.box/ref/heap/pointer); nested chains like box<ref<heap<array<...>>>>
/// are rare but legal.
inline constexpr int kTypeWrapperPeelDepth = 32;

/// Default walk budget for traceToDecl/traceConstInt (long-running walks back to the originating declare/constant).
inline constexpr int kTraceToDeclMax = 1024;
inline constexpr int kTraceConstIntMax = 128;

/// Max memref-walk depth in asAssumedShapeAlias (peels fir.convert between the alias declare and the outer declare).
inline constexpr int kAliasMemrefWalkDepth = 32;

/// Default budget for an SSA back-walk peeling fir.convert/load/box/declare/designate to an originating declare or
/// memref; several passes hand-roll this as a bare ``< 128``, named here for one shared value.
inline constexpr int kSsaBackWalkDepth = 128;

/// Budget for the shallow shape-recovery walk in PropagateShapes (declare -> shape/hint within a few hops).
inline constexpr int kShapeWalkDepth = 20;

}  // namespace limits

/// Shape-hint attribute PropagateShapes attaches to assumed-shape dummy declares; ArrayAttr of StringAttrs, one per dim
/// (empty if that dim disagreed across callers).
inline constexpr const char* kShapeHintAttr = "hlfir_bridge.shape_hint";

/// Per-dim lower-bound hint stamped by hlfir-flatten-structs on a flat-companion declare, so resolveLowerBounds
/// recovers a nested member's non-default lb after its designate is rewritten away; ArrayAttr of StringAttrs, one per
/// flattened dim.
inline constexpr const char* kLbHintAttr = "hlfir_bridge.lb_hint";

/// UnitAttr on an inlined dummy whose subscripts ``hlfir-rebase-inlined-dummies`` counts from the bounds of its actual.
inline constexpr const char* kRebasedDummyAttr = "hlfir_bridge.rebased_dummy";

/// UnitAttr on a ``fir.box_dims`` whose lower bound is the one the memlets of the array subtract, its offset symbol.
inline constexpr const char* kStorageLowerBoundAttr = "hlfir_bridge.storage_lower_bound";

/// StringAttr on a kernel local that stands for state of the caller no binding can hand back: why, for the
/// variable's ``unbindable_reason``.
inline constexpr const char* kUnbindableAttr = "hlfir_bridge.unbindable";

/// Module ArrayAttr of StringAttrs: why the bindings refuse a DEALLOCATE or a conditional pointer association of the
/// caller's that they cannot hand back.
inline constexpr const char* kCallerDeallocationsAttr = "hlfir_bridge.caller_deallocations";

/// Module ArrayAttr of [module, name] StringAttr pairs: the record arrays the host allocates, whose members
/// hlfir-flatten-structs holds flattened from index 1. The bindings stop when one has another lower bound.
inline constexpr const char* kHostRecordArraysAttr = "hlfir_bridge.host_record_arrays";

/// ``t`` without any ``box`` / ``ref`` / ``heap`` / ``ptr`` wrappers.
mlir::Type peelTypeLayers(mlir::Type t);

/// Array rank of a value's type under those wrappers, 0 for a non-array.
int arrayRankOf(mlir::Value v);

/// True iff ``attrs`` contains any of ``flags``.
bool hasFortranAttr(std::optional<fir::FortranVariableFlagsEnum> attrs, fir::FortranVariableFlagsEnum flags);

/// Extract the short Fortran name from Flang's mangled name (e.g. "_QFcompute_z_v_grad_wEnproma" -> "nproma"); consults
/// a thread-local override map (set by extract_vars) to avoid inlined-dummy vs caller-scope short-name collisions.
std::string extractName(const std::string& mangled);

/// Register mangled -> shortName override for extractName, used by extract_vars to break short-name collisions between
/// caller and inlined-callee dummy declares. Per thread.
void setManglingOverride(const std::string& mangled, const std::string& shortName);
/// Puts ``prefix`` before the short name of ``mangled`` in extractName, unless a scope prefix already sets it apart.
void setReservedNamePrefix(const std::string& mangled, const std::string& prefix);
/// Names the inlined-callee alias declare ``aliasMangled`` after its root declare ``rootMangled`` in ``extractName``.
void setAliasRoot(const std::string& aliasMangled, const std::string& rootMangled);

/// Drop every mangling-override binding; called at the start of each extractVariables/extractAST so prior-module
/// overrides don't leak.
void clearManglingOverrides();

/// Set the entry procedure's F-scope name; extractName consults it to scope-qualify non-entry-scope declares on demand.
/// Set once per build after set_entry_symbol; cleared with the override map each fresh extract. Per thread.
void setEntryScope(const std::string& scope);
/// The entry procedure's F-scope name ("" when unset, e.g. a single-procedure build).
std::string getEntryScope();

/// Set of short names colliding across F-scopes; extractName qualifies as <scope>_<short> only for names in this set,
/// keeping unambiguous ones bare. Per thread, cleared each fresh extract.
void setShortNameCollisions(const std::set<std::string>& collisions);

/// Extract the F-segment (procedure scope between last F and last E) of a mangled name; "" if absent (module globals,
/// type-info metadata).
std::string getFScope(const std::string& uniq);

/// True for the Fortran runtime ALLOCATE / DEALLOCATE entry points of allocatables and pointers that return a STAT=
/// value. Matched by family prefix so new variants are recognised. A caller wanting a narrower set matches the exact
/// name on top.
bool isAllocationRuntimeCall(llvm::StringRef name);

/// Name of the hlfir.declare / fir.declare behind ``val``, "" if the chain breaks. Applies the alloc-alias map.
std::string traceToDecl(mlir::Value val, int max = limits::kTraceToDeclMax);

/// Fortran name of ``loop``'s induction variable: the declare its body first stores to, or "".
std::string traceLoopIter(fir::DoLoopOp loop);

/// Look up the active alias for a raw allocatable name; returns the raw name unchanged if none set.
std::string allocAliasFor(const std::string& raw);

/// Bind raw (allocatable base name) to alias for subsequent traceToDecl calls. Per thread.
void setAllocAlias(const std::string& raw, const std::string& alias);

/// Remove the active alias for raw (on DEALLOCATE, so branch joins know this arm freed it). Per thread.
void clearAllocAlias(const std::string& raw);

/// Snapshot/restore the thread-local alloc-alias map across conditional arms.
std::unordered_map<std::string, std::string> snapshotAllocAliases();
void restoreAllocAliases(std::unordered_map<std::string, std::string> aliases);

/// Drop every alloc-alias binding (module-walk start, so each extractAST call sees a clean state).
void clearAllocAliases();

/// Declares (mangled uniq_name) whose ALLOCATABLE storage is the caller's: a kernel re-ALLOCATE is guarded, never
/// rebinds. Per thread.
void setCallerOwnedAllocatable(const std::string& uniqName);
bool isCallerOwnedAllocatable(const std::string& uniqName);
/// Drop every caller-owned registration (called at the start of extractVariables; extractAST must still see the
/// set filled by the extractVariables call that preceded it).
void clearCallerOwnedAllocatables();

/// Trace an SSA value to a compile-time integer constant through any number of fir.convert wrappings; nullopt if not
/// constant-foldable.
std::optional<int64_t> traceConstInt(mlir::Value v);
/// ``x`` of Flang's clamp of an extent to zero, ``select(cmp(x, 0), x, 0)`` with either arm the constant 0; null for
/// any other select. Its compare runs in ``index``, which a Fortran MERGE or MAX never does.
mlir::Value clampedExtent(mlir::arith::SelectOp sel);
/// ``x`` of ``select(x > 0, x, 0)`` (or ``>=``) in any integer type, null for any other select. Only for a value known
/// to be an extent: a negative one gives an empty array, so the clamp can go. Elsewhere it may be a Fortran MAX.
mlir::Value nonnegativeExtent(mlir::arith::SelectOp sel);

/// ``v`` through any fir.convert, fir.box_addr and fir.load: from an allocatable's address or status to the reference
/// its descriptor is loaded from.
mlir::Value peelToDescriptorRef(mlir::Value v);

/// The mangled ``uniq_name`` of the hlfir.declare / fir.declare that defines ``ref``, empty when none does.
std::string declareUniqName(mlir::Value ref);

/// The value a ``fir.global`` body hands to its ``fir.has_value`` terminator; null without an initialiser body.
mlir::Value globalInitValue(fir::GlobalOp gop);

/// Default of component ``path`` ({"inner", "flag"}) in a record global's initialiser (a ``fir.insert_value`` chain),
/// null when not named.
mlir::Value componentInitValue(fir::GlobalOp gop, llvm::ArrayRef<std::string> path);

/// A compile-time scalar constant (float, logical or integer) widened to ``double``, through any ``fir.convert``s (a
/// LOGICAL init is ``arith.constant false : i1`` -> ``fir.convert`` to ``logical<4>``); nullopt otherwise.
std::optional<double> scalarConstantValue(mlir::Value v);

/// ``%boxref`` of the ASSOCIATED/ALLOCATED lowering ``cmpi ne (box_addr(load %boxref)), 0``, else null. With
/// ``negated`` also matches ``eq`` (``.NOT.``) and sets it.
mlir::Value matchAssociatedStatusBoxRef(mlir::arith::CmpIOp cmp, bool* negated = nullptr);

/// An integer SSA value as a Python expression over Fortran scalars, "" if unrecognised (callers then use "?"). Leaf
/// scalars must be SDFG symbols.
/// ``element`` names a runtime-indexed element load (``lo(k)``) the walk meets, or returns "" to give up there.
using ElementSymbolFn = std::function<std::string(mlir::Value)>;
std::string traceExtentExpr(mlir::Value v, const ElementSymbolFn& element = {});

/// Walk the same SSA chain traceExtentExpr recognises, appending every leaf scalar-declare name to out; used by
/// extract_vars Pass 2 to promote those scalars so traceExtentExpr's expression string doesn't reference undeclared
/// SDFG names.
void collectExtentExprScalars(mlir::Value v, std::set<std::string>& out);

/// ``__sym_<array>_<i1>_...`` for a constant-indexed element read. MUST match internPosSymbol (AST builder).
std::string posSymbolName(const std::string& array, const std::vector<int64_t>& one_based_idxs);

/// {array, 1-based indices} when ``v`` loads one constant-indexed element, else nullopt.
std::optional<std::pair<std::string, std::vector<int64_t>>> constIndexedElementLoad(mlir::Value v);

/// Calls ``fn`` (idempotent) for every constant-indexed element read in an extent expression.
void forEachConstIndexedElement(mlir::Value v,
                                const std::function<void(const std::string&, const std::vector<int64_t>&)>& fn);

/// Decoded declare shape operand: fir.shape<N> (extents only, lb=1), fir.shape_shift<N> (interleaved lb,ext pairs), or
/// fir.shift<N> (lbs only, extents on the box).
struct ShapeOperandInfo {
  enum Kind : std::uint8_t { None, Shape, ShapeShift, Shift } kind = None;
  std::vector<mlir::Value> lbs;      // empty for Shape (implicit 1)
  std::vector<mlir::Value> extents;  // empty for Shift (box-carried)
  unsigned rank = 0;
};

/// Single decoder for the AnyShapeOrShiftType shape operand of hlfir.declare/fir.declare; the one source of truth
/// extent/lower-bound helpers share instead of re-matching ShapeOp/ShapeShiftOp by hand.
ShapeOperandInfo classifyShapeOperand(mlir::Value shape);

/// The shape operand holding the declared bounds of the component ``dg`` designates.  flang puts it on
/// ``component_shape`` when the member is subscripted (``s%w(0)``) and on ``shape`` when it is named whole (``s%w``).
/// Without subscripts ``shape`` is the member's only for one record: over an array of them it is the records' shape.
inline mlir::Value componentBoundsShape(hlfir::DesignateOp dg) {
  if (dg.getComponentShape() || !dg.getIndices().empty()) return dg.getComponentShape();
  mlir::Type base = dg.getMemref().getType();
  if (auto box = mlir::dyn_cast<fir::BaseBoxType>(base)) base = box.getEleTy();
  return mlir::isa<fir::RecordType>(fir::unwrapRefType(base)) ? dg.getShape() : mlir::Value();
}

/// Extract extent SSA values from a fir.shape or fir.shape_shift; empty if neither (or null).
llvm::SmallVector<mlir::Value, 4> extractExtents(mlir::Value shape);

/// The outer declare when ``decl`` is an inlined assumed-shape callee alias sharing its storage, else null.
hlfir::DeclareOp asAssumedShapeAlias(hlfir::DeclareOp decl);
/// The declare that owns the storage an inlined dummy names, ``decl`` itself for any other.
hlfir::DeclareOp aliasedStorage(hlfir::DeclareOp decl);

/// The storage operand of a box reinterpret (fir.convert/load/embox/rebox/box_addr, hlfir.copy_in), else null.
mlir::Value boxOperand(mlir::Operation* op);

/// Peel storage-transparent reinterpret ops (see ``boxOperand``, plus coordinate_of and as_expr). Every access-path
/// walker must use it, not a hand-rolled subset.
mlir::Value peelBoxReinterpret(mlir::Value v, int maxDepth = limits::kAliasMemrefWalkDepth);

/// True iff ``mr`` peels to a component designate: an inlined dummy bound to a caller struct member.
bool leadsToComponentDesignate(mlir::Value mr);

/// The array-of-records section (no component selector) over a struct component that ``v`` peels to, else null.
/// Plain-real member sections stay on the flattened-companion path.
hlfir::DesignateOp asSectionOverComponent(mlir::Value v);

/// asSectionOverComponent applied to decl's memref: the inlined AoR-section dummy (vec_in) whose box_addr/copy_in peels
/// to the section.
hlfir::DesignateOp asInlinedSectionOverComponent(hlfir::DeclareOp decl);

/// Number of SCALAR (non-triplet) subscript dims of a section designate -- the fixed record indices the AoR section
/// pins. vec_in over p_vn(:,:,blockno) -> 1.
unsigned countScalarSectionDims(hlfir::DesignateOp sec);

/// Source of a local record-object POINTER's single rebind, null otherwise (ambiguous, or a view handled by
/// view_alias). Mirrors RewritePointerAssigns::traceRebindChain.
mlir::Value traceLocalPointerRebindSource(hlfir::DeclareOp decl);

/// Per-dim lower-bound constants for an hlfir.declare: from fir.shape_shift if present, else rank 1s (Fortran default);
/// a non-constant lb comes back as nullopt.
std::vector<std::optional<int64_t>> declareLowerBounds(hlfir::DeclareOp decl);

/// The record type of a ``type(T), pointer|allocatable`` scalar member, else null. FlattenStructs and
/// LiftAllocArrayOfRecords must agree on it.
fir::RecordType pointerToRecordMember(mlir::Type t);

/// Same for an array of records (``box<heap|ptr<seq<record>>>``): no companion can be pre-allocated for it.
fir::RecordType allocOrPtrArrayOfRecordsMember(mlir::Type t);

/// The present branch's value of the ``fir.if`` flang builds when a POINTER/ALLOCATABLE is forwarded to an OPTIONAL
/// dummy, {} otherwise.
mlir::Value presentBranchOfRuntimeOptional(fir::IfOp ifOp, mlir::Value result);

/// The DaCe dtype name of a scalar element type, "" for a type with no DaCe dtype.  ``LOGICAL(KIND=k)`` is the
/// unsigned integer of its width (``uint8`` .. ``uint64``): the SDFG works on the caller's LOGICAL storage, reads it as
/// ``!= 0`` and writes 0 / 1 (flang's and gfortran's .FALSE. / .TRUE.).  MLIR's ``i1`` is ``bool``.
std::string dtypeName(mlir::Type t);

}  // namespace hlfir_bridge
