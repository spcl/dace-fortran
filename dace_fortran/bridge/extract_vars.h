// Copyright 2026 ETH Zurich and the dace-fortran authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// extract_vars.h -- Collect and classify every hlfir.declare in a module.

#pragma once

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/IR/BuiltinOps.h"

namespace hlfir_bridge {

/// One Fortran variable (one per hlfir.declare). shape_symbols per dim: shape_hint attribute, else shape operand, else
/// synthetic ``<var>_d<i>``.
struct VarInfo {
  std::string fortran_name, mangled_name, intent, dtype;
  int rank = 0;
  bool is_dynamic = false;
  /// True for a module-scope global the kernel WRITES; if it also carries const_data, it's a writable transient seeded
  /// at SDFG entry, not a read-only constexpr.
  bool is_written = false;
  std::vector<std::string> shape_symbols;
  std::vector<std::string> lower_bounds;
  std::string role;
  /// Initial values of a constant global, row-major doubles (booleans 0.0/1.0). Non-empty triggers an init state.
  std::vector<double> const_data;
  /// The same values for an integer(8) global, which a double cannot hold exactly.
  std::vector<int64_t> const_ints;
  /// role "view_alias": source array and one 0-based subset per source dim (storage-association reshape).
  std::string view_source;
  std::vector<std::string> view_subset;
  /// role "section_alias": per source dim a ``_d<N>`` placeholder or a 1-based index, spliced into index_exprs without
  /// a view. Only for lo=1, stride=1 sections.
  std::vector<std::string> view_dim_map;
  /// Module and entity of the ``_QM..E..`` global behind the storage, for the binding's ``use``. Empty otherwise.
  std::string module_origin_mod;
  std::string module_origin_name;
  /// Storage class of that global, so the binding guards an unallocated host with allocated()/associated().
  bool module_origin_allocatable = false;
  bool module_origin_pointer = false;
  /// Bounds-remap pointer view: source array and flat total extent (``n*k``). bounds_remap_view gates them.
  bool bounds_remap_view = false;
  std::string bounds_remap_source;
  std::string bounds_remap_total_extent;
  /// Dummy bound to a section the bridge cannot view: registered as a read-only transient, not an argument.
  bool unbindable_section = false;
  /// A module global the kernel allocates and frees within the call (QE's qgm): no host state, so descriptors.py
  /// registers it as a kernel-owned transient sized where it is allocated, never an argument.
  bool kernel_scoped_alloc = false;
  /// Marshalling of a flattened module array-of-structs component (``becxx(ikq)%k``). global_alloc_inside: the kernel
  /// ALLOCATEs it, so the binding allocates the host and skips copy-in. member_alloc_inside: the kernel ALLOCATEs the
  /// component itself, so a scalar struct's binding cannot size it while the host has not.
  std::string aos_origin_mod;
  std::string aos_origin_struct;
  std::string aos_member_path;
  int aos_outer_rank = 0;
  bool global_alloc_inside = false;
  bool member_alloc_inside = false;
  /// The struct is neither ALLOCATABLE nor POINTER, so it has no presence to test.
  bool aos_struct_static = false;
  /// Fortran POINTER (vs ALLOCATABLE): the binding must use associated(), allocated() is a type error.
  bool aos_struct_pointer = false;
  bool aos_member_pointer = false;
  /// Why no bindings can be generated for this argument, empty when they can.
  std::string unbindable_reason;
  /// Lower bounds the kernel's ALLOCATE gives a caller's array, which its offsets are baked from.
  std::vector<std::string> alloc_lower_bounds;
  /// 0-based subset per source dim the bounds-remap view covers, empty for a whole-array view.
  std::vector<std::string> bounds_remap_source_subset;
};

/// Decodes a Flang module-global mangled symbol (``_QM<module>E<entity>``) into (module, entity); empty pair if not a
/// module-global form (function-scope ``_QF..``, program ``_QP..``, ``_QQro`` constant pool, etc.).
std::pair<std::string, std::string> decodeModuleGlobalSymbol(const std::string& sym);

/// An array element used where the SDFG needs a symbol. The builder seeds ``symbol`` from the element read and asserts
/// it stays constant.
struct ValueSymbol {
  std::string symbol;      // mangled symbol, e.g. ``__sym_nrdmax_jg``
  std::string array;       // the data descriptor read from, e.g. ``nrdmax``
  std::string index_expr;  // 1-based Fortran index expression, e.g. ``jg``
};

/// One VarInfo per hlfir.declare. ``value_symbols`` (optional) collects element-as-symbol promotions, ``entry_symbol``
/// (as for set_entry_symbol) anchors scope qualification.
std::vector<VarInfo> extractVariables(mlir::ModuleOp module, std::vector<ValueSymbol>* value_symbols = nullptr,
                                      const std::string& entry_symbol = "");

/// Sets up the per-thread naming state shared with extractAST, which would otherwise see a previous extraction's.
/// Throws when a dummy's name collides with a rendered intrinsic.
void prepareExtractionState(mlir::ModuleOp module, const std::string& entry_symbol);

/// One entry dummy argument before flattening. Read before hlfir-flatten-structs, which destroys the struct view.
struct FortranArgInfo {
  std::string name;
  std::string dtype;   // element dtype, empty for a derived-type arg
  std::string intent;  // "in" / "out" / "inout" / ""
  bool optional = false;
  std::string alloc;  // "allocatable" / "pointer" / ""
  int rank = 0;
  std::vector<std::string> shape_symbols;  // per-dim extent symbol / literal
  bool is_struct = false;
  std::string struct_name;    // derived type, when ``is_struct``
  std::string struct_module;  // its defining module or ""
};

/// One field of a derived type reachable from an entry dummy.
struct FortranMemberInfo {
  std::string name;
  std::string dtype;  // element dtype, empty for a nested record or unsupported leaf
  int rank = 0;
  std::vector<std::string> shape_symbols;  // static extents / "?"
  std::string struct_name;                 // nested record type, key into struct_types
  std::string struct_module;
  std::string alloc;  // "allocatable" / "pointer" / "", drives the binding's presence guards
};

/// One derived-type layout the entry's dummies reference.
struct FortranStructLayout {
  std::string name;    // ``t_fld``
  std::string module;  // defining module (``mo_fld``), or ``""`` for a
                       // host-associated / program-local type
  std::vector<FortranMemberInfo> members;
  // Pointer-to-record members (ICON's ``comm_pat_c``), kept out of ``members`` (the C ABI) and listed only so the
  // binding can read the scalars a kernel extent comes from through them
  std::vector<FortranMemberInfo> handles;
};

/// The whole caller-facing surface of one entry: its dummies in order, plus the ``use <mod>, only: <syms>`` set the
/// wrapper needs to resolve derived-type names and module-parameter bounds.
struct FortranInterfaceInfo {
  std::vector<FortranArgInfo> args;
  /// module name -> referenced symbols (derived-type names + shape params).
  std::map<std::string, std::set<std::string>> used_modules;
  /// struct name -> layout, one entry per distinct derived type in ``args`` whose ``fir::RecordType`` was reachable in
  /// the entry's signature.
  std::map<std::string, FortranStructLayout> struct_types;
};

/// Walks the entry function's block args IN ORDER, describing each as the caller sees it (pre-flatten). ``entry`` is
/// the mangled symbol (empty selects the single public function); returns empty args if none resolvable.
FortranInterfaceInfo extractFortranInterface(mlir::ModuleOp module, const std::string& entry);

/// Index of every fir.allocmem keyed by uniq_name, built with one module walk; passing it to the helpers below turns
/// their per-variable module.walk into an O(1) lookup (O(module+variables) vs O(variables x module)).
using AllocSitesIndex = std::map<std::string, std::vector<fir::AllocMemOp>>;

/// One module walk: every fir.allocmem keyed by uniq_name.
AllocSitesIndex buildAllocSitesIndex(mlir::ModuleOp module);

/// One module walk: the short names with an ALLOCATED()/ASSOCIATED() reader (a fir.box_addr of their box).
std::set<std::string> buildAllocatedReaderNames(mlir::ModuleOp module);

/// True iff ``declUniqName`` needs the ``<name>_allocated`` tracker: it has an ALLOCATE site or an
/// ALLOCATED()/ASSOCIATED() reader.
bool needsAllocatedTracker(const std::string& declUniqName, mlir::ModuleOp module, const AllocSitesIndex* idx,
                           const std::set<std::string>* readerNames);

/// Name of allocation site ``site``: the Fortran name, then ``x_alloc<N>``.
std::string allocAliasName(const std::string& fortran, unsigned site);

/// Every fir.allocmem whose uniq_name is ``<declName>.alloc``, in IR walk order; uses the prebuilt ``idx`` when given
/// instead of a module walk.
std::vector<fir::AllocMemOp> collectAllocSites(const std::string& declName, mlir::ModuleOp module,
                                               const AllocSitesIndex* idx = nullptr);

/// ALLOCATE sites partitioned into buffers: sites merging at an if join share one (branch-dependent extent), sequential
/// re-allocations get their own.
std::vector<std::vector<fir::AllocMemOp>> groupAllocSites(const std::string& declName, mlir::ModuleOp module,
                                                          const AllocSitesIndex* idx = nullptr);

}  // namespace hlfir_bridge
