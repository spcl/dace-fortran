# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""fparser-based single-TU module inliner (opt-in alternative to the regex ``merge_used_modules``).

Port of the source-text half of the upstream DaCe Fortran frontend: parse a multi-file project into one
fparser AST, resolve ``USE``, prune what the entry cannot reach, desugar, and serialise to one ``.f90``.
The SDFG translator is not vendored.

Public API: ``inline_to_single_tu`` (writes the file) and ``inline_to_ast`` (returns the tree).
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple, Union, cast

import fparser.two.Fortran2003 as f03
from fparser.api import get_reader
from fparser.two.C99Preprocessor import CPP_CLASS_NAMES
from fparser.two.parser import ParserFactory
from fparser.two.utils import Base, FortranSyntaxError, walk

from dace_fortran.entry_names import resolve_entry_name
from dace_fortran.external_functions import ExternalFunction, dont_inline_names, validate_registry
from dace_fortran.inliner.ast_desugaring import (
    analysis,
    cleanup,
    desugaring,
    optimizations,
    pruning,
    types,
    utils,
)
from dace_fortran.inliner.ast_desugaring import (
    specialize_at_source as specialize_at_source_mod,
)
from dace_fortran.inliner.ast_desugaring.monomorphize_rewrite import monomorphize_auto
from dace_fortran.inliner.ast_utils import atmost_one, children_of_type, singular
from dace_fortran.llvm_toolchain import require_flang
from dace_fortran.preprocess import INTRINSIC_MODULE_NAMES, with_generic_specifics

logger = logging.getLogger(__name__)

#: Stubs so ``USE iso_c_binding``/``iso_fortran_env`` parse without the standard library sources.
BUILTINS = """
! This file provides stub implementations for standard Fortran intrinsic modules.
! These are included during preprocessing to ensure that `USE` statements for
! these common modules can be resolved by the parser, even if the full
! standard library implementations are not available.

module iso_c_binding
  integer, parameter :: c_int8_t = 1, c_int16_t = 2, c_int32_t = 4, c_int64_t = 8
  integer, parameter :: c_char = c_int8_t, c_signed_char = c_char, c_bool = c_int8_t, c_int = c_int32_t, c_long = c_int, c_size_t = c_int64_t
  integer, parameter :: c_float = 4, c_double = 8

  type c_ptr
  end type c_ptr

  type c_funptr
  end type c_funptr

  type(c_ptr), parameter :: c_null_ptr = c_ptr()
  character(kind=c_char), parameter :: c_null_char = char(0)

  interface c_f_pointer
    module procedure :: cfp_logical_r3
  end interface c_f_pointer

  interface c_f_procpointer
  end interface c_f_procpointer

  interface c_loc
  end interface c_loc

  interface c_associated
    module procedure :: cass_cptr
  end interface c_associated
contains
  subroutine cfp_logical_r3(cptr, fptr, shape, lower)
    type(c_ptr), intent(in) :: cptr
    logical, pointer, intent(out) :: fptr(:, :, :)
    integer, optional :: shape(:)
    integer, optional :: lower(:)
  end subroutine cfp_logical_r3

  logical function cass_cptr(a, b)
    type(c_ptr), intent(in) :: a
    type(c_ptr), optional, intent(in) :: b
  end function cass_cptr
end module iso_c_binding

module iso_fortran_env
  integer, parameter :: real32 = 4
  integer, parameter :: real64 = 8
  integer, parameter :: int32 = 4
  integer, parameter :: int64 = 8
  integer, parameter :: error_unit = 0
  integer, parameter :: output_unit = 6
  character, parameter :: compiler_version = "", compiler_options = ""
end module iso_fortran_env
"""

#: Stubs surviving pruning (no entry point) must be dropped, or they collide with the compiler's modules.
BUILTIN_STUB_MODULE_NAMES = frozenset({"iso_c_binding", "iso_fortran_env"})

#: External libraries among :data:`INTRINSIC_MODULE_NAMES`. ``tolerate_external_uses`` (a self-contained
#: kernel extraction) drops their ``USE``s, since no ``.mod`` is on a downstream gfortran's path.
EXTERNAL_LIBRARY_MODULE_NAMES = frozenset({"omp_lib", "omp_lib_kinds", "openacc", "mpi", "mpi_f08"})


def _preserved_intrinsic_modules(ast: f03.Program) -> frozenset:
    """Compiler-provided modules whose ``USE`` is captured before the pipeline and restored after.

    Under ``tolerate_external_uses`` the external libraries are excluded, unless ``ast`` provides them as
    a stub ``MODULE``: the inlined halo mode injects ``module mpi``, and ``mo_mpi``'s raw ``mpi_*``
    calls then resolve against its assumed-type interfaces instead of needing
    ``-fallow-argument-mismatch``."""
    if not analysis.OPTIONS.tolerate_external_uses:
        return INTRINSIC_MODULE_NAMES
    provided = set()
    for ms in walk(ast, f03.Module_Stmt):
        nm = next(iter(children_of_type(ms, f03.Name)), None)
        if nm is not None:
            provided.add(nm.string.lower())
    return (INTRINSIC_MODULE_NAMES - EXTERNAL_LIBRARY_MODULE_NAMES) | (EXTERNAL_LIBRARY_MODULE_NAMES & provided)


def strip_builtin_stub_modules(ast: f03.Program) -> f03.Program:
    """Remove the injected intrinsic-module stubs (:data:`BUILTIN_STUB_MODULE_NAMES`) in place."""
    kept = []
    for child in ast.children:
        if isinstance(child, f03.Module):
            stmt = atmost_one(children_of_type(child, f03.Module_Stmt))
            name = stmt.children[1].string.lower() if stmt else None
            if name in BUILTIN_STUB_MODULE_NAMES:
                continue
        kept.append(child)
    if len(kept) != len(ast.children):
        ast.init(kept)
    return ast


def serialize_single_tu(ast: f03.Program) -> str:
    """The compilable text of an inlined AST. Strips the builtin stub modules from ``ast``."""
    # The partial ``iso_c_binding`` stub would shadow the real module (no ``c_ptr``).
    f90 = strip_builtin_stub_modules(ast).tofortran()
    # fparser drops the mandatory ``()`` of a no-argument ``SUBROUTINE foo() BIND(C)``.
    return re.sub(r"(?im)^(\s*(?:[A-Z_]+\s+)*SUBROUTINE\s+\w+)\s+(BIND\s*\()", r"\1() \2", f90)


def find_all_f90_files(root: Path) -> Iterable[Path]:
    """Yield every Fortran source under ``root`` (recursively), or ``root`` itself when it is a file."""
    if root.is_file():
        yield root
        return
    for pat in ("*.f90", "*.F90", "*.incf"):
        yield from sorted(root.rglob(pat))


class ParseConfig:
    """Configuration of one inliner run, canonicalising the accepted input forms (see
    :func:`inline_to_single_tu` for the parameters)."""

    __slots__ = (
        "ast_checkpoint_dir",
        "bodies_elsewhere",
        "config_injections",
        "consolidate_global_data",
        "do_not_prune",
        "do_not_prune_type_components",
        "do_not_rename",
        "drop_noop_calls",
        "entry_points",
        "f2py_safe",
        "keep_bind_c",
        "keep_type_components",
        "make_noop",
        "make_return_false",
        "monomorphize",
        "rename_specifics",
        "rename_uniquely",
        "sources",
        "specialize_at_source",
    )

    sources: dict[str, str]
    entry_points: list[types.SPEC]
    config_injections: list
    make_return_false: set[str]
    do_not_prune: list[types.SPEC]
    do_not_rename: list[types.SPEC]
    make_noop: list[types.SPEC]
    drop_noop_calls: set[str]
    ast_checkpoint_dir: Path | None
    bodies_elsewhere: set[types.SPEC]
    consolidate_global_data: bool
    rename_uniquely: bool
    do_not_prune_type_components: bool
    keep_type_components: dict[str, list[str]]
    monomorphize: bool
    rename_specifics: dict[str, str]
    specialize_at_source: list[str]
    f2py_safe: bool
    keep_bind_c: bool

    def __init__(
        self,
        sources: Union[None, list[Path], dict[str, str]] = None,
        entry_points: Union[None, types.SPEC, list[types.SPEC]] = None,
        do_not_prune: Union[None, types.SPEC, list[types.SPEC]] = None,
        do_not_rename: Union[None, types.SPEC, list[types.SPEC]] = None,
        make_noop: Union[None, types.SPEC, list[types.SPEC]] = None,
        ast_checkpoint_dir: Union[None, str, Path] = None,
        consolidate_global_data: bool = False,
        rename_uniquely: bool = False,
        do_not_prune_type_components: bool = False,
        keep_type_components: dict[str, Iterable[str]] | None = None,
        monomorphize: bool = True,
        rename_specifics: dict[str, str] | None = None,
        specialize_at_source: Iterable[str] | None = None,
        f2py_safe: bool = False,
        keep_bind_c: bool = False,
    ) -> None:
        # Make the configs canonical, by processing the various types upfront.
        if not sources:
            sources = {}
        elif isinstance(sources, list):
            sources = {str(p): Path(p).read_text() for p in sources}
        if not entry_points:
            entry_points = []
        elif isinstance(entry_points, tuple):
            entry_points = [entry_points]
        if not do_not_prune:
            do_not_prune = []
        elif isinstance(do_not_prune, tuple):
            do_not_prune = [do_not_prune]
        do_not_prune = list(set(entry_points + do_not_prune))
        if not do_not_rename:
            do_not_rename = []
        elif isinstance(do_not_rename, tuple):
            do_not_rename = [do_not_rename]
        do_not_rename = list(set(entry_points + do_not_rename))
        if not make_noop:
            make_noop = []
        elif isinstance(make_noop, tuple):
            make_noop = [make_noop]
        if isinstance(ast_checkpoint_dir, str):
            ast_checkpoint_dir = Path(ast_checkpoint_dir)

        self.sources = sources
        self.entry_points = entry_points
        self.config_injections = []
        # Stubbed LOGICAL functions returning .FALSE., a subset of ``make_noop``.
        self.make_return_false = set()
        self.do_not_prune = do_not_prune
        self.do_not_rename = do_not_rename
        self.make_noop = make_noop
        # Stubs of external functions: the real body is linked in later and may write anything.
        self.bodies_elsewhere = set()
        # The EXPLICIT make_noop names, snapshotted before the external stubs are merged in: calls to
        # these are dropped, calls to external stubs stay.
        self.drop_noop_calls = {s[-1].lower() for s in make_noop}
        self.ast_checkpoint_dir = ast_checkpoint_dir
        self.consolidate_global_data = consolidate_global_data
        self.rename_uniquely = rename_uniquely
        self.do_not_prune_type_components = do_not_prune_type_components
        # ``typename -> components`` kept in place through pruning.
        self.keep_type_components = {
            t.lower(): [c.lower() for c in comps] for t, comps in (keep_type_components or {}).items()
        }
        # Collapse single-level abstract ``CLASS(base)`` dispatch into static calls (the bridge cannot
        # lower it). No-op without live dispatch.
        self.monomorphize = monomorphize
        # ``old -> new`` for a specific sharing its generic's name (cleanup.rename_clashing_specifics).
        self.rename_specifics = dict(rename_specifics or {})
        # Subprograms inlined per call site. ICON's ``sync_patch_array`` rebinds a pointer under a
        # ``typ`` ladder the bridge cannot lower while ``typ`` is symbolic, and HLFIR inlining is too late.
        self.specialize_at_source = [n.lower() for n in (specialize_at_source or [])]
        # f2py safety (empty-type placeholder, CLASS -> TYPE stub dummies). Off keeps a gfortran-only
        # extraction byte-identical to its committed TU.
        self.f2py_safe = f2py_safe
        # ``BIND(C)`` on subprograms in the output. Off for the HLFIR path: flang names a ``BIND(C)`` symbol by
        # its binding label, and the bridge looks procedures up by their Fortran names.
        self.keep_bind_c = keep_bind_c

    def set_all_possible_entry_points_from(self, ast: f03.Program) -> None:
        """Make every top-level subprogram / main program an entry point."""
        self.entry_points = [
            analysis.ident_spec(singular(children_of_type(c, utils.NAMED_STMTS_OF_INTEREST_CLASSES)))
            for c in walk(ast, utils.ENTRY_POINT_OBJECT_CLASSES)
            if isinstance(c, utils.ENTRY_POINT_OBJECT_CLASSES)
        ]
        self.do_not_prune = list(set(self.entry_points + self.do_not_prune))

    def avoid_pruning_type_components(self, ast: f03.Program) -> None:
        """Mark every derived-type component to be preserved during pruning."""
        ident_map = analysis.identifier_specs(ast)
        comp_specs = [k for k, v in ident_map.items() if isinstance(v, f03.Component_Decl)]
        self.do_not_prune = list(set(comp_specs + self.do_not_prune))

    def keep_named_type_components(self, ast: f03.Program) -> None:
        """Keep the :attr:`keep_type_components` components through pruning. Specs are
        ``(module, type, component)``: match the last two, so the caller need not name the module."""
        if not self.keep_type_components:
            return
        ident_map = analysis.identifier_specs(ast)
        keep: list[types.SPEC] = []
        for spec, node in ident_map.items():
            if not isinstance(node, f03.Component_Decl) or len(spec) < analysis.MODULE_MEMBER_DEPTH:
                continue
            tname, cname = spec[-2].lower(), spec[-1].lower()
            if cname in self.keep_type_components.get(tname, ()):
                keep.append(spec)
        self.do_not_prune = list(set(keep + self.do_not_prune))


def top_level_objects_map(ast: f03.Program, path: str) -> dict[str, Base]:
    """``{lowercase name: node}`` of the top-level units. Leftover cpp directives are warned and skipped."""
    out: dict[str, Base] = {}
    for top in ast.children:
        if type(top).__name__ in CPP_CLASS_NAMES:
            logger.warning(
                "Resolve the C++ preprocessor statements before starting to do anything with it; got `%s` in %s",
                top,
                path,
            )
            continue
        name = utils.find_name_of_node(top)
        assert name
        out[name.lower()] = top
    return out


def _get_toplevel_objects(
    path: str, f90: str, parser: Callable[..., f03.Program], sources: dict[str, str]
) -> dict[str, Base]:
    """Parse one source file, resolve its ``INCLUDE`` statements by text
    substitution from ``sources``, and map its top-level objects."""
    assert isinstance(f90, str)
    try:
        # cpp does not resolve Fortran INCLUDE statements.
        cast = parser(get_reader(f90))
        inc_map = {}
        for inc in walk(cast, f03.Include_Stmt):
            (file,) = inc.children
            repls = {k: c for k, c in sources.items() if k.endswith(f"{file}")}
            if not repls:
                logger.warning("Could not find the file to include `%s` in %s; moving on", inc, path)
                continue
            if len(repls) > 1:
                logger.warning(
                    "Found multiple candidate files to include `%s` in %s: %s; proceeding arbitrarily",
                    inc,
                    path,
                    sorted(repls.keys()),
                )
            _, content = repls.popitem()
            inc_map[inc.tofortran()] = content
        if inc_map:
            f90_again = cast.tofortran()
            for k, v in inc_map.items():
                f90_again = f90_again.replace(k, v)
            cast = parser(get_reader(f90_again))
        return top_level_objects_map(cast, path)
    except FortranSyntaxError as e:
        logger.warning("Could not parse `%s`; got %s", path, e)
        return {}


def construct_full_ast(
    sources: dict[str, str], parser: Callable[..., f03.Program], entry_points: Iterable[types.SPEC] | None = None
) -> f03.Program:
    """Combine every source file into one AST, resolving ``INCLUDE`` and pruning modules unreachable
    from ``entry_points`` (``None`` keeps all)."""
    tops: dict[str, Base] = {}
    for path, f90 in sources.items():
        ctops = _get_toplevel_objects(path, f90, parser=parser, sources=sources)
        if ctops.keys() & tops.keys():
            logger.warning("Found duplicate names for top-level objects: %s", ctops.keys() & tops.keys())
        tops.update(ctops)

    ast = f03.Program(get_reader(""))
    ast.content = []
    for v in tops.values():
        utils.append_children(ast, v)

    return pruning.keep_sorted_used_modules(ast, entry_points)


def _module_name_of_use(use: f03.Use_Stmt) -> str | None:
    """Lowercased module name of a ``USE`` statement."""
    nm = next(iter(children_of_type(use, f03.Name)), None)
    return nm.string.lower() if nm else None


class VisibleNames(NamedTuple):
    bound: set[str]
    whole_use_modules: set[str]


def _scope_visible_names(scope: Base, host_spec: f03.Specification_Part | None) -> VisibleNames:
    """Names bound in ``scope`` (own name, dummies, entities, ``USE`` imports, plus the host module's)
    that must not be re-imported, and the modules imported whole."""
    visible: set[str] = set()
    whole_use_mods: set[str] = set()
    own_stmt = atmost_one(children_of_type(scope, (f03.Subroutine_Stmt, f03.Function_Stmt, f03.Program_Stmt)))
    if own_stmt is not None:
        for nm in walk(own_stmt, f03.Name):  # proc name + dummy-arg names (+ result)
            visible.add(nm.string.lower())
    own_spec = atmost_one(children_of_type(scope, f03.Specification_Part))
    for spec in (own_spec, host_spec):
        if spec is None:
            continue
        for use in walk(spec, f03.Use_Stmt):
            only = atmost_one(children_of_type(use, f03.Only_List))
            if only is None:
                mnm = _module_name_of_use(use)
                if mnm:
                    whole_use_mods.add(mnm)
            else:
                for nm in walk(only, f03.Name):  # ONLY: a, b => c -> a, b, c all blocked
                    visible.add(nm.string.lower())
        for ent in walk(spec, f03.Entity_Decl):
            nm = next(iter(children_of_type(ent, f03.Name)), None)
            if nm:
                visible.add(nm.string.lower())
    return VisibleNames(visible, whole_use_mods)


def _insert_spec_part(scope: Base, source: str) -> None:
    """Give ``scope`` a Specification_Part parsed from ``source``, right after its opening statement."""
    kids = list(scope.children)
    kids.insert(1, f03.Specification_Part(get_reader(source)))
    utils.set_children(scope, kids)


def _prepend_use(scope: Base, clause: str) -> None:
    """Put a ``USE`` statement ahead of ``IMPLICIT`` and the declarations of ``scope``."""
    spec = atmost_one(children_of_type(scope, f03.Specification_Part))
    if spec is not None:
        utils.prepend_children(spec, f03.Use_Stmt(clause))
    else:
        _insert_spec_part(scope, clause)


_SCOPE_CLASSES = (f03.Module, f03.Main_Program, f03.Subroutine_Subprogram, f03.Function_Subprogram)


def _scope_qualname(scope: Base) -> tuple[str, ...]:
    """Lowercased names of the enclosing program units, root first. Keys a scope across the pipeline."""
    names: list[str] = []
    node: Base | None = scope
    while node is not None:
        if isinstance(node, _SCOPE_CLASSES):
            nm = utils.find_name_of_node(node)
            if nm:
                names.append(nm.lower())
        node = node.parent
    return tuple(reversed(names))


def collect_intrinsic_uses(ast: f03.Program) -> dict[tuple[str, ...], list[str]]:
    """Every ``USE`` of a preserved intrinsic module, keyed by the qualified name of its scope."""
    preserved = _preserved_intrinsic_modules(ast)
    captured: dict[tuple[str, ...], list[str]] = {}
    for use in walk(ast, f03.Use_Stmt):
        if _module_name_of_use(use) not in preserved:
            continue
        scope = utils.find_ancestor(use, _SCOPE_CLASSES)
        if scope is None:
            continue
        captured.setdefault(_scope_qualname(scope), []).append(str(use).strip())
    return captured


def restore_intrinsic_uses(ast: f03.Program, captured: dict[tuple[str, ...], list[str]]) -> f03.Program:
    """Re-add the ``USE``s captured by :func:`collect_intrinsic_uses` to their scopes."""
    if not captured:
        return ast
    # The pipeline leaves partial ``ONLY:`` imports of the stripped stubs' names, without
    # ``, INTRINSIC``, which flang rejects: replace them all with the originals.
    preserved = _preserved_intrinsic_modules(ast)
    for use in list(walk(ast, f03.Use_Stmt)):
        if _module_name_of_use(use) in preserved:
            utils.remove_self(use)
    # An external-library stub module can be folded away and pruned (the halo ``module mpi`` of
    # constants). Restoring its ``USE`` would dangle, as flang has no ``mpi.mod``.
    still_defined = {
        (stmt.children[1].string.lower() if stmt else None)
        for m in walk(ast, f03.Module)
        for stmt in [atmost_one(children_of_type(m, f03.Module_Stmt))]
    }
    for scope in walk(ast, _SCOPE_CLASSES):
        for clause in captured.get(_scope_qualname(scope), []):
            mod = _module_name_of_use(f03.Use_Stmt(clause))
            if mod in EXTERNAL_LIBRARY_MODULE_NAMES and mod not in still_defined:
                continue  # stub folded + pruned -> restoring would dangle
            _prepend_use(scope, clause)
    return ast


def _interface_block_decl_names(ib: f03.Interface_Block) -> set[str]:
    """The lower-cased names of the procedures an ``INTERFACE`` block declares."""
    return {
        nm.lower()
        for nm in (utils.find_name_of_stmt(s) for s in walk(ib, (f03.Function_Stmt, f03.Subroutine_Stmt)))
        if nm
    }


def collect_external_interfaces(ast: f03.Program) -> dict[tuple[str, ...], list[str]]:
    """``INTERFACE`` blocks declaring procedures defined nowhere in the project (C library ``BIND(C)``),
    keyed by scope. The pipeline removes them, but the serialised Fortran needs them to compile."""
    defined = utils.defined_proc_names(ast)
    captured: dict[tuple[str, ...], list[str]] = {}
    for ib in walk(ast, f03.Interface_Block):
        # ABSTRACT blocks are templates, not link-time procedures, and their ``IMPORT``ed types may be
        # pruned, which would leave a dangling ``IMPORT``.
        istmt = ib.children[0]
        if isinstance(istmt, f03.Interface_Stmt) and istmt.children[0] == "ABSTRACT":
            continue
        decl = _interface_block_decl_names(ib)
        # Skip generic interfaces and those a local procedure backs: the pipeline resolves them.
        if not decl or (decl & defined):
            continue
        scope = utils.find_ancestor(ib, _SCOPE_CLASSES)
        if scope is None:
            continue
        captured.setdefault(_scope_qualname(scope), []).append(str(ib))
    return captured


def restore_external_interfaces(ast: f03.Program, captured: dict[tuple[str, ...], list[str]]) -> f03.Program:
    """Re-insert the blocks captured by :func:`collect_external_interfaces` into their scopes."""
    if not captured:
        return ast
    for scope in walk(ast, _SCOPE_CLASSES):
        blocks = captured.get(_scope_qualname(scope))
        if not blocks:
            continue
        spec = atmost_one(children_of_type(scope, f03.Specification_Part))
        # The pipeline may have left a mangled copy (``BIND(C)`` stripped, kinds folded) that text
        # dedup misses, giving a second declaration. The verbatim capture replaces it.
        captured_names = {
            n for text in blocks for n in _interface_block_decl_names(f03.Interface_Block(get_reader(text)))
        }
        if spec is not None:
            for ib in list(walk(spec, f03.Interface_Block)):
                if _interface_block_decl_names(ib) & captured_names:
                    utils.remove_self(ib)
        present = {str(ib) for ib in walk(spec, f03.Interface_Block)} if spec is not None else set()
        for text in blocks:
            if text in present:
                continue
            if spec is None:
                _insert_spec_part(scope, text)
                spec = atmost_one(children_of_type(scope, f03.Specification_Part))
            else:
                utils.append_children(spec, f03.Interface_Block(get_reader(text)))
            present.add(text)
    return ast


def restore_cross_module_uses(ast: f03.Program) -> f03.Program:
    """Restore in place the ``USE <mod>, ONLY: <proc>`` statements the pipeline dropped, which a real
    compiler needs. Local names, dummies, existing imports and procedures defined in several modules
    are left alone, so a local array sharing a procedure's name is never imported."""
    # Map each module-procedure name to its defining module(s).
    proc_mods: dict[str, set[str]] = {}
    for mod in walk(ast, f03.Module):
        mname = utils.find_name_of_stmt(singular(children_of_type(mod, f03.Module_Stmt)))
        subpart = atmost_one(children_of_type(mod, f03.Module_Subprogram_Part))
        if not mname or subpart is None:
            continue
        for sp in children_of_type(subpart, (f03.Subroutine_Subprogram, f03.Function_Subprogram)):
            pname = utils.find_name_of_node(sp)
            if pname:
                proc_mods.setdefault(pname.lower(), set()).add(mname.lower())
    unique_proc_mod = {p: next(iter(m)) for p, m in proc_mods.items() if len(m) == 1}
    if not unique_proc_mod:
        return ast

    # Planned per target node, so sibling procedures needing one import add it once at module level.
    plan: dict[int, tuple[Base, dict[str, set[str]]]] = {}
    planned: dict[int, set[str]] = {}
    for scope in walk(ast, (f03.Subroutine_Subprogram, f03.Function_Subprogram, f03.Main_Program)):
        exec_part = atmost_one(children_of_type(scope, f03.Execution_Part))
        if exec_part is None:
            continue
        # The USE goes into the enclosing module (host association), else the scope itself.
        host = utils.find_ancestor(scope, f03.Module)
        cmod, host_spec, target = None, None, scope
        if isinstance(host, f03.Module):
            cmod = utils.find_name_of_stmt(singular(children_of_type(host, f03.Module_Stmt)))
            cmod = cmod.lower() if cmod else None
            host_spec = atmost_one(children_of_type(host, f03.Specification_Part))
            target = host

        visible, whole_use_mods = _scope_visible_names(scope, host_spec)
        refs: set[str] = set()
        for call in walk(exec_part, f03.Call_Stmt):
            nm = next(iter(children_of_type(call, f03.Name)), None)
            if nm:
                refs.add(nm.string.lower())
        for ref in walk(exec_part, (f03.Function_Reference, f03.Part_Ref)):
            nm = next(iter(children_of_type(ref, f03.Name)), None)
            if nm:
                refs.add(nm.string.lower())

        tid = id(target)
        seen = planned.setdefault(tid, set())
        for rn in sorted(refs):
            if rn in visible or rn in seen:
                continue
            tgt = unique_proc_mod.get(rn)
            if not tgt or tgt == cmod or tgt in whole_use_mods:
                continue
            plan.setdefault(tid, (target, {}))[1].setdefault(tgt, set()).add(rn)
            seen.add(rn)

    for target, mod_procs in plan.values():
        for mod, procs in sorted(mod_procs.items()):
            _prepend_use(target, f"use {mod}, only: {', '.join(sorted(procs))}")
    return ast


class ProcBinding(NamedTuple):
    stmt: f03.Base
    name: str
    spec: f03.Language_Binding_Spec


def collect_proc_bindings(ast: f03.Program) -> list[ProcBinding]:
    """The ``BIND(C)`` suffix of every subprogram definition, which the pipeline strips. ``INTERFACE`` bodies
    are captured whole by :func:`collect_external_interfaces`."""
    return [
        ProcBinding(spec_owner, spec_owner.children[1].string, spec)
        for spec in walk(ast, f03.Language_Binding_Spec)
        if utils.find_ancestor(spec, f03.Interface_Block) is None
        for spec_owner in [utils.find_ancestor(spec, (f03.Subroutine_Stmt, f03.Function_Stmt))]
        if spec_owner is not None
    ]


def restore_proc_bindings(bindings: list[ProcBinding]) -> None:
    """Re-attach in place the suffixes of :func:`collect_proc_bindings`. A renamed procedure keeps its C name.

    :raises ValueError: for a ``BIND(C)`` procedure that was given the consolidated global-data argument.
    """
    for stmt, name, spec in bindings:
        prefix, new_name, dummies, tail = stmt.children
        if dummies is not None and cleanup.GLOBAL_DATA_OBJ_NAME in (str(d).lower() for d in dummies.children):
            raise ValueError(
                f"consolidate_global_data is unsupported with BIND(C) procedure {name!r}: the consolidated "
                "derived-type argument is not interoperable"
            )
        if spec.children[0] is None and new_name.string != name:
            spec = f03.Language_Binding_Spec(f'BIND(C, NAME="{name}")')
        if isinstance(tail, f03.Suffix):
            utils.set_children(tail, (tail.children[0], spec))
        else:
            utils.set_children(stmt, (prefix, new_name, dummies, spec))


def _external_noop_specs(ast: f03.Program, names: Iterable[str]) -> list[types.SPEC]:
    """``make_noop`` specs of the subprograms in ``names`` and of the specifics of a generic among them."""
    targets = with_generic_specifics(ast.tofortran(), names)
    specs = (analysis.ident_spec(fn) for fn in walk(ast, (f03.Subroutine_Stmt, f03.Function_Stmt)))
    return [spec for spec in specs if spec[-1] in targets]


#: ``/group/ obj, obj, ...`` segment of a ``NAMELIST`` statement.
_NAMELIST_GROUP_RE = re.compile(r"/\s*(\w+)\s*/\s*([^/]+)")


def _prune_namelists_to_declared(ast: f03.Program) -> None:
    """Restrict each ``NAMELIST`` to variables pruning kept (dropping emptied ones), else the TU names
    undeclared variables. Run after pruning."""
    declared = {
        nm.string.lower()
        for ed in walk(ast, f03.Entity_Decl)
        for nm in (next(iter(children_of_type(ed, f03.Name)), None),)
        if nm is not None
    }
    for nml in list(walk(ast, f03.Namelist_Stmt)):
        groups = []
        for grp, objs in _NAMELIST_GROUP_RE.findall(str(nml)):
            kept = [o.strip() for o in objs.split(",") if o.strip().lower() in declared]
            if kept:
                groups.append(f"/{grp}/ {', '.join(kept)}")
        if not groups:
            utils.remove_self(nml)
        elif " ".join(groups) != str(nml).split("NAMELIST", 1)[-1].strip():
            utils.replace_node(nml, f03.Namelist_Stmt(get_reader("NAMELIST " + " ".join(groups))))


def create_fparser_ast(cfg: ParseConfig) -> f03.Program:
    """Parse the configured sources into one combined, lowercased AST."""
    parser = ParserFactory().create(std="f2008")
    ast = construct_full_ast(cfg.sources, parser, cfg.entry_points or None)
    ast = cleanup.lower_identifier_names(ast)
    assert isinstance(ast, f03.Program)
    return ast


def _checkpoint_ast(cfg: ParseConfig, name: str, ast: f03.Program) -> None:
    """Dump an intermediate AST as Fortran into the checkpoint dir, if set."""
    if cfg.ast_checkpoint_dir:
        cfg.ast_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with open(cfg.ast_checkpoint_dir.joinpath(name), "w") as f:
            f.write(ast.tofortran())


def run_fparser_transformations(ast: f03.Program, cfg: ParseConfig, *, optimize: bool = True) -> f03.Program:
    """Turn the raw combined AST into a simplified, self-contained single-TU AST.

    :param ast: combined AST from :func:`create_fparser_ast`.
    :param cfg: the run's configuration.
    :param optimize: run constant propagation, branch and entity pruning. The HLFIR build path turns it
        off: flang and the bridge fold constants, and the optimizers are fragile on inlined calls.
    """
    if not cfg.entry_points:
        cfg.set_all_possible_entry_points_from(ast)
    if cfg.do_not_prune_type_components:
        cfg.avoid_pruning_type_components(ast)
    # Before the first prune, or members only a sibling kernel reads are gone.
    cfg.keep_named_type_components(ast)
    # The pipeline strips these, so capture them now and restore them at the end.
    captured_intrinsic_uses = collect_intrinsic_uses(ast)
    captured_external_interfaces = collect_external_interfaces(ast)
    captured_bindings = collect_proc_bindings(ast) if cfg.keep_bind_c else []
    _checkpoint_ast(cfg, "ast_v0.f90", ast)

    if cfg.make_noop:
        logger.debug("FParser Op: Making certain functions no-op in the AST...")
        noop_missed: set[types.SPEC] = set(cfg.make_noop)
        # f2py only: a stubbed module procedure with a CLASS dummy gives a NULL f2py module entry
        # (import segfault). An ABSTRACT type is never demoted, ``TYPE(abstract)`` is illegal.
        abstract_type_names = set()
        if cfg.f2py_safe:
            for dtd in walk(ast, f03.Derived_Type_Def):
                head, _, tail = str(walk(dtd, f03.Derived_Type_Stmt)[0]).partition("::")
                if "ABSTRACT" in head.upper():
                    abstract_type_names.add((tail.strip() or head.strip()).split("(")[0].split()[-1].lower())
        for fn in walk(ast, (f03.Function_Stmt, f03.Subroutine_Stmt)):
            fnspec = analysis.ident_spec(fn)
            if fnspec not in cfg.make_noop:
                continue
            noop_missed.discard(fnspec)
            expart = atmost_one(children_of_type(fn.parent, f03.Execution_Part))
            if expart:
                utils.remove_self(expart)
            if cfg.f2py_safe:
                spec_part = atmost_one(children_of_type(fn.parent, f03.Specification_Part))
                if spec_part is not None:
                    for dts in walk(spec_part, f03.Declaration_Type_Spec):
                        kw, tname = dts.children
                        if (
                            str(kw).upper() == "CLASS"
                            and isinstance(tname, f03.Type_Name)
                            and str(tname).lower() not in abstract_type_names
                        ):
                            utils.replace_node(dts, f03.Declaration_Type_Spec(f"TYPE({tname})"))
            # Return-false stubs need a body, or the LOGICAL result stays undefined.
            if isinstance(fn, f03.Function_Stmt) and fnspec[-1].lower() in cfg.make_return_false:
                result = utils.function_result_name(fn)
                end = fn.parent.children[-1]  # End_Function_Stmt stays last
                utils.replace_node(end, (f03.Execution_Part(get_reader(f"{result} = .FALSE.\n")), end))
        if noop_missed:
            logger.warning("The following functions could not be found for making no-op: %s", noop_missed)

    if cfg.monomorphize:
        # Before procedure-call deconstruction and pruning, which would drop the concrete arm
        # overrides of a still-polymorphic dispatch as unreferenced.
        stats = monomorphize_auto(ast)
        if any(
            (
                stats.locals_rewritten,
                stats.components_rewritten,
                stats.interposers_cloned,
                stats.declarations_retyped,
                stats.pointer_constructors_cloned,
                stats.dummy_dispatch_cloned,
            )
        ):
            logger.debug("FParser Op: monomorphised abstract dispatch: %s", stats)
            _checkpoint_ast(cfg, "ast_v0b.f90", ast)

    logger.debug("FParser Op: Removing local indirections from AST...")
    # fparser splits spec/exec parts after a statement function (ECMWF includes): merge them first.
    ast = desugaring.coalesce_split_specification_parts(ast)
    ast = desugaring.deconstruct_enums(ast)
    ast = desugaring.deconstruct_associations(ast, cfg.bodies_elsewhere)
    ast = cleanup.remove_access_and_bind_statements(ast, keep_data_bindings=cfg.keep_bind_c)
    ast = desugaring.deconstruct_goto_statements(ast)
    ast = desugaring.deconstruct_external_statements(ast)
    # Prune coarsely early: later alias maps need full resolution.
    ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
    ast.init([n for n in ast.children if n is not None])
    _checkpoint_ast(cfg, "ast_v1.f90", ast)

    logger.debug("FParser Op: Removing remote indirections from AST...")
    ast = cleanup.correct_for_function_calls(ast)
    ast = desugaring.deconstruct_statement_functions(ast)
    ast = desugaring.deconstruct_procedure_calls(ast)

    # Drop calls to EXPLICIT noops (after deconstruct_procedure_calls made them plain CALLs), so the
    # stubs prune away: f2py cannot wrap CLOUDSC's PERFORMANCE_TIMER stubs. External stubs keep calls.
    def drop_explicit_noop_calls(a: f03.Program) -> None:
        # A ``<name>_deconproc_<n>`` clone of a noop is a noop.
        def is_noop_name(nm: str) -> bool:
            nm = nm.lower()
            if nm in cfg.drop_noop_calls:
                return True
            base = nm.rsplit("_deconproc_", 1)[0]
            return base != nm and base in cfg.drop_noop_calls

        for call in walk(a, f03.Call_Stmt):
            callee, _ = call.children
            if isinstance(callee, f03.Name) and is_noop_name(callee.string):
                utils.remove_self(call)

    if cfg.drop_noop_calls:
        drop_explicit_noop_calls(ast)
    ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
    ast_f90_old, ast_f90_new = None, ast.tofortran()
    while not ast_f90_old or ast_f90_old != ast_f90_new:
        ast = cleanup.correct_for_function_calls(ast)
        ast = desugaring.deconstruct_interface_calls(ast)
        # Calls resolved only inside this loop get the same treatment.
        if cfg.drop_noop_calls:
            drop_explicit_noop_calls(ast)
        ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
        ast_f90_old, ast_f90_new = ast_f90_new, ast.tofortran()
    if walk(ast, f03.Interface_Stmt):
        _checkpoint_ast(cfg, "ast_v1.error.f90", ast)
        if not analysis.OPTIONS.tolerate_external_uses:
            raise RuntimeError("Could not remove all the interfaces from AST")
        # A kept-external generic called only from unreachable code may stay unresolved. It is still
        # valid Fortran, and the final gfortran gate rejects a TU that does not compile.
        surviving = sorted(
            {name for i in walk(ast, f03.Interface_Stmt) if (name := utils.find_name_of_stmt(i)) is not None}
        )
        logger.warning(
            "Left %d generic interface(s) unresolved while tolerating externals: %s",
            len(surviving),
            ", ".join(surviving),
        )
    ast = cleanup.correct_for_function_calls(ast)
    _checkpoint_ast(cfg, "ast_v2.f90", ast)

    # After generic/type-bound resolution (call names are concrete) and before the fold loop, which
    # collapses the now-constant ``typ`` ladder.
    if cfg.specialize_at_source:
        n_sub, n_fun = specialize_at_source_mod.specialize_at_source(ast, cfg.specialize_at_source)
        if n_sub or n_fun:
            logger.debug(
                "FParser Op: specialized-at-source %d subprogram call(s) + %d function ref(s): %s",
                n_sub,
                n_fun,
                cfg.specialize_at_source,
            )
            ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
            _checkpoint_ast(cfg, "ast_v2b.f90", ast)

    ast_f90_old, ast_f90_new = None, ast.tofortran()
    while not ast_f90_old or ast_f90_old != ast_f90_new:
        logger.debug("FParser Op: Coarsely pruning the AST...")
        ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
        if optimize:
            ast = optimizations.inject_const_evals(ast, cfg.config_injections)
            ast = optimizations.make_practically_constant_arguments_constants(ast, cfg.entry_points)
            ast = optimizations.exploit_locally_constant_variables(ast)
            ast = optimizations.const_eval_nodes(ast)
            ast = pruning.prune_branches(ast)
            # Not in merge mode: it removes the declaration of an unused F77 named constant but leaves
            # the orphaned ``PARAMETER`` statement (NPB LU's ``tolrsd*_def``), which fails to compile.
            ast = pruning.prune_unused_objects(ast, cfg.do_not_prune, f2py_safe=cfg.f2py_safe)
        ast = pruning.consolidate_uses(ast)
        ast_f90_old, ast_f90_new = ast_f90_new, ast.tofortran()
    logger.debug("FParser Op: AST-size settled at %d lines.", len(ast_f90_new.splitlines()))
    _checkpoint_ast(cfg, "ast_v3.f90", ast)

    if analysis.OPTIONS.tolerate_external_uses:
        # Comm-pattern abstract interfaces whose IMPORTed types were pruned.
        ast = pruning.prune_dangling_interface_bodies(ast)
        _checkpoint_ast(cfg, "ast_v3b.f90", ast)

    if cfg.consolidate_global_data:
        logger.debug("FParser Op: Consolidating the global variables of the AST...")
        ast = cleanup.consolidate_global_data_into_arg(ast)
        ast = pruning.prune_coarsely(ast, cfg.do_not_prune)
        _checkpoint_ast(cfg, "ast_v4.f90", ast)

    if cfg.rename_uniquely:
        logger.debug("FParser Op: Rename uniquely...")
        ast = cleanup.assign_globally_unique_subprogram_names(ast, set(cfg.do_not_rename))
        ast = cleanup.assign_globally_unique_variable_names(ast, set(cfg.do_not_rename))
        ast = pruning.consolidate_uses(ast)
        _checkpoint_ast(cfg, "ast_v5.f90", ast)

    # Restore what the pipeline stripped. No ``consolidate_uses`` afterwards: it would strip it again.
    ast = restore_cross_module_uses(ast)
    ast = restore_intrinsic_uses(ast, captured_intrinsic_uses)
    ast = restore_external_interfaces(ast, captured_external_interfaces)
    restore_proc_bindings(captured_bindings)
    _checkpoint_ast(cfg, "ast_v6.f90", ast)

    return ast


def parse_and_improve(sources: dict[str, str], entry_points: Iterable[types.SPEC] | None = None) -> f03.Program:
    """Parse ``sources`` and apply only ``correct_for_function_calls``, for the ported unit tests."""
    parser = ParserFactory().create(std="f2008")
    ast = construct_full_ast(sources, parser, entry_points=entry_points)
    ast = cleanup.correct_for_function_calls(ast)
    assert isinstance(ast, f03.Program)
    return ast


def _entry_to_spec(source: str, entry: str | None) -> types.SPEC | None:
    """``entry`` (``proc`` / ``module::proc``) as an entry-point SPEC, through the same
    ``resolve_entry_name`` as the HLFIR build path. ``None`` passes through."""
    if entry is None:
        return None
    module, proc = resolve_entry_name([source], entry)
    return (module, proc) if module else (proc,)


#: One physical ``!$acc`` sentinel line (directive opener or continuation piece).
_ACC_SENTINEL_LINE_RE = re.compile(r"^\s*!\s*\$\s*acc\b", re.IGNORECASE)
#: Marker-call name stem; the ``dace_`` namespace is reserved for generated names.
_ACC_MARKER_STEM = "dace_acc_dirmark_"
#: A serialised marker call in the emitted single-TU text.
_ACC_MARKER_CALL_RE = re.compile(rf"^\s*CALL\s+{_ACC_MARKER_STEM}(\d+)\s*$", re.IGNORECASE)
#: Specification-part directives stay comments (and are lost): a CALL marker there does not parse.
_ACC_SPEC_PART_HEADS = frozenset({"declare", "routine"})


class EncodedAccDirectives(NamedTuple):
    sources: dict[str, str]
    directives: dict[int, list[str]]


def encode_acc_directives(src_map: dict[str, str]) -> EncodedAccDirectives:
    """Replace each ``!$acc`` directive (continuations joined) with a marker ``CALL``, which survives
    fparser's comment dropping and is pruned with the code it annotates.

    :param src_map: ``{name: source}``.
    :returns: rewritten sources and ``{marker number: original lines}``.
    """
    table: dict[int, list[str]] = {}
    out_map: dict[str, str] = {}
    counter = 0
    for name, text in src_map.items():
        lines = text.splitlines()
        out: list[str] = []
        i = 0
        while i < len(lines):
            if not _ACC_SENTINEL_LINE_RE.match(lines[i]):
                out.append(lines[i])
                i += 1
                continue
            block = [lines[i]]
            while lines[i].rstrip().endswith("&") and i + 1 < len(lines) and _ACC_SENTINEL_LINE_RE.match(lines[i + 1]):
                i += 1
                block.append(lines[i])
            i += 1
            first = _ACC_SENTINEL_LINE_RE.match(block[0])
            if first is None:
                raise ValueError(f"not a !$acc sentinel line: {block[0]!r}")
            head = re.match(r"\s*([A-Za-z_]\w*)", block[0][first.end() :])
            if head is not None and head.group(1).lower() in _ACC_SPEC_PART_HEADS:
                out.extend(block)
                continue
            indent = block[0][: len(block[0]) - len(block[0].lstrip())]
            table[counter] = block
            out.append(f"{indent}CALL {_ACC_MARKER_STEM}{counter}")
            counter += 1
        out_map[name] = "\n".join(out) + ("\n" if text.endswith("\n") else "")
    return EncodedAccDirectives(out_map, table)


def decode_acc_directives(text: str, table: dict[int, list[str]]) -> str:
    """Turn surviving marker CALLs of serialised Fortran back into their ``!$acc`` lines."""
    out: list[str] = []
    for line in text.splitlines():
        match = _ACC_MARKER_CALL_RE.match(line)
        if match is not None and int(match.group(1)) in table:
            out.extend(table[int(match.group(1))])
        else:
            out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


#: fparser cannot parse a standalone ``CONTIGUOUS :: a`` statement, which is inert under DaCe's
#: contiguity assumption. Commented out rather than deleted to keep line numbers.
_STANDALONE_CONTIGUOUS_RE = re.compile(r"(?im)^([ \t]*)CONTIGUOUS([ \t]*::.*)$")


def _strip_unparseable_attrs(text: str) -> str:
    """Comment out the attribute statements fparser cannot parse."""
    return _STANDALONE_CONTIGUOUS_RE.sub(r"\1! CONTIGUOUS\2", text)


def _cpp_expand_one(name: str, content: str, *, defines: list[str], include_dirs: list[Path], flang: str | None) -> str:
    """Expand cpp (flang ``-cpp -E -P``) in one source: fparser runs none. ``-P`` drops the linemarkers
    fparser rejects."""
    with tempfile.TemporaryDirectory() as td:
        # ``.F90`` for cpp, the basename for diagnostics.
        stem = Path(name).stem or "src"
        srcf = Path(td) / f"{stem}.F90"
        srcf.write_text(content)
        # Co-located includes live next to the real source.
        local = Path(name).parent
        inc = ([local] if local.is_dir() else []) + list(include_dirs)
        cmd = [flang or require_flang(), "-cpp", "-E", "-P", "-U_OPENMP", "-U_OPENACC"]
        cmd += [f"-D{d}" for d in defines]
        cmd += [f"-I{Path(d)}" for d in inc]
        cmd += [str(srcf)]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"cpp preprocessing failed for {name!r} (exit {proc.returncode}):\n{proc.stderr.strip()}"
            )
        return _strip_unparseable_attrs(proc.stdout)


def cpp_expand_sources(
    src_map: dict[str, str],
    *,
    defines: Iterable[str] = (),
    include_dirs: Iterable[Union[str, Path]] = (),
    flang: str | None = None,
) -> dict[str, str]:
    """cpp-expand every source of a ``{name: content}`` map (``expand_cpp=True`` of the inline entry
    points).

    :param src_map: ``{name: content}``.
    :param defines: cpp macros selecting ``#ifdef`` arms.
    :param include_dirs: must hold the ``.inc`` headers (ICON: ``src/include``).
    :param flang: flang executable, found on the system when omitted.
    """
    defs = list(defines)
    incs = [Path(d) for d in include_dirs]
    return {
        name: _cpp_expand_one(name, content, defines=defs, include_dirs=incs, flang=flang)
        for name, content in src_map.items()
    }


def inline_to_ast(
    sources: Union[dict[str, str], Iterable[Union[str, Path]]],
    entry: str | None = None,
    *,
    expand_cpp: bool = False,
    force_double_precision: bool = False,
    defines: Iterable[str] = (),
    include_dirs: Iterable[Union[str, Path]] = (),
    flang: str | None = None,
    make_noop: Union[None, types.SPEC, list[types.SPEC]] = None,
    make_return_false: Iterable[str] = (),
    external_functions: Iterable[ExternalFunction] = (),
    do_not_emit: Iterable[str] = (),
    consolidate_global_data: bool = False,
    rename_uniquely: bool = False,
    do_not_prune_type_components: bool = False,
    keep_type_components: dict[str, Iterable[str]] | None = None,
    checkpoint_dir: Union[None, str, Path] = None,
    include_builtins: bool = True,
    tolerate_external_uses: bool = False,
    monomorphize: bool = True,
    rename_specifics: dict[str, str] | None = None,
    specialize_at_source: Iterable[str] = (),
    f2py_safe: bool = False,
    optimize: bool = True,
    keep_bind_c: bool = False,
) -> f03.Program:
    """Run the inliner pipeline and return the combined fparser AST.

    Parameters are those of :func:`inline_to_single_tu`, plus:

    :param external_functions: procedures the bridge later emits as external calls.
    :param do_not_emit: procedures whose calls the bridge drops. Both kinds (and their generic
        specifics) are stubbed empty so their internals never enter the TU.
    :param tolerate_external_uses: leave ``USE``s of libraries without source (``netcdf``, ``mpi``)
        unresolved and let pruning drop their users.
    :param optimize: see :func:`run_fparser_transformations`.
    :param keep_bind_c: keep ``BIND(C)`` on subprograms, for a tree that is serialised for a Fortran compiler
        rather than lowered by the bridge.
    """
    src_map = _normalize_sources(sources)
    if expand_cpp:
        src_map = cpp_expand_sources(src_map, defines=defines, include_dirs=include_dirs, flang=flang)
    if force_double_precision:
        # Every parametrized real kind is a ``SELECTED_REAL_KIND``: all become fp64. Integer kinds stay.
        src_map = {
            name: re.sub(r"SELECTED_REAL_KIND\s*\([^)]*\)", "8", src, flags=re.IGNORECASE)
            for name, src in src_map.items()
        }
    spec = _entry_to_spec("\n".join(src_map.values()), entry)
    cfg = ParseConfig(
        sources=dict(src_map),
        entry_points=spec,
        make_noop=make_noop,
        ast_checkpoint_dir=checkpoint_dir,
        consolidate_global_data=consolidate_global_data,
        rename_uniquely=rename_uniquely,
        do_not_prune_type_components=do_not_prune_type_components,
        keep_type_components=keep_type_components,
        monomorphize=monomorphize,
        rename_specifics=rename_specifics,
        specialize_at_source=specialize_at_source,
        f2py_safe=f2py_safe,
        keep_bind_c=keep_bind_c,
    )
    if include_builtins:
        cfg.sources.setdefault("_builtins.f90", BUILTINS)
    validate_registry(external_functions, do_not_emit)
    dont_inline = dont_inline_names(external_functions, do_not_emit)
    # Return-false stubs are also non-inlined (stubbed), then assigned .FALSE.
    cfg.make_return_false = {n.lower() for n in make_return_false}
    dont_inline |= cfg.make_return_false
    with analysis.tolerate_external_uses(tolerate_external_uses):
        ast = create_fparser_ast(cfg)
        if cfg.rename_specifics:
            # Before the noop specs resolve, so externalising the generic stubs the renamed specific.
            n = cleanup.rename_clashing_specifics(ast, cfg.rename_specifics)
            if n:
                logger.debug("FParser Op: renamed %d generic/specific name-clash specific(s)", n)
        if dont_inline:
            # Never stub an ENTRY POINT even if also external (``velocity_tendencies`` is both): an
            # empty entry unreferences every struct it reads and pruning drops them.
            noop_specs = [s for s in _external_noop_specs(ast, dont_inline) if s not in cfg.entry_points]
            cfg.make_noop = list(cfg.make_noop or []) + noop_specs
            cfg.bodies_elsewhere = set(_external_noop_specs(ast, {c.name.lower() for c in external_functions}))
        ast = run_fparser_transformations(ast, cfg, optimize=optimize)
        _prune_namelists_to_declared(ast)
    assert ast.children, "Nothing remains in this AST after pruning."
    return ast


def inline_to_single_tu(
    sources: Union[dict[str, str], Iterable[Union[str, Path]]],
    entry: str | None = None,
    *,
    output: Union[None, str, Path] = None,
    out_dir: Union[None, str, Path] = None,
    name: str = "inlined",
    expand_cpp: bool = False,
    force_double_precision: bool = False,
    defines: Iterable[str] = (),
    include_dirs: Iterable[Union[str, Path]] = (),
    flang: str | None = None,
    make_noop: Union[None, types.SPEC, list[types.SPEC]] = None,
    make_return_false: Iterable[str] = (),
    external_functions: Iterable[ExternalFunction] = (),
    do_not_emit: Iterable[str] = (),
    consolidate_global_data: bool = False,
    rename_uniquely: bool = False,
    do_not_prune_type_components: bool = False,
    keep_type_components: dict[str, Iterable[str]] | None = None,
    checkpoint_dir: Union[None, str, Path] = None,
    include_builtins: bool = True,
    tolerate_external_uses: bool = False,
    monomorphize: bool = True,
    rename_specifics: dict[str, str] | None = None,
    specialize_at_source: Iterable[str] = (),
    f2py_safe: bool = False,
    keep_acc_directives: bool = False,
) -> Path:
    """Inline a multi-file Fortran project into one self-contained ``.f90`` and return its path.

    :param sources: ``{filename: content}`` mapping, or an iterable of
        file / directory paths.
    :param entry: target procedure -- plain Fortran name (``graupel_run``),
        ``module::proc``, or a mangled ``_Q...`` symbol.  ``None`` keeps
        every top-level subprogram.
    :param output: explicit output ``.f90`` path.  When omitted, the file
        is written to ``<out_dir>/<name>.f90`` (``out_dir`` defaults to the
        current directory).
    :param out_dir: directory for the default output filename.
    :param name: base name of the default output file.
    :param make_noop: subprogram specs to replace with an empty body.
    :param make_return_false: names of LOGICAL functions to stub so their body
        is ``<result> = .FALSE.`` (NOT inlined; the kept call sites still bind).
    :param consolidate_global_data: gather module-level variables into one
        derived type passed by argument.
    :param rename_uniquely: rename subprograms / variables to globally
        unique identifiers.
    :param do_not_prune_type_components: keep unused derived-type
        components.
    :param keep_type_components: ``{typename: [component, ...]}`` -- keep
        EXACTLY these derived-type components through pruning even when the
        entry never references them (targeted counterpart of
        ``do_not_prune_type_components``, which keeps all components of all
        types).  Kept members retain their source declaration order.  Used to
        make one kernel's single-TU carry the union of struct members a sibling
        kernel also consumes, so a per-member-SoA callback ABI aligns on both
        sides.  Type / component names are matched case-insensitively.
    :param checkpoint_dir: dump intermediate ASTs (``ast_v*.f90``) here.
    :param include_builtins: inject intrinsic-module stubs so ``USE
        iso_c_binding`` / ``iso_fortran_env`` resolve during parsing.
    :param keep_acc_directives: opt-in -- carry ``!$acc`` directive lines
        through the (comment-dropping) fparser pipeline as marker statements
        and restore them, attached to the surviving statements, in the emitted
        TU (see :func:`encode_acc_directives`).
    :returns: the path to the written single-TU ``.f90``.
    """
    acc_table: dict[int, list[str]] | None = None
    if keep_acc_directives:
        src_map = _normalize_sources(sources)
        if expand_cpp:
            # cpp before marker encoding, so only live arms get markers.
            src_map = cpp_expand_sources(src_map, defines=defines, include_dirs=include_dirs, flang=flang)
            expand_cpp = False
        sources, acc_table = encode_acc_directives(src_map)
    ast = inline_to_ast(
        sources,
        entry,
        expand_cpp=expand_cpp,
        force_double_precision=force_double_precision,
        defines=defines,
        include_dirs=include_dirs,
        flang=flang,
        make_noop=make_noop,
        make_return_false=make_return_false,
        external_functions=external_functions,
        do_not_emit=do_not_emit,
        consolidate_global_data=consolidate_global_data,
        rename_uniquely=rename_uniquely,
        do_not_prune_type_components=do_not_prune_type_components,
        keep_type_components=keep_type_components,
        checkpoint_dir=checkpoint_dir,
        include_builtins=include_builtins,
        tolerate_external_uses=tolerate_external_uses,
        monomorphize=monomorphize,
        rename_specifics=rename_specifics,
        specialize_at_source=specialize_at_source,
        f2py_safe=f2py_safe,
        keep_bind_c=True,
    )
    f90 = serialize_single_tu(ast)
    if acc_table is not None:
        f90 = decode_acc_directives(f90, acc_table)

    if output is not None:
        out_path = Path(output)
    else:
        base = Path(out_dir) if out_dir is not None else Path.cwd()
        out_path = base / f"{name}.f90"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f90)
    return out_path


def _normalize_sources(sources: Union[dict[str, str], Iterable[Union[str, Path]]]) -> dict[str, str]:
    """``{name: content}`` from such a mapping or from file / directory paths."""
    if isinstance(sources, dict):
        return dict(cast(dict[str, str], sources))
    out: dict[str, str] = {}
    for item in sources:
        p = Path(item)
        for f in find_all_f90_files(p):
            out[str(f)] = f.read_text()
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m dace_fortran.fparser_inliner -i SRC -k ENTRY -o OUT.f90``."""
    argp = argparse.ArgumentParser(
        prog="dace_fortran.fparser_inliner",
        description="Inline a multi-file Fortran project into one self-contained .f90 (fparser engine).",
    )
    argp.add_argument(
        "-i",
        "--in_src",
        action="append",
        default=[],
        required=True,
        help="A Fortran source file or directory (repeatable).",
    )
    argp.add_argument("-k", "--entry_point", default=None, help="Entry procedure: plain name or module::proc.")
    argp.add_argument(
        "-o", "--output", default=None, help="Output .f90 path (default: ./inlined.f90; '-' writes to stdout)."
    )
    argp.add_argument(
        "--noop",
        action="append",
        default=[],
        help="Function/subroutine to make no-op, as dot-separated spec (repeatable).",
    )
    argp.add_argument("-d", "--checkpoint_dir", default=None, help="Dump intermediate ASTs here.")
    argp.add_argument(
        "--consolidate_global_data", action="store_true", help="Consolidate module-level globals into one structure."
    )
    argp.add_argument(
        "--rename_uniquely", action="store_true", help="Rename variables/functions to globally unique names."
    )
    args = argp.parse_args(argv)

    src_map = _normalize_sources(args.in_src)
    noops = [tuple(n.split(".")) for n in args.noop]

    if args.output == "-":
        ast = inline_to_ast(
            src_map,
            args.entry_point,
            make_noop=noops or None,
            consolidate_global_data=args.consolidate_global_data,
            rename_uniquely=args.rename_uniquely,
            checkpoint_dir=args.checkpoint_dir,
            keep_bind_c=True,
        )
        print(serialize_single_tu(ast))
        return 0

    out = inline_to_single_tu(
        src_map,
        args.entry_point,
        output=args.output,
        name="inlined",
        make_noop=noops or None,
        consolidate_global_data=args.consolidate_global_data,
        rename_uniquely=args.rename_uniquely,
        checkpoint_dir=args.checkpoint_dir,
    )
    print(f"Wrote single-TU Fortran to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
