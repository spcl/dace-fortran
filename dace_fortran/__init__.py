# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran (HLFIR) frontend for DaCe: lowers Fortran through flang-new's
HLFIR and an MLIR/C++ bridge into a ``dace.SDFG``.

Entry points below are exposed lazily so ``import dace_fortran`` stays
cheap -- the C++ bridge builds on first use, not at import time. See
README "Building an SDFG" for worked examples.
"""

from importlib import metadata
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any


def _require_one_dace() -> None:
    """Raise unless exactly one of DaCe and DaCe extended is installed: both provide the package ``dace``."""
    if find_spec("dace") is None:
        raise ImportError(
            'dace-fortran needs DaCe: pip install --pre "dace-fortran[dace]" or "dace-fortran[dace-extended]"'
        )
    found = []
    for name in ("dace", "dace-extended"):
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            continue
    if len(found) > 1:
        raise ImportError(
            f"{' and '.join(found)} both install the package `dace`, one over the other: "
            "pip uninstall dace dace-extended, then install one of them"
        )


_require_one_dace()

if TYPE_CHECKING:
    from dace_fortran.acc_residency import extract_acc_residency, write_acc_residency_sidecar
    from dace_fortran.build import build_sdfg, build_sdfg_from_files, build_sdfg_from_hlfir, build_sdfg_from_project
    from dace_fortran.builder import DEFAULT_PIPELINE, MULTI_FILE_PIPELINE, SDFGBuilder
    from dace_fortran.external import (
        Arg,
        ArgKind,
        CAbi,
        ExternalSignature,
        Intent,
        apply_external_functions,
        clear_external_registry,
        keep_external,
        register_external,
    )
    from dace_fortran.external_functions import ExternalFunction
    from dace_fortran.flang_codebase import (
        FLANG_BUG_PATCHES,
        LIBRARY_STUBS,
        emit_hlfir_from_codebase,
        extract_make_compile_args,
        find_openmpi_include,
        mpi_stub_source,
        prepare_flang_translation_unit,
        vendor_netcdf_fortran,
    )
    from dace_fortran.fparser_inliner import inline_to_ast, inline_to_single_tu
    from dace_fortran.preprocess import (
        MergeEngine,
        merge_used_modules,
        normalize_kind_parameters,
        preprocess_fortran,
        preprocess_fortran_source,
        replace_external_with_modules,
        rewrite_integer_powers,
        rewrite_string_enum_to_integer,
    )

_LAZY = {
    # Public build entry points (the documented surface).
    "build_sdfg": "dace_fortran.build",
    "build_sdfg_from_files": "dace_fortran.build",
    "build_sdfg_from_hlfir": "dace_fortran.build",
    "build_sdfg_from_project": "dace_fortran.build",
    # emit_hlfir is a module (CLI or direct import), not a single function -- not in this facade.
    "register_external": "dace_fortran.external",
    "keep_external": "dace_fortran.external",
    "apply_external_functions": "dace_fortran.external",
    "ExternalSignature": "dace_fortran.external",
    "Arg": "dace_fortran.external",
    "ArgKind": "dace_fortran.external",
    "CAbi": "dace_fortran.external",
    "Intent": "dace_fortran.external",
    "clear_external_registry": "dace_fortran.external",
    # Distinct from the internal ExternalCall libnode / ExternalSignature ABI record -- no name conflict.
    "ExternalFunction": "dace_fortran.external_functions",
    # Lower-level / advanced.
    "SDFGBuilder": "dace_fortran.builder",
    "DEFAULT_PIPELINE": "dace_fortran.builder",
    "MULTI_FILE_PIPELINE": "dace_fortran.builder",
    "MergeEngine": "dace_fortran.preprocess",
    "preprocess_fortran_source": "dace_fortran.preprocess",
    "merge_used_modules": "dace_fortran.preprocess",
    # fparser-based single-TU inliner (opt-in alternative to the regex merge_used_modules splicer).
    "inline_to_single_tu": "dace_fortran.fparser_inliner",
    "inline_to_ast": "dace_fortran.fparser_inliner",
    "preprocess_fortran": "dace_fortran.preprocess",
    "rewrite_integer_powers": "dace_fortran.preprocess",
    "normalize_kind_parameters": "dace_fortran.preprocess",
    "replace_external_with_modules": "dace_fortran.preprocess",
    "rewrite_string_enum_to_integer": "dace_fortran.preprocess",
    # Real-world-codebase helpers (ICON / IFS / ECRAD etc.).
    "prepare_flang_translation_unit": "dace_fortran.flang_codebase",
    "emit_hlfir_from_codebase": "dace_fortran.flang_codebase",
    "extract_make_compile_args": "dace_fortran.flang_codebase",
    "vendor_netcdf_fortran": "dace_fortran.flang_codebase",
    "mpi_stub_source": "dace_fortran.flang_codebase",
    "find_openmpi_include": "dace_fortran.flang_codebase",
    "LIBRARY_STUBS": "dace_fortran.flang_codebase",
    "FLANG_BUG_PATCHES": "dace_fortran.flang_codebase",
    # OpenACC data-residency pre-pass (reads the ORIGINAL source: the HLFIR path
    # strips !$ACC before flang, so residency cannot come from the parse tree).
    "extract_acc_residency": "dace_fortran.acc_residency",
    "write_acc_residency_sidecar": "dace_fortran.acc_residency",
}

__all__ = [
    "DEFAULT_PIPELINE",
    "FLANG_BUG_PATCHES",
    "LIBRARY_STUBS",
    "MULTI_FILE_PIPELINE",
    "Arg",
    "ArgKind",
    "CAbi",
    "ExternalFunction",
    "ExternalSignature",
    "Intent",
    "MergeEngine",
    "SDFGBuilder",
    "apply_external_functions",
    "build_sdfg",
    "build_sdfg_from_files",
    "build_sdfg_from_hlfir",
    "build_sdfg_from_project",
    "clear_external_registry",
    "emit_hlfir_from_codebase",
    "extract_acc_residency",
    "extract_make_compile_args",
    "find_openmpi_include",
    "inline_to_ast",
    "inline_to_single_tu",
    "keep_external",
    "merge_used_modules",
    "mpi_stub_source",
    "normalize_kind_parameters",
    "prepare_flang_translation_unit",
    "preprocess_fortran",
    "preprocess_fortran_source",
    "register_external",
    "replace_external_with_modules",
    "rewrite_integer_powers",
    "rewrite_string_enum_to_integer",
    "vendor_netcdf_fortran",
    "write_acc_residency_sidecar",
]

# Static ``__all__`` for type checkers; it must name exactly the lazily-exported attributes.
assert set(__all__) == set(_LAZY), set(__all__) ^ set(_LAZY)


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute access -- defers importing the builder (and its C++-bridge build) until first use."""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target), name)
    globals()[name] = value  # cache so __getattr__ runs once per name
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
