# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a Fortran-callable shared library from a built SDFG.

The dace-fortran-only entrypoint tying the binding contract together;
``dace.SDFG.compile`` stays vanilla DaCe.  Order: compile the SDFG,
verify it still matches the ``FrozenSignature`` snapshot (raises
:class:`SignatureDriftError` before any binding is emitted), emit the
``<entry>_bindings.f90`` wrapper, then gfortran-link it with the
kernel ``.so`` and any extra sources into one shared library.
"""

from __future__ import annotations

import ctypes
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING

from dace_fortran.bindings.acc_transfers import Directive
from dace_fortran.bindings.bind_c_shim import emit_bind_c_shim
from dace_fortran.bindings.block_builders import Downcasts
from dace_fortran.bindings.emit_bindings import emit_bindings
from dace_fortran.bindings.flatten_plan import FlattenPlan, member_flat_names
from dace_fortran.bindings.fortran_interface import OriginalInterface, build_auto_interface
from dace_fortran.bindings.frozen_signature import FrozenSignature, get_frozen_signature
from dace_fortran.preprocess import MODULE_OPEN_RE, scan_code_lines
from dace_fortran.symbol_writeback import assigned_symbols

if TYPE_CHECKING:
    from dace import SDFG


class CompilerFamily(Enum):
    """The flag dialect of a Fortran compiler."""

    GNU = auto()  # gfortran
    LLVM = auto()  # flang, ROCm amdflang


@dataclass(frozen=True, slots=True)
class FortranCompiler:
    """The compiler that builds the binding library, and the flag dialect it speaks."""

    executable: str
    family: CompilerFamily


GFORTRAN = FortranCompiler("gfortran", CompilerFamily.GNU)


class BuildMode(Enum):
    """Optimisation flags of the binding library: bit-reproducible, or fast."""

    DEBUG = auto()
    RELEASE = auto()


#: Mandatory flags besides ``-shared`` -- position-independent, long-line sources (flang has no line limit to lift).
_SOURCE_FLAGS = {
    CompilerFamily.GNU: ("-fPIC", "-ffree-line-length-none"),
    CompilerFamily.LLVM: ("-fPIC",),
}

#: True when a source line is a module-level variable declaration carrying
#: ALLOCATABLE (i.e. a deferred-shape array) without a TARGET attribute.
_TARGET_RE = re.compile(r"\bTARGET\b", re.IGNORECASE)
_DECL_TYPE_RE = re.compile(r"^\s*(?:REAL|INTEGER|LOGICAL|COMPLEX|DOUBLE\s+PRECISION|CHARACTER)\b", re.IGNORECASE)
_ALLOCATABLE_RE = re.compile(r"\bALLOCATABLE\b", re.IGNORECASE)
_POINTER_RE = re.compile(r"\bPOINTER\b", re.IGNORECASE)
_NON_VAR_RE = re.compile(
    r"^\s*(?:TYPE|INTERFACE|ABSTRACT\s+INTERFACE|PROCEDURE|MODULE\s+PROCEDURE|"
    r"SUBROUTINE|FUNCTION|END\b)",
    re.IGNORECASE,
)

_TYPE_DEF_START_RE = re.compile(r"^\s*TYPE\b(?:\s+[A-Za-z_]\w*|\s*(?:,|::))", re.IGNORECASE)
_END_TYPE_RE = re.compile(r"^\s*END\s*TYPE\b", re.IGNORECASE)


def _ensure_target_on_module_deferred_arrays(text: str) -> str:
    """Add ``TARGET`` to module-level allocatable array declarations that lack it.

    The generated binding aliases contiguous module arrays with a wrapper-local
    ``pointer, contiguous`` and ``X => X__mod``; this requires the host variable
    to carry the ``TARGET`` attribute.  Inserting it in the prelude sources is
    safe: it only enables pointer association, it does not change the variable's
    type, layout, or lifetime.

    ``POINTER`` variables are left untouched: Fortran prohibits both ``POINTER``
    and ``TARGET`` on the same entity, and a pointer can already be the target of
    another pointer association.  Derived-type components are also untouched.
    """
    lines = text.splitlines(keepends=True)
    in_module = False
    in_spec = True
    in_type = False
    out: list[str] = []
    for raw, code in zip(lines, scan_code_lines(text), strict=True):
        if MODULE_OPEN_RE.match(code):
            in_module = True
            in_spec = True
            in_type = False
        elif in_module and re.match(r"^\s*CONTAINS\b", raw, re.IGNORECASE):
            in_spec = False
            in_type = False
        elif in_module and re.match(r"^\s*END\s*MODULE\b", raw, re.IGNORECASE):
            in_module = False
            in_spec = True
            in_type = False
        elif in_spec and _TYPE_DEF_START_RE.match(raw):
            in_type = True
        elif in_type and _END_TYPE_RE.match(raw):
            in_type = False
        elif (
            in_spec
            and not in_type
            and _DECL_TYPE_RE.match(raw)
            and _ALLOCATABLE_RE.search(raw)
            and not _POINTER_RE.search(raw)
            and not _TARGET_RE.search(raw)
            and "::" in raw
            and not _NON_VAR_RE.match(raw)
        ):
            # Insert TARGET right before the first :: on the line.
            raw = re.sub(r"(\S)(\s*)(::)", r"\1, target\2\3", raw, count=1)
        out.append(raw)
    return "".join(out)


#: Optimised + debug info + strict IEEE (no fast-math/fp-contract,
#: rounding-aware) so SDFG-vs-reference comparisons stay bit-reproducible.
#: flang has no ``-frounding-math``; it keeps the default rounding mode anyway.
_DEBUG_FLAGS = {
    CompilerFamily.GNU: ("-O3", "-g", "-fno-fast-math", "-ffp-contract=off", "-frounding-math"),
    CompilerFamily.LLVM: ("-O3", "-g", "-fno-fast-math", "-ffp-contract=off"),
}

#: -O3 -ffast-math -- trades IEEE reproducibility for speed.
_RELEASE_FLAGS = ("-O3", "-ffast-math")


def compiled_init_symbols(sdfg_so: Path, sdfg_name: str) -> tuple[str, ...] | None:
    """Parameter names of the compiled SDFG's ``__dace_init_<name>``, in declaration order.

    Read from the header DaCe generates next to the library (``<build>/include/<name>.h``), which is the only
    authoritative record: the init routine takes the symbols the generated code uses, not every free symbol of the
    SDFG.  ``None`` when the header is absent (callers then assume every free symbol).
    """
    header = sdfg_so.parent.parent / "include" / f"{sdfg_name}.h"
    if not header.is_file():
        return None
    match = re.search(rf"__dace_init_{re.escape(sdfg_name)}\(([^)]*)\)", header.read_text())
    if match is None:
        return None
    params = [p.strip() for p in match.group(1).split(",") if p.strip()]
    return tuple(re.split(r"[\s*&]+", p)[-1] for p in params)


@dataclass(slots=True)
class FortranLibrary:
    """A built Fortran-callable shared library: linked ``.so``, its SDFG
    kernel ``.so``, the emitted bindings wrapper, and (if requested) the
    bind(c) shim source."""

    so_path: Path
    sdfg_so: Path
    bindings_f90: Path
    bind_c_shim_f90: Path | None = None

    def load(self) -> ctypes.CDLL:
        """Open the library with :class:`ctypes.CDLL`.

        If the kernel needs OpenMP, supply it via ``LD_PRELOAD`` --
        deliberately not hard-coded here so any runtime works."""
        return ctypes.CDLL(str(self.so_path))


def written_scalar_names(frozen: FrozenSignature, plan: FlattenPlan, sdfg: SDFG) -> tuple[str, ...]:
    """Flat names of the scalars the kernel writes, as ``emit_bind_c_shim`` compares them."""
    # A record member that is a symbol is listed by its path ``s%n``, the shim knows its leaf ``s_n``.
    flats = member_flat_names(plan)
    return (*(flats.get(name, name) for name in frozen.symbol_outputs.values()), *assigned_symbols(sdfg))


def build_fortran_library(
    sdfg: SDFG,
    iface: OriginalInterface | None = None,
    plan: FlattenPlan | None = None,
    out_dir: str | Path | None = None,
    *,
    name: str | None = None,
    prelude_sources: Sequence[str | Path] = (),
    extra_sources: Sequence[str | Path] = (),
    mode: BuildMode = BuildMode.DEBUG,
    flags: Sequence[str] | None = None,
    extra_flags: Sequence[str] = (),
    verify: bool = True,
    bind_c_shim: bool = False,
    bind_c_shim_debug_prints: bool = False,
    bind_c_shim_module_symbol_forward: Sequence[tuple[str, str, str, int]] = (),
    directive: Directive = Directive.OPENACC,
    fortran_compiler: FortranCompiler = GFORTRAN,
    downcasts: Downcasts | None = None,
) -> FortranLibrary:
    """Emit + verify + link a Fortran-callable library for ``sdfg``.

    ``iface``/``plan`` default to the SDFG's stamped snapshots when
    omitted.  ``prelude_sources`` compile BEFORE the binding (deps the
    binding ``use``s); ``extra_sources`` compile AFTER (callers/shims
    that ``use`` the binding) -- order matters for gfortran's
    left-to-right module resolution.  ``mode`` picks debug (bit-
    reproducible) or release flags unless ``flags`` overrides it
    entirely; ``extra_flags`` appends rather than replaces.
    ``bind_c_shim=True`` auto-generates and links a ``bind(c)`` C-ABI
    entry point (flat + inline-flat-struct dummies only; raises
    :class:`UnsupportedShimInterfaceError` otherwise).

    ``directive`` picks the device-staging language of the binding (see :func:`emit_bindings`) and
    ``fortran_compiler`` the compiler that builds it; an OpenMP-offload build passes its offload flags in
    ``extra_flags`` (``amdflang`` with ``--offload-arch=gfx942``, say).

    :raises SignatureDriftError: live SDFG drifted from the snapshot.

    ``downcasts`` reads struct members the host declares polymorphic through their concrete type
    (:func:`dace_fortran.bindings.block_builders.apply_downcasts`).
    """
    if out_dir is None:
        raise ValueError("build_fortran_library: out_dir is required")
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    name = name or sdfg.name

    if flags is not None:
        opt_flags = tuple(flags)
    elif mode is BuildMode.DEBUG:
        opt_flags = _DEBUG_FLAGS[fortran_compiler.family]
    else:
        opt_flags = _RELEASE_FLAGS

    frozen = get_frozen_signature(sdfg)
    if frozen is None:
        raise ValueError(
            "build_fortran_library requires an SDFG built by "
            "SDFGBuilder.build() (no _frozen_signature attached). "
            "Plain SDFGs are unaffected -- dace-core codegen is "
            "vanilla; the drift contract is dace-fortran-only."
        )
    # Refuse to emit a wrapper that disagrees with the kernel -- checked
    # before compile so it never produces a stale binding.
    if verify:
        frozen.verify_against(sdfg)

    # Auto-derive when not given, after the drift gate so a drift error
    # surfaces first; iface is built against final ``name`` for symbol match.
    if plan is None:
        raw = sdfg.__dict__.get("_flatten_plan_raw")  # sidecar set by SDFGBuilder.build()
        if raw is None:
            raise ValueError(
                "build_fortran_library: no plan given and the SDFG "
                "carries no _flatten_plan_raw (build via SDFGBuilder)."
            )
        plan = FlattenPlan.from_dict(raw)
    if iface is None:
        raw = sdfg.__dict__.get("_fortran_interface_raw")  # sidecar set by SDFGBuilder.build()
        if raw is None:
            raise ValueError(
                "build_fortran_library: no iface given and the SDFG "
                "carries no _fortran_interface_raw (build via SDFGBuilder)."
            )
        iface = build_auto_interface(raw, name)

    compiled = sdfg.compile()
    sdfg_so = Path(compiled._lib._library_filename)

    # Authoritative __program_<entry> arg order comes live from
    # CompiledSDFG._sig (codegen output, transform-dependent -- NOT
    # snapshotted in FrozenSignature).  Empty -> falls back to frozen.args.
    dace_arglist = tuple(compiled._sig or ())
    init_symbols = compiled_init_symbols(sdfg_so, sdfg.name)

    bindings_f90 = out_dir_path / f"{name}_bindings.f90"
    emit_bindings(
        frozen,
        iface,
        plan,
        str(bindings_f90),
        dace_arglist,
        init_symbols=init_symbols,
        directive=directive,
        downcasts=downcasts,
    )

    # Threaded between the binding (which the shim USEs) and extra_sources
    # -- gfortran compiles strictly left-to-right by module dependency.
    shim_f90 = None
    if bind_c_shim:
        shim_f90 = out_dir_path / f"{iface.entry}_c.f90"
        emit_bind_c_shim(
            iface,
            str(shim_f90),
            debug_prints=bind_c_shim_debug_prints,
            module_symbol_forward=bind_c_shim_module_symbol_forward,
            plan=plan,
            written_scalars=written_scalar_names(frozen, plan, sdfg),
        )

    so_path = out_dir_path / f"lib{name}.so"
    # A file named like the SDFG library's SONAME (lib<sdfg>.so) shadows it for an executable that links both.
    if so_path.name == f"lib{sdfg.name}.so":
        so_path = out_dir_path / f"lib{name}_fortran.so"
    # Copy and patch prelude sources in the build dir so module arrays used by
    # the binding carry TARGET; the originals are left untouched.
    patched_preludes: list[Path] = []
    for src in prelude_sources:
        src_path = Path(src)
        patched = out_dir_path / f"{src_path.stem}_target{src_path.suffix}"
        patched.write_text(_ensure_target_on_module_deferred_arrays(src_path.read_text()))
        patched_preludes.append(patched)

    # gfortran compiles left-to-right, no reordering: deps before, users after.
    cmd = [
        fortran_compiler.executable,
        "-shared",
        *_SOURCE_FLAGS[fortran_compiler.family],
        *opt_flags,
        *extra_flags,
        "-fopenmp",
        f"-J{out_dir_path}",
        *[str(s) for s in patched_preludes],
        str(bindings_f90),
        *([str(shim_f90)] if shim_f90 else []),
        *[str(s) for s in extra_sources],
        "-o",
        str(so_path),
        f"-L{sdfg_so.parent}",
        f"-Wl,-rpath,{sdfg_so.parent}",
        f"-l:{sdfg_so.name}",
    ]
    subprocess.check_call(cmd, cwd=out_dir_path)
    return FortranLibrary(so_path=so_path, sdfg_so=sdfg_so, bindings_f90=bindings_f90, bind_c_shim_f90=shim_f90)
