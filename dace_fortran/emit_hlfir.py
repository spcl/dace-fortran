# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tier-3 HLFIR emitter: drive flang per translation unit from a
build's ``compile_commands.json`` (or an explicit ``--source`` list)
so the user need not wire flang into their build by hand.  CLI usage
and flags are in :func:`main`'s argparse help; the README's
*Building an SDFG from a real project* section is the walkthrough.

Two file-list sources, mutually exclusive:

* ``compile_commands`` -- the preferred path: build order and per-TU
  ``-I`` / ``-D`` flags come straight from the artefact, so the
  emitter never guesses.  Produced by ``cmake
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`` or, for autotools / plain make,
  ``bear -- make``.
* ``sources`` -- a fallback for builds with no such artefact; order is
  a ``USE``-graph topo-sort (regex scan, the shape ``makedepf90`` /
  ``fortdepend`` / ``fpm`` use).

``stubs`` are flang-buildable stand-ins for modules flang ships no
``.mod`` for (``mpi`` / ``netcdf`` / ``hdf5`` / ...); compiled first
so the project's ``USE`` lines resolve.  The emitted directory feeds
:func:`dace_fortran.build_sdfg_from_hlfir` /
:func:`dace_fortran.build_sdfg_from_project`.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from dace_fortran.entry_names import resolve_entry_name
from dace_fortran.llvm_toolchain import intrinsic_modules_path, require_flang
from dace_fortran.preprocess import MODULE_OPEN_RE, USE_RE, scan_code_lines

#: (source_path, include_dirs, cpp_defines) of one Fortran translation unit.
CompileEntry = tuple[Path, list[str], list[str]]


def _module_scan(src: Path) -> tuple[list[str], list[str]]:
    """``(modules defined, modules USE-d)`` of one source file, lower-cased."""
    codes = list(scan_code_lines(src.read_text(errors="ignore")))
    defined = [m.group(1).lower() for m in map(MODULE_OPEN_RE.match, codes) if m]
    return defined, [m.group(1).lower() for m in map(USE_RE.match, codes) if m]


def _topo_order(sources: Sequence[Path]) -> list[Path]:
    """USE-graph topo-sort over an explicit file list (fallback path
    for projects without ``compile_commands.json``).  Files defining
    no module sort last.  Multi-module files are emitted once.  A
    ``USE`` cycle (rare in well-formed Fortran) is broken silently --
    the ``"visiting"`` re-entry just returns, leaving the back-edge
    file wherever the recursion first reached it.
    """
    file_modules: dict = {}
    module_owner: dict = {}
    file_uses: dict = {}
    for src in sources:
        file_modules[src], file_uses[src] = _module_scan(src)
        for nm in file_modules[src]:
            module_owner[nm] = src

    order: list = []
    state: dict = {}

    def _visit(src: Path) -> None:
        if state.get(src) == "done":
            return
        if state.get(src) == "visiting":
            return
        state[src] = "visiting"
        for nm in file_uses[src]:
            owner = module_owner.get(nm)
            if owner is not None and owner is not src:
                _visit(owner)
        state[src] = "done"
        order.append(src)

    for src in sources:
        _visit(src)
    return order


def parse_compile_commands(cc_path: Path) -> list[CompileEntry]:
    """Return ``[(source_path, include_dirs, cpp_defines), ...]``
    in the order cmake / ninja recorded -- they topo-sort Fortran
    via the same scanner the regular build uses, so reusing that
    order is robust and matches the user's expectations exactly.

    Only Fortran entries (``.f90`` / ``.F90``) are kept; C / C++
    entries that share the same ``compile_commands.json`` (mixed
    project) are filtered.  ``-I`` / ``-D`` flags are extracted from
    the recorded command so the flang invocation sees the same cpp
    surface gfortran did.
    """
    with open(cc_path) as f:
        entries = json.load(f)
    out: list[CompileEntry] = []
    for e in entries:
        # ``file`` and relative ``-I`` paths are relative to the entry's ``directory``
        directory = Path(e.get("directory", "."))
        src = directory / e["file"]
        # Fortran TUs only -- a mixed project's C/C++ entries (yaxt,
        # cdi, ...) share the same compile_commands.json and must be
        # skipped.  Suffix already lower-cased, so ``.F90`` is covered.
        if src.suffix.lower() not in (".f90", ".f", ".for"):
            continue
        # Skip entries whose source no longer exists.  ``bear`` captures
        # cmake's compiler-ABI probe TUs (``CMakeFortranCompilerABI.F90``
        # under ``/usr/share/cmake-*/Modules``), whose throw-away sources are
        # gone once configure finishes -- they are never part of any project
        # USE-closure, and a non-existent source can't be emitted anyway, so
        # the closure scan + flang invocation must never see them.
        if not src.is_file():
            continue
        # Recorded command may be a string ("cc -I/x foo.c") or a list.
        cmd = e["command"] if "command" in e else " ".join(e.get("arguments", []))
        tokens = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        includes: list[str] = []
        defines: list[str] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t == "-I":
                includes.append(tokens[i + 1])
                i += 2
                continue
            if t.startswith("-I"):
                includes.append(t[2:])
                i += 1
                continue
            if t == "-D":
                defines.append(tokens[i + 1])
                i += 2
                continue
            if t.startswith("-D"):
                defines.append(t[2:])
                i += 1
                continue
            i += 1
        out.append((src, [str(directory / inc) for inc in includes], defines))
    return out


def _select_use_closure(parsed: list[CompileEntry], root_module: str) -> list[CompileEntry]:
    """Filter parsed ``(src, includes, defines)`` entries down to the TU
    that defines ``root_module`` plus the transitive ``USE``-closure it
    needs, preserving the original (build) order.

    A whole project's ``compile_commands.json`` lists every TU (ICON's is
    ~900); emitting all of them to lower one entry is wasteful and drags
    in modules flang need never see.  The bridge inlines only the entry's
    call tree, so it only needs the entry's TU + the modules it ``USE``s
    (transitively) for the ``.mod`` chain.  Falls back to the full list
    if the root module's defining TU isn't found (safe over-emit)."""
    module_owner: dict = {}
    file_uses: dict = {}
    for src, _, _ in parsed:
        defined, file_uses[src] = _module_scan(src)
        module_owner.update(dict.fromkeys(defined, src))

    root = module_owner.get(root_module)
    if root is None:
        return parsed

    needed: set = set()
    stack = [root]
    while stack:
        s = stack.pop()
        if s in needed:
            continue
        needed.add(s)
        for use in file_uses.get(s, []):
            owner = module_owner.get(use)
            if owner is not None:
                stack.append(owner)
    return [t for t in parsed if t[0] in needed]


def _require_distinct_outputs(sources: Iterable[Path]) -> None:
    """``<stem>.hlfir`` names the output, so two source files with one stem would overwrite each other.

    :raises ValueError: naming the clashing sources.
    """
    by_stem: dict[str, list[Path]] = {}
    for src in dict.fromkeys(src.resolve() for src in sources):
        by_stem.setdefault(src.stem, []).append(src)
    clashes = [str(src) for group in by_stem.values() if len(group) > 1 for src in group]
    if clashes:
        raise ValueError(
            f"source files with the same stem are unsupported, emit_hlfir names each output <stem>.hlfir: {clashes}"
        )


def _flang_emit(flang: str, src: Path, out_dir: Path, includes: Sequence[str], defines: Sequence[str]) -> None:
    """Run one ``flang -fc1 -emit-hlfir`` invocation.  ``cwd`` and
    ``-J/-I`` all point at ``out_dir`` so flang only ever sees the
    ``.mod`` files it wrote itself -- with ``cwd`` set to ``out_dir`` the
    implicit ``.`` lookup and the leading ``-I`` both resolve there, ahead
    of any build ``-I`` dir, so the gfortran-format binary ``.mod`` files
    the regular build emits next door (and the stubs') never shadow ours.
    ``out_dir`` is resolved to an absolute path first: it doubles as
    ``cwd``, so a relative ``-J/-I out_dir`` would otherwise nest under
    itself.

    We deliberately do NOT pass ``-fhermetic-module-files``: a hermetic
    ``.mod`` embeds a private copy of every type it transitively uses, so a
    type reaching a module by two ``USE`` paths (e.g. ICON's
    ``t_tracer_meta`` arriving both directly and inside
    ``t_var_metadata_dynamic``) loses identity, and ``SELECT TYPE`` /
    ``TYPE IS`` against it fails with "must be an extension of itself".
    Plain (path-referencing) ``.mod`` files keep one identity per type, and
    the ``out_dir``-first search order already prevents cross-format
    collisions, so hermetic mode buys nothing here."""
    out_dir = out_dir.resolve()
    cmd = [flang, "-fc1", "-cpp", "-U_OPENMP", "-U_OPENACC", "-J", str(out_dir), "-I", str(out_dir)]
    # -fc1 searches only <bin>/../include/flang, which LLVM 23 no longer ships.
    cmd += ["-fintrinsic-modules-path", str(intrinsic_modules_path(flang))]
    for d in includes:
        cmd += ["-I", str(d)]
    for d in defines:
        cmd += ["-D", d]
    cmd += ["-emit-hlfir", str(src.resolve()), "-o", str(out_dir / f"{src.stem}.hlfir")]
    subprocess.check_call(cmd, cwd=str(out_dir))


def emit(
    *,
    compile_commands: Path | None = None,
    sources: Sequence[Path] = (),
    stubs: Sequence[Path] = (),
    out_dir: Path,
    extra_includes: Sequence[Path] = (),
    extra_defines: Sequence[str] = (),
    entry: str | None = None,
    flang: str | None = None,
) -> list[Path]:
    """Emit ``.hlfir`` files under ``out_dir``.  Exactly one of
    ``compile_commands`` or ``sources`` must drive the file list:

    * ``compile_commands`` -- a path to a cmake/ninja- or
      ``bear``/autotools-emitted ``compile_commands.json``; build order
      + per-TU ``-I`` / ``-D`` flags come from there (recommended).
    * ``sources`` -- explicit ``.f90`` list, topo-sorted by ``USE``;
      ``extra_includes`` becomes ``-I`` for every invocation.

    ``extra_defines`` are extra ``-D`` cpp macros (``NAME`` or
    ``NAME=val``) passed to flang on top of whatever the build flags
    already carry -- the only way to set the cpp configuration when
    there is no build system to read it from (the ``sources`` path), and
    an override/augment for the ``compile_commands`` path.

    ``stubs`` is a list of flang-buildable stub sources for external
    modules flang has no shipped ``.mod`` for (``mpi`` / ``netcdf``
    / ``hdf5`` / ...); they are emitted first (in the order given)
    so the project sources' ``USE`` lines resolve.

    ``entry`` (the Fortran name ``proc`` or ``module::proc``) restricts the
    ``compile_commands`` run to the entry's TU + its transitive
    ``USE``-closure -- the only TUs the bridge needs to lower that entry.
    Without it every TU in the database is emitted (fine for small
    projects, wasteful for a whole-codebase ``compile_commands.json``).

    :returns: the emitted ``.hlfir`` paths in build order.
    """
    # XOR: exactly one of the two file-list sources must drive the run.
    if (compile_commands is None) == (not sources):
        raise ValueError("emit() takes exactly one of compile_commands= or sources=")
    flang = flang or require_flang()
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_defs = list(extra_defines)
    units: list[CompileEntry] = [(src, [], extra_defs) for src in _topo_order([Path(s) for s in stubs])]
    if compile_commands is not None:
        parsed = parse_compile_commands(Path(compile_commands))
        if entry is not None:
            # The entry's enclosing module (scanned from the sources) keeps only its USE-closure.
            module = resolve_entry_name((src.read_text(errors="ignore") for src, _, _ in parsed), entry).module
            if module is not None:
                parsed = _select_use_closure(parsed, module)
        units += [(src, incs, list(defs) + extra_defs) for src, incs, defs in parsed]
    else:
        incs = [str(Path(d).resolve()) for d in extra_includes]
        units += [(src, incs, extra_defs) for src in _topo_order([Path(s) for s in sources])]
    _require_distinct_outputs(src for src, _, _ in units)
    emitted: list[Path] = []
    for src, includes, defines in units:
        _flang_emit(flang, src, out_dir, includes, defines)
        emitted.append(out_dir / f"{src.stem}.hlfir")
    return emitted


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m dace_fortran.emit_hlfir",
        description="Emit HLFIR for a Fortran project so dace_fortran.build_sdfg_from_hlfir can consume it.",
    )
    p.add_argument(
        "compile_commands",
        nargs="?",
        type=Path,
        help="path to a cmake / ninja compile_commands.json "
        "(use -DCMAKE_EXPORT_COMPILE_COMMANDS=ON when "
        "configuring) -- preferred path; build order + "
        "-I/-D flags inferred from this artefact.",
    )
    p.add_argument(
        "--source",
        action="append",
        default=[],
        type=Path,
        dest="sources",
        help="fallback: explicit .f90 file (repeat) when no "
        "compile_commands.json is available; ordering "
        "derived by USE-graph topo-sort.",
    )
    p.add_argument(
        "--stub",
        action="append",
        default=[],
        type=Path,
        dest="stubs",
        help="flang-buildable stub source for an external "
        "module flang has no shipped .mod for "
        "(mpi / netcdf / hdf5 / ...); compiled first.",
    )
    p.add_argument(
        "--include",
        action="append",
        default=[],
        type=Path,
        dest="extra_includes",
        help="extra -I path (--source mode only; compile_commands inherits its own -I list).",
    )
    p.add_argument(
        "--define",
        "-D",
        action="append",
        default=[],
        dest="extra_defines",
        metavar="NAME[=val]",
        help="extra -D cpp macro for flang's preprocessor "
        "(repeat); the only way to set cpp config in "
        "--source mode, and an augment in compile_commands "
        "mode.",
    )
    p.add_argument(
        "--entry",
        default=None,
        help="Fortran name of the entry procedure (proc or module::proc); restricts a "
        "compile_commands run to that entry's USE-closure "
        "instead of emitting every TU.",
    )
    p.add_argument("--out", required=True, type=Path, help="output directory; .hlfir + .mod files land here.")
    p.add_argument(
        "--flang", default=None, help="flang binary to drive (default: the first supported LLVM flang on PATH)."
    )
    args = p.parse_args(argv)
    if args.flang is not None and shutil.which(args.flang) is None:
        p.error(f"flang binary {args.flang!r} not on PATH")
    if (args.compile_commands is None) == (not args.sources):
        p.error("pass either compile_commands.json (positional) or one or more --source paths, not both / neither")
    out = emit(
        compile_commands=args.compile_commands,
        sources=args.sources,
        stubs=args.stubs,
        out_dir=args.out,
        extra_includes=args.extra_includes,
        extra_defines=args.extra_defines,
        entry=args.entry,
        flang=args.flang,
    )
    print(f"emitted {len(out)} .hlfir under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
