# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tier-3 HLFIR emitter: drive flang per translation unit from a
build's ``compile_commands.json`` (or an explicit ``--source`` list)
so the user need not wire flang into their build by hand.  CLI usage
and flags are in :func:`main`'s argparse help; the README's
*Building an SDFG* section is the walkthrough.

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
from dace_fortran.llvm_toolchain import flang_fc1_command, require_flang
from dace_fortran.preprocess import MODULE_OPEN_RE, USE_RE, scan_code_lines

#: (source_path, include_dirs, cpp_defines) of one Fortran translation unit.
CompileEntry = tuple[Path, list[str], list[str]]


def _module_graph(sources: Iterable[Path]) -> tuple[dict[str, Path], dict[Path, list[str]]]:
    """``(module name -> defining file, file -> USE-d module names)`` by regex scan."""
    module_owner: dict[str, Path] = {}
    file_uses: dict[Path, list[str]] = {}
    for src in sources:
        codes = list(scan_code_lines(src.read_text(errors="ignore")))
        for m in filter(None, map(MODULE_OPEN_RE.match, codes)):
            module_owner[m.group(1).lower()] = src
        file_uses[src] = [m.group(1).lower() for m in map(USE_RE.match, codes) if m]
    return module_owner, file_uses


def _topo_order(sources: Sequence[Path]) -> list[Path]:
    """USE-graph topo-sort of an explicit file list. A ``USE`` cycle is broken silently."""
    module_owner, file_uses = _module_graph(sources)
    order: list[Path] = []
    visited: set[Path] = set()

    def _visit(src: Path) -> None:
        if src in visited:
            return
        visited.add(src)
        for nm in file_uses[src]:
            owner = module_owner.get(nm)
            if owner is not None and owner is not src:
                _visit(owner)
        order.append(src)

    for src in sources:
        _visit(src)
    return order


def parse_compile_commands(cc_path: Path) -> list[CompileEntry]:
    """The Fortran entries of a ``compile_commands.json`` as ``(source, include_dirs, cpp_defines)``, in build order."""
    with open(cc_path) as f:
        entries = json.load(f)
    out: list[CompileEntry] = []
    for e in entries:
        # ``file`` and relative ``-I`` paths are relative to the entry's ``directory``
        directory = Path(e.get("directory", "."))
        src = directory / e["file"]
        if src.suffix.lower() not in (".f90", ".f", ".for"):
            continue
        # ``bear`` records cmake's compiler-probe sources, which are deleted after configure
        if not src.is_file():
            continue
        cmd = e["command"] if "command" in e else " ".join(e.get("arguments", []))
        tokens = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        includes: list[str] = []
        defines: list[str] = []
        flag_values = {"-I": includes, "-D": defines}
        i = 0
        while i < len(tokens):
            flag, value = tokens[i][:2], tokens[i][2:]
            if flag in flag_values:
                if not value:
                    i += 1
                    value = tokens[i]
                flag_values[flag].append(value)
            i += 1
        out.append((src, [str(directory / inc) for inc in includes], defines))
    return out


def _select_use_closure(parsed: list[CompileEntry], root_module: str) -> list[CompileEntry]:
    """Keep the TU that defines ``root_module`` and its transitive ``USE``-closure, in build order.

    Returns ``parsed`` unchanged when no TU defines ``root_module`` (safe over-emit).
    """
    module_owner, file_uses = _module_graph(src for src, _, _ in parsed)

    root = module_owner.get(root_module)
    if root is None:
        return parsed

    needed: set[Path] = set()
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


def _flang_emit(flang: str, src: Path, out_dir: Path, includes: Sequence[str], defines: Sequence[str]) -> Path:
    """Run one ``flang -fc1 -emit-hlfir`` invocation in ``out_dir`` and return the emitted path.

    ``out_dir`` leads the module search path, ahead of any build ``-I`` holding gfortran-format ``.mod`` files.
    No ``-fhermetic-module-files``: a type reached by two ``USE`` paths would lose its identity.
    """
    hlfir = out_dir / f"{src.stem}.hlfir"
    out_dir = out_dir.resolve()
    cmd = [*flang_fc1_command(flang), "-J", str(out_dir), "-I", str(out_dir)]
    for d in includes:
        cmd += ["-I", str(d)]
    for d in defines:
        cmd += ["-D", d]
    cmd += ["-emit-hlfir", str(src.resolve()), "-o", str(out_dir / hlfir.name)]
    subprocess.check_call(cmd, cwd=str(out_dir))
    return hlfir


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
    """Emit one ``.hlfir`` per translation unit under ``out_dir``.

    :param compile_commands: cmake / ``bear`` database giving build order and per-TU ``-I`` / ``-D`` flags.
    :param sources: explicit ``.f90`` list, used instead of ``compile_commands`` and topo-sorted by ``USE``.
    :param stubs: flang-buildable stand-ins for modules flang ships no ``.mod`` for, compiled first.
    :param out_dir: output directory.
    :param extra_includes: ``-I`` paths for the ``sources`` run.
    :param extra_defines: ``-D`` macros (``NAME`` / ``NAME=val``) added to every invocation.
    :param entry: ``proc`` or ``module::proc``; restricts a ``compile_commands`` run to its ``USE``-closure.
    :param flang: flang binary (default: the first supported one on ``PATH``).
    :returns: the emitted ``.hlfir`` paths in build order.
    """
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
    return [_flang_emit(flang, src, out_dir, includes, defines) for src, includes, defines in units]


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
