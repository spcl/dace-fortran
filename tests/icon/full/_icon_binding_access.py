# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the ICON state the solve_nh binding reads visible outside its modules, without changing what ICON computes.

The binding wrapper is compiled outside ICON and reads, by name, state that ICON 2026.04 keeps private: the MPI state of
``mo_mpi``, ``mo_sync``'s ``do_sync_checks``, and the components of ``t_comm_pattern_orig`` (the halo exchange's
pattern, which the SDFG's inlined exchange walks). It also aliases ``vct_a`` with a pointer, which needs ``TARGET``.
Visibility and ``TARGET`` change no result, so the stock build carries the same edits and both builds share the
``.mod`` files the binding compiles against. :func:`restore` puts every original back.
"""

import re
import shutil
from pathlib import Path

#: Module variables the binding imports, by file under ``src/``; only those not already public get a PUBLIC statement.
PUBLIC_VARIABLES = {
    "parallel_infrastructure/mo_mpi.f90": (
        "my_process_mpi_all_id",
        "p_error",
        "p_irequest",
        "p_mrequest",
        "p_real_dp",
        "p_real_sp",
        "p_request",
        "p_status",
        "process_is_mpi_parallel",
        "process_mpi_all_size",
    ),
    "parallel_infrastructure/mo_sync.f90": ("do_sync_checks",),
}
#: The derived type whose components the binding reads, and its file.
COMPONENTS = ("parallel_infrastructure/mo_communication_orig.f90", "t_comm_pattern_orig")
#: Module arrays the binding aliases with ``X => X__mod``, by file.
TARGETS = {"shared/mo_vertical_coord_table.f90": ("vct_a",)}

BACKUP_SUFFIX = ".binding-access.bak"


def public_names(source: str) -> set[str]:
    """Names a module already makes public: PUBLIC statements and ``, PUBLIC`` declarations (continuations joined)."""
    joined = re.sub(r"&[ \t]*(?:!.*)?\n[ \t]*&?", " ", source)
    names: set[str] = set()
    for line in joined.splitlines():
        code = line.split("!", 1)[0]
        if re.match(r"\s*PUBLIC\s*::", code, re.IGNORECASE) or re.search(r",\s*PUBLIC\b[^:]*::", code, re.IGNORECASE):
            names.update(name.strip().lower() for name in code.split("::", 1)[1].split(",") if name.strip())
    return {re.sub(r"\s*=.*", "", name) for name in names}


def with_public(source: str, variables: tuple[str, ...]) -> str:
    """``source`` with a PUBLIC statement for the ``variables`` it keeps private, after its module-level PRIVATE."""
    missing = [name for name in variables if name.lower() not in public_names(source)]
    if not missing:
        return source
    statement = re.search(r"^[ \t]*PRIVATE[ \t]*(?:!.*)?$", source, re.IGNORECASE | re.MULTILINE)
    if statement is None:
        raise ValueError(f"no module-level PRIVATE statement to follow with PUBLIC :: {', '.join(missing)}")
    line = f"\nPUBLIC :: {', '.join(missing)}  ! dace-fortran solve_nh binding access"
    return source[: statement.end()] + line + source[statement.end() :]


def with_public_components(source: str, type_name: str) -> str:
    """``source`` without the PRIVATE statement that hides ``type_name``'s components (its type-bound part stays)."""
    pattern = rf"(^[ \t]*TYPE\b[^\n]*::[ \t]*{type_name}\b[^\n]*\n(?:(?![ \t]*(?:CONTAINS|END[ \t]*TYPE)\b).*\n)*?)[ \t]*PRIVATE[ \t]*\n"
    patched, count = re.subn(pattern, r"\1", source, count=1, flags=re.IGNORECASE | re.MULTILINE)
    if count != 1:
        raise ValueError(f"no component PRIVATE statement in TYPE {type_name}")
    return patched


def with_target(source: str, names: tuple[str, ...]) -> str:
    """``source`` with TARGET on the ALLOCATABLE module arrays ``names``."""
    for name in names:
        pattern = rf"^([ \t]*REAL\b[^\n:]*\bALLOCATABLE\b)([^\n:]*::[ \t]*{name}\b)"
        source, count = re.subn(pattern, r"\1, TARGET\2", source, count=1, flags=re.IGNORECASE | re.MULTILINE)
        if count != 1 and not re.search(rf"\bTARGET\b[^\n]*::[ \t]*{name}\b", source, re.IGNORECASE):
            raise ValueError(f"no ALLOCATABLE declaration of {name}")
    return source


def patched_sources(icon_src: Path) -> dict[Path, str]:
    """Every edited file under ``icon_src`` with its edited text, from the pristine originals."""
    src = icon_src / "src"

    def pristine(path: Path) -> str:
        backup = path.with_name(path.name + BACKUP_SUFFIX)
        return (backup if backup.is_file() else path).read_text()

    out = {src / name: with_public(pristine(src / name), names) for name, names in PUBLIC_VARIABLES.items()}
    out[src / COMPONENTS[0]] = with_public_components(pristine(src / COMPONENTS[0]), COMPONENTS[1])
    for name, names in TARGETS.items():
        out[src / name] = with_target(pristine(src / name), names)
    return out


def apply(icon_src: Path) -> None:
    """Edits ICON in place, keeping each original beside it once; rewriting an unchanged file keeps its mtime."""
    for path, text in patched_sources(icon_src).items():
        backup = path.with_name(path.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copy2(path, backup)
        if path.read_text() != text:
            path.write_text(text)


def restore(icon_src: Path) -> None:
    for backup in (icon_src / "src").rglob(f"*{BACKUP_SUFFIX}"):
        shutil.move(backup, backup.with_name(backup.name.removesuffix(BACKUP_SUFFIX)))
