# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Source and module directories of an ICON tree, shared by the ``build_icon_*`` scripts."""

from pathlib import Path


def icon_search_dirs(icon_src: Path) -> list[Path]:
    """Roots of the ``USE``-graph closure: ICON's ``src`` plus the external libraries it bundles."""
    return [
        icon_src / "src",
        icon_src / "externals/fortran-support/src",
        icon_src / "externals/mtime/src",
        icon_src / "externals/iconmath/src",
        icon_src / "externals/cdi/src",
        icon_src / "externals/memman/src/bindings/fortran",
        icon_src / "support",
    ]


def icon_mod_dirs(icon_build: Path) -> list[Path]:
    """Every directory under the ICON build holding a compiled ``.mod``, absolute (the link runs in another cwd)."""
    return sorted({p.parent.resolve() for p in icon_build.rglob("*.mod")})
