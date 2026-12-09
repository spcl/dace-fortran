# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared double-compare harness for bridge numerics tests.

Each check builds a gfortran/f2py reference, asserts the reference matches a
hand-computed NumPy expectation first (catches bad test data, not bridge
bugs), then builds the SDFG and asserts the SDFG matches the reference
bitwise. The reference self-check is mandatory: ``expected`` has no default
and no flag skips it.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tests._util import build_sdfg, f2py_compile


def check_bridge(
    tmp_path: Path,
    src: str,
    *,
    routine: str,
    ref_args: tuple = (),
    ref_kwargs: Mapping[str, Any] | None = None,
    expected,
    sdfg_args: dict,
    out: str | Sequence[str],
    mod_name: str | None = None,
    sdfg_name: str | None = None,
) -> Any:
    """Run the double-compare for one Fortran kernel.

    :param tmp_path: pytest scratch dir; the reference builds under ``ref/``.
    :param src: Fortran source text.
    :param routine: f2py entry point (free subroutine) to call on the reference.
    :param ref_args: positional args forwarded to the f2py reference.
    :param ref_kwargs: keyword args forwarded to the f2py reference (e.g. VALUE scalars).
    :param expected: hand-computed NumPy expectation. Required -- the
        ``reference vs expected`` self-check always runs before the SDFG build.
    :param sdfg_args: kwargs forwarded to the built SDFG, including
        preallocated Fortran-order ``intent(out)`` buffers (compared in place).
    :param out: name (or names) of the ``intent(out)`` entries in ``sdfg_args``
        to compare against the reference result.
    :param mod_name: f2py module name; defaults to ``f"{routine}_ref"``.
    :param sdfg_name: SDFG name; defaults to ``routine``.
    :returns: the f2py reference result.
    """
    mod = f2py_compile(src, tmp_path / "ref", mod_name or f"{routine}_ref")
    ref = getattr(mod, routine)(*ref_args, **dict(ref_kwargs or {}))
    # Self-check first: a red reference means bad test data, not a bridge bug.
    np.testing.assert_array_equal(ref, expected)

    sdfg = build_sdfg(src, tmp_path, name=sdfg_name or routine).build()
    sdfg(**sdfg_args)

    outs = [out] if isinstance(out, str) else list(out)
    if len(outs) == 1:
        np.testing.assert_array_equal(sdfg_args[outs[0]], ref)
    else:
        assert isinstance(ref, (tuple, list)) and len(ref) == len(outs)
        for name, r in zip(outs, ref, strict=True):
            np.testing.assert_array_equal(sdfg_args[name], r)
    return ref
