# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library call starts where its operand starts: at a ``ddot`` element, or inside an inlined section dummy."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg

# a = [1, 2, 3, 4, 5, 6], b = 10 * a, c(3, 3) holds 1..9 column by column: statement, m, result
DDOT = {
    "elements": ("s = ddot(3, a(4), 1, b(4), 1)", 0, 770.0),
    "matrix_elements": ("s = ddot(3, c(1, 2), 1, c(1, 3), 1)", 0, 122.0),
    "element_and_array": ("s = ddot(2, a(5), 1, b, 1)", 0, 170.0),
    "shorter_than_the_arrays": ("s = ddot(3, a, 1, b, 1)", 0, 140.0),
    "shorter_than_the_sections": ("s = ddot(2, c(:, 2), 1, c(:, 3), 1)", 0, 68.0),
    "symbolic_length": ("s = ddot(m, a, 1, b, 1)", 3, 140.0),
    "symbolic_length_of_the_extent": ("s = ddot(m, a, 1, b, 1)", 6, 910.0),
    "increment": ("s = ddot(3, a, 2, b, 1)", 0, 220.0),
    "increment_from_an_element": ("s = ddot(2, a(2), 3, b, 1)", 0, 120.0),
}

# v is the column c(:, 2) = [4, 5, 6]
DUMMY = {
    "dot_explicit_shape": ("v(3)", "s = dot_product(v(2:3), v(1:2))", [50.0, 0.0]),
    "dot_assumed_shape": ("v(:)", "s = dot_product(v(2:3), v(1:2))", [50.0, 0.0]),
    "cshift_assumed_shape": ("v(:)", "r = cshift(v(2:3), 1)", [6.0, 5.0]),
}


def run(sdfg, **scalars):
    a = np.arange(1.0, 7.0)
    c = np.arange(1.0, 10.0).reshape(3, 3, order="F").copy(order="F")
    out = {"r": np.zeros(2), "s": np.zeros(1)}
    sdfg(a=a, b=10 * a, c=c, **scalars, **out)
    return out


def ddot_source(case: str, statement: str) -> str:
    return f"""
subroutine probe_{case}(a, b, c, m, r, s)
  integer, intent(in) :: m
  double precision, intent(in) :: a(6), b(6), c(3, 3)
  double precision, intent(inout) :: r(2), s
  double precision, external :: ddot
  {statement}
end subroutine
"""


@pytest.mark.parametrize("case", DDOT)
def test_ddot_reads_n_elements_from_its_operand(tmp_path: Path, case):
    """Reproducer (never remove): ``ddot`` ran over the whole arrays, whatever its element, ``n`` or increments."""
    statement, m, expected = DDOT[case]
    sdfg = build_sdfg(ddot_source(case, statement), tmp_path, name=f"probe_{case}").build()
    out = run(sdfg, **({"m": np.int32(m)} if m else {}))
    np.testing.assert_allclose(out["s"], expected)


def test_ddot_refuses_a_negative_increment(tmp_path: Path):
    """Reproducer (never remove): a negative increment was ignored."""
    src = ddot_source("backwards", "s = ddot(3, a, -1, b, 1)")
    with pytest.raises(NotImplementedError, match="not a positive literal"):
        build_sdfg(src, tmp_path, name="probe_backwards").build()


@pytest.mark.parametrize("case", DUMMY)
def test_section_of_a_section_dummy(tmp_path: Path, case):
    """Reproducer (never remove): a section of an inlined section dummy read the dummy's whole column."""
    declaration, statement, expected = DUMMY[case]
    src = f"""
module m_{case}
contains
  subroutine probe(a, b, c, r, s)
    double precision, intent(in) :: a(6), b(6), c(3, 3)
    double precision, intent(inout) :: r(2), s
    call inner(c(:, 2), r, s)
  end subroutine
  subroutine inner(v, r, s)
    double precision, intent(in) :: {declaration}
    double precision, intent(inout) :: r(2), s
    {statement}
  end subroutine
end module
"""
    out = run(build_sdfg(src, tmp_path, name=f"probe_{case}", entry=f"m_{case}::probe").build())
    name = statement.split(" = ")[0]
    np.testing.assert_allclose(out[name], expected[0] if name == "s" else expected)
