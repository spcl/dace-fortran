# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A BLAS/LAPACK operand passed as an element or a section starts there, not at the array's first element."""

from pathlib import Path

import numpy as np
import pytest

from tests._util import build_sdfg


def window(a, rows=3, cols=3):
    """The ``a(2, 2)`` block the calls below address in a 4 x 4 array."""
    return a[1 : 1 + rows, 1 : 1 + cols]


def symmetric_from_upper(m):
    return np.triu(m) + np.triu(m, 1).T


def copy(a, b):
    b[0:3] = a[1:4, 1]


def copy_section(a, b):
    b[0:4] = a[:, 1]


def swap(a, b):
    a[1:4, 0], b[0:3] = b[0:3].copy(), a[1:4, 0].copy()


def axpy_element_alpha(a, b):
    b[0:3] += a[1, 0] * a[0:3, 2]


def symv(a, b):
    b[0:3, 0] = symmetric_from_upper(window(a)) @ a[1:4, 0]


def symm(a, b):
    window(b)[:] = symmetric_from_upper(window(a)) @ window(a)


def syrk(a, b):
    w = window(b)
    w[:] = np.triu(window(a) @ window(a).T) + np.tril(w, -1)


# routine: (call, shape of b, what Fortran does to (a, b))
CALLS = {
    "dcopy": ("call dcopy(3, a(2, 2), 1, b, 1)", (4,), copy),
    "dcopy_section": ("call dcopy(4, a(:, 2), 1, b, 1)", (4,), copy_section),
    "dswap": ("call dswap(3, a(2, 1), 1, b, 1)", (4,), swap),
    "daxpy": ("call daxpy(3, a(2, 1), a(1, 3), 1, b, 1)", (4,), axpy_element_alpha),
    "dsymv": ("call dsymv('U', 3, 1d0, a(2, 2), 4, a(2, 1), 1, 0d0, b, 1)", (4, 1), symv),
    "dsymm": ("call dsymm('L', 'U', 3, 3, 1d0, a(2, 2), 4, a(2, 2), 4, 0d0, b(2, 2), 4)", (4, 4), symm),
    "dsyrk": ("call dsyrk('U', 'N', 3, 3, 1d0, a(2, 2), 4, 0d0, b(2, 2), 4)", (4, 4), syrk),
}


@pytest.mark.parametrize("routine", CALLS)
def test_blas_operand_starts_at_its_element(tmp_path: Path, routine):
    """Reproducer (never remove): a BLAS operand given as an element or section did not build."""
    call, b_shape, fortran = CALLS[routine]
    src = f"""
subroutine probe_{routine}(a, b)
  double precision, intent(inout) :: a(4, 4)
  double precision, intent(inout) :: b({", ".join(map(str, b_shape))})
  {call}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name=f"probe_{routine}").build()
    rng = np.random.default_rng(0)
    a, b = np.asfortranarray(rng.random((4, 4))), np.asfortranarray(rng.random(b_shape))
    expected_a, expected_b = a.copy(order="F"), b.copy(order="F")
    fortran(expected_a, expected_b)
    sdfg(a=a, b=b)
    np.testing.assert_allclose(a, expected_a)
    np.testing.assert_allclose(b, expected_b)


@pytest.mark.parametrize(
    "call",
    ["call dgetrf(3, 3, a(2, 2), 4, ipiv, info)", "call dpotrf('L', 3, a(2, 2), 4, info)"],
    ids=["dgetrf", "dpotrf"],
)
def test_lapack_node_gets_the_block_at_its_element(tmp_path: Path, call):
    """Reproducer (never remove): getrf/potrf on the block at ``a(2, 2)`` did not build. The wiring is checked, not the
    numbers: the CI runner has no OpenBLAS, which DaCe's LAPACK nodes need."""
    src = f"""
subroutine probe_factor(a, ipiv, info)
  double precision, intent(inout) :: a(4, 4)
  integer, intent(inout) :: ipiv(3)
  integer, intent(out) :: info
  {call}
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_factor").build()
    [(node, state)] = [(n, s) for n, s in sdfg.all_nodes_recursive() if type(n).__name__ in ("Getrf", "Potrf")]
    [read] = state.in_edges_by_connector(node, "_xin")
    [written] = state.out_edges_by_connector(node, "_xout")
    for edge, view in ((read, read.src), (written, written.dst)):
        assert str(edge.data.subset) == "0:3, 0:3"
        desc = sdfg.arrays[view.data]
        assert ([int(e) for e in desc.shape], [int(e) for e in desc.strides]) == ([4, 3], [1, 4])
        [link] = [e for e in state.all_edges(view) if e is not edge]
        assert link.data.data == "a"
        assert [int(e) for e in link.data.subset.min_element()] == [1, 1]
