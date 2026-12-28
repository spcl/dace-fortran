# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stress tests for indirect-array access patterns.

Targets the bridge's indirect-symbol synthesis path
(``access.py::collect_indirect`` + ``__sym_<arr>_<n>`` minting).  Each test
builds a gfortran/f2py reference (verifying the reference itself first) and
checks the bridge SDFG matches it bitwise.

Patterns: 1-level gather/scatter, 2/3-level nested gather, 3-level nested
scatter, high-dim (up to 6-D) indirect gather/scatter with mixed direct +
indirect axes.
"""

from pathlib import Path

import numpy as np

from tests.numerics import check_bridge

# ---------------------------------------------------------------------------
# 1-level gather: B(i) = A(idx(i))
# ---------------------------------------------------------------------------

_1L_GATHER_SRC = """
SUBROUTINE k_1l_gather(a, idx, b, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: idx(n)
  REAL(KIND=8), INTENT(OUT) :: b(n)
  INTEGER :: i
  DO i = 1, n
    b(i) = a(idx(i))
  END DO
END SUBROUTINE
"""


def test_indirect_1l_gather(tmp_path: Path):
    n = 8
    rng = np.random.default_rng(11)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    idx = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))

    b_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _1L_GATHER_SRC,
        routine="k_1l_gather",
        ref_args=(a, idx),
        expected=a[idx - 1],
        sdfg_args={"a": a, "idx": idx, "b": b_sdfg, "n": n},
        out="b",
    )


# ---------------------------------------------------------------------------
# 1-level scatter: C(idx(i)) = A(i)
# ---------------------------------------------------------------------------

_1L_SCATTER_SRC = """
SUBROUTINE k_1l_scatter(a, idx, c, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: idx(n)
  REAL(KIND=8), INTENT(OUT) :: c(n)
  INTEGER :: i
  c = 0.0D0
  DO i = 1, n
    c(idx(i)) = a(i)
  END DO
END SUBROUTINE
"""


def test_indirect_1l_scatter(tmp_path: Path):
    n = 8
    rng = np.random.default_rng(12)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    # Permutation so each idx(i) is unique and the scatter is bijective.
    idx = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))

    c_expected = np.zeros(n, dtype=np.float64)
    c_expected[idx - 1] = a
    c_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _1L_SCATTER_SRC,
        routine="k_1l_scatter",
        ref_args=(a, idx),
        expected=c_expected,
        sdfg_args={"a": a, "idx": idx, "c": c_sdfg, "n": n},
        out="c",
    )


# ---------------------------------------------------------------------------
# 2-level nested gather: B(i) = A(idx1(idx2(i)))
# ---------------------------------------------------------------------------

_2L_GATHER_SRC = """
SUBROUTINE k_2l_gather(a, idx1, idx2, b, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: idx1(n), idx2(n)
  REAL(KIND=8), INTENT(OUT) :: b(n)
  INTEGER :: i
  DO i = 1, n
    b(i) = a(idx1(idx2(i)))
  END DO
END SUBROUTINE
"""


def test_indirect_2l_nested_gather(tmp_path: Path):
    n = 8
    rng = np.random.default_rng(13)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    idx1 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    idx2 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))

    b_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _2L_GATHER_SRC,
        routine="k_2l_gather",
        ref_args=(a, idx1, idx2),
        expected=a[idx1[idx2 - 1] - 1],
        sdfg_args={"a": a, "idx1": idx1, "idx2": idx2, "b": b_sdfg, "n": n},
        out="b",
    )


# ---------------------------------------------------------------------------
# 3-level nested gather: B(i) = A(idx1(idx2(idx3(i))))
# ---------------------------------------------------------------------------

_3L_GATHER_SRC = """
SUBROUTINE k_3l_gather(a, idx1, idx2, idx3, b, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: idx1(n), idx2(n), idx3(n)
  REAL(KIND=8), INTENT(OUT) :: b(n)
  INTEGER :: i
  DO i = 1, n
    b(i) = a(idx1(idx2(idx3(i))))
  END DO
END SUBROUTINE
"""


def test_indirect_3l_nested_gather(tmp_path: Path):
    n = 8
    rng = np.random.default_rng(14)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    idx1 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    idx2 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    idx3 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))

    b_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _3L_GATHER_SRC,
        routine="k_3l_gather",
        ref_args=(a, idx1, idx2, idx3),
        expected=a[idx1[idx2[idx3 - 1] - 1] - 1],
        sdfg_args={"a": a, "idx1": idx1, "idx2": idx2, "idx3": idx3, "b": b_sdfg, "n": n},
        out="b",
    )


# ---------------------------------------------------------------------------
# 3-level nested scatter: C(idx1(idx2(idx3(i)))) = A(i)
# ---------------------------------------------------------------------------

_3L_SCATTER_SRC = """
SUBROUTINE k_3l_scatter(a, idx1, idx2, idx3, c, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: idx1(n), idx2(n), idx3(n)
  REAL(KIND=8), INTENT(OUT) :: c(n)
  INTEGER :: i
  c = 0.0D0
  DO i = 1, n
    c(idx1(idx2(idx3(i)))) = a(i)
  END DO
END SUBROUTINE
"""


def test_indirect_3l_nested_scatter(tmp_path: Path):
    n = 8
    rng = np.random.default_rng(15)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    # Chained permutations keep the composite map bijective, avoiding "last writer
    # wins" non-determinism from overlapping scatter.
    p1 = (rng.permutation(n) + 1).astype(np.int32)
    p2 = (rng.permutation(n) + 1).astype(np.int32)
    p3 = (rng.permutation(n) + 1).astype(np.int32)
    idx1 = np.asfortranarray(p1)
    idx2 = np.asfortranarray(p2)
    idx3 = np.asfortranarray(p3)

    # Compute expected by hand: c[idx1[idx2[idx3[i]-1]-1]-1] = a[i].
    c_expected = np.zeros(n, dtype=np.float64)
    for i in range(n):
        j = idx1[idx2[idx3[i] - 1] - 1] - 1
        c_expected[j] = a[i]

    c_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _3L_SCATTER_SRC,
        routine="k_3l_scatter",
        ref_args=(a, idx1, idx2, idx3),
        expected=c_expected,
        sdfg_args={"a": a, "idx1": idx1, "idx2": idx2, "idx3": idx3, "c": c_sdfg, "n": n},
        out="c",
    )


# ---------------------------------------------------------------------------
# 3-D indirect gather (one indirect axis per dim).
# ---------------------------------------------------------------------------

_3D_GATHER_SRC = """
SUBROUTINE k_3d_gather(a, ix, iy, iz, b, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n, n, n)
  INTEGER(KIND=4), INTENT(IN) :: ix(n), iy(n), iz(n)
  REAL(KIND=8), INTENT(OUT) :: b(n)
  INTEGER :: i
  DO i = 1, n
    b(i) = a(ix(i), iy(i), iz(i))
  END DO
END SUBROUTINE
"""


def test_indirect_3d_gather(tmp_path: Path):
    n = 5
    rng = np.random.default_rng(16)
    a = np.asfortranarray(rng.standard_normal((n, n, n), dtype=np.float64))
    ix = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    iy = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    iz = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))

    b_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _3D_GATHER_SRC,
        routine="k_3d_gather",
        ref_args=(a, ix, iy, iz),
        expected=np.array([a[ix[i] - 1, iy[i] - 1, iz[i] - 1] for i in range(n)]),
        sdfg_args={"a": a, "ix": ix, "iy": iy, "iz": iz, "b": b_sdfg, "n": n},
        out="b",
    )


# ---------------------------------------------------------------------------
# 6-D indirect gather (one direct + five indirect axes).  Stresses high-rank
# memlet subset construction and deep linearisation.
# ---------------------------------------------------------------------------

_6D_GATHER_SRC = """
SUBROUTINE k_6d_gather(a, i1, i2, i3, i4, i5, b, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n, n, n, n, n, n)
  INTEGER(KIND=4), INTENT(IN) :: i1(n), i2(n), i3(n), i4(n), i5(n)
  REAL(KIND=8), INTENT(OUT) :: b(n)
  INTEGER :: i
  DO i = 1, n
    b(i) = a(i, i1(i), i2(i), i3(i), i4(i), i5(i))
  END DO
END SUBROUTINE
"""


def test_indirect_6d_gather(tmp_path: Path):
    n = 4
    rng = np.random.default_rng(17)
    a = np.asfortranarray(rng.standard_normal((n, n, n, n, n, n), dtype=np.float64))
    i1 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    i2 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    i3 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    i4 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))
    i5 = np.asfortranarray(rng.integers(1, n + 1, size=n, dtype=np.int32))

    b_sdfg = np.zeros(n, dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _6D_GATHER_SRC,
        routine="k_6d_gather",
        ref_args=(a, i1, i2, i3, i4, i5),
        expected=np.array([a[i, i1[i] - 1, i2[i] - 1, i3[i] - 1, i4[i] - 1, i5[i] - 1] for i in range(n)]),
        sdfg_args={"a": a, "i1": i1, "i2": i2, "i3": i3, "i4": i4, "i5": i5, "b": b_sdfg, "n": n},
        out="b",
    )


# ---------------------------------------------------------------------------
# 6-D indirect scatter: C(i1(i), i2(i), i3(i), i4(i), i5(i), i) = A(i).
# ---------------------------------------------------------------------------

_6D_SCATTER_SRC = """
SUBROUTINE k_6d_scatter(a, i1, i2, i3, i4, i5, c, n)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: n
  REAL(KIND=8), INTENT(IN)  :: a(n)
  INTEGER(KIND=4), INTENT(IN) :: i1(n), i2(n), i3(n), i4(n), i5(n)
  REAL(KIND=8), INTENT(OUT) :: c(n, n, n, n, n, n)
  INTEGER :: i
  c = 0.0D0
  DO i = 1, n
    c(i1(i), i2(i), i3(i), i4(i), i5(i), i) = a(i)
  END DO
END SUBROUTINE
"""


def test_indirect_6d_scatter(tmp_path: Path):
    n = 3
    rng = np.random.default_rng(18)
    a = np.asfortranarray(rng.standard_normal(n, dtype=np.float64))
    # Permutations on each axis keep the (i1..i5,i) tuple unique across i -- no overlapping writes.
    i1 = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))
    i2 = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))
    i3 = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))
    i4 = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))
    i5 = np.asfortranarray((rng.permutation(n) + 1).astype(np.int32))

    c_expected = np.zeros((n, n, n, n, n, n), dtype=np.float64, order="F")
    for i in range(n):
        c_expected[i1[i] - 1, i2[i] - 1, i3[i] - 1, i4[i] - 1, i5[i] - 1, i] = a[i]

    c_sdfg = np.zeros((n, n, n, n, n, n), dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _6D_SCATTER_SRC,
        routine="k_6d_scatter",
        ref_args=(a, i1, i2, i3, i4, i5),
        expected=c_expected,
        sdfg_args={"a": a, "i1": i1, "i2": i2, "i3": i3, "i4": i4, "i5": i5, "c": c_sdfg, "n": n},
        out="c",
    )


# ---------------------------------------------------------------------------
# ICON loopnest_4 minimal repro: mixed direct/indirect axes inside a nested IF
# inside a DO.  Previously ``collect_indirect`` was only called from
# ``emit_loop``'s batch path, not individual ``emit_assign`` inside an IF body,
# so indirect array names leaked bare into the memlet subset.
# ---------------------------------------------------------------------------

_ICON4_REPRO_SRC = """
SUBROUTINE icon4_repro(vn, iqidx, iqblk, mask, out, nproma, nlev, nblks, jb)
  IMPLICIT NONE
  INTEGER(KIND=4), VALUE :: nproma, nlev, nblks, jb
  REAL(KIND=8), INTENT(IN)  :: vn(nproma, nlev, nblks)
  INTEGER(KIND=4), INTENT(IN) :: iqidx(nproma, nblks), iqblk(nproma, nblks)
  INTEGER(KIND=4), INTENT(IN) :: mask(nlev)
  REAL(KIND=8), INTENT(OUT) :: out(nproma, nlev)
  INTEGER :: jk, je
  out = 0.0D0
  DO jk = 1, nlev
    IF (mask(jk) /= 0) THEN
      DO je = 1, nproma
        out(je, jk) = vn(iqidx(je, jb), jk, iqblk(je, jb))
      END DO
    END IF
  END DO
END SUBROUTINE
"""


def test_indirect_icon4_minimal_repro(tmp_path: Path):
    nproma, nlev, nblks = 4, 5, 3
    rng = np.random.default_rng(42)
    vn = np.asfortranarray(rng.standard_normal((nproma, nlev, nblks)))
    iqidx = np.asfortranarray(rng.integers(1, nproma + 1, size=(nproma, nblks), dtype=np.int32))
    iqblk = np.asfortranarray(rng.integers(1, nblks + 1, size=(nproma, nblks), dtype=np.int32))
    mask = np.asfortranarray(rng.integers(0, 2, size=nlev, dtype=np.int32))
    jb = 2

    # Hand expectation mirroring the Fortran body (mask gate + indirect gather).
    out_expected = np.zeros((nproma, nlev), dtype=np.float64, order="F")
    for jk in range(nlev):
        if mask[jk] != 0:
            for je in range(nproma):
                out_expected[je, jk] = vn[iqidx[je, jb - 1] - 1, jk, iqblk[je, jb - 1] - 1]

    out_sdfg = np.zeros((nproma, nlev), dtype=np.float64, order="F")
    check_bridge(
        tmp_path,
        _ICON4_REPRO_SRC,
        routine="icon4_repro",
        ref_args=(vn, iqidx, iqblk, mask),
        ref_kwargs={"nproma": nproma, "nlev": nlev, "nblks": nblks, "jb": jb},
        expected=out_expected,
        sdfg_args={
            "vn": vn,
            "iqidx": iqidx,
            "iqblk": iqblk,
            "mask": mask,
            "out": out_sdfg,
            "nproma": nproma,
            "nlev": nlev,
            "nblks": nblks,
            "jb": jb,
            "jk": 0,
            "je": 0,
        },
        out="out",
    )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
