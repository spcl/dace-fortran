# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin the COMPLEX(KIND=*) ``%re`` / ``%im`` field accessor lowering.

Fortran 2008's ``z%re``/``z%im`` are INTRINSIC COMPLEX accessors (equivalent
to ``REAL(z,kind)``/``AIMAG(z)``, with LHS support), not struct field
accesses -- the bridge must not scope-qualify them and must preserve the
COMPLEX dtype on the SDFG signature rather than splitting into ``_re``/``_im``.
"""

import numpy as np

from tests._util import build_sdfg


# ===========================================================================
# Basic %re / %im read paths
# ===========================================================================
# Scalar COMPLEX(8) dummies register as length-1 Array (not Scalar): DaCe's
# ctypes interop mis-handles by-value complex (complex128.as_ctypes() drops
# the imaginary part). Callers bind a 1-element numpy complex array.
def test_complex_re_read_scalar(tmp_path):
    """``out = z%re`` on a SCALAR COMPLEX dummy returns the real part."""
    src = """
MODULE cplx_re_scalar_mod
CONTAINS
SUBROUTINE cplx_re_scalar(z, out)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z
  REAL(8), INTENT(OUT) :: out
  out = z%re
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_re_scalar", entry="cplx_re_scalar_mod::cplx_re_scalar").build()
    z = np.array([3 + 4j], dtype=np.complex128)  # scalar dummy, by-ref bind
    out_arr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out=out_arr)
    assert out_arr[0] == 3.0


def test_complex_im_read_scalar(tmp_path):
    """``out = z%im`` on a SCALAR COMPLEX dummy returns the imag part."""
    src = """
MODULE cplx_im_scalar_mod
CONTAINS
SUBROUTINE cplx_im_scalar(z, out)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z
  REAL(8), INTENT(OUT) :: out
  out = z%im
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_im_scalar", entry="cplx_im_scalar_mod::cplx_im_scalar").build()
    z = np.array([3 + 4j], dtype=np.complex128)
    out_arr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out=out_arr)
    assert out_arr[0] == 4.0


# Reproducer: complex %re/%im accessor lowering + complex-scalar by-ref ABI + drop 'i' from sympy-rename +... (a2a986a)
def test_complex_re_read_element(tmp_path):
    """``out = z(1)%re`` returns the real part of a COMPLEX element."""
    src = """
MODULE cplx_re_elem_mod
CONTAINS
SUBROUTINE cplx_re_elem(z, out)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z(1)
  REAL(8), INTENT(OUT) :: out
  out = z(1)%re
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_re_elem", entry="cplx_re_elem_mod::cplx_re_elem").build()
    z = np.array([3 + 4j], dtype=np.complex128, order="F")
    out_arr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out=out_arr)
    assert out_arr[0] == 3.0


# Reproducer: complex %re/%im accessor lowering + complex-scalar by-ref ABI + drop 'i' from sympy-rename +... (a2a986a)
def test_complex_im_read_element(tmp_path):
    """``out = z(1)%im`` returns the imaginary part of a COMPLEX element."""
    src = """
MODULE cplx_im_elem_mod
CONTAINS
SUBROUTINE cplx_im_elem(z, out)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z(1)
  REAL(8), INTENT(OUT) :: out
  out = z(1)%im
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_im_elem", entry="cplx_im_elem_mod::cplx_im_elem").build()
    z = np.array([3 + 4j], dtype=np.complex128, order="F")
    out_arr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out=out_arr)
    assert out_arr[0] == 4.0


def test_complex_re_im_read_array(tmp_path):
    """``out_re(i) = z(i)%re`` element-wise over a 1-D COMPLEX array."""
    src = """
MODULE cplx_arr_split_mod
CONTAINS
SUBROUTINE cplx_arr_split(z, out_re, out_im, n)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  COMPLEX(8), INTENT(IN) :: z(n)
  REAL(8), INTENT(OUT) :: out_re(n), out_im(n)
  INTEGER :: i
  DO i = 1, n
    out_re(i) = z(i)%re
    out_im(i) = z(i)%im
  END DO
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_arr_split", entry="cplx_arr_split_mod::cplx_arr_split").build()
    z = np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex128, order="F")
    out_re = np.zeros(3, dtype=np.float64, order="F")
    out_im = np.zeros(3, dtype=np.float64, order="F")
    sdfg(z=z, out_re=out_re, out_im=out_im, n=np.int32(3))
    np.testing.assert_array_equal(out_re, [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(out_im, [2.0, 4.0, 6.0])


# ===========================================================================
# Equivalent intrinsics REAL() / AIMAG() must produce the SAME result
# ===========================================================================
def test_complex_re_equivalent_to_real_intrinsic(tmp_path):
    """``z(1)%re`` and ``REAL(z(1), KIND=8)`` are semantically equal."""
    src = """
MODULE cplx_re_vs_real_mod
CONTAINS
SUBROUTINE cplx_re_vs_real(z, out_field, out_intr)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z(1)
  REAL(8), INTENT(OUT) :: out_field, out_intr
  out_field = z(1)%re
  out_intr  = REAL(z(1), KIND=8)
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(
        src, tmp_path / "sdfg", name="cplx_re_vs_real", entry="cplx_re_vs_real_mod::cplx_re_vs_real"
    ).build()
    z = np.array([2.5 - 1.5j], dtype=np.complex128, order="F")
    field = np.zeros(1, dtype=np.float64)
    intr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out_field=field, out_intr=intr)
    assert field[0] == intr[0] == 2.5


def test_complex_im_equivalent_to_aimag(tmp_path):
    """``z(1)%im`` and ``AIMAG(z(1))`` produce the same value."""
    src = """
MODULE cplx_im_vs_aimag_mod
CONTAINS
SUBROUTINE cplx_im_vs_aimag(z, out_field, out_intr)
  IMPLICIT NONE
  COMPLEX(8), INTENT(IN) :: z(1)
  REAL(8), INTENT(OUT) :: out_field, out_intr
  out_field = z(1)%im
  out_intr  = AIMAG(z(1))
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(
        src, tmp_path / "sdfg", name="cplx_im_vs_aimag", entry="cplx_im_vs_aimag_mod::cplx_im_vs_aimag"
    ).build()
    z = np.array([2.5 - 1.5j], dtype=np.complex128, order="F")
    field = np.zeros(1, dtype=np.float64)
    intr = np.zeros(1, dtype=np.float64)
    sdfg(z=z, out_field=field, out_intr=intr)
    assert field[0] == intr[0] == -1.5


# ===========================================================================
# SDFG signature shape -- COMPLEX must NOT split into separate re/im arrays
# ===========================================================================
def test_complex_array_stays_single_complex_descriptor(tmp_path):
    """A COMPLEX array dummy lands as ONE complex descriptor, not split into
    ``z_re``/``z_im`` -- guards against a future struct-flattening regression."""
    src = """
MODULE cplx_signature_mod
CONTAINS
SUBROUTINE cplx_signature(z, n)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  COMPLEX(8), INTENT(INOUT) :: z(n)
  z(1) = (1.0_8, 0.0_8)
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_signature", entry="cplx_signature_mod::cplx_signature").build()
    arglist = sdfg.arglist()
    assert "z" in arglist
    # No spurious split arrays
    assert "z_re" not in arglist
    assert "z_im" not in arglist
    assert "re" not in arglist
    assert "im" not in arglist
    # dtype is complex128 (16-byte)
    import dace

    z_arr = arglist["z"]
    assert z_arr.dtype == dace.complex128, f"expected dace.complex128, got {z_arr.dtype}"


# ===========================================================================
# kind=4 complex too (32-bit real per component)
# ===========================================================================
def test_complex_kind4_re_im(tmp_path):
    src = """
MODULE cplx_k4_mod
CONTAINS
SUBROUTINE cplx_k4(z, out_re, out_im)
  IMPLICIT NONE
  COMPLEX(4), INTENT(IN) :: z(1)
  REAL(4), INTENT(OUT) :: out_re, out_im
  out_re = z(1)%re
  out_im = z(1)%im
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="cplx_k4", entry="cplx_k4_mod::cplx_k4").build()
    z = np.array([1.5 + 2.5j], dtype=np.complex64, order="F")
    out_re = np.zeros(1, dtype=np.float32)
    out_im = np.zeros(1, dtype=np.float32)
    sdfg(z=z, out_re=out_re, out_im=out_im)
    assert out_re[0] == 1.5
    assert out_im[0] == 2.5
    assert out_im[0] == 2.5


# ===========================================================================
# User ``im`` INTEGER var vs COMPLEX ``%im`` accessor: RESERVED_DACE_NAMES
# shield handles the SymPy collision; the two paths must stay independent.
# ===========================================================================
def test_user_integer_im_does_not_conflict_with_complex_im_accessor(tmp_path):
    """User ``im`` integer counter AND a COMPLEX ``%im`` accessor coexist: the
    Python shield renames the user var; ``%im`` routes through ``fir.extract_value``."""
    src = """
MODULE im_dual_use_mod
CONTAINS
SUBROUTINE im_dual_use(z, sums, n)
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: n
  COMPLEX(8), INTENT(IN) :: z(n)
  REAL(8), INTENT(OUT) :: sums
  INTEGER :: im
  sums = 0.0_8
  DO im = 1, n
    sums = sums + z(im)%im
  END DO
END SUBROUTINE
END MODULE
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="im_dual_use", entry="im_dual_use_mod::im_dual_use").build()
    z = np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex128, order="F")
    sums = np.zeros(1, dtype=np.float64)
    sdfg(z=z, sums=sums, n=np.int32(3))
    assert sums[0] == 12.0  # 2 + 4 + 6


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
