# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SIZE / LBOUND / UBOUND / SHAPE intrinsics -- Flang lowers these to ``fir.box_dims`` on the
array's box; the bridge maps each result number to the right shape symbol:

* ``#0`` (lower bound) -> declared lb (``fir.shape_shift`` 1st operand) or default ``1``.
* ``#1`` (extent) -> declare's extent operand or the assumed-shape symbol ``<arr>_d<dim>``.
* ``#2`` (stride) -> ``1`` (contiguous).

Each test compares an SDFG run against an f2py/gfortran reference.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg, f2py_compile


def _build(src: str, tmp: Path, name: str = "main"):
    sdfg_dir = tmp / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    return build_sdfg(src, sdfg_dir, name=name).build()


def test_size_assumed_shape_2d(tmp_path: Path):
    src = """
subroutine main(arr, out)
  integer, intent(in)  :: arr(:, :)
  integer, intent(out) :: out(3)
  out(1) = SIZE(arr)
  out(2) = SIZE(arr, 1)
  out(3) = SIZE(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "size_assumed_shape_ref")
    n, m = 4, 7
    arr = np.asfortranarray(np.arange(n * m, dtype=np.int32).reshape((n, m)))
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(3, dtype=np.int32)
    sdfg(arr=arr, out=out, arr_d0=n, arr_d1=m)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [n * m, n, m])


def test_size_explicit_shape(tmp_path: Path):
    src = """
subroutine main(arr, out, n, m)
  integer, intent(in)  :: n, m
  integer, intent(in)  :: arr(n, m)
  integer, intent(out) :: out(3)
  out(1) = SIZE(arr)
  out(2) = SIZE(arr, 1)
  out(3) = SIZE(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "size_explicit_ref")
    n, m = 4, 7
    arr = np.asfortranarray(np.arange(n * m, dtype=np.int32).reshape((n, m)))
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(3, dtype=np.int32)
    sdfg(arr=arr, out=out, n=n, m=m)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [n * m, n, m])


def test_lbound_assumed_shape(tmp_path: Path):
    """Assumed-shape arrays default to lower bound 1 on every dim (callee gets a plain box
    without lb metadata); ``LBOUND`` returns 1 regardless of the caller's array."""
    src = """
subroutine main(arr, out)
  integer, intent(in)  :: arr(:, :)
  integer, intent(out) :: out(2)
  out(1) = LBOUND(arr, 1)
  out(2) = LBOUND(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "lbound_assumed_ref")
    n, m = 5, 3
    arr = np.zeros((n, m), order="F", dtype=np.int32)
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(2, dtype=np.int32)
    sdfg(arr=arr, out=out, arr_d0=n, arr_d1=m)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [1, 1])


def test_lbound_explicit_offset(tmp_path: Path):
    """``dimension(L:U)`` lowers via ``fir.shape_shift`` so ``LBOUND(arr, K)`` returns ``L`` (not the default 1)."""
    src = """
subroutine main(arr, out)
  integer, intent(in)  :: arr(20:24, 4)
  integer, intent(out) :: out(2)
  out(1) = LBOUND(arr, 1)
  out(2) = LBOUND(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "lbound_offset_ref")
    arr = np.zeros((5, 4), order="F", dtype=np.int32)
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(2, dtype=np.int32)
    sdfg(arr=arr, out=out)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [20, 1])


def test_ubound_default_lb(tmp_path: Path):
    """Default lower bound 1 -> ``UBOUND(arr, K) == SIZE(arr, K)``."""
    src = """
subroutine main(arr, out, n, m)
  integer, intent(in)  :: n, m
  integer, intent(in)  :: arr(n, m)
  integer, intent(out) :: out(2)
  out(1) = UBOUND(arr, 1)
  out(2) = UBOUND(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "ubound_default_ref")
    n, m = 6, 9
    arr = np.zeros((n, m), order="F", dtype=np.int32)
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(2, dtype=np.int32)
    sdfg(arr=arr, out=out, n=n, m=m)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [n, m])


def test_ubound_explicit_offset(tmp_path: Path):
    """``dimension(L:U)`` -> ``UBOUND(arr, K) == U`` (lb + size - 1)."""
    src = """
subroutine main(arr, out)
  integer, intent(in)  :: arr(20:24, 7:10)
  integer, intent(out) :: out(2)
  out(1) = UBOUND(arr, 1)
  out(2) = UBOUND(arr, 2)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "ubound_offset_ref")
    arr = np.zeros((5, 4), order="F", dtype=np.int32)
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(2, dtype=np.int32)
    sdfg(arr=arr, out=out)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [24, 10])


def test_size_assumed_shape_3d(tmp_path: Path):
    """3-D assumed-shape  --  exercises the per-dim symbol path with rank>2."""
    src = """
subroutine main(arr, out)
  integer, intent(in)  :: arr(:, :, :)
  integer, intent(out) :: out(4)
  out(1) = SIZE(arr)
  out(2) = SIZE(arr, 1)
  out(3) = SIZE(arr, 2)
  out(4) = SIZE(arr, 3)
end subroutine main
"""
    mod = f2py_compile(src, tmp_path / "ref", "size_3d_ref")
    n, m, p = 3, 4, 5
    arr = np.asfortranarray(np.arange(n * m * p, dtype=np.int32).reshape((n, m, p)))
    out_ref = np.asarray(mod.main(arr), dtype=np.int32)

    sdfg = _build(src, tmp_path)
    out = np.zeros(4, dtype=np.int32)
    sdfg(arr=arr, out=out, arr_d0=n, arr_d1=m, arr_d2=p)
    np.testing.assert_array_equal(out, out_ref)
    np.testing.assert_array_equal(out, [n * m * p, n, m, p])


def test_size_through_an_explicit_shape_dummy_is_its_declared_extent(tmp_path: Path):
    """``a(n, k)`` reshapes its ``x(4, 8)`` actual by sequence association, so ``SIZE`` of the assumed-shape
    dummy it is passed on to is ``k``, not the 8 of ``x`` (ICON's ``sync_patch_array`` on ``vort(nproma,
    n_zlev, nblks_v)``)."""
    src = """
module m
  implicit none
contains
  subroutine inner(arr, nb)
    real(8), intent(inout) :: arr(:, :)
    integer, intent(out) :: nb
    nb = size(arr, 2)
  end subroutine
  subroutine mid(n, k, a, nb)
    integer, intent(in) :: n, k
    real(8), intent(inout) :: a(n, k)
    integer, intent(out) :: nb
    call inner(a, nb)
  end subroutine
  subroutine driver(k, x, nb)
    integer, intent(in) :: k
    real(8), intent(inout) :: x(4, 8)
    integer, intent(out) :: nb
    call mid(4, k, x, nb)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="size_explicit_shape_dummy", entry="m::driver").build()
    nb = np.zeros(1, dtype=np.int32)
    sdfg(k=1, x=np.zeros((4, 8), order="F"), nb=nb)
    assert nb[0] == 1


def test_size_through_an_explicit_shape_dummy_of_a_pointer_actual(tmp_path: Path):
    """A POINTER actual reaches ``a(n, k)`` through a copy-in the bridge folds away; ``SIZE`` of the assumed-shape
    dummy ``a`` is passed on to stays ``k`` (the folded copy's declared extent), not the pointer's 8."""
    src = """
module m
  implicit none
  type t
    real(8), pointer :: v(:, :)
  end type
contains
  subroutine inner(arr, nb)
    real(8), intent(inout) :: arr(:, :)
    integer, intent(out) :: nb
    nb = size(arr, 2)
    arr(1, 1) = 5d0
  end subroutine
  subroutine mid(n, k, a, nb)
    integer, intent(in) :: n, k
    real(8), intent(inout) :: a(n, k)
    integer, intent(out) :: nb
    call inner(a, nb)
  end subroutine
  subroutine driver(n, k, d, nb)
    integer, intent(in) :: n, k
    type(t), intent(inout) :: d
    integer, intent(out) :: nb
    call mid(n, k, d % v, nb)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="size_pointer_actual_explicit_dummy", entry="m::driver").build()
    nb = np.zeros(1, dtype=np.int32)
    v = np.zeros((4, 8), order="F")
    sdfg(d_v=v, nb=nb, d_v_d0=4, d_v_d1=8, k=1, n=4, offset_d_v_d0=1, offset_d_v_d1=1)
    assert nb[0] == 1
    assert v[0, 0] == 5.0


def test_size_of_a_section_of_a_local_allocatable_is_its_allocated_extent(tmp_path: Path):
    """``SIZE`` of an assumed-shape dummy two calls below a local ``ALLOCATE(psi1(n, m))``, passed as ``psi1(:, :)``
    then ``f_out(:, 1:1)``, is ``n``: no unbound ``psi1_d0`` extent symbol (QE ``vloc_psi_k_acc`` -> ``wave_r2g`` ->
    ``fftx_psi2c_k``)."""
    src = """
module m
  implicit none
contains
  subroutine leaf(vout, ngw)
    complex(8), intent(out) :: vout(:, :)
    integer, intent(in) :: ngw
    integer :: ig
    do ig = 1, min(ngw, size(vout, 1))
      vout(ig, 1) = (2d0, 0d0)
    end do
  end subroutine
  subroutine mid(f_out, ngw)
    complex(8), intent(out) :: f_out(:, :)
    integer, intent(in) :: ngw
    call leaf(f_out(:, 1:1), ngw)
  end subroutine
  subroutine driver(n, m, psi, hpsi)
    integer, intent(in) :: n, m
    complex(8), intent(in) :: psi(n)
    complex(8), intent(inout) :: hpsi(n)
    complex(8), allocatable :: psi1(:, :)
    allocate(psi1(n, m))
    psi1(:, 1) = psi
    call mid(psi1(:, :), n)
    hpsi = hpsi + psi1(:, 1)
    deallocate(psi1)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="size_local_allocatable_section", entry="m::driver").build()
    assert not {str(s) for s in sdfg.free_symbols} - {"n", "m"}, sdfg.free_symbols
    n = 4
    hpsi = np.zeros(n, dtype=np.complex128)
    sdfg(n=n, m=1, psi=np.full(n, 7 + 1j), hpsi=hpsi)
    np.testing.assert_array_equal(hpsi, np.full(n, 2 + 0j))


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        test_size_assumed_shape_2d(Path(tempfile.mkdtemp(dir=tmp)))
        test_size_explicit_shape(Path(tempfile.mkdtemp(dir=tmp)))
        test_lbound_assumed_shape(Path(tempfile.mkdtemp(dir=tmp)))
        test_lbound_explicit_offset(Path(tempfile.mkdtemp(dir=tmp)))
        test_ubound_default_lb(Path(tempfile.mkdtemp(dir=tmp)))
        test_ubound_explicit_offset(Path(tempfile.mkdtemp(dir=tmp)))
        test_size_assumed_shape_3d(Path(tempfile.mkdtemp(dir=tmp)))
        test_size_through_an_explicit_shape_dummy_is_its_declared_extent(Path(tempfile.mkdtemp(dir=tmp)))
        test_size_through_an_explicit_shape_dummy_of_a_pointer_actual(Path(tempfile.mkdtemp(dir=tmp)))
        test_size_of_a_section_of_a_local_allocatable_is_its_allocated_extent(Path(tempfile.mkdtemp(dir=tmp)))
