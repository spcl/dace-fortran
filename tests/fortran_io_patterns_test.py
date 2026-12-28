# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end bridge tests for the Fortran I/O patterns in FV3 / ICON.

Each test writes a known input (file or namelist), runs the kernel through the bridge, and
asserts the read-back VALUES match what was written -- a build that drops or mis-reads a
statement must fail here. Filenames are hardcoded relative paths; the test ``chdir``s into
``tmp_path`` so no character argument crosses the SDFG ABI.

Pins the acceptance criteria for the ``_FortranAio*`` recognizer (maps Fortran I/O to
``dace_fortran.libraries.fortran_io`` nodes).
"""

import numpy as np

from tests._util import build_sdfg


def test_list_directed_read(tmp_path, monkeypatch):
    """``read(u,*) y`` of a whole array must yield the file's values."""
    src = """
module m
  implicit none
contains
  subroutine read_vals(y)
    real(8), intent(out) :: y(3)
    integer :: u
    open (newunit=u, file='data.txt', status='old')
    read (u, *) y
    close (u)
  end subroutine read_vals
end module m
"""
    (tmp_path / "data.txt").write_text("1.5 2.5 3.5\n")
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="read_vals", entry="m::read_vals").build()
    y = np.zeros(3, dtype=np.float64)
    sdfg(y=y)
    np.testing.assert_allclose(y, [1.5, 2.5, 3.5])


def test_namelist_read_external(tmp_path, monkeypatch):
    """``open`` + ``read(u, nml=cfg)`` + ``close`` (the FV3 init pattern) must read each member's value from the file."""
    src = """
module m
  implicit none
contains
  subroutine nml_read(y)
    real(8), intent(out) :: y(2)
    real(8) :: alpha, beta
    integer :: u
    namelist /cfg/ alpha, beta
    alpha = 0.0d0
    beta = 0.0d0
    open (newunit=u, file='cfg.nml', status='old')
    read (u, nml=cfg)
    close (u)
    y(1) = alpha
    y(2) = beta
  end subroutine nml_read
end module m
"""
    (tmp_path / "cfg.nml").write_text("&cfg\n  alpha = 1.5\n  beta = 2.5\n/\n")
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="nml_read", entry="m::nml_read").build()
    y = np.zeros(2, dtype=np.float64)
    sdfg(y=y)
    np.testing.assert_allclose(y, [1.5, 2.5])


def test_list_directed_write(tmp_path, monkeypatch):
    """``write(u,*) x`` must emit real values (not silently dropped); read the file back and check it round-trips."""
    src = """
module m
  implicit none
contains
  subroutine write_vals(x)
    real(8), intent(in) :: x(3)
    integer :: u
    open (newunit=u, file='out.txt', status='replace')
    write (u, *) x
    close (u)
  end subroutine write_vals
end module m
"""
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="write_vals", entry="m::write_vals").build()
    x = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    sdfg(x=x)
    written = [float(tok) for tok in (tmp_path / "out.txt").read_text().split()]
    np.testing.assert_allclose(written, [4.0, 5.0, 6.0])


def test_io_statement_ordering(tmp_path, monkeypatch):
    """Write then read back in the same kernel: I/O statements must keep program order (each lands in its own SDFG state, else nodes in one state could reorder)."""
    src = """
module m
  implicit none
contains
  subroutine roundtrip(x, y)
    real(8), intent(in) :: x(3)
    real(8), intent(out) :: y(3)
    integer :: u
    open (newunit=u, file='rt.txt', status='replace')
    write (u, *) x
    close (u)
    open (newunit=u, file='rt.txt', status='old')
    read (u, *) y
    close (u)
  end subroutine roundtrip
end module m
"""
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="roundtrip", entry="m::roundtrip").build()
    x = np.array([7.0, 8.0, 9.0], dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, x)


def test_two_writes_distinct_files(tmp_path, monkeypatch):
    """Two writes to different files in one kernel must both land (each its own SDFG state)."""
    src = """
module m
  implicit none
contains
  subroutine two_writes(x)
    real(8), intent(in) :: x(3)
    integer :: u
    open (newunit=u, file='wa.txt', status='replace'); write (u, *) x; close (u)
    open (newunit=u, file='wb.txt', status='replace'); write (u, *) x*2.0d0; close (u)
  end subroutine two_writes
end module m
"""
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="two_writes", entry="m::two_writes").build()
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    sdfg(x=x)
    wa = [float(t) for t in (tmp_path / "wa.txt").read_text().split()]
    wb = [float(t) for t in (tmp_path / "wb.txt").read_text().split()]
    np.testing.assert_allclose(wa, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(wb, [2.0, 4.0, 6.0])


def test_two_sequential_reads_same_file(tmp_path, monkeypatch):
    """``read a`` then ``read b`` from one open read consecutive records: the recognizer fuses adjacent same-file transfers into one Read node sharing a single open."""
    src = """
module m
  implicit none
contains
  subroutine two_reads(a, b)
    real(8), intent(out) :: a(2), b(2)
    integer :: u
    open (newunit=u, file='seq.txt', status='old')
    read (u, *) a
    read (u, *) b
    close (u)
  end subroutine two_reads
end module m
"""
    (tmp_path / "seq.txt").write_text("1.0 2.0\n3.0 4.0\n")
    monkeypatch.chdir(tmp_path)
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="two_reads", entry="m::two_reads").build()
    a = np.zeros(2, dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    sdfg(a=a, b=b)
    np.testing.assert_allclose(a, [1.0, 2.0])
    np.testing.assert_allclose(b, [3.0, 4.0])


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
