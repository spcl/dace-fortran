# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran bitwise intrinsics (IBSET/IBCLR/IEOR/ISHFT/IAND/IOR/BTEST/IBITS) lower to
``arith.*`` op trees. ISHFT's right shift is *logical* (zero-fill via unsigned shift),
not the sign-extending ``arith.shrsi`` -- the key gotcha the tests below pin."""

from pathlib import Path

import numpy as np
import pytest

from tests._helpers import xfail
from tests._util import build_sdfg


def test_bitwise_set_clear_xor_shift_and(tmp_path: Path):
    src = """
subroutine probe(x, y, out)
  integer, intent(in)  :: x, y
  integer, intent(out) :: out(6)
  out(1) = ibset(x, 2)
  out(2) = ibclr(x, 2)
  out(3) = ieor(x, y)
  out(4) = ishft(x, 3)
  out(5) = iand(x, y)
  out(6) = ior(x, y)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe").build()
    x_in, y_in = 0b1010, 0b1100
    out = np.zeros(6, dtype=np.int32)
    sdfg(x=x_in, y=y_in, out=out)
    assert int(out[0]) == x_in | (1 << 2)  # ibset
    assert int(out[1]) == x_in & ~(1 << 2)  # ibclr
    assert int(out[2]) == x_in ^ y_in  # ieor
    assert int(out[3]) == x_in << 3  # ishft (positive)
    assert int(out[4]) == x_in & y_in  # iand
    assert int(out[5]) == x_in | y_in  # ior


def test_ishft_negative_shift_is_logical(tmp_path: Path):
    """``ISHFT`` with a negative shift is a *logical* (zero-fill) right shift, even for
    negative operands: a signed C++ ``>>`` would sign-extend (``ishft(-182,-2)==-46``
    instead of the correct ``1073741778``). Expected values via numpy's unsigned shift."""
    src = """
subroutine probe(x, s, o_var, o_negconst, o_negx)
  integer, intent(in)  :: x, s
  integer, intent(out) :: o_var, o_negconst, o_negx
  o_var      = ishft(x, s)      ! runtime sign of shift
  o_negconst = ishft(x, -2)     ! constant negative -> logical right
  o_negx     = ishft(-100, -2)  ! negative operand, logical right
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe").build()
    csdfg = sdfg.compile()

    def fortran_ishft(x, s):
        u = np.uint32(np.int32(x))
        r = (u << np.uint32(s)) if s >= 0 else (u >> np.uint32(-s))
        return np.int32(r)

    for x_in, s_in in [(-182, -2), (-1, -1), (12345, -5), (-99999, -7), (255, 4), (-255, 3), (1, 31)]:
        o_var = np.zeros(1, np.int32)
        o_negc = np.zeros(1, np.int32)
        o_negx = np.zeros(1, np.int32)
        csdfg(x=np.int32(x_in), s=np.int32(s_in), o_var=o_var, o_negconst=o_negc, o_negx=o_negx)
        assert int(o_var[0]) == int(fortran_ishft(x_in, s_in)), (x_in, s_in)
        assert int(o_negc[0]) == int(fortran_ishft(x_in, -2)), x_in
        assert int(o_negx[0]) == int(fortran_ishft(-100, -2))


def test_ishft_integer8_with_literal_shift(tmp_path: Path):
    """The 64-bit operand and the literal shift differ in C++ type, and both directions must compile."""
    src = """
subroutine probe_ishft8(x, out)
  integer(8), intent(in)  :: x
  integer(8), intent(out) :: out(2)
  out(1) = ishft(x, 3)
  out(2) = ishft(x, -1)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_ishft8").build()
    out = np.zeros(2, dtype=np.int64)
    sdfg(x=np.int64(10), out=out)
    assert out.tolist() == [80, 5]


def test_ishft_runs_in_the_kind_of_a_widened_operand(tmp_path: Path):
    """A transparent ``int(a, 8)`` must not leave the shift in 32 bits."""
    src = """
subroutine probe_ishft_widen(a, out)
  integer(4), intent(in)  :: a
  integer(8), intent(out) :: out(2)
  out(1) = ishft(int(a, 8), 32)
  out(2) = ishft(int(a, 8), -1)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_ishft_widen").build()
    out = np.zeros(2, dtype=np.int64)
    sdfg(a=np.int32(-1), out=out)
    assert out.tolist() == [-(1 << 32), (1 << 63) - 1]


@xfail("no int16 cast in symbolic expressions yet, so the shift runs in the promoted int")
def test_ishft_runs_in_a_narrow_kind(tmp_path: Path):
    """C++ promotes integer(2) arithmetic to int; the logical shift must not see the extra bits."""
    src = """
subroutine probe_ishft_narrow(a, out)
  integer(2), intent(in)  :: a
  integer(2), intent(out) :: out(1)
  out(1) = ishft(a + 1_2, -1)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_ishft_narrow").build()
    out = np.zeros(1, dtype=np.int16)
    sdfg(a=np.int16(-2), out=out)
    assert out.tolist() == [32767]


@xfail("no int16 cast in symbolic expressions yet, so the mask is built in the promoted int")
def test_ibits_runs_in_a_narrow_kind(tmp_path: Path):
    """``ibits`` with a runtime length builds its mask with a logical shift, which integer(2) cannot express yet."""
    src = """
subroutine probe_ibits_narrow(i, n, out)
  integer(2), intent(in)  :: i
  integer, intent(in)  :: n
  integer(2), intent(out) :: out(1)
  out(1) = ibits(i, 0, n)
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe_ibits_narrow").build()
    out = np.zeros(1, dtype=np.int16)
    sdfg(i=np.int16(-1), n=np.int32(4), out=out)
    assert out.tolist() == [15]


def test_narrow_logical_shift_is_refused_loudly(tmp_path: Path):
    src = """
subroutine probe_refused_narrow(i, n, out)
  integer(2), intent(in)  :: i
  integer, intent(in)  :: n
  integer(2), intent(out) :: out(1)
  out(1) = ibits(i, 0, n)
end subroutine
"""
    with pytest.raises(RuntimeError, match="integer\\(1\\) or integer\\(2\\)"):
        build_sdfg(src, tmp_path, name="probe_refused_narrow").build()


def test_bit_query_and_extract(tmp_path: Path):
    """``btest(x, p)`` and ``ibits(x, p, n)``  --  bit query + slice extract."""
    src = """
subroutine probe(x, out_ibits, out_btest)
  integer, intent(in)  :: x
  integer, intent(out) :: out_ibits, out_btest
  out_ibits = ibits(x, 2, 3)
  if (btest(x, 1)) then
    out_btest = 1
  else
    out_btest = 0
  end if
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="probe").build()
    x_in = 0b101110
    out_ibits = np.zeros(1, dtype=np.int32)
    out_btest = np.zeros(1, dtype=np.int32)
    sdfg(x=x_in, out_ibits=out_ibits, out_btest=out_btest)
    assert int(out_ibits[0]) == (x_in >> 2) & ((1 << 3) - 1)
    assert int(out_btest[0]) == 1 if (x_in & (1 << 1)) else 0


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
