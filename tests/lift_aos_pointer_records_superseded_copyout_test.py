# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A later cross-block rebind must revoke the earlier target's final copy-out."""

import numpy as np

from tests._util import build_sdfg

_UNCOND_THEN_COND = """
module m
  implicit none
  type tp
    real(8), pointer :: p(:)
  end type
contains
  subroutine run(c, y, achk, bchk)
    logical, intent(in) :: c
    real(8), intent(out) :: y, achk, bchk
    real(8), target :: a(3) = [1.0d0, 2.0d0, 3.0d0]
    real(8), target :: b(3) = [10.0d0, 20.0d0, 30.0d0]
    type(tp) :: q(1)
    q(1) % p => a
    if (c) q(1) % p => b
    y = q(1) % p(1) + q(1) % p(2)
    achk = a(1) + a(2) + a(3)
    bchk = b(1) + b(2) + b(3)
  end subroutine
end module
"""

_COND_THEN_UNCOND = """
module m
  implicit none
  type tp
    real(8), pointer :: p(:)
  end type
contains
  subroutine run(c, y, achk, bchk)
    logical, intent(in) :: c
    real(8), intent(out) :: y, achk, bchk
    real(8), target :: a(3) = [1.0d0, 2.0d0, 3.0d0]
    real(8), target :: b(3) = [10.0d0, 20.0d0, 30.0d0]
    type(tp) :: q(1)
    if (c) q(1) % p => b
    q(1) % p => a
    y = q(1) % p(1) + q(1) % p(2)
    achk = a(1) + a(2) + a(3)
    bchk = b(1) + b(2) + b(3)
  end subroutine
end module
"""

_WRITE_UNCOND_THEN_COND = _UNCOND_THEN_COND.replace(
    "    q(1) % p => a\n",
    "    q(1) % p => a\n    q(1) % p(1) = q(1) % p(1) + 5.0d0\n",
).replace(
    "    if (c) q(1) % p => b\n",
    "    if (c) then\n      q(1) % p => b\n      q(1) % p(2) = q(1) % p(2) + 7.0d0\n    end if\n",
)
_WRITE_COND_THEN_UNCOND = _COND_THEN_UNCOND.replace(
    "    if (c) q(1) % p => b\n",
    "    if (c) then\n      q(1) % p => b\n      q(1) % p(2) = q(1) % p(2) + 7.0d0\n    end if\n",
).replace(
    "    q(1) % p => a\n",
    "    q(1) % p => a\n    q(1) % p(1) = q(1) % p(1) + 5.0d0\n",
)


def _run(src, tmp_path, c):
    sdfg = build_sdfg(src, tmp_path, name="aos_sup", entry="m::run").build()
    sdfg(c=np.bool_(c), y=(y := np.zeros(1)), achk=(achk := np.zeros(1)), bchk=(bchk := np.zeros(1)))
    return (float(y[0]), float(achk[0]), float(bchk[0]))


def test_uncond_then_cond_superseded_target_intact_taken(tmp_path):
    assert _run(_UNCOND_THEN_COND, tmp_path, True) == (30.0, 6.0, 60.0)


def test_uncond_then_cond_superseded_target_intact_untaken(tmp_path):
    assert _run(_UNCOND_THEN_COND, tmp_path, False) == (3.0, 6.0, 60.0)


def test_cond_then_uncond_superseded_target_intact_taken(tmp_path):
    assert _run(_COND_THEN_UNCOND, tmp_path, True) == (3.0, 6.0, 60.0)


def test_cond_then_uncond_superseded_target_intact_untaken(tmp_path):
    assert _run(_COND_THEN_UNCOND, tmp_path, False) == (3.0, 6.0, 60.0)


def test_uncond_then_cond_preserves_writes_on_both_paths(tmp_path):
    assert _run(_WRITE_UNCOND_THEN_COND, tmp_path / "taken", True) == (37.0, 11.0, 67.0)
    assert _run(_WRITE_UNCOND_THEN_COND, tmp_path / "untaken", False) == (8.0, 11.0, 60.0)


def test_cond_then_uncond_preserves_writes_on_both_paths(tmp_path):
    assert _run(_WRITE_COND_THEN_UNCOND, tmp_path / "taken", True) == (8.0, 11.0, 67.0)
    assert _run(_WRITE_COND_THEN_UNCOND, tmp_path / "untaken", False) == (8.0, 11.0, 60.0)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
