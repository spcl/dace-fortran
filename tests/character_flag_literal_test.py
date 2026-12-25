# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A character flag a caller passes as a literal selects the arm Fortran selects.

``hlfir-strip-character-runtime`` used to run before inlining and took every flag for the first literal its callee tests,
so QE's ``addusxx_g(..., 'r', ...)`` silently computed the ``'c'`` arm.
"""

import numpy as np
import pytest

from tests._util import build_sdfg

_MODULE = """
module flags_mod
  implicit none
contains
subroutine add(flag, y)
  character(len=1), intent(in) :: flag
  real(8), intent(inout) :: y(1)
  logical :: add_c, add_r
  add_c = (flag == 'c' .or. flag == 'C')
  add_r = (flag == 'r')
  if (add_c) then
    y(1) = y(1) + 1.0d0
  else if (add_r) then
    y(1) = y(1) + 10.0d0
  else
    y(1) = y(1) + 100.0d0
  end if
end subroutine add
subroutine forward(which, y)
  character(len=*), intent(in) :: which
  real(8), intent(inout) :: y(1)
  call add(which, y)
end subroutine forward
subroutine choose(what, y)
  character(len=*), intent(in) :: what
  real(8), intent(inout) :: y(1)
  select case (what)
  case ('GRADIENT')
    y(1) = y(1) + 1.0d0
  case ('HYBRID')
    y(1) = y(1) + 10.0d0
  case default
    y(1) = y(1) + 100.0d0
  end select
end subroutine choose
subroutine before(name, y)
  character(len=*), intent(in) :: name
  real(8), intent(inout) :: y(1)
  if (name < 'b') then
    y(1) = y(1) + 1.0d0
  else
    y(1) = y(1) + 10.0d0
  end if
end subroutine before
subroutine drive(y)
  real(8), intent(inout) :: y(1)
{calls}
end subroutine drive
end module flags_mod
"""

_ENTRY_FLAG = _MODULE.replace("{calls}", "")


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        pytest.param(["add('r', y)"], 10.0, id="second-arm"),
        pytest.param(["add('c', y)", "add('r', y)", "add('r', y)"], 21.0, id="each-call-its-own-literal"),
        pytest.param(["add('R', y)"], 100.0, id="case-sensitive"),
        pytest.param(["forward('r', y)"], 10.0, id="through-two-dummies"),
        pytest.param(["forward('real', y)"], 10.0, id="cut-to-the-dummy-length"),
        pytest.param(["choose('HYBRID', y)"], 10.0, id="select-case"),
        pytest.param(["choose('HYBRID  ', y)"], 10.0, id="trailing-blanks-do-not-count"),
        pytest.param(["choose('META', y)"], 100.0, id="select-case-default"),
        pytest.param(["before('a', y)", "before('c', y)"], 11.0, id="ordering"),
    ],
)
def test_the_literal_a_caller_passes_selects_the_arm(tmp_path, calls, expected):
    source = _MODULE.replace("{calls}", "\n".join(f"  call {call}" for call in calls))
    y = np.zeros(1)
    build_sdfg(source, tmp_path, name="drive", entry="flags_mod::drive").build()(y=y)
    assert y[0] == expected


@pytest.mark.parametrize(("flag", "expected"), [("c", 1.0), ("r", 10.0), ("x", 100.0)])
def test_the_build_states_a_flag_of_the_entry(tmp_path, flag, expected):
    y = np.zeros(1)
    build_sdfg(_ENTRY_FLAG, tmp_path, name="add", entry="flags_mod::add", character_values={"flag": flag}).build()(y=y)
    assert y[0] == expected


def test_an_entry_flag_without_a_value_is_refused(tmp_path, capfd):
    with pytest.raises(RuntimeError, match="pipeline failed"):
        build_sdfg(_ENTRY_FLAG, tmp_path, name="add", entry="flags_mod::add")
    assert 'character_values={"flag": "c"}' in capfd.readouterr().err


def test_a_value_for_no_argument_is_refused(tmp_path):
    with pytest.raises(ValueError, match="flagg"):
        build_sdfg(_ENTRY_FLAG, tmp_path, name="add", entry="flags_mod::add", character_values={"flagg": "c"})
