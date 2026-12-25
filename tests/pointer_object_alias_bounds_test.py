# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole-object pointer ``p => patch % pat`` reads its members with the target's bounds.

ICON's ``exchange_data_r3d`` walks ``p_pat % pelist_recv(np)`` through ``p_pat => p_patch % comm_pat_e``.
The alias's lower-bound offset stayed a free symbol of its own, the bindings bound it to 0, and every
read landed one element past its neighbour: a 0-byte receive and MPI_ERR_TRUNCATE at 4+ ranks.
"""

import numpy as np

from tests._util import build_sdfg

_SRC = """
module lib
  implicit none
  type t_pat
    integer :: np
    integer, allocatable :: pelist(:)
  end type t_pat
  type t_patch
    type(t_pat) :: pat
  end type t_patch
end module lib

subroutine main(patch, out)
  use lib
  implicit none
  type(t_patch), target, intent(in) :: patch
  integer, intent(out) :: out(3)
  type(t_pat), pointer :: p
  integer :: i
  p => patch % pat
  do i = 1, 3
    out(i) = p % pelist(i)
  end do
end subroutine main
"""


# Reproducer: ICON solve_nh halo exchange at 4/8/16 ranks read pelist_recv(np + 1) (ault 933766)
def test_object_pointer_member_takes_the_target_lower_bound(tmp_path):
    sdfg = build_sdfg(_SRC, tmp_path, name="main").build()

    own_offsets = sorted(s for s in map(str, sdfg.free_symbols) if s.startswith("offset_p_"))
    assert own_offsets == [], f"the alias keeps offsets the caller cannot bind: {own_offsets}"

    pelist = np.array([7, 11, 13], dtype=np.int32)
    out = np.zeros(3, dtype=np.int32)
    args = {name: pelist for name in sdfg.arrays if name.endswith("pat_pelist") and not sdfg.arrays[name].transient}
    assert len(args) == 1, f"one flat pelist argument expected, found {sorted(args)}"
    counts = {name: np.int32(3) for name in sdfg.arglist() if name.endswith("pat_np")}
    sdfg(out=out, **args, **counts, **{s: 1 for s in map(str, sdfg.free_symbols) if s.startswith("offset_")})
    assert out.tolist() == [7, 11, 13]
