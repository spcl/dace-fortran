# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pointer-array member on a DUMMY-ARG struct (distinct from
``derived_type_test::test_struct_pointer_member_slice_rebind``, which covers a LOCAL
instance). Route: ``FlattenStructs::replaceStructArg``. Before the fix at
FlattenStructs.cpp:2199, the flat companion ``h_data`` was synthesised without
``fortran_attrs<pointer>``, got misclassified as Scalar, and arglist raised
``KeyError: 'h_data_d0'`` looking up the deferred-shape extent symbol.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg

_SRC = """
module mo_holder
  implicit none
  type :: holder_t
    real(kind = 8), pointer, contiguous :: data(:, :, :)
  end type holder_t
end module mo_holder

module read_holder_mod
  use mo_holder, only: holder_t
  implicit none
contains
subroutine read_holder(h, out, n)
  use mo_holder, only: holder_t
  implicit none
  integer, intent(in) :: n
  type(holder_t), intent(in) :: h
  real(kind = 8), intent(out) :: out(n, n, n)
  integer :: i, j, k
  do k = 1, n
    do j = 1, n
      do i = 1, n
        out(i, j, k) = h % data(i, j, k)
      end do
    end do
  end do
end subroutine read_holder
end module read_holder_mod
"""


def test_pointer_array_member_dummy_arg_flattens(tmp_path: Path):
    sdfg_dir = tmp_path / "sdfg"
    sdfg_dir.mkdir(parents=True, exist_ok=True)
    sdfg = build_sdfg(_SRC, sdfg_dir, name="read_holder", entry="read_holder_mod::read_holder").build()
    sdfg.validate()

    # flat companion must be rank-3 Array, not Scalar (the pre-fix classification)
    desc = sdfg.arrays.get("h_data")
    assert desc is not None, f"expected flat companion `h_data` in SDFG; arrays: {sorted(sdfg.arrays.keys())}"
    assert type(desc).__name__ == "Array", (
        f"`h_data` must classify as rank-3 Array (not Scalar) after pointer-attr propagation; got {type(desc).__name__}"
    )
    assert len(desc.shape) == 3, f"`h_data` rank must be 3, got shape={desc.shape}"

    n = 4
    rng = np.random.default_rng(0)
    data = np.asfortranarray(rng.standard_normal((n, n, n)))
    out = np.zeros((n, n, n), dtype=np.float64, order="F")

    # dummy-arg deferred-shape POINTER: bridge leaves the per-dim offset as a free symbol
    # with no literal-index hint in the body -- pass the actual 1-based lower bound here.
    sdfg(
        h_data=data,
        out=out,
        n=np.int32(n),
        h_data_d0=np.int64(n),
        h_data_d1=np.int64(n),
        offset_h_data_d0=np.int64(1),
        offset_h_data_d1=np.int64(1),
        offset_h_data_d2=np.int64(1),
    )

    np.testing.assert_array_equal(out, data)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
