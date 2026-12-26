# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A QE routine is recognised whatever letters its module's name holds."""

from pathlib import Path

from tests._util import build_sdfg


def test_fwfft_from_a_module_with_a_p_in_its_name(tmp_path: Path):
    """Reproducer (never remove): the first ``p`` of the mangled name was taken for the procedure separator."""
    src = """
module fft_support
  interface
    module subroutine fwfft_y(fft_kind, f, dfft_size)
      character(len=*), intent(in) :: fft_kind
      complex(8), intent(inout) :: f(*)
      integer, intent(in) :: dfft_size
    end subroutine
  end interface
contains
  subroutine run_fwfft(n, f)
    integer, intent(in) :: n
    complex(8), intent(inout) :: f(n)
    call fwfft_y('Wave', f, n)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path, name="run_fwfft", entry="fft_support::run_fwfft").build()
    assert "FFT" in {type(node).__name__ for node, _ in sdfg.all_nodes_recursive()}
