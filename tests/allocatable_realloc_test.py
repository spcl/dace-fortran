# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ALLOCATABLE re-allocation: each ALLOCATE lands as a fresh SDFG transient (first keeps the Fortran name, later ones get ``x_allocN``); DEALLOCATE is a no-op at the SDFG level.

Straight-line re-allocation of kernel-owned allocatables is fully versioned.  A re-ALLOCATE of
*caller-owned* storage (a module global or entry dummy) cannot be: the caller's buffer is a fixed
pointer in the ABI, so growing it is not representable.  Such a site keeps the caller extent and is
guarded at runtime -- the kernel aborts with a clear message instead of running past the buffer.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from dace.sdfg import SDFG
from dace.sdfg.nodes import AccessNode, Tasklet

from tests._util import build_sdfg

REPO_ROOT = Path(__file__).resolve().parents[1]

#: ICON's ``mo_mpi`` request pool: the caller owns ``p_request(64)`` and ``p_mrequest = 64``;
#: ``p_inc_request`` grows the pool when it runs out of slots.
_POOL_SRC = """
module mo_mpi
  implicit none
  integer, allocatable, save :: p_request(:)
  integer :: p_irequest, p_mrequest
contains
  subroutine p_inc_request
    integer, allocatable :: tmp(:)
    p_irequest = p_irequest + 1
    if (p_irequest > p_mrequest) then
      allocate(tmp(p_mrequest))
      tmp(:) = p_request(:)
      deallocate(p_request)
      allocate(p_request(p_mrequest + 4096))
      p_request(1:p_mrequest) = tmp(:)
      p_mrequest = p_mrequest + 4096
      deallocate(tmp)
    end if
  end subroutine p_inc_request
  subroutine record(out_request)
    integer, intent(in) :: out_request
    call p_inc_request
    p_request(p_irequest) = out_request
  end subroutine record
end module mo_mpi

subroutine driver(n)
  use mo_mpi
  implicit none
  integer, intent(in) :: n
  integer :: i
  p_irequest = 0
  allocate(p_request(64))
  p_request = 0
  do i = 1, n
    call record(i)
  end do
end subroutine driver
"""


def _pool_sdfg(tmp_path: Path) -> SDFG:
    return build_sdfg(_POOL_SRC, tmp_path, name="driver", entry="driver").build()


def _tasklet_codes(sdfg: SDFG) -> list[str]:
    return [node.code.as_string for node, graph in sdfg.all_nodes_recursive() if isinstance(node, Tasklet)]


def test_realloc_size_change(tmp_path: Path):
    """Realloc x(n1)->x(n2): second allocation lives under its own transient (x_alloc1), out reflects its contents."""
    src = """
subroutine main(n1, n2, src1, src2, out)
  integer, intent(in) :: n1, n2
  double precision, intent(in)  :: src1(n1)
  double precision, intent(in)  :: src2(n2)
  double precision, intent(out) :: out(n2)
  double precision, allocatable :: x(:)
  allocate(x(n1))
  x = src1
  deallocate(x)
  allocate(x(n2))
  x = src2
  out = x
  deallocate(x)
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main").build()
    assert "x_alloc1" in sdfg.arrays, f"expected x_alloc1 transient, got {list(sdfg.arrays)}"
    assert sdfg.arrays["x_alloc1"].transient
    n1, n2 = 4, 6
    src1 = np.empty(n1, dtype=np.float64, order="F")
    src1[:] = np.arange(1, n1 + 1)
    src2 = np.empty(n2, dtype=np.float64, order="F")
    src2[:] = np.arange(100, 100 + n2)
    out = np.zeros(n2, dtype=np.float64, order="F")
    sdfg(n1=n1, n2=n2, src1=src1, src2=src2, out=out)
    np.testing.assert_array_equal(out, src2)


def test_realloc_same_size(tmp_path: Path):
    """Same-shape realloc still gets its own transient -- without per-site rebind, leftover writes from the first allocation would leak through."""
    src = """
subroutine main(n, src1, src2, out)
  integer, intent(in) :: n
  double precision, intent(in)  :: src1(n)
  double precision, intent(in)  :: src2(n)
  double precision, intent(out) :: out(n)
  double precision, allocatable :: x(:)
  allocate(x(n))
  x = src1
  deallocate(x)
  allocate(x(n))
  x = src2
  out = x
  deallocate(x)
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main").build()
    assert "x_alloc1" in sdfg.arrays
    n = 5
    src1 = np.empty(n, dtype=np.float64, order="F")
    src1[:] = -1.0
    src2 = np.empty(n, dtype=np.float64, order="F")
    src2[:] = np.arange(1, n + 1)
    out = np.zeros(n, dtype=np.float64, order="F")
    sdfg(n=n, src1=src1, src2=src2, out=out)
    np.testing.assert_array_equal(out, src2)


def test_realloc_inside_kernel_does_not_redefine_a_caller_extent(tmp_path: Path):
    """The in-kernel ALLOCATE keeps the caller's p_request extent and lowers to a capacity guard instead.

    The caller's buffer is a fixed pointer in the ABI, so the grown pool cannot be returned through it.  The
    growth branch is guarded -- it aborts with a message rather than run 4098 elements over a 64-element
    allocation (spcl/dace-fortran#26).
    """
    sdfg = _pool_sdfg(tmp_path)
    # The caller's extent is part of the ABI ...
    assert "p_request_d0" in sdfg.arglist(), f"caller extent missing: {list(sdfg.arglist())}"
    # ... and the in-kernel ALLOCATE must never redefine it: its size is p_mrequest-based, the caller's is not.
    rebinds = [
        edge.data.assignments
        for edge in sdfg.all_interstate_edges()
        for key, value in edge.data.assignments.items()
        if str(key) == "p_request_d0" and "p_mrequest" in str(value)
    ]
    assert not rebinds, f"the in-kernel ALLOCATE redefined the caller's p_request extent: {rebinds}"
    # Instead, the growth branch carries a loud capacity guard.
    guards = [code for code in _tasklet_codes(sdfg) if "caller-owned allocatable 'p_request'" in code]
    assert guards, "no capacity guard for the caller-owned p_request ALLOCATE"
    for code in guards:
        assert "abort()" in code
        assert "p_request_d0 <" in code


_DUMMY_POOL_SRC = """
subroutine main(n, x, out)
  implicit none
  integer, intent(in) :: n
  integer, allocatable, intent(inout) :: x(:)
  integer, intent(out) :: out
  integer, allocatable :: tmp(:)
  if (size(x) < n) then
    allocate(tmp(size(x)))
    tmp(:) = x(:)
    deallocate(x)
    allocate(x(n))
    x(1:size(tmp)) = tmp(:)
    deallocate(tmp)
  end if
  out = size(x)
end subroutine main
"""


def test_realloc_of_a_caller_owned_dummy_is_guarded(tmp_path: Path):
    """An entry allocatable dummy re-allocated in-kernel keeps its caller extent ``x_d0`` and is guarded too."""
    sdfg = build_sdfg(_DUMMY_POOL_SRC, tmp_path, name="main").build()
    assert "x_d0" in sdfg.arglist(), f"caller extent missing: {list(sdfg.arglist())}"
    guards = [code for code in _tasklet_codes(sdfg) if "caller-owned allocatable 'x'" in code]
    assert guards, "no capacity guard for the caller-owned dummy x"
    assert any("x_d0 < n" in code for code in guards)


def test_first_caller_owned_alloc_with_element_extent_is_checked_against_the_element(tmp_path: Path):
    """An unrendered first ALLOCATE must not silently use the caller buffer without a capacity check."""
    src = """
subroutine main(n, x, out)
  implicit none
  integer, intent(in) :: n(1)
  integer, allocatable, intent(inout) :: x(:)
  integer, intent(out) :: out
  if (.not. allocated(x)) allocate(x(n(1)))
  if (n(1) > size(x)) then
    deallocate(x)
    allocate(x(n(1)))
  end if
  out = size(x)
end subroutine main
"""
    sdfg = build_sdfg(src, tmp_path, name="main").build()

    assert "x_d0" in sdfg.arglist(), f"caller extent missing: {list(sdfg.arglist())}"
    guards = [code for code in _tasklet_codes(sdfg) if "caller-owned allocatable 'x'" in code]
    assert len(guards) == 2, f"both ALLOCATE sites need capacity protection; got {guards}"
    for code in guards:
        assert "needs more storage than the caller provided" in code
        assert "abort()" in code
    # Each guard tests a symbol the element is read into at its own ALLOCATE.
    checks = [v for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items() if k.startswith("__req_")]
    # ``n(1)`` is read directly or through the scalar it is staged into.
    staged = {
        edge.dst.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, AccessNode) and edge.src.data == "n" and isinstance(edge.dst, AccessNode)
    }
    read = tuple(f"x_d0 < max({name}, 0)" for name in staged)
    assert len(checks) == 2 and all("x_d0 < n[" in check or check in read for check in checks), (checks, staged)


def test_realloc_inside_kernel_runs_within_the_caller_extent(tmp_path: Path):
    """n <= p_mrequest takes no growth branch: the pool records every request in the caller's buffer."""
    sdfg = _pool_sdfg(tmp_path)
    n = 64
    pool = np.zeros(64, dtype=np.int32, order="F")
    sdfg(n=n, p_request=pool, p_mrequest=64, p_request_d0=64)
    np.testing.assert_array_equal(pool, np.arange(1, n + 1, dtype=np.int32))


def test_realloc_inside_kernel_aborts_loudly_when_the_pool_must_grow(tmp_path: Path):
    """n > p_mrequest would need 4160 elements from a 64-element caller buffer: abort, never overflow."""
    sdfg = _pool_sdfg(tmp_path)
    saved = tmp_path / "pool.sdfg"
    sdfg.save(saved)
    script = f"""
import numpy as np
import dace
import dace_fortran  # registers the builder's library nodes for code generation
sdfg = dace.SDFG.from_file({str(saved)!r})
csdfg = sdfg.compile()
csdfg(n=65, p_request=np.zeros(64, dtype=np.int32, order="F"), p_mrequest=64, p_request_d0=64)
print("no abort")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=1800, check=False
    )
    assert proc.returncode != 0, "the growth path ran over the caller's buffer without aborting"
    assert "caller-owned allocatable 'p_request'" in proc.stdout + proc.stderr, (
        f"guard message missing (stdout={proc.stdout!r}, stderr={proc.stderr!r})"
    )
    assert "no abort" not in proc.stdout


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
