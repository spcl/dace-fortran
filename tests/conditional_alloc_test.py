# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conditional and sequential ALLOCATE of the same allocatable -- two
patterns the bridge must tell apart:

* Conditional ALLOCATE (IF/ELSE or IF/ELSEIF/.../ELSE, mutually exclusive
  branches, same descriptor): `a` stays ONE transient with a branch-dependent
  extent symbol (`a_d0`), merging at the IF join. Versioning into `a_alloc1`
  would wrongly split it and bind post-IF reads to one buffer.
* Sequential re-allocation (ALLOCATE; ...; DEALLOCATE; ALLOCATE): DOES get a
  fresh buffer (`a_alloc1`) per site; reads after the K-th site route there.

Each kernel checked against an f2py reference on several inputs.
"""

import numpy as np
import pytest

from tests._util import build_sdfg, f2py_compile


def _run(tmp_path, src, cases, argnames):
    """Build src through bridge and f2py; run both on each cases tuple (mapped to argnames); assert out(10) arrays match."""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="probe", entry="probe_mod::probe").build()
    csdfg = sdfg.compile()
    mod = f2py_compile(src, tmp_path / "ref", f"ca_ref_{tmp_path.name}")
    for args in cases:
        s = np.zeros(10, dtype=np.float64)
        r = np.zeros(10, dtype=np.float64)
        kw = {k: np.int32(v) for k, v in zip(argnames, args, strict=False)}
        csdfg(out=s, **kw)
        # probe lives in probe_mod, so f2py exposes it under the module's submodule namespace.
        mod.probe_mod.probe(*args, r)
        np.testing.assert_array_equal(s, r)
    return sdfg


def _size_loop_parts(hop):
    """Fortran fragments for a DO i = 1, SIZE(a) loop bound, in the two
    spellings the bridge must handle: direct, or via a `sz = SIZE(a)` scalar
    hop. Returns (declaration, loop_header); caller appends body + end do."""
    if hop:
        return "integer :: i, sz", "  sz = size(a)\n  do i = 1, sz"
    return "integer :: i", "  do i = 1, size(a)"


_SIZE_LOOP_FORMS = pytest.mark.parametrize("hop", [False, True], ids=["direct", "hop"])


@_SIZE_LOOP_FORMS
def test_cond_alloc_if_else(tmp_path, hop):
    """``IF (c) ALLOCATE(a(n)) ELSE ALLOCATE(a(m))`` -- one transient with a
    branch-dependent extent symbol; ``size(a)`` is ``n`` or ``m`` per branch."""
    decl, loop = _size_loop_parts(hop)
    src = f"""
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  {decl}
  if (cond > 0) then
    allocate(a(n))
  else
    allocate(a(m))
  end if
{loop}
    a(i) = real(i, 8)
  end do
  out(1) = a(1)
  out(2) = real(size(a), 8)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 3), (0, 5, 3), (1, 2, 7), (0, 2, 7)], ["cond", "n", "m"])
    # Single array, not versioned, with the branch-extent symbol shape.
    assert "a" in sdfg.arrays and "a_alloc1" not in sdfg.arrays
    assert str(sdfg.arrays["a"].shape) == "(a_d0,)"


@_SIZE_LOOP_FORMS
def test_cond_alloc_if_elif_else(tmp_path, hop):
    """Nested ``IF/ELSEIF/ELSEIF/ELSE`` (four mutually-exclusive branches)."""
    decl, loop = _size_loop_parts(hop)
    src = f"""
module probe_mod
  implicit none
contains
subroutine probe(sel, n1, n2, n3, n4, out)
  implicit none
  integer, intent(in) :: sel, n1, n2, n3, n4
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  {decl}
  if (sel == 1) then
    allocate(a(n1))
  else if (sel == 2) then
    allocate(a(n2))
  else if (sel == 3) then
    allocate(a(n3))
  else
    allocate(a(n4))
  end if
{loop}
    a(i) = real(i, 8)
  end do
  out(1) = real(size(a), 8)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(
        tmp_path,
        src,
        [(1, 5, 3, 7, 2), (2, 5, 3, 7, 2), (3, 5, 3, 7, 2), (4, 5, 3, 7, 2)],
        ["sel", "n1", "n2", "n3", "n4"],
    )
    assert "a_alloc1" not in sdfg.arrays
    assert str(sdfg.arrays["a"].shape) == "(a_d0,)"


def test_cond_alloc_single_branch(tmp_path):
    """``IF (c) THEN; ALLOCATE(a(n)); ...; ENDIF`` -- a single alloc site;
    ``a`` is used only on the allocated path."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(sel, n, out)
  implicit none
  integer, intent(in) :: sel, n
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  if (sel > 0) then
    allocate(a(n))
    do i = 1, n
      a(i) = real(i, 8)
    end do
    out(1) = a(n)
    deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    _run(tmp_path, src, [(1, 6), (0, 6)], ["sel", "n"])


def test_realloc_sequential_new_buffer(tmp_path):
    """ALLOCATE(a(n)); ...; DEALLOCATE(a); ALLOCATE(a(m)) -- sequential re-allocation gets a fresh buffer (a_alloc1); NOT the conditional case, must stay versioned."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(n, m, out)
  implicit none
  integer, intent(in) :: n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(n))
  do i = 1, n
    a(i) = real(i, 8)
  end do
  out(1) = a(n)
  deallocate(a)
  allocate(a(m))
  do i = 1, m
    a(i) = real(2*i, 8)
  end do
  out(2) = a(m)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(5, 3), (4, 8)], ["n", "m"])
    # Sequential realloc -> a fresh versioned buffer (new name).
    assert "a_alloc1" in sdfg.arrays


def test_realloc_chain_four_buffers(tmp_path):
    """``ALLOC; DEALLOC`` repeated four times -> four versioned buffers
    (``a``, ``a_alloc1``, ``a_alloc2``, ``a_alloc3``), one per epoch."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(n1, n2, n3, n4, out)
  implicit none
  integer, intent(in) :: n1, n2, n3, n4
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(n1)); do i=1,n1; a(i)=real(i,8);   end do; out(1)=a(n1); deallocate(a)
  allocate(a(n2)); do i=1,n2; a(i)=real(2*i,8); end do; out(2)=a(n2); deallocate(a)
  allocate(a(n3)); do i=1,n3; a(i)=real(3*i,8); end do; out(3)=a(n3); deallocate(a)
  allocate(a(n4)); do i=1,n4; a(i)=real(4*i,8); end do; out(4)=a(n4); deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(5, 3, 7, 2), (1, 9, 4, 6)], ["n1", "n2", "n3", "n4"])
    assert {"a", "a_alloc1", "a_alloc2", "a_alloc3"} <= set(sdfg.arrays)


@_SIZE_LOOP_FORMS
def test_cond_alloc_then_realloc(tmp_path, hop):
    """Conditional ALLOCATE (used via size, deallocated), then re-ALLOCATEd to
    a new size -- conditional + sequential realloc on one array. then/else ->
    conditional buffer `a` (extent `a_d0`); realloc -> `a_alloc1` (extent `a_alloc1_d0`)."""
    decl, loop = _size_loop_parts(hop)
    src = f"""
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, k, out)
  implicit none
  integer, intent(in) :: cond, n, m, k
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  {decl}
  if (cond > 0) then
    allocate(a(n))
  else
    allocate(a(m))
  end if
{loop}
    a(i) = real(i, 8)
  end do
  out(1) = real(size(a), 8)
  out(2) = a(1)
  deallocate(a)
  allocate(a(k))
  do i = 1, k
    a(i) = real(2*i, 8)
  end do
  out(3) = real(size(a), 8)
  out(4) = a(k)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 3, 4), (0, 5, 3, 4)], ["cond", "n", "m", "k"])
    assert str(sdfg.arrays["a"].shape) == "(a_d0,)"  # conditional buffer
    assert "a_alloc1" in sdfg.arrays  # realloc buffer


@_SIZE_LOOP_FORMS
def test_realloc_chain_inside_if(tmp_path, hop):
    """Realloc chain inside one IF branch (alloc; use; dealloc; alloc) vs a
    single alloc in the other. Post-IF use is reached by the then-branch's
    LAST buffer + the else buffer, merging into one conditional buffer; the
    then-branch's first (freed) buffer is a separate transient."""
    decl, loop = _size_loop_parts(hop)
    src = f"""
module probe_mod
  implicit none
contains
subroutine probe(cond, n, n2, m, out)
  implicit none
  integer, intent(in) :: cond, n, n2, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  {decl}
  if (cond > 0) then
    allocate(a(n))
    a(1) = 99.0d0
    deallocate(a)
    allocate(a(n2))
  else
    allocate(a(m))
  end if
{loop}
    a(i) = real(i, 8)
  end do
  out(1) = real(size(a), 8)
  out(2) = a(1)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 8, 3), (0, 5, 8, 3), (1, 2, 6, 9)], ["cond", "n", "n2", "m"])
    # post-IF buffer merges then-last/else (conditional); then's first (freed) buffer is separate.
    assert "a_alloc1" in sdfg.arrays


@_SIZE_LOOP_FORMS
def test_size_of_concrete_base_buffer(tmp_path, hop):
    """SIZE(a) on a plain allocate(a(n)) base buffer. SIZE lowers to
    fir.box_dims, rendered as extent symbol a_d0; binding a_d0 = n at the
    ALLOCATE site keeps it from leaking as a free symbol (was unbound -> KeyError)."""
    decl, loop = _size_loop_parts(hop)
    src = f"""
module probe_mod
  implicit none
contains
subroutine probe(n, out)
  implicit none
  integer, intent(in) :: n
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  {decl}
  allocate(a(n))
{loop}
    a(i) = real(i, 8)
  end do
  out(1) = a(1)
  out(2) = a(n)
  out(3) = real(size(a), 8)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    _run(tmp_path, src, [(5,), (3,), (8,)], ["n"])


def test_an_extent_no_path_allocates_starts_at_zero(tmp_path):
    """``a_d0`` is set only by the ALLOCATEs, and the ``cond == 0`` path runs none: the extent is 0 (unallocated) at
    entry, so that path never reads it unset (QE ``h_psi``'s ``g_d0``, which gcc proves uninitialized)."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  if (cond > 0) then
    allocate(a(n))
  else if (cond < 0) then
    allocate(a(m))
  end if
  if (allocated(a)) then
    a = 2d0
    out(1) = a(1)
    out(2) = real(size(a), 8)
    deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 3), (-1, 5, 3), (0, 5, 3)], ["cond", "n", "m"])
    (entry,) = sdfg.out_edges(sdfg.start_block)
    assert str(sdfg.arrays["a"].shape) == "(a_d0,)"
    assert str(entry.data.assignments.get("a_d0")) == "0", entry.data.assignments


def test_arm_local_alloc_dealloc_splits_buffers(tmp_path):
    """Both arms allocate, use, and deallocate ``a`` locally (QE ``fwfft_orbital_gamma``'s ``psio``): ``DEALLOCATE``
    kills the reaching set before the join, so each arm gets its own transient (``a``, ``a_alloc1``)."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  if (cond > 0) then
    allocate(a(n))
    do i = 1, n
      a(i) = real(i, 8)
    end do
    out(1) = a(n)
    deallocate(a)
  else
    allocate(a(m))
    do i = 1, m
      a(i) = real(2 * i, 8)
    end do
    out(1) = a(m)
    deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 3), (0, 5, 3), (1, 2, 7), (0, 2, 7)], ["cond", "n", "m"])
    assert {"a", "a_alloc1"} <= set(sdfg.arrays)


def test_seq_alloc_dealloc_then_conditional_alloc_dealloc_splits_buffers(tmp_path):
    """``ALLOCATE; DEALLOCATE`` followed by ``IF (c) ALLOCATE; DEALLOCATE`` splits into two transients."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(n))
  do i = 1, n
    a(i) = real(i, 8)
  end do
  out(1) = a(n)
  deallocate(a)
  if (cond > 0) then
    allocate(a(m))
    do i = 1, m
      a(i) = real(10 + i, 8)
    end do
    out(2) = a(m)
    deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 4, 7), (0, 4, 7), (1, 6, 2)], ["cond", "n", "m"])
    assert {"a", "a_alloc1"} <= set(sdfg.arrays)


def test_guarded_deallocate_splits_buffers(tmp_path):
    """``IF (ALLOCATED(a)) DEALLOCATE(a)`` unconditionally kills ``a`` so independent arm lifetimes split."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  if (cond > 0) then
    allocate(a(n))
    do i = 1, n
      a(i) = real(i, 8)
    end do
    out(1) = a(n)
    if (allocated(a)) deallocate(a)
  else
    allocate(a(m))
    do i = 1, m
      a(i) = real(3 * i, 8)
    end do
    out(1) = a(m)
    if (allocated(a)) deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 5, 3), (0, 5, 3)], ["cond", "n", "m"])
    assert {"a", "a_alloc1"} <= set(sdfg.arrays)


def test_branch_local_alloc_dealloc_does_not_clobber_else_alias(tmp_path):
    """A ``then`` arm that frees ``a``, allocates a new local buffer, and frees it must not clobber the ``else``
    arm's alias for the outer ``a``."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  allocate(a(n))
  do i = 1, n
    a(i) = real(i, 8)
  end do
  if (cond > 0) then
    deallocate(a)
    allocate(a(m))
    do i = 1, m
      a(i) = real(100 + i, 8)
    end do
    out(1) = a(m)
    deallocate(a)
  else
    out(1) = a(n)
    deallocate(a)
  end if
end subroutine probe
end module probe_mod
"""
    sdfg = _run(tmp_path, src, [(1, 4, 6), (0, 4, 6)], ["cond", "n", "m"])
    assert {"a", "a_alloc1"} <= set(sdfg.arrays)


def test_cond_alloc_filled_in_arms_read_after(tmp_path):
    """QE ``vloc_psi_tg_nc``'s ``tg_v``: each arm of an ``IF/ELSE`` allocates ``a`` with its own size and fills it,
    and post-``IF`` code reads it. Hoisting the sizing prefix lets DaCe allocate ``a`` once at the right size."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, m, out)
  implicit none
  integer, intent(in) :: cond, n, m
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: a(:)
  integer :: i
  if (cond > 0) then
    allocate(a(n))
    do i = 1, n
      a(i) = real(i, 8)
    end do
  else
    allocate(a(m))
    do i = 1, m
      a(i) = real(10 + i, 8)
    end do
  end if
  out(1) = a(1)
  out(2) = a(size(a))
  out(3) = real(size(a), 8)
  deallocate(a)
end subroutine probe
end module probe_mod
"""
    _run(tmp_path, src, [(1, 5, 3), (0, 5, 3), (1, 2, 7), (0, 2, 7)], ["cond", "n", "m"])


def test_loop_counted_branch_alloc_read_in_second_branch(tmp_path):
    """QE ``qvan_init`` / ``addusxx_g``'s ``qgm``: inside a loop, a first ``IF (cond)`` counts ``nij``, allocates
    ``qgm(nij)``, and fills it; a second ``IF (cond)`` reads it; a third ``IF (cond)`` deallocates it."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(cond, n, out)
  implicit none
  integer, intent(in) :: cond, n
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: qgm(:)
  integer :: k, j, nij
  do k = 1, 2
    if (cond > 0) then
      nij = 0
      do j = 1, n
        if (j > 0) nij = nij + 1
      end do
      allocate(qgm(nij))
      do j = 1, nij
        qgm(j) = real(j + k, 8)
      end do
    end if
    if (cond > 0) then
      out(1) = qgm(1)
      out(2) = qgm(nij)
    end if
    if (cond > 0) then
      deallocate(qgm)
    end if
  end do
end subroutine probe
end module probe_mod
"""
    _run(tmp_path, src, [(1, 5), (0, 5), (1, 8)], ["cond", "n"])


def test_hoist_sizing_does_not_leak_nested_condition_symbol(tmp_path):
    """Splitting an outer conditional whose prefix defines a nested branch condition consumed in the remainder
    must be refused so the condition symbol cannot leak into ``sdfg.free_symbols`` (regression for ICON
    ``solve_nh``)."""
    src = """
module probe_mod
  implicit none
contains
subroutine probe(flag, n, out)
  implicit none
  integer, intent(in) :: flag, n
  real(8), intent(inout) :: out(10)
  real(8), allocatable :: buf(:)
  integer :: m, j
  logical :: do_work
  if (flag > 0) then
    do_work = (n > 2)
    m = n
    if (do_work) then
      allocate(buf(m))
      do j = 1, m
        buf(j) = real(j, 8)
      end do
      out(1) = buf(1)
      out(2) = buf(m)
      deallocate(buf)
    end if
  end if
end subroutine probe
end module probe_mod
"""
    _run(tmp_path, src, [(1, 5), (1, 1), (0, 5)], ["flag", "n"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
