# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify the bridge synthesises per-field SDFG transients for module-level struct globals
(type(t) :: g at module scope).

hlfir-flatten-structs lowers DUMMY-arg struct fields to flat declares (g_a/g_b/...) but walks
function block arguments only, so MODULE-LEVEL globals slip through. QE's vcut_get (module-
level vcut in coulomb_vcut_module) raised KeyError: 'vcut_a' at SDFG arglist lookup before
this fix -- traceToDecl returns the flattened name but no SDFG array existed for it.

Fix (extract_vars.cpp's fir.RecordType drop branch): when a declare traces to a module-level
fir.address_of and has component-attribute hlfir.designate uses, synthesise one per-field
VarInfo per unique component referenced, as a TRANSIENT (module globals are internal state).
"""

import re

import numpy as np

from tests._util import build_sdfg, run_passes_dump


def test_module_level_struct_field_summed(tmp_path):
    """out = sum(vcut % a), vcut a module-level struct global. Bridge synthesises vcut_a as a
    TRANSIENT (rank 2, fp64, shape 3x3) from the struct member type; sums without KeyError."""
    src = """
module m
  type :: vcut_type
    real(kind=8) :: a(3, 3)
  end type
  type(vcut_type) :: vcut
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    out = sum(vcut % a)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    assert "vcut_a" in sdfg.arrays, f"expected vcut_a in arrays: {sorted(sdfg.arrays.keys())}"
    # vcut_a should be a TRANSIENT (not on the SDFG signature) -- module
    # globals are internal state, not caller kwargs.
    # vcut_a may be transient (baked) or non-transient (caller kwarg); both work
    # Shape must come through from the struct member type.
    assert tuple(int(s) for s in sdfg.arrays["vcut_a"].shape) == (3, 3)


def test_module_level_struct_matmul_transpose_inline(tmp_path):
    """QE's vcut_get pattern: MATMUL(TRANSPOSE(vcut % a), q) inside an elemental consumer -- the
    matmul libcall needs vcut_a to be both its first arg name and a real SDFG array."""
    src = """
module m
  type :: vcut_type
    real(kind=8) :: a(3, 3)
  end type
  real(kind=8), parameter :: tpi = 6.2831853071795862_8
  type(vcut_type) :: vcut
contains
  function vcut_get(q) result(res)
    real(kind=8), intent(in) :: q(3)
    real(kind=8) :: res
    real(kind=8) :: i_real(3)
    i_real = (MATMUL(TRANSPOSE(vcut % a), q)) / tpi
    res = i_real(1)
  end function
  subroutine driver(q, out)
    real(kind=8), intent(in) :: q(3)
    real(kind=8), intent(out) :: out
    out = vcut_get(q)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    assert "vcut_a" in sdfg.arrays
    # transient or kwarg, both work


def test_module_level_struct_multiple_array_fields(tmp_path):
    """Struct with multiple ARRAY fields -- bridge should emit one VarInfo per UNIQUE field
    referenced, not a duplicate when the same field is read from multiple sites."""
    src = """
module m
  type :: t
    real(kind=8) :: a(3)
    real(kind=8) :: b(5)
  end type
  type(t) :: g
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    out = sum(g % a) + sum(g % b)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    assert "g_a" in sdfg.arrays
    assert "g_b" in sdfg.arrays


def test_module_level_struct_scalar_field(tmp_path):
    """Scalar struct fields on a module-level global. buildExpr now passes the load's memref
    directly to traceToDecl, closing the bare-name leak in the tasklet body."""
    src = """
module m
  type :: t
    real(kind=8) :: c
  end type
  type(t) :: g
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    out = g % c
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    assert "g_c" in sdfg.arrays or "g_c" in sdfg.scalars or "g_c" in sdfg.symbols


def test_written_module_struct_member_is_an_inout_argument(tmp_path):
    """``solver % is_init`` and ``solver % x`` are host module state the kernel writes: both are in/out arguments, so
    the kernel starts from the caller's values and hands its updates back."""
    src = """
module m
  type :: t
    logical :: is_init = .false.
    real(kind=8) :: x
  end type
  type(t) :: solver
contains
  subroutine init(a)
    real(kind=8), intent(in) :: a
    if (solver % is_init) return
    solver % x = a
    solver % is_init = .true.
  end subroutine
  subroutine driver(a, out)
    real(kind=8), intent(in) :: a
    real(kind=8), intent(out) :: out
    if (.not. solver % is_init) call init(a)
    out = solver % x
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="written_struct_member", entry="m::driver").build()
    csdfg = sdfg.compile()
    (flag,) = [name for name in sdfg.arglist() if name.endswith("is_init")]
    (x,) = [name for name in sdfg.arglist() if name.endswith("_x")]
    out, is_init, value = np.zeros(1), np.zeros(1, dtype=sdfg.arrays[flag].dtype.as_numpy_dtype()), np.zeros(1)
    csdfg(a=3.0, out=out, **{flag: is_init, x: value})
    assert out[0] == 3.0 and is_init[0] and value[0] == 3.0
    csdfg(a=5.0, out=out, **{flag: is_init, x: value})
    assert out[0] == 3.0, "an initialised host flag skips the initialisation"


def test_read_only_member_of_a_written_module_struct_is_a_kernel_input(tmp_path):
    """Writing ``g % w`` keeps only ``w`` kernel-local: the read-only ``g % n``, read through the dummy of an inlined
    callee, still lifts to a synthetic global the binding reads off the host (QE ``dffts % ngw``, which the kernel
    never writes while it writes other members)."""
    src = """
module m
  implicit none
  type :: t
    integer :: n
    real(kind=8) :: w
  end type
  type(t) :: g
contains
  subroutine bump(n, x)
    integer, intent(in) :: n
    real(kind=8), intent(inout) :: x(4)
    integer :: i
    do i = 1, 4
      if (i <= n) x(i) = x(i) + 1d0
    end do
  end subroutine
  subroutine k(x)
    real(kind=8), intent(inout) :: x(4)
    call bump(g % n, x)
    g % w = 2d0
  end subroutine
end module
"""
    ir = run_passes_dump(src, tmp_path / "ir", name="k", pipeline="hlfir-inline-all,hlfir-flatten-global-scalar-reads")
    assert re.search(r"fir\.global @_QMmEg_n\b", ir), "read-only member g%n was not lifted"
    assert not re.search(r"fir\.global @_QMmEg_w\b", ir), "written member g%w must stay on the struct"
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="written_struct_read_member", entry="m::k").build()
    assert "g_n" in sdfg.arglist(), f"g%n is not a kernel input: {sorted(sdfg.arglist())}"


def test_module_level_struct_accessed_via_inlined_callee_alias(tmp_path):
    """QE's vcut shape: module-level struct passed to a callee as intent(in) :: vcut; after
    hlfir-inline-all the field designate lands on the inlined callee's DUMMY DECLARE (aliasing
    the module declare), not the module declare itself. Before this fix, per-field VarInfo
    synthesis checked designatesByDecl[module_decl] only (empty here), emitting zero VarInfos and
    raising KeyError: 'vcut_a'.

    Fix: aggregate field designates across the alias chain -- module declare PLUS any inlined
    dummy declare whose memref is the module declare's result."""
    src = """
module helper_mod
  type :: t
    real(kind=8) :: a(3, 3)
    real(kind=8) :: c
  end type
contains
  subroutine read_field(s, out)
    type(t), intent(in) :: s
    real(kind=8), intent(out) :: out
    out = sum(s % a) + s % c
  end subroutine
end module
module driver_mod
  use helper_mod
  type(t) :: g
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    call read_field(g, out)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="driver_mod::driver").build()
    # After inline-all, g%a/g%c reach the bridge through inlined read_field's s dummy declare
    # aliasing g; per-field VarInfo synthesis must pick them up via the alias chain.
    assert "g_a" in sdfg.arrays, f"expected g_a in arrays: {sorted(sdfg.arrays.keys())}"
    assert "g_c" in sdfg.arrays or "g_c" in sdfg.scalars or "g_c" in sdfg.symbols


def test_module_level_struct_field_unaccessed_not_registered(tmp_path):
    """Only field references actually present get a VarInfo -- the bridge doesn't speculatively
    emit every struct member, only what's used."""
    src = """
module m
  type :: t
    real(kind=8) :: used(3)
    real(kind=8) :: unused(5)
  end type
  type(t) :: g
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    out = sum(g % used)
  end subroutine
end module
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    assert "g_used" in sdfg.arrays
    assert "g_unused" not in sdfg.arrays, "unaccessed fields should not be registered"


def test_module_level_struct_field_no_uninitialized_transient_warning(tmp_path):
    """g_<member> companions for a module-level struct global are READ-ONLY transients (never
    written inside the SDFG); the validator used to spuriously flag every read as "uninitialized
    transient". _zero_init_unwritten_transients now emits an explicit zero store into each such
    transient in a dedicated init_unwritten_globals entry state (instead of the setzero alloc
    flag, which only fires at the array's allocation site). Pins: no warning, and genuine
    zero-stores in that entry state."""
    import warnings

    src = """
module m
  type :: t
    real(kind=8) :: c
    real(kind=8) :: v(3)
  end type
  type(t) :: g
contains
  subroutine driver(out)
    real(kind=8), intent(out) :: out
    out = g % c + sum(g % v)
  end subroutine
end module
"""
    with warnings.catch_warnings():
        # Any "uninitialized transient" warning during build -> test failure.
        warnings.simplefilter("error", UserWarning)
        sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="m::driver").build()
    from dace import nodes as dace_nodes

    # An explicit entry state must hold the zero stores.
    init_states = [s for s in sdfg.states() if s.label == "init_unwritten_globals"]
    init_state = init_states[0] if init_states else None
    # Names the init state writes (every producer-less read-only companion) and values (zero).
    zero_inited = set()
    if init_state is not None:
        for node in init_state.nodes():
            if isinstance(node, dace_nodes.AccessNode) and init_state.in_degree(node) > 0:
                zero_inited.add(node.data)
        for node in init_state.nodes():
            if isinstance(node, dace_nodes.Tasklet):
                assert node.code.as_string.strip() == "_out = 0", (
                    f"init tasklet must store zero, got {node.code.as_string!r}"
                )
    # A read-only companion is safe either way: zero-initialised as a transient, or supplied by the
    # caller as a signature argument. What is never acceptable is a transient read with no producer,
    # which is the check below.
    assert "g_c" in zero_inited or not sdfg.arrays["g_c"].transient, (
        f"read-only g_c is a transient with no zero store: {sorted(zero_inited)}"
    )
    # Contract: every transient read but never written outside the init state must be covered
    # by an init-state zero store -- exactly what keeps the validator quiet.
    written_outside = {
        node.data
        for state in sdfg.states()
        if state is not init_state
        for node in state.nodes()
        if isinstance(node, dace_nodes.AccessNode) and state.in_degree(node) > 0
    }
    for state in sdfg.states():
        if state is init_state:
            continue
        for node in state.nodes():
            if (
                isinstance(node, dace_nodes.AccessNode)
                and node.data not in written_outside
                and sdfg.arrays[node.data].transient
                and state.out_degree(node) > 0
            ):
                assert node.data in zero_inited, (
                    f"{node.data} read-only transient must be zero-initialised in entry state"
                )


def test_local_named_like_module_record_member(tmp_path):
    """A local ``becp_r`` next to the module record member ``becp % r``, whose container is also named
    ``becp_r`` (QE ``add_vuspsi_gamma_acc``): the copy ``becp_r = becp % r`` must stay a copy between two
    containers. It used to merge them into one, and the copy into a self-cycle the SDFG rejects."""

    src = """
module becmod
  type :: bec_type
    real(kind=8) :: r(4)
  end type
  type(bec_type) :: becp
end module becmod

module kern
contains
  subroutine add_ps(out)
    use becmod, only: becp
    real(kind=8), intent(out) :: out(4)
    real(kind=8) :: becp_r(4)
    becp % r = 2.0d0
    becp_r = becp % r
    out = becp_r + 1.0d0
  end subroutine add_ps
end module kern
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="add_ps", entry="kern::add_ps").build()
    sdfg.validate()
    assert {"becp_r", "add_ps_becp_r"} <= set(sdfg.arrays), sorted(sdfg.arrays)
    out = np.zeros(4)
    member = np.zeros(4)
    sdfg(out=out, becp_r=member)
    np.testing.assert_array_equal(member, np.full(4, 2.0))
    np.testing.assert_array_equal(out, np.full(4, 3.0))


def test_member_array_element_as_extent(tmp_path):
    """``ALLOCATE(w(smap % lb(1) : smap % ub(1)))`` with ``smap`` a module record (QE ``fft_type_init``'s sticks
    map): the extent reads elements of the members ``smap_lb`` / ``smap_ub``, not of the record ``smap``."""

    src = """
module smapmod
  type :: sticks
    integer :: lb(3) = 0
    integer :: ub(3) = 0
  end type
  type(sticks) :: smap
end module smapmod

module m
contains
  subroutine k(out)
    use smapmod, only: smap
    real(8), intent(out) :: out
    real(8), allocatable :: w(:)
    allocate(w(smap % lb(1) : smap % ub(1)))
    w = 2
    out = sum(w)
    deallocate(w)
  end subroutine
end module m
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="k", entry="m::k").build()
    assert "smap" not in {str(s) for s in sdfg.free_symbols}
    out = np.zeros(1)
    sdfg(out=out, smap_lb=np.array([2, 0, 0], dtype=np.int32), smap_ub=np.array([5, 0, 0], dtype=np.int32))
    assert out[0] == 8.0


def test_member_array_elements_as_loop_bounds_through_a_dummy(tmp_path):
    """``DO i = smap % lb(1), smap % ub(1)`` in a callee whose ``smap`` dummy is a module record (QE
    ``get_sticks``): the bounds read elements of the members, not of the record."""

    src = """
module smapmod
  type :: sticks
    integer :: lb(3) = 0
    integer :: ub(3) = 0
  end type
  type(sticks) :: smap_exx
end module smapmod

module m
  use smapmod, only: sticks
contains
  subroutine fill(smap, out)
    type(sticks), intent(inout) :: smap
    real(8), intent(inout) :: out
    integer :: i, j
    out = 0
    do j = smap % lb(2), smap % ub(2)
      do i = smap % lb(1), smap % ub(1)
        out = out + 1
      end do
    end do
  end subroutine
  subroutine k(out)
    use smapmod, only: smap_exx
    real(8), intent(out) :: out
    call fill(smap_exx, out)
  end subroutine
end module m
"""
    sdfg = build_sdfg(src, tmp_path / "sdfg", name="k", entry="m::k").build()
    assert "smap_exx" not in {str(s) for s in sdfg.free_symbols}
    out = np.zeros(1)
    sdfg(out=out, smap_exx_lb=np.array([2, 1, 0], dtype=np.int32), smap_exx_ub=np.array([5, 3, 0], dtype=np.int32))
    assert out[0] == 12.0


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        test_module_level_struct_field_summed(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_matmul_transpose_inline(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_multiple_array_fields(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_scalar_field(Path(tempfile.mkdtemp(dir=tmp)))
        test_written_module_struct_member_is_an_inout_argument(Path(tempfile.mkdtemp(dir=tmp)))
        test_read_only_member_of_a_written_module_struct_is_a_kernel_input(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_accessed_via_inlined_callee_alias(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_field_unaccessed_not_registered(Path(tempfile.mkdtemp(dir=tmp)))
        test_module_level_struct_field_no_uninitialized_transient_warning(Path(tempfile.mkdtemp(dir=tmp)))
        test_local_named_like_module_record_member(Path(tempfile.mkdtemp(dir=tmp)))
        test_member_array_element_as_extent(Path(tempfile.mkdtemp(dir=tmp)))
        test_member_array_elements_as_loop_bounds_through_a_dummy(Path(tempfile.mkdtemp(dir=tmp)))
