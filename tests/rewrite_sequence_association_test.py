# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone tests for the hlfir-rewrite-sequence-association pass.

Fortran 2003 12.4.1.5: a caller may pass a single array element where the formal expects an
explicit-shape array; the formal then sees N consecutive elements from that point. Flang
lowers this to a deterministic IR shape:

    %elt   = hlfir.designate %parent (%idx)            : !fir.ref<T>
    %arr   = fir.convert     %elt                      : ref<T> -> ref<array<?xT>>
    fir.call @callee(%arr, ...)

The pass collapses this into an explicit section designate %parent(lo:lo+N-1:1) so normal
section-aware lowering takes over. Tests exercise the pass at the IR level, independent of
SDFG codegen.
"""

from pathlib import Path

import dace
import numpy as np
import pytest

from tests._util import build_sdfg, compile_to_hlfir

_PRELUDE = (
    "lower-fir-select-case,hlfir-inline-all,hlfir-fold-element-aliases,"
    "hlfir-expand-vector-subscript-gather,hlfir-expand-vector-subscript-scatter,symbol-dce,"
    "fir-polymorphic-op,hlfir-reject-polymorphism"
)
_REWRITE = "hlfir-rewrite-sequence-association"


def _run(source: str, out_dir: Path, name: str, extra: str = ""):
    from dace_fortran.build_bridge import hb

    hlfir = compile_to_hlfir(source, out_dir, name)
    m = hb.HLFIRModule()
    assert m.parse_file(str(hlfir))
    m.set_entry_symbol("main")
    m.run_passes(_PRELUDE)
    before = m.dump()
    m.run_passes(_REWRITE + (("," + extra) if extra else ""))
    after = m.dump()
    return before, after


def _count_seq_adapter(ir: str) -> int:
    """Count rank-0 -> rank-1 ``fir.convert`` adapter shapes in the IR."""
    n = 0
    for line in ir.splitlines():
        if "fir.convert" not in line:
            continue
        # Pattern: "(!fir.ref<T>) -> !fir.ref<!fir.array<?xT>>"
        if ("ref<!fir.array" in line and "!fir.ref<f" in line.split("->")[0]) or (
            "ref<!fir.array" in line and "!fir.ref<i" in line.split("->")[0]
        ):
            n += 1
    return n


def test_literal_size_collapses_to_section(tmp_path):
    """f(d(11), 5) -> callee sees d(11:15). The literal 5 reaches the inlined callee via flang's
    __assoc_scalar adapter (alloca+store+load); the pass walks load->alloca->store to recover the
    constant and emit a section designate of shape 5."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, out)
  use lib
  real, intent(inout) :: d(50)
  real, intent(out)   :: out
  out = f(d(11), 5)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_literal")
    # Adapter present before, gone after.
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    # Section designate of constant shape <5> appears.
    assert "fir.array<5xf32>" in after
    # Triplet form: lo:hi:1 with hi = 11 + (5 - 1).
    assert " (%c11" in after  # lower bound is the original element index


def test_pass_is_noop_without_seq_adapter(tmp_path):
    """A program with no sequence association should round-trip
    unchanged  --  no spurious rewrites of ordinary array views."""
    src = """
subroutine main(a, b, n)
  implicit none
  integer, intent(in)   :: n
  real, intent(in)      :: a(n)
  real, intent(out)     :: b(n)
  b = a + 1.0
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_noop")
    # No rank-0 -> rank-1 adapter present before, none after.
    assert _count_seq_adapter(before) == 0
    assert _count_seq_adapter(after) == 0


def test_full_section_passed_unchanged(tmp_path):
    """Passing a real triplet section ``f(d(11:15), 5)`` lowers through
    a triplet designate, not a sequence-association adapter  --  the pass
    must leave that path alone."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, out)
  use lib
  real, intent(inout) :: d(50)
  real, intent(out)   :: out
  out = f(d(11:15), 5)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_full_section")
    # No adapter to collapse  --  the call already takes a section box.
    assert _count_seq_adapter(before) == 0
    assert _count_seq_adapter(after) == 0


def test_constant_arithmetic_extent_folds(tmp_path):
    """Variant 2: ``f(d(11), 2*K + 1)`` with ``K`` itself a literal  --
    extent expression folds through ``arith.muli`` / ``addi`` after
    recursive trace.  Section ends up shape <7> = 2*3 + 1."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, out)
  use lib
  real, intent(inout)  :: d(50)
  real, intent(out)    :: out
  integer, parameter :: K = 3
  out = f(d(11), 2*K + 1)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_arith")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    assert "fir.array<7xf32>" in after


def test_module_parameter_constant_extent(tmp_path):
    """Variant 3: f(d(11), NMAX) with integer, parameter :: NMAX = 8 -- extent folds via the
    global's fir.has_value initialiser (picks up the constant from the module-level parameter)."""
    src = """
module lib
  implicit none
  integer, parameter :: NMAX = 8
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, out)
  use lib
  real, intent(inout)  :: d(50)
  real, intent(out)    :: out
  out = f(d(11), NMAX)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_param")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    assert "fir.array<8xf32>" in after


def test_runtime_symbolic_extent_emits_dynamic_section(tmp_path):
    """Variant 4: f(d(11), sz) with sz computed at runtime -- can't fold to a constant, so the
    pass falls back to a runtime-extent section box<array<?xf32>> with upper bound lo + sz - 1."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, sz, out)
  use lib
  real, intent(inout)  :: d(50)
  integer, intent(in)  :: sz
  real, intent(out)    :: out
  out = f(d(11), sz)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_symbolic")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0, "runtime-symbolic should still rewrite into a section, not leave the adapter"
    # Triplet section view of unknown extent.
    assert "fir.box<!fir.array<?xf32>>" in after


def test_qe_blas_pattern_2d_element_to_1d_column(tmp_path):
    """Variant 5: the QE/BLAS pattern. f(d(1, j), M) with rank-2 d(M, N) -- column-major
    contiguity means the formal sees one full column starting at d(1, j); the pass must keep j
    as a passthrough scalar index and place the triplet on dim 1: d(1:M, j)."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, j, out)
  use lib
  real, intent(inout)  :: d(8, 4)
  integer, intent(in)  :: j
  real, intent(out)    :: out
  out = f(d(1, j), 8)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_qe_blas")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    # Triplet-on-dim-1 + scalar-on-dim-2: ``(%c1:%c8:%c1, j)``.
    assert "fir.array<8xf32>" in after
    # Both element-form d(1,j) and rewritten section d(1:8:1,j) may appear; we only require
    # a triplet section over the rank-2 parent with a fixed scalar second index.
    section_lines = [ln for ln in after.splitlines() if "hlfir.designate" in ln and "fir.array<8xf32>" in ln]
    assert section_lines, f"no section designate of array<8xf32>:\n{after}"


def test_pass_with_offset_index(tmp_path):
    """``f(d(i*2 + 3), 4)``  --  the start index is a runtime expression.
    Pass should still fire (N=4 is constant) and emit a section using
    the runtime ``lo`` value as the triplet's lower bound."""
    src = """
module lib
contains
  real function f(d, dz)
    integer, intent(in) :: dz
    real, intent(in) :: d(dz)
    f = sum(d)
  end function f
end module lib

subroutine main(d, i, out)
  use lib
  real, intent(inout)  :: d(50)
  integer, intent(in)  :: i
  real, intent(out)    :: out
  out = f(d(i*2 + 3), 4)
end subroutine main
"""
    before, after = _run(src, tmp_path, "seq_offset")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    assert "fir.array<4xf32>" in after


def test_multidim_column_element_access_e2e(tmp_path):
    """2-D-column element passed to an explicit-shape dummy the inlined callee reads BY ELEMENT
    (the FV3 acr3d(..., acco(1,k), ...) shape). Sequence association maps a(1:3,j) to formal
    c(3); per-element reads must compose back to a(i,j). Regression for the kept-declare/box_addr
    path: erasing the formal declare dropped the section-alias dim-map, collapsing the memlet to
    1-D on the 2-D parent. Runs e2e so the composed subset is checked numerically."""
    src = """
module seqassoc2d_mod
  implicit none
contains
  real function dot3(c)
    real, intent(in) :: c(3)
    dot3 = c(1) + 2.0 * c(2) + 3.0 * c(3)
  end function dot3
  subroutine apply(a, out)
    real, intent(in) :: a(3, 4)
    real, intent(out) :: out
    out = dot3(a(1, 2))
  end subroutine apply
end module seqassoc2d_mod
"""
    sdfg = build_sdfg(src, tmp_path, name="seq2d", entry="seqassoc2d_mod::apply").build()
    a = np.arange(1, 13, dtype=np.float32).reshape(3, 4, order="F").copy(order="F")
    out = np.zeros(1, dtype=np.float32)
    sdfg(a=a, out=out)
    # a(1,2) + 2*a(2,2) + 3*a(3,2) -- proves the column section composed right.
    np.testing.assert_allclose(out[0], a[0, 1] + 2.0 * a[1, 1] + 3.0 * a[2, 1], rtol=1e-6)


_ICON_INIT_ZERO = """
module seqassoc3d_mod
  implicit none
contains
  subroutine init_contiguous(var, n, v)
    integer, intent(in) :: n
    real(8), intent(inout) :: var(n)
    real(8), intent(in) :: v
    integer :: i
    do i = 1, n
      var(i) = v
    end do
  end subroutine init_contiguous
  subroutine init_zero_contiguous(var, n)
    integer, intent(in) :: n
    real(8), intent(out) :: var(n)
    call init_contiguous(var, n, 0.0d0)
  end subroutine init_zero_contiguous
  subroutine apply(a, np, nl, nb, k, j0, n)
    integer, intent(in) :: np, nl, nb, k, j0, n
    real(8), intent(inout) :: a(np, nl, nb)
    call init_zero_contiguous(a(j0, 1, k), n)
  end subroutine apply
end module seqassoc3d_mod
"""


def test_element_formal_past_first_dimension_is_delinearised(tmp_path):
    """Variant 6, ICON's ``init_zero_contiguous_dp(z_rho_e(1, 1, jb), nproma * nlev * n)``: the formal is written
    element by element through a re-declare in a second inlined callee, and its runtime extent can run past the
    parent's first dimension. Each element becomes a parent element with every index inside its dimension
    (``remsi`` / ``divsi`` over the leading extents), not a section past the end of dimension 1."""
    main = """
subroutine main(a, np, nl, nb, k, n)
  use seqassoc3d_mod
  integer, intent(in) :: np, nl, nb, k, n
  real(8), intent(inout) :: a(np, nl, nb)
  call apply(a, np, nl, nb, k, 1, n)
end subroutine main
"""
    before, after = _run(_ICON_INIT_ZERO + main, tmp_path, "seq_icon_init_zero")
    assert _count_seq_adapter(before) >= 1
    assert _count_seq_adapter(after) == 0
    assert "arith.remsi" in after and "arith.divsi" in after
    sections = [ln for ln in after.splitlines() if "hlfir.designate" in ln and ":" in ln.split("(", 1)[1].split(")")[0]]
    assert not sections, f"section designate left over the 3-D parent:\n{sections}"


@pytest.mark.parametrize(
    "j0, k, n",
    [
        (1, 2, 4 * 3 * 2),  # whole blocks 2 and 3, the ICON call
        (2, 1, 4 + 3),  # from the middle of a column across two columns
        (3, 2, 4 * 3 + 2),  # across the block boundary
    ],
)
def test_element_formal_past_first_dimension_e2e(tmp_path, j0, k, n):
    """Variant 6 end to end: exactly the ``n`` elements from ``a(j0, 1, k)`` on in array element order are zeroed."""
    sdfg = build_sdfg(_ICON_INIT_ZERO, tmp_path, name=f"seq3d_{j0}_{k}_{n}", entry="seqassoc3d_mod::apply").build()
    np_, nl, nb = 4, 3, 4
    a = np.arange(1, np_ * nl * nb + 1, dtype=np.float64).reshape(np_, nl, nb, order="F").copy(order="F")
    flat = a.ravel(order="F").copy()
    start = (j0 - 1) + (k - 1) * np_ * nl
    flat[start : start + n] = 0.0
    want = flat.reshape(np_, nl, nb, order="F")
    sdfg(a=a, np=np_, nl=nl, nb=nb, k=k, j0=j0, n=n)
    np.testing.assert_array_equal(a, want)


_COLUMN = """
module lib
contains
  real(8) function total(x, n)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    total = sum(x)
  end function total
end module lib

subroutine main(a, r, n, m)
  use lib
  integer, intent(inout) :: n
  integer, intent(in) :: m
  real(8), intent(in) :: a({extent}, m)
  real(8), intent(out) :: r(m)
  integer :: j, k
  {before}
  do j = 1, m
    r(j) = total(a({start}, j), {count})
  end do
end subroutine main
"""


@pytest.mark.parametrize(
    "extent, start, count, before, inside",
    [
        ("n", "1", "n", "", True),
        ("n + 1", "2", "n", "", True),
        ("0:n", "0", "n + 1", "", True),
        ("n", "1", "k", "k = n - 1", True),
        ("n", "2", "n", "", False),
        ("n", "1", "m", "", False),
        ("n", "1", "n", "n = n + 1", False),
        ("n", "1", "k", "k = n; if (m > 2) k = m", False),
    ],
)
def test_a_column_of_symbolic_length_stays_a_section(tmp_path, extent, start, count, before, inside):
    """Elements that provably stay in the first dimension are a section, over which every DaCe parallelizes the loop.
    All others are a view (the adapter stays), also where a variable of the sizes changes before the call."""
    source = _COLUMN.format(extent=extent, start=start, count=count, before=before)
    _, after = _run(source, tmp_path, "seq_column")
    assert (_count_seq_adapter(after) == 0) == inside


_ALLOCATED_COLUMN = """
module lib
  type grid
    integer :: ngm
  end type grid
  real(8), allocatable :: q(:, :)
  interface
    subroutine outside(n)
      integer, intent(inout) :: n
    end subroutine outside
  end interface
contains
  subroutine fill(x, n)
    integer, intent(in) :: n
    real(8), intent(out) :: x(n)
    x = 0.0d0
  end subroutine fill
  subroutine columns(n, m)
    integer, intent({intent}) :: n
    integer, intent(in) :: m
    integer :: j
    {allocate}
    do j = 1, m
      call fill(q(1, j), n)
    end do
    deallocate(q)
  end subroutine columns
end module lib

subroutine main(g, m, r)
  use lib
  type(grid), intent(inout) :: g
  integer, intent(in) :: m
  real(8), intent(out) :: r
  call columns(g%ngm, m)
  r = 1.0d0
end subroutine main
"""


@pytest.mark.parametrize(
    "intent, allocate, inside",
    [
        ("in", "allocate(q(n, m))", True),
        ("in", "allocate(q(0:n, m))", True),
        ("in", "allocate(q(m, n))", False),
        ("in", "if (m > 2) allocate(q(n, m))", False),
        ("in", "if (m > 2) then; allocate(q(n, m)); else; allocate(q(m, m)); end if", False),
        ("inout", "allocate(q(n, m)); n = n + 1", False),
        ("inout", "n = n + 1; allocate(q(n, m))", True),
        ("inout", "call outside(n); allocate(q(n, m))", True),
        ("inout", "allocate(q(n, m)); call outside(n)", False),
    ],
)
def test_a_column_of_an_allocated_array_stays_a_section(tmp_path, intent, allocate, inside):
    """QE's ``qvan2(..., qgm(1, ijh))`` on ``allocate(qgm(ngms, nij))``, with ``ngms`` a record member: the only ALLOCATE,
    which runs before the call, gives the first extent, if nothing may write the size in between. Without that certainty
    the dummy is a view."""
    source = _ALLOCATED_COLUMN.format(intent=intent, allocate=allocate.replace("; ", "\n    "))
    _, after = _run(source, tmp_path, "seq_allocated")
    assert (_count_seq_adapter(after) == 0) == inside


_WHOLE_ARRAY_USES = """
module seqwhole_mod
  implicit none
contains
  subroutine scale(var, n)
    integer, intent(in) :: n
    real(8), intent(inout) :: var(n)
    var = 2.0d0 * var + 1.0d0
  end subroutine scale
  real(8) function total(var, n)
    integer, intent(in) :: n
    real(8), intent(in) :: var(n)
    total = sum(var)
  end function total
  subroutine apply(a, out, np, nl, nb, k, j0, n)
    integer, intent(in) :: np, nl, nb, k, j0, n
    real(8), intent(inout) :: a(np, nl, nb)
    real(8), intent(out) :: out
    call scale(a(j0, 1, k), n)
    out = total(a(j0, 1, k), n)
  end subroutine apply
end module seqwhole_mod
"""


@pytest.mark.parametrize("j0, k, n", [(1, 2, 4 * 3 * 2), (2, 1, 4 + 3), (3, 2, 4 * 3 + 2)])
def test_whole_array_use_past_first_dimension_stays_in_bounds(tmp_path, j0, k, n):
    """``var = 2 * var + 1`` and ``sum(var)`` on an element actual: the values are right, and every memlet on ``a`` stays
    inside its dimensions. ``a[j0 - 2 + i, 0, k - 1]`` with ``i`` up to ``n`` also hits the right address, but only
    in column-major layout."""
    sdfg = build_sdfg(_WHOLE_ARRAY_USES, tmp_path, name=f"seqwhole_{j0}_{k}_{n}", entry="seqwhole_mod::apply").build()
    np_, nl, nb = 4, 3, 4
    sizes = {"np": np_, "nl": nl, "nb": nb, "k": k, "j0": j0, "n": n}
    checked = 0
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data != "a":
                continue
            for (_, last, _), extent in zip(edge.data.subset.ndrange(), (np_, nl, nb), strict=True):
                free = {str(s) for s in dace.symbolic.pystr_to_symbolic(last).free_symbols}
                assert free <= set(sizes), (
                    f"index {last} of memlet a[{edge.data.subset}] runs with a map over the dummy"
                )
                assert dace.symbolic.evaluate(last, sizes) < extent
            checked += 1
    assert checked

    a = np.arange(1, np_ * nl * nb + 1, dtype=np.float64).reshape(np_, nl, nb, order="F").copy(order="F")
    flat = a.ravel(order="F").copy()
    start = (j0 - 1) + (k - 1) * np_ * nl
    flat[start : start + n] = 2.0 * flat[start : start + n] + 1.0
    out = np.zeros(1)
    sdfg(a=a, out=out, **sizes)
    np.testing.assert_array_equal(a, flat.reshape(np_, nl, nb, order="F"))
    assert out[0] == flat[start : start + n].sum()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
