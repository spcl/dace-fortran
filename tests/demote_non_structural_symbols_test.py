# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Only iteration domains and data accesses keep their symbols; every other interstate symbol becomes a scalar."""

import inspect

import dace
import numpy as np
import pytest
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow import AugAssignToWCR
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes import scalar_to_symbol

from dace_fortran.dace_types import connectors
from dace_fortran.demote_symbols import PROMOTED_INIT_STATE, DemoteNonStructuralSymbols
from dace_fortran.pipelines import num_loops, optimize
from tests._util import build_sdfg


def counting_sdfg() -> dace.SDFG:
    """ICON's ``clip_count``: ``n = N; k = 0; for i < n: if A[i] > 0.5: k = k + 1``, then ``C[0] = k``."""
    sdfg = dace.SDFG("count_above_half")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("C", [1], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"n": "N", "k": "0"}))
    cond = ConditionalBlock("above")
    branch = ControlFlowRegion("count")
    first = branch.add_state(is_start_block=True)
    branch.add_state_after(first, assignments={"k": "k + 1"})
    cond.add_branch(dace.properties.CodeBlock("A[i] > 0.5"), branch)
    loop.add_node(cond, is_start_block=True)
    end = sdfg.add_state("end")
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    write = end.add_tasklet("store", {}, {"o"}, "o = k")
    end.add_edge(write, "o", end.add_write("C"), None, dace.Memlet("C[0]"))
    return sdfg


def test_a_counter_becomes_a_scalar_and_its_loop_maps():
    """``k`` shapes nothing, so it becomes a scalar; ``n`` bounds the loop and stays a symbol."""
    sdfg = counting_sdfg()
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "k" in sdfg.arrays and "k" not in sdfg.symbols
    assert "n" in sdfg.symbols and "n" not in sdfg.arrays

    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    A = np.arange(32, dtype=np.float64) / 31.0
    C = np.zeros(1, dtype=np.int64)
    sdfg(A=A, C=C, N=32)
    assert C[0] == np.count_nonzero(A > 0.5)


def test_a_demoted_value_keeps_its_arithmetic_as_written():
    """CloudSC's ``zrhc = ramid + (1 - ramid) * ((s - 0.8) / 0.2) ** 2`` must round exactly as the interstate edge
    did: a sympy round-trip distributes the divisor (``5.0 * s - 4.0``) and changes the last bits."""
    sdfg = dace.SDFG("demoted_value_as_written")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2"})
    write = use.add_tasklet("store", {}, {"o"}, "o = z")
    use.add_edge(write, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    assign = next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label == "assign_z"
    )
    assert "/ 0.2" in assign.code.as_string, assign.code.as_string

    S = np.array([0.9137], dtype=np.float64)
    R = np.zeros(1)
    sdfg(S=S, R=R)
    assert R[0] == 0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2


# Reproducer: a(ip(1)) read became an invalid memlet subset, DemoteNonStructuralSymbols (QE vexx, dbcb18a)
def test_a_demoted_value_read_through_an_index_array():
    """QE vexx: ``z = A[ip[0]]`` reads an element at an index another container holds; no memlet subset spells it."""
    sdfg = dace.SDFG("demoted_indirect_value")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("ip", [1], dace.int64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "A[ip[0]] + 1.0"})
    write = use.add_tasklet("store", {}, {"o"}, "o = z")
    use.add_edge(write, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    A = np.array([1.0, 2.0, 3.0, 4.0])
    R = np.zeros(1)
    sdfg(A=A, ip=np.array([2]), R=R)
    assert R[0] == 4.0


def test_a_tasklet_reading_a_demoted_symbol_keeps_its_expression():
    """The read of a demoted symbol becomes a connector without reordering the tasklet: ``x - z + y`` stays in that
    order (sympy writes ``x + y - z``, which rounds differently)."""
    sdfg = dace.SDFG("tasklet_keeps_expression")
    sdfg.add_symbol("z", dace.float64)
    for name in ("S", "X", "Y", "R"):
        sdfg.add_array(name, [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "S[0]"})
    tasklet = use.add_tasklet("combine", connectors(["x", "y"]), {"o"}, "o = x - z + y")
    use.add_edge(use.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]"))
    use.add_edge(use.add_read("Y"), None, tasklet, "y", dace.Memlet("Y[0]"))
    use.add_edge(tasklet, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "(x - _in_z) + y" in tasklet.code.as_string, tasklet.code.as_string

    S, X, Y, R = np.array([1e16]), np.array([1.0]), np.array([-1e16]), np.zeros(1)
    sdfg(S=S, X=X, Y=Y, R=R)
    assert R[0] == X[0] - S[0] + Y[0]


def test_an_index_read_inside_a_branch_condition_stays_a_symbol():
    """``j = I[0]`` then ``if A[j] > 0.5``: ``j`` selects the element the condition reads, so it is a data-access
    symbol, while ``w = A[j]`` (a value only compared) becomes a scalar."""
    sdfg = dace.SDFG("index_in_condition")
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_array("I", [1], dace.int64)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    read = sdfg.add_state_after(start, "read", assignments={"j": "I[0]"})
    cond = ConditionalBlock("above")
    branch = ControlFlowRegion("store")
    body = branch.add_state(is_start_block=True)
    write = body.add_tasklet("store", {}, {"o"}, "o = w")
    body.add_edge(write, "o", body.add_write("R"), None, dace.Memlet("R[0]"))
    cond.add_branch(dace.properties.CodeBlock("A[j] > 0.5"), branch)
    sdfg.add_node(cond)
    sdfg.add_edge(read, cond, dace.InterstateEdge(assignments={"w": "A[j]"}))
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "j" in sdfg.symbols and "w" in sdfg.arrays

    idx, A, R = np.array([2], dtype=np.int64), np.array([0.0, 0.1, 0.9, 0.2]), np.zeros(1)
    sdfg(I=idx, A=A, R=R)
    assert R[0] == 0.9


def entry_writes(sdfg: dace.SDFG, name: str) -> int:
    """Writes of ``name`` in the states outside the loop."""
    states = [state for state in sdfg.nodes() if isinstance(state, dace.SDFGState)]
    return sum(state.in_degree(n) for state in states for n in state.data_nodes() if n.data == name)


def test_a_promoted_scalars_entry_value_does_not_become_a_write():
    """The value promotion invents is undefined in the program; as a write it would pin the scalar outside the loop."""
    sdfg = counting_sdfg()
    sdfg.start_block.label = PROMOTED_INIT_STATE

    DemoteNonStructuralSymbols().apply_pass(sdfg, {})

    assert entry_writes(sdfg, "k") == 0


def test_a_programs_own_initial_value_stays_a_write():
    """``k = 0`` the program wrote is the counter's start value."""
    sdfg = counting_sdfg()

    DemoteNonStructuralSymbols().apply_pass(sdfg, {})

    assert entry_writes(sdfg, "k") >= 1


def test_the_promotion_state_is_the_one_dace_creates():
    """The label is the only mark promotion leaves; a rename in DaCe must fail here, not silently lose a map."""
    assert f'"{PROMOTED_INIT_STATE}"' in inspect.getsource(scalar_to_symbol)


@pytest.mark.extended
def test_symbol_a_later_condition_reads_stays_a_symbol(tmp_path):
    """``k`` holds the last iteration's value at the IF, which a privatized scalar would lose."""
    src = """
subroutine last(n, b, x)
  integer, intent(in) :: n
  real(8), intent(out) :: b(n)
  real(8), intent(inout) :: x(1)
  integer :: i, k
  do i = 1, n
    k = i * 2
    b(i) = k + 1
  end do
  if (k > 3) x(1) = 1.0d0
end subroutine
"""
    sdfg = build_sdfg(src, tmp_path, name="last", entry="last").build()
    optimize(sdfg)
    assert "k" in sdfg.symbols and "k" not in sdfg.arrays
    assert num_loops(sdfg) == 1, "LoopToMap privatized the value the IF reads"


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    test_a_promoted_scalars_entry_value_does_not_become_a_write()
    test_a_programs_own_initial_value_stays_a_write()
    test_the_promotion_state_is_the_one_dace_creates()
    test_a_counter_becomes_a_scalar_and_its_loop_maps()
    test_a_demoted_value_keeps_its_arithmetic_as_written()
    test_a_demoted_value_read_through_an_index_array()
    test_a_tasklet_reading_a_demoted_symbol_keeps_its_expression()
    test_an_index_read_inside_a_branch_condition_stays_a_symbol()
    with tempfile.TemporaryDirectory() as tmp:
        test_symbol_a_later_condition_reads_stays_a_symbol(Path(tmp))
