# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
"""A Reduce lib-node's edges name its fixed connectors: ``_in``/``_out`` in DaCe extended, none in DaCe.

# Reproducer: ``_emit_reduce`` wired a bare Reduce with unnamed edges, which dace-extended's validation refuses
# as "Dangling in-connector _in" (QE us_exx::newdxx_g and vexx).
"""

from dace_fortran import extended
from tests._util import build_sdfg


def test_a_sum_reduce_names_its_connectors(tmp_path):
    src = """
module driver_mod
  implicit none
contains
subroutine driver(a, s, n)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(n)
  real(8), intent(out) :: s
  s = sum(a)
end subroutine driver
end module driver_mod
"""
    from dace.libraries.standard.nodes import Reduce

    sdfg = build_sdfg(src, tmp_path / "sdfg", name="driver", entry="driver_mod::driver").build()
    found = [(state, node) for state in sdfg.states() for node in state.nodes() if isinstance(node, Reduce)]
    assert found, "SUM(a) builds no Reduce lib-node"
    source, target = ("_in", "_out") if extended.available() else (None, None)
    for state, node in found:
        assert [edge.dst_conn for edge in state.in_edges(node)] == [source], node
        assert [edge.src_conn for edge in state.out_edges(node)] == [target], node
    sdfg.validate()
