# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A Reduce lib-node's edges name its fixed connectors (``_in``/``_out``).

# Reproducer: ``_emit_reduce`` wired a bare Reduce with unnamed edges, which dace-extended's validation refuses
# as "Dangling in-connector _in" (QE us_exx::newdxx_g and vexx).
"""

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
    for state, node in found:
        assert [edge.dst_conn for edge in state.in_edges(node)] == ["_in"], node
        assert [edge.src_conn for edge in state.out_edges(node)] == ["_out"], node
    sdfg.validate()
