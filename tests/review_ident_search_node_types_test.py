# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bug 38: search_real_ident_spec dropped the node_types filter when it moved to a parent scope."""

import fparser.two.Fortran2003 as f03

from dace_fortran.inliner.ast_desugaring import analysis
from dace_fortran.inliner.ast_desugaring.monomorphize import parse_program

SRC = """
module helper
end module helper

module m
contains
  subroutine run()
  end subroutine run
end module m
"""


def test_a_module_is_not_found_when_only_procedures_are_asked_for():
    alias_map = analysis.alias_specs(parse_program(SRC))
    procedures = (f03.Function_Stmt, f03.Subroutine_Stmt)
    assert analysis.search_real_ident_spec("helper", ("m",), alias_map, procedures) is None
