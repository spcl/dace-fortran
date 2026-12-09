# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``READ`` library node: list-directed read from a file into its outputs.

Lowers a Fortran ``read`` statement (fused with its ``open``/``close``) to a
C++ tasklet calling the shipped ``dace_fio_*`` wrappers, so the real Fortran
runtime performs the transfer.
"""

from __future__ import annotations

from typing import Any

import dace.library
import dace.properties
from dace import SDFG, SDFGState
from dace.sdfg import nodes
from dace.sdfg.nodes import LibraryNode
from dace.transformation.transformation import ExpandTransformation

from dace_fortran.dace_types import library_node
from dace_fortran.libraries.fortran_io import environments

from .node import FortranIONode, c_string, io_tasklet, transfer_line


@dace.library.expansion
class ExpandReadFortranIO(ExpandTransformation):
    environments = [environments.FortranIO]

    @staticmethod
    def expansion(
        node: LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG, *args: Any, **kwargs: Any
    ) -> nodes.Tasklet:
        assert isinstance(node, Read)
        items = node.ordered_items(parent_sdfg, parent_state, "_out_", edges_in=False, num_items=node.num_items)
        path = c_string(node.filename)
        lines = [f'int _u = dace_fio_open("{path}", {len(node.filename.encode())}, 0);']
        for item in items:
            lines.append(transfer_line("dace_fio_read", "_u", item))
        lines.append("dace_fio_close(_u);")
        return io_tasklet(node, lines)


@library_node
class Read(FortranIONode):
    """Read ``num_items`` connected outputs from ``filename`` (list-directed)."""

    implementations = {"FortranIO": ExpandReadFortranIO}
    default_implementation = "FortranIO"

    filename = dace.properties.Property(dtype=str, default="", desc="Input file path")
    num_items = dace.properties.Property(dtype=int, default=0, desc="Number of items read")

    def __init__(self, name: str, filename: str = "", num_items: int = 0, **kwargs: Any) -> None:
        super().__init__(name, inputs=set(), outputs={f"_out_{i}" for i in range(num_items)}, **kwargs)
        self.filename = filename
        self.num_items = num_items
