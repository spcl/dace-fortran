# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared base and helpers for the Fortran I/O library nodes."""

from typing import NamedTuple

from dace import SDFG, SDFGState, data, dtypes
from dace.sdfg import nodes
from dace.subsets import Range


class FioType(NamedTuple):
    suffix: str
    ctype: str


class IoItem(NamedTuple):
    connector: str
    descriptor: data.Data
    elements: str
    is_value: bool


#: DaCe base type to (``dace_fio_*`` suffix, C type). The call site casts to the C type, so ``int64`` versus
#: ``long long`` never trips ``-Werror``.
_FIO_TYPES = {
    dtypes.float64: FioType("f64", "double"),
    dtypes.float32: FioType("f32", "float"),
    dtypes.int32: FioType("i32", "int"),
    dtypes.int64: FioType("i64", "long long"),
}


def fio_type(dtype: dtypes.typeclass) -> FioType:
    """Resolve the ``dace_fio_*`` wrapper suffix and C cast type for ``dtype``."""
    base = dtype.base_type
    if base not in _FIO_TYPES:
        raise NotImplementedError(f"fortran_io has no wrapper for dtype {dtype}")
    return _FIO_TYPES[base]


class FortranIONode(nodes.LibraryNode):
    """Base of the Fortran I/O nodes. They touch the file system, so they are never dead code."""

    def has_side_effects(self, sdfg: SDFG) -> bool:
        return True

    def ordered_items(self, sdfg: SDFG, state: SDFGState, prefix: str, edges_in: bool, num_items: int) -> list[IoItem]:
        """The ``num_items`` connected items ``<prefix><i>`` in connector order. ``is_value`` marks a single element,
        passed by address."""
        if edges_in:
            edges = {e.dst_conn: e for e in state.in_edges(self) if e.dst_conn}
        else:
            edges = {e.src_conn: e for e in state.out_edges(self) if e.src_conn}
        items: list[IoItem] = []
        for i in range(num_items):
            conn = f"{prefix}{i}"
            edge = edges.get(conn)
            if edge is None:
                raise ValueError(f"{type(self).__name__} '{self.name}': item connector '{conn}' is not connected")
            subset = edge.data.subset
            if edge.data.data is None or not isinstance(subset, Range):
                raise ValueError(f"{type(self).__name__} '{self.name}': connector '{conn}' carries no range memlet")
            desc = sdfg.arrays[edge.data.data]
            is_value = isinstance(desc, data.Scalar) or subset.num_elements() == 1
            count = "*".join(str(s) for s in subset.size_exact()) or "1"
            items.append(IoItem(conn, desc, count, is_value))
        return items


def c_string(text: str) -> str:
    """Render ``text`` as a C string literal body (escaping ``\\`` and ``"``)."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def transfer_line(verb: str, handle: str, item: IoItem, const: str = "", extra: str = "") -> str:
    """One ``dace_fio_*`` / ``dace_nml_*`` call for ``item``.

    :param verb: wrapper prefix, e.g. ``dace_fio_read``.
    :param handle: open handle variable.
    :param item: the connected item.
    :param const: pointer qualifier, ``""`` or ``"const "``.
    :param extra: arguments after the handle (namelist member name and length).
    """
    suffix, ctype = fio_type(item.descriptor.dtype)
    if item.is_value:
        return f"{verb}_{suffix}({handle}{extra}, ({const}{ctype} *)&{item.connector});"
    return f"{verb}_{suffix}_arr({handle}{extra}, ({const}{ctype} *){item.connector}, {item.elements});"


def io_tasklet(node: FortranIONode, lines: list[str]) -> nodes.Tasklet:
    """Build the final C++ ``Tasklet`` for an I/O expansion from ``lines``."""
    return nodes.Tasklet(
        node.name,
        node.in_connectors,
        node.out_connectors,
        "\n".join(lines),
        language=dtypes.Language.CPP,
        side_effects=True,
    )
