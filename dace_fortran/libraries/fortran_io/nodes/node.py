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


#: DaCe base type -> (``dace_fio_*`` entry suffix, C scalar type) for the
#: shipped wrappers.  The suffix selects the typed ``read``/``write`` entry; the
#: C type is the pointer cast at the call site (so int64 vs ``long long`` and
#: similar width spellings never trip ``-Werror``).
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


def c_string(text: str) -> str:
    """Render ``text`` as a C string literal body (escaping ``\\`` and ``"``)."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def io_lines(filename: str, items: list[IoItem], *, verb: str, mode: int, const: bool) -> list[str]:
    """The C++ body of a Fortran I/O tasklet: one open, one typed ``dace_fio_<verb>_*`` call per item
    (a scalar by address), one close.  ``mode`` is the ``fopen`` mode; a written item is ``const``."""
    lines = [f'int _u = dace_fio_open("{c_string(filename)}", {len(filename.encode())}, {mode});']
    cast = "const {} *" if const else "{} *"
    for conn, desc, count, is_value in items:
        suffix, ctype = fio_type(desc.dtype)
        entry = f"dace_fio_{verb}_{suffix}" + ("" if is_value else "_arr")
        target = f"&{conn}" if is_value else f"{conn}, {count}"
        lines.append(f"{entry}(_u, ({cast.format(ctype)}){target});")
    lines.append("dace_fio_close(_u);")
    return lines


class FortranIONode(nodes.LibraryNode):
    """Abstract base for a Fortran external-file I/O library node.

    Fortran I/O has observable side effects (it touches the file system), so
    these nodes report :py:meth:`has_side_effects` and must never be removed as
    dead code even when, like ``WRITE``, they have no output connectors.
    """

    def has_side_effects(self, sdfg: SDFG) -> bool:
        return True

    def ordered_items(self, sdfg: SDFG, state: SDFGState, prefix: str, edges_in: bool, num_items: int) -> list[IoItem]:
        """Resolve the ``num_items`` connected I/O items in connector order, as ``(connector,
        descriptor, count, is_value)``.  ``is_value`` marks a scalar/single-element
        connector (emitted by value, so the call site takes its address)."""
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
