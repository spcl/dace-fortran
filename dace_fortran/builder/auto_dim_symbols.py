# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-resolve the bridge's synthetic Fortran extent symbols at call time.

Bindings-emitted callers always pass correct values; direct ``sdfg(...)``
calls (test suite) need ``<arr>_d<i>``/``offset_<arr>_d<i>`` filled in -- from
the passed array's shape; an extent no argument supplies raises when the SDFG accesses that array (never silently
defaulted).  SDFG
signature itself is unchanged.
"""

from __future__ import annotations

import re
from typing import Any, Protocol, cast, runtime_checkable

import dace
import numpy as np

from dace_fortran.bindings.frozen_signature import get_frozen_signature


@runtime_checkable
class HasShape(Protocol):
    """Any array-like call argument (numpy, cupy, torch, ...)."""

    @property
    def shape(self) -> tuple[int, ...]: ...


#: ``<arr>_d<i>`` / ``offset_<arr>_d<i>`` synthetic-extent symbol name; greedy
#: ``.+`` matches the rightmost ``_d<i>`` since an array name may itself contain ``_d``.
_DIM_SYMBOL_RE = re.compile(r"^(?P<off>offset_)?(?P<arr>.+)_d(?P<idx>\d+)$")


class AutoDimSDFG(dace.SDFG):
    """``SDFG`` that fills missing synthetic Fortran extent symbols from
    the passed array arguments before the real call.  An extent that no argument supplies raises when the
    array is accessed by the SDFG (its size would be observed); for an array no state touches it is irrelevant.

    The annotated attributes are the sidecars ``SDFGBuilder.build`` stashes for the binding emitter."""

    _fortran_offset_values: dict[str, int | str | None]
    _fortran_interface_raw: Any
    _flatten_plan_raw: Any

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._check_lower_bounds(kwargs)
        for sym in (str(s) for s in self.free_symbols):
            if sym in kwargs:
                continue
            m = _DIM_SYMBOL_RE.match(sym)
            if m is None:
                continue
            is_offset = m.group("off") is not None
            actual = kwargs.get(m.group("arr"))
            shape = actual.shape if isinstance(actual, HasShape) else None
            idx = int(m.group("idx"))
            if not is_offset and shape is not None and idx < len(shape):
                kwargs[sym] = int(shape[idx])  # always the correct extent
            elif is_offset:
                # A free offset (unknown caller bound, e.g. ICON's
                # ``end_block(min_rl:)``) must be bound explicitly via the
                # bindings emitter (``lbound``) or an ``offset_=`` argument.
                # Silently defaulting to 1 reads every such array off by
                # (true_lb - 1) -- wrong at any rank count whose allocation
                # bound differs (issue #26). Refuse loudly instead; only an
                # offset whose array no state touches keeps the harmless default.
                arr = m.group("arr")
                if arr in self._touched_arrays():
                    raise ValueError(
                        f"offset symbol {sym!r} is unbound: pass {sym}=<lower bound> explicitly "
                        "(usually lbound(array, dim)); refusing to default it"
                    )
                kwargs[sym] = 1
            else:
                arr = m.group("arr")
                if arr in self._touched_arrays():
                    raise ValueError(
                        f"extent symbol {sym!r} is unbound: no argument {arr!r} supplies its extent "
                        f"(pass {sym}=<extent> explicitly); refusing to default it"
                    )
                kwargs[sym] = 1  # extent of an array no state reads or writes: its size is never observed
        return super().__call__(*args, **kwargs)

    def _check_lower_bounds(self, kwargs: dict[str, Any]) -> None:
        """A passed ``offset_<arr>_d<i>`` must be the bound the kernel ALLOCATEs ``arr`` from: the offsets are baked
        into the SDFG, so another value would be ignored. A saved and loaded SDFG is a plain ``SDFG``
        without this check.

        :raises ValueError: the two differ, or the bound cannot be evaluated from the scalar arguments.
        """
        frozen = get_frozen_signature(self)
        for arg in frozen.args if frozen is not None else ():
            for dim, bound in enumerate(arg.alloc_lower_bounds):
                name = f"offset_{arg.sdfg_name}_d{dim}"
                if bound == "?" or name not in kwargs:
                    continue
                expr = dace.symbolic.pystr_to_symbolic(bound)
                values = {
                    symbol: int(kwargs[str(symbol)])
                    for symbol in expr.free_symbols
                    if isinstance(kwargs.get(str(symbol)), (int, np.integer))
                }
                value = cast(Any, expr).subs(values)
                where = f"{arg.sdfg_name!r}, dimension {dim + 1}"
                if value.free_symbols:
                    raise ValueError(
                        f"{where}: the kernel ALLOCATEs it from lower bound {bound!r}, which the scalar arguments of "
                        f"the call do not determine, so {name}={kwargs[name]} cannot be checked"
                    )
                if int(value) != int(kwargs[name]):
                    raise ValueError(
                        f"{where}: {name} gives lower bound {int(kwargs[name])}, the kernel ALLOCATEs it from "
                        f"{int(value)}"
                    )

    def _touched_arrays(self) -> set[str]:
        """Names of the arrays some state of this SDFG reads or writes through an access node."""
        return {node.data for state in self.states() for node in state.data_nodes()}

    def to_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Serialise as plain ``SDFG`` so strict-type ``from_json`` (e.g.
        ``distributed_compile`` reloading a gzipped ``program.sdfgz`` per rank)
        accepts the dump; the auto-fill ``__call__`` wrapper isn't persisted
        state, so nothing is lost."""
        d = super().to_json(*args, **kwargs)
        d["type"] = dace.SDFG.__name__
        return d
