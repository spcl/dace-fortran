# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fill the bridge's synthetic ``<arr>_d<i>`` / ``offset_<arr>_d<i>`` symbols at call time, for direct ``sdfg(...)``
calls. Bindings-emitted callers pass them. The SDFG signature is unchanged.
"""

from __future__ import annotations

import re
from typing import Any, Protocol, runtime_checkable

import dace


@runtime_checkable
class HasShape(Protocol):
    """Any array-like call argument (numpy, cupy, torch, ...)."""

    @property
    def shape(self) -> tuple[int, ...]: ...


#: ``<arr>_d<i>`` / ``offset_<arr>_d<i>`` synthetic-extent symbol name; greedy
#: ``.+`` matches the rightmost ``_d<i>`` since an array name may itself contain ``_d``.
_DIM_SYMBOL_RE = re.compile(r"^(?P<off>offset_)?(?P<arr>.+)_d(?P<idx>\d+)$")


class AutoDimSDFG(dace.SDFG):
    """``SDFG`` that fills missing synthetic extent symbols from the passed arrays. An extent no argument supplies
    raises if the SDFG accesses that array.

    The annotated attributes are the sidecars ``SDFGBuilder.build`` stashes for the binding emitter.
    """

    _fortran_offset_values: dict[str, int | str | None]
    _fortran_interface_raw: Any
    _flatten_plan_raw: Any

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        for sym in (str(s) for s in self.free_symbols):
            if sym in kwargs:
                continue
            m = _DIM_SYMBOL_RE.match(sym)
            if m is None:
                continue
            is_offset = m.group("off") is not None
            arr = m.group("arr")
            actual = kwargs.get(arr)
            shape = actual.shape if isinstance(actual, HasShape) else None
            idx = int(m.group("idx"))
            if not is_offset and shape is not None and idx < len(shape):
                kwargs[sym] = int(shape[idx])  # always the correct extent
            elif is_offset:
                # A free offset (ICON's ``end_block(min_rl:)``) must come from the bindings (``lbound``) or
                # ``offset_=``. Defaulting to 1 would silently shift every read (issue #26). Only an array no state
                # touches gets 1.
                if arr in self._touched_arrays():
                    raise ValueError(
                        f"offset symbol {sym!r} is unbound: pass {sym}=<lower bound> explicitly "
                        "(usually lbound(array, dim)); refusing to default it"
                    )
                kwargs[sym] = 1
            else:
                if arr in self._touched_arrays():
                    raise ValueError(
                        f"extent symbol {sym!r} is unbound: no argument {arr!r} supplies its extent "
                        f"(pass {sym}=<extent> explicitly); refusing to default it"
                    )
                kwargs[sym] = 1  # extent of an array no state reads or writes: its size is never observed
        return super().__call__(*args, **kwargs)

    def _touched_arrays(self) -> set[str]:
        """Names of the arrays some state of this SDFG reads or writes through an access node."""
        return {node.data for state in self.states() for node in state.data_nodes()}

    def to_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Serialise as a plain ``SDFG`` so strict-type ``from_json`` (e.g. ``distributed_compile``) accepts the
        dump."""
        d = super().to_json(*args, **kwargs)
        d["type"] = dace.SDFG.__name__
        return d
