# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-sufficiency for the ISHFT lowering's logical-shift helpers.

``arith.shli`` / ``arith.shrui`` lower to ``logical_left_shift`` /
``logical_right_shift`` (``bridge/ast/expressions.cpp``). Those helpers live in
``dace/runtime/include/dace/math.h`` only once spcl/dace#2448 (FaCe) lands on
main; dace main at the 1.6.0 lock does not have them. When the installed DaCe
lacks them and the lowering emitted such a call, attach byte-identical copies
of FaCe's templates as SDFG global code, so codegen emits them into every
generated file that may carry the call. Once main gains the helpers, the gate
self-disables and codegen uses the canonical definitions instead.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from dace import SDFG

#: Locations dace's codegen passes to ``generate_fileheader`` (frame / cuda / mpi);
#: global code at a location lands in that code object's ``.cpp``. Location
#: ``None`` ("all files") is deliberately not used: it does not survive an SDFG
#: save/load round trip (JSON turns the None key into "null", which codegen
#: never looks up), while these string keys do.
_GLOBAL_CODE_LOCATIONS = ("frame", "cuda", "mpi")

#: Copies of the definitions spcl/dace#2448 adds to
#: ``dace/runtime/include/dace/math.h`` (FaCe commit 933a4f357c), under an
#: include guard because ``generate_fileheader`` writes EVERY nested SDFG's
#: global code into the same generated file: composition (ConfigPropagation,
#: inline_external) otherwise emits these templates repeatedly and g++ reports
#: a redefinition. ``static`` gives internal linkage in every generated
#: ``.cpp``; the feature gate guarantees dace's math.h does not also define
#: them when we emit these.
_LOGICAL_SHIFT_HELPERS = """
#ifndef DACE_FORTRAN_LOGICAL_SHIFT_HELPERS_DEFINED
#define DACE_FORTRAN_LOGICAL_SHIFT_HELPERS_DEFINED
// Fortran ISHFT: shifts on the unsigned bit pattern, so the right shift zero-fills (C++ >> sign-extends).
template<typename T, typename TShift>
static DACE_CONSTEXPR DACE_HDFI T logical_left_shift(const T& x, const TShift& n) {
    return (T)(((typename std::make_unsigned<T>::type)x) << n);
}
template<typename T, typename TShift>
static DACE_CONSTEXPR DACE_HDFI T logical_right_shift(const T& x, const TShift& n) {
    return (T)(((typename std::make_unsigned<T>::type)x) >> n);
}
#endif  // DACE_FORTRAN_LOGICAL_SHIFT_HELPERS_DEFINED
"""

#: Marker for the idempotence check in :func:`attach_logical_shift_helpers`.
_MARKER = "static DACE_CONSTEXPR DACE_HDFI T logical_left_shift"


@cache
def dace_defines_logical_shift_helpers() -> bool:
    """Whether the *installed* DaCe defines the ISHFT helpers (probed once).

    Looks up ``<dace package>/runtime/include/dace/math.h`` and searches it for
    ``logical_left_shift``. A later dace may move the definitions to another
    runtime header, so the rest of the include tree is searched as a fallback:
    the gate must keep self-disabling after FaCe merges, or we would emit a
    duplicate definition alongside dace's own. An unreadable / absent header
    means "absent" -- that is the failing configuration, and emitting our
    definitions is the safe side of that uncertainty.
    """
    import dace

    include = Path(dace.__file__).resolve().parent / "runtime" / "include"
    math_h = include / "dace" / "math.h"
    if math_h.is_file() and "logical_left_shift" in math_h.read_text(errors="ignore"):
        return True
    if include.is_dir():
        for header in include.rglob("*.h"):
            if "logical_left_shift" in header.read_text(errors="ignore"):
                return True
    return False


def attach_logical_shift_helpers(sdfg: SDFG) -> None:
    """Append FaCe's helper definitions to every generated-file location.

    Idempotent: ``global_code`` survives transformations / serialization, so
    re-attaching must not emit a second copy of the same templates into one
    ``.cpp`` (that would be a C++ redefinition).
    """
    for location in _GLOBAL_CODE_LOCATIONS:
        existing = sdfg.global_code.get(location)
        if existing is not None and _MARKER in existing.code:
            continue
        sdfg.append_global_code(_LOGICAL_SHIFT_HELPERS, location)
