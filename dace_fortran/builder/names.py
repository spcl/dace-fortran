# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reserved Fortran identifiers and the rename prefix the bridge and emitters share.

Leaf module: nothing here imports the builder package, so the access/descriptor
emitters can use these names without a circular import.
"""

from __future__ import annotations

import keyword

# Sympy module-level attributes that turn user-source identifiers into
# parser hazards.  ``test`` / ``doctest`` are ``LazyFunction`` wrappers
# that fail sympify with ``cannot sympify object of type LazyFunction``
# whenever a string referencing them is parsed (interstate-edge
# expressions, memlet subsets, etc.).
#
# Sympy also exposes a family of *FunctionClass* attributes  --  ``im``
# (imaginary part), ``re`` (real part), ``N`` (numeric eval), etc. --
# whose names commonly appear as Fortran scalars (QE uses ``im`` as a
# band-index loop counter).  A memlet subset string ``(im + start) - 1``
# becomes ``sympy.im + Symbol("start") - 1`` after parse, which fails
# with ``unsupported operand type(s) for +: 'FunctionClass' and
# 'Symbol'``.  Renaming any matching SDFG entry to ``program_<name>``
# keeps the parsed expression on plain Symbols.
#
# Restricted to ``im`` / ``re`` / ``ln`` (sympy's imaginary-part,
# real-part and natural-log ``FunctionClass``  --  the sympy-attribute
# clashes we've actually seen raise; ``ln`` is the QE ``xclib_dft_is``
# string length, whose loop condition ``i <= ln`` fails the same way in
# ``loop_analysis.get_loop_end``).  Other reserved names like ``S`` /
# ``N`` / ``zeta`` / ``gamma`` shadow without raising and are common
# Fortran physics-variable names, so renaming them would break
# user-side bindings interfaces that key on the original name.
#
# C++ keywords are reserved too, for containers only: generated code declares
# every container by its name, and ``INTEGER :: new`` (QE h_psi) would be
# ``int new;``. Subset strings are rewritten for the sympy names alone, as they
# also hold casts and operators spelled like C++ keywords (``int``, ``and``).
#
# The bridge renames any matching Fortran identifier to ``program_<name>``
# at the SDFG layer; the binding emitter restores the original name on
# the Python wrapper.
CPP_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "and",
        "and_eq",
        "asm",
        "auto",
        "bitand",
        "bitor",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "char8_t",
        "char16_t",
        "char32_t",
        "class",
        "compl",
        "concept",
        "const",
        "consteval",
        "constexpr",
        "constinit",
        "const_cast",
        "continue",
        "co_await",
        "co_return",
        "co_yield",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "not_eq",
        "nullptr",
        "operator",
        "or",
        "or_eq",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "requires",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "while",
        "xor",
        "xor_eq",
    }
)

SYMPY_RESERVED_NAMES = frozenset({"test", "doctest", "im", "re", "ln", "limit"})
RESERVED_DACE_NAMES = SYMPY_RESERVED_NAMES | CPP_KEYWORDS

DACE_NAME_PREFIX = "program_"


def python_keyword_of(name: str) -> str | None:
    """The Fortran name of a dummy the bridge renamed because Python reads it as a keyword (``program_in`` -> ``in``).

    The bridge does this rename, before any expression is written: in text, ``in`` and ``not`` are also operators.
    """
    fortran_name = name.removeprefix(DACE_NAME_PREFIX)
    return fortran_name if fortran_name != name and keyword.iskeyword(fortran_name) else None
