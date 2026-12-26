# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reserved Fortran identifiers and the rename prefix the bridge and emitters share.

Leaf module: nothing here imports the builder package, so the access/descriptor
emitters can use these names without a circular import.
"""

from __future__ import annotations

# Fortran identifiers that break sympy parsing of memlet and interstate strings: ``test`` / ``doctest`` do not
# sympify, and ``im`` / ``re`` / ``ln`` are sympy functions (QE uses ``im`` and ``ln`` as variables). Other sympy
# names (``S``, ``N``, ``zeta``, ``gamma``) shadow without raising and are common Fortran variables, so renaming them
# would break binding interfaces keyed on the original name.
#
# C++ keywords are reserved for containers only (``INTEGER :: new`` would be ``int new;``), because subset strings
# also hold casts and operators spelled like keywords (``int``, ``and``).
#
# The bridge renames a match to ``program_<name>`` and the binding emitter restores it.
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
