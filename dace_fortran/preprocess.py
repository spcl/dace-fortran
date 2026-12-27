# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran-source-level pre-processor: text-only rewrites that must run before
``flang-new -fc1 -emit-hlfir`` sees the source.

SED-style rewrites, not a Fortran parser: deliberately narrow (single-identifier
IF guards, kind aliases in the usual spellings) and brittle by construction.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from dace_fortran.external_functions import ExternalFunction

_BARE_IF_RE = re.compile(r"\b(IF\s*\(\s*)([A-Za-z_]\w*)(\s*\))", re.IGNORECASE)


class StringSpan(NamedTuple):
    start: int
    end: int


class ScannedLine(NamedTuple):
    comment: int
    strings: list[StringSpan]


class MergeEngine(Enum):
    """How ``merge_used_modules`` splices the ``USE``-d modules into one TU."""

    REGEX = "regex"
    FPARSER = "fparser"


def _scan_line(body: str) -> ScannedLine:
    """Comment start and character-literal spans of one line (doubled quotes stay inside one span)."""
    spans: list[StringSpan] = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c in "'\"":
            j = i + 1
            while j < n:
                if body[j] == c:
                    if j + 1 < n and body[j + 1] == c:
                        j += 2  # doubled quote -> escaped, stay in string
                        continue
                    break
                j += 1
            spans.append(StringSpan(i, min(j + 1, n)))
            i = j + 1
        elif c == "!":
            return ScannedLine(i, spans)
        else:
            i += 1
    return ScannedLine(n, spans)


class Edit(NamedTuple):
    start: int
    end: int
    text: str


def matches_outside_strings(pattern: re.Pattern[str], code: str, strings: list[StringSpan]) -> Iterator[re.Match[str]]:
    """Matches of ``pattern`` in ``code`` that do not start inside a character literal."""
    for m in pattern.finditer(code):
        if not any(s <= m.start() < e for s, e in strings):
            yield m


def edit_code_lines(source: str, find_edits: Callable[[str, list[StringSpan]], list[Edit]]) -> str:
    """Apply the non-overlapping edits ``find_edits(code, strings)`` returns to the code part of every line."""
    out = []
    for line in source.splitlines(keepends=True):
        nl = line[len(line.rstrip("\r\n")) :]
        body = line[: len(line) - len(nl)]
        cut, strings = _scan_line(body)
        code, tail = body[:cut], body[cut:]
        for start, end, text in sorted(find_edits(code, strings), reverse=True):  # right to left: stable indices
            code = code[:start] + text + code[end:]
        out.append(code + tail + nl)
    return "".join(out)


# Directive lines that are inert without ``-fopenmp`` but noisy or fatal for flang.
_DIRECTIVE_LINE_RES = (
    # ``!$omp``/``!$acc``/``!$cuf`` sentinels, including ``!$OMP&`` continuations.
    re.compile(r"^\s*!\s*\$\s*(?:omp|acc|cuf)\b", re.IGNORECASE),
    # ``!$ <stmt>`` conditional compilation. The required blank keeps ``!$OMP`` out.
    re.compile(r"^\s*!\s*\$[ \t]+\S"),
    # ICON's ``omp_definitions.inc`` cpp include: the bridge runs no cpp, so the raw ``#include``
    # crashes flang. Its macros only expand to OpenMP sentinels.
    re.compile(r'^\s*#\s*include\s*[<"][^>"]*omp_definitions[^>"]*\.inc[>"]\s*$', re.IGNORECASE),
    # Vendor directives (``!DIR$``): flang warns on every one.
    re.compile(r"^\s*!\s*DIR\$", re.IGNORECASE),
)

# Macros treated as undefined by ``strip_openmp_directives``. Other ``#ifdef``s belong to other steps.
_OMP_ACC_MACROS = frozenset({"_OPENMP", "_OPENACC"})

_CPP_IFDEF_RE = re.compile(r"^\s*#\s*(ifn?def)\s+(\w+)", re.IGNORECASE)
_CPP_IFDEFINED_RE = re.compile(r"^\s*#\s*if\s+(!)?\s*defined\s*\(\s*(\w+)\s*\)\s*$", re.IGNORECASE)
_CPP_IF_RE = re.compile(r"^\s*#\s*if\b", re.IGNORECASE)
_CPP_ELSE_RE = re.compile(r"^\s*#\s*else\b", re.IGNORECASE)
_CPP_ELIF_RE = re.compile(r"^\s*#\s*elif\b", re.IGNORECASE)
_CPP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b", re.IGNORECASE)


def strip_openmp_directives(source: str) -> str:
    """Drop OpenMP/OpenACC/CUDA-Fortran sentinels, vendor directives, the ICON ``omp_definitions.inc``
    include and the ``_OPENMP``/``_OPENACC`` cpp arms (the ``#else`` arm stays). Idempotent.

    :param source: Fortran source text.
    """
    out = []
    # One entry per open cpp conditional: ``None`` for an unrelated one, else whether the current
    # OMP/ACC arm is dropped.
    stack: list[bool | None] = []
    for line in source.splitlines(keepends=True):
        m_ifdef = _CPP_IFDEF_RE.match(line)
        m_defined = _CPP_IFDEFINED_RE.match(line)
        if m_ifdef or m_defined:
            drop, macro = False, ""
            if m_ifdef:
                drop, macro = m_ifdef.group(1).lower() == "ifdef", m_ifdef.group(2)
            elif m_defined:
                drop, macro = not m_defined.group(1), m_defined.group(2)
            if macro in _OMP_ACC_MACROS:
                stack.append(drop)
                continue
            stack.append(None)
        elif _CPP_IF_RE.match(line):
            stack.append(None)
        elif _CPP_ELSE_RE.match(line):
            if stack and stack[-1] is not None:
                stack[-1] = not stack[-1]
                continue
        elif _CPP_ELIF_RE.match(line):
            if stack and stack[-1] is not None:
                # Known limitation: an ``#elif FOO`` arm of an OMP/ACC block is dropped too.
                stack[-1] = True
                continue
        elif _CPP_ENDIF_RE.match(line):
            # An ``#endif`` whose ``#if`` predates ``source`` passes through.
            if stack and stack.pop() is not None:
                continue
        if any(stack) or any(pat.match(line) for pat in _DIRECTIVE_LINE_RES):
            continue
        out.append(line)
    return "".join(out)


# Unresolved kind symbol -> byte width, the conventions of ECMWF/ICON/CLOUDSC code.
_DEFAULT_KIND_ALIASES = {
    "wp": 8,
    "rp": 8,
    "sp": 4,
    "dp": 8,
    "qp": 16,
}

# ``KIND = sym``
_KIND_EQ_RE = re.compile(r"\b(KIND\s*=\s*)([A-Za-z_]\w*)\b", re.IGNORECASE)

# Sole-argument type-spec form ``REAL(sym)``.
_TYPE_PAREN_RE = re.compile(
    r"\b(REAL|INTEGER|COMPLEX|LOGICAL)(\s*\(\s*)([A-Za-z_]\w*)(\s*\))",
    re.IGNORECASE,
)

# Literal-kind suffix ``1.0_wp``. The leading ``\\b`` keeps the match off the middle of identifiers.
_LITERAL_KIND_RE = re.compile(r"\b(\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)_([A-Za-z_]\w*)\b")

# (pattern, group of the alias): the places where a name stands for a kind.
_KIND_POSITIONS = ((_KIND_EQ_RE, 2), (_TYPE_PAREN_RE, 3), (_LITERAL_KIND_RE, 2))

_NAME_RE = re.compile(r"[A-Za-z_]\w*")


def _bound_names(source: str) -> set[str]:
    """Lower-cased names that stand anywhere but in a kind position: declared, imported or used as a value."""
    bound: set[str] = set()
    for code in scan_code_lines(source):
        kinds = {m.span(group) for pattern, group in _KIND_POSITIONS for m in pattern.finditer(code)}
        bound.update(m.group().lower() for m in _NAME_RE.finditer(code) if m.span() not in kinds)
    return bound


def normalize_kind_parameters(source: str, *, kind_map: dict | None = None, passthrough: bool = False) -> str:
    """Substitute precision kind aliases (``REAL(KIND=wp)``, ``1.0_wp``) with literal kind ints.

    flang resolves an alias only when its definition is in the TU, which a single-file slice lacks. A name the source
    declares, imports or uses as a value is left to flang. Idempotent.

    :param source: Fortran source text.
    :param kind_map: kind per alias, also for an alias the source binds (an fp32 build). ``None`` keeps the alias.
    :param passthrough: return ``source`` unchanged.
    """
    if passthrough:
        return source

    bound = _bound_names(source)
    aliases = {name: kind for name, kind in _DEFAULT_KIND_ALIASES.items() if name not in bound}
    aliases.update({name.lower(): kind for name, kind in (kind_map or {}).items()})
    aliases = {name: kind for name, kind in aliases.items() if kind is not None}
    if not aliases:
        return source

    def _kind_edits(code: str, strings: list[StringSpan]) -> list[Edit]:
        edits: list[Edit] = []
        for pattern, group in _KIND_POSITIONS:
            for m in matches_outside_strings(pattern, code, strings):
                sym = m.group(group).lower()
                if sym not in aliases:
                    continue
                if any(m.end() > start and m.start() < end for start, end, _ in edits):
                    continue  # overlaps an edit already queued
                repl = code[m.start() : m.start(group)] + f"{aliases[sym]}" + code[m.end(group) : m.end()]
                edits.append(Edit(m.start(), m.end(), repl))
        return edits

    return edit_code_lines(source, _kind_edits)


#: Intrinsic, or derived-type, declaration opener. Group 1 is the type keyword.
_TYPE_STMT_RE = re.compile(
    r"^\s*(INTEGER|REAL|DOUBLE\s*PRECISION|DOUBLE\s*COMPLEX|COMPLEX|LOGICAL|CHARACTER|TYPE(?=\s*\()|CLASS(?=\s*\())(?!\w)",
    re.IGNORECASE,
)
# Scoping units a declaration can be local to, besides modules and submodules.
_LOCAL_SCOPE_OPEN_RE = re.compile(
    r"^(?!\s*END)[\w\s()*=]*?\b(?:SUBROUTINE|FUNCTION)\s+[A-Za-z]\w*\s*(?:\(|BIND\b|RESULT\b|$)"
    r"|^\s*PROGRAM\s+[A-Za-z]\w*\s*$"
    r"|^\s*(?:[A-Za-z]\w*\s*:\s*)?BLOCK\s*$"
    r"|^\s*BLOCK\s*DATA\b"
    r"|^\s*TYPE\b(?!\s*\(|\s*IS\s*\()\s*(?:,[^:]*)?(?:::)?\s*[A-Za-z]\w*\s*(?:\([^)]*\))?\s*$",
    re.IGNORECASE,
)
_SUBMODULE_OPEN_RE = re.compile(r"^\s*SUBMODULE\s*\(\s*([A-Za-z]\w*)", re.IGNORECASE)
_UNIT_END_RE = re.compile(r"^\s*END\s*(?:MODULE|SUBMODULE|PROGRAM|TYPE|BLOCK)\b", re.IGNORECASE)


class IntegerScopes:
    """Which names are INTEGER scalars at the current statement: fed one statement at a time, it follows
    host association and the ``USE``-association of modules that appear earlier in the same source."""

    __slots__ = ("interface_depth", "modules", "stack")

    def __init__(self) -> None:
        self.modules: dict[str, dict[str, bool]] = {}
        self.stack: list[dict[str, bool]] = [{}]
        self.interface_depth = 0

    def is_integer(self, name: str) -> bool:
        name = name.lower()
        return next((scope[name] for scope in reversed(self.stack) if name in scope), False)

    def feed(self, stmt: str) -> None:
        # Interface bodies declare their own dummies, which no statement outside them sees.
        if _INTERFACE_OPEN_RE.match(stmt):
            self.interface_depth += 1
        elif _INTERFACE_END_RE.match(stmt):
            self.interface_depth -= 1
        elif self.interface_depth:
            return
        elif module := MODULE_OPEN_RE.match(stmt):
            self.stack.append(self.modules.setdefault(module.group(1).lower(), {}))
        elif submodule := _SUBMODULE_OPEN_RE.match(stmt):
            self.stack.append(dict(self.modules.get(submodule.group(1).lower(), {})))
        elif _LOCAL_SCOPE_OPEN_RE.match(stmt):
            self.stack.append({})
        elif _UNIT_END_RE.match(stmt) or PROC_END_ANY_RE.match(stmt):
            if len(self.stack) > 1:
                self.stack.pop()
        elif use := USE_RE.match(stmt):
            self._use(use.group(1).lower(), stmt[use.end() :].lower())
        elif decl := _TYPE_STMT_RE.match(stmt):
            self._declare(decl.group(1).upper(), stmt[decl.end() :])

    def _use(self, module: str, tail: str) -> None:
        exported = self.modules.get(module, {})
        only = re.match(r"\s*,\s*only\s*:", tail)
        if only is None:
            self.stack[-1].update(exported)
        for item in tail[only.end() if only else 0 :].split(","):
            local, arrow, remote = (part.strip() for part in item.partition("=>"))
            remote = remote if arrow else local
            if remote in exported and (only or arrow):
                self.stack[-1][local] = exported[remote]

    def _declare(self, type_keyword: str, tail: str) -> None:
        # Every parenthesised group becomes ``@``, so commas and ``::`` inside one do not count.
        while (flat := re.sub(r"\([^()]*\)", "@", tail)) != tail:
            tail = flat
        tail = re.sub(r"^\s*(?:@|\*\s*(?:\d+|@))", "", tail)
        attributes, colons, entities = tail.partition("::")
        if not colons:
            attributes, entities = "", tail
        scalar_type = type_keyword == "INTEGER" and "dimension" not in attributes.lower()
        for entity in entities.split(","):
            if name := re.match(r"\s*([A-Za-z]\w*)\s*(@)?", entity):
                self.stack[-1][name.group(1).lower()] = scalar_type and name.group(2) is None


def preprocess_fortran(source: str) -> str:
    """Rewrite ``IF (intvar)`` to ``IF (intvar /= 0)`` for names that are INTEGER scalars in the scope of the
    ``IF``: flang rejects a bare INTEGER condition. Comments and strings stay. Idempotent.

    :param source: Fortran source text.
    """
    scopes = IntegerScopes()
    continued = ""

    def _if_edits(code: str, strings: list[StringSpan]) -> list[Edit]:
        nonlocal continued
        blanked = _code_of(code).strip()
        if blanked and not blanked.startswith("#"):
            statement = continued + blanked.removeprefix("&")
            if statement.endswith("&"):
                continued = statement[:-1]
            else:
                continued = ""
                for part in statement.split(";"):
                    scopes.feed(part)
        return [
            Edit(m.end(2), m.end(2), " /= 0")
            for m in matches_outside_strings(_BARE_IF_RE, code, strings)
            if scopes.is_integer(m.group(2))
        ]

    return edit_code_lines(source, _if_edits)


# Modules flang supplies itself, so a ``USE`` of one is left untouched.
INTRINSIC_MODULE_NAMES = frozenset(
    {
        "iso_c_binding",
        "iso_fortran_env",
        "ieee_arithmetic",
        "ieee_exceptions",
        "ieee_features",
        "omp_lib",
        "omp_lib_kinds",
        "openacc",
        "mpi",
        "mpi_f08",
    }
)

#: ``use [[, intrinsic | non_intrinsic] ::] <name>``, matched on the code part of a line.
USE_RE = re.compile(r"^\s*use\b(?:\s*,\s*(?:non_)?intrinsic\s*::|\s*::|(?=\s))\s*([A-Za-z]\w*)", re.IGNORECASE)
#: ``module <name>`` opener, not ``module procedure``/``subroutine``/``function``. Code part of a line.
MODULE_OPEN_RE = re.compile(r"^\s*module\s+(?!procedure\b|subroutine\b|function\b)([A-Za-z]\w*)\s*$", re.IGNORECASE)
#: Words closing a block construct, derived type or program unit, never the ``<name>`` of ``END <name>``.
NON_PROC_END_WORDS = (
    "INTERFACE|IF|DO|SELECT|WHERE|FORALL|ASSOCIATE|BLOCK|CRITICAL|ENUM|TEAM|"
    "SUBMODULE|PROCEDURE|TYPE|CLASS|PROGRAM|BLOCKDATA"
)
#: ``END SUBROUTINE``/``END FUNCTION [name]``, or the pre-F2008 bare ``END`` / ``END <name>``.
PROC_END_ANY_RE = re.compile(
    r"^\s*END"
    r"(?:\s*(?:SUBROUTINE|FUNCTION)(?:\s+[A-Za-z]\w*)?"
    r"|\s+(?!(?:SUBROUTINE|FUNCTION|MODULE|" + NON_PROC_END_WORDS + r")\b)[A-Za-z]\w*)?"
    r"\s*$",
    re.IGNORECASE,
)
MODULE_END_STRICT_RE = re.compile(r"^\s*end\s+module(\s+[A-Za-z]\w*)?\s*$", re.IGNORECASE)
#: Bare ``END`` / ``END <name>`` with a non-keyword name (shared with :data:`PROC_END_ANY_RE`).
BARE_END_RE = re.compile(
    r"^\s*END(?:\s+((?!(?:SUBROUTINE|FUNCTION|MODULE|" + NON_PROC_END_WORDS + r")\b)[A-Za-z]\w*))?\s*$",
    re.IGNORECASE,
)


def is_module_end(code: str, modname: str) -> bool:
    """Whether ``code`` closes module ``modname``: ``END MODULE [name]``, ``END`` or ``END <modname>``."""
    if MODULE_END_STRICT_RE.match(code):
        return True
    m = BARE_END_RE.match(code)
    if m is None:
        return False
    return m.group(1) is None or m.group(1).lower() == modname


def _code_of(line: str) -> str:
    """Code part of one line with character literals blanked, so keyword scans skip their contents."""
    cut, strings = _scan_line(line)
    code = list(line[:cut])
    for s, e in strings:
        for i in range(s, min(e, cut)):
            code[i] = " "
    return "".join(code)


def scan_code_lines(source: str) -> Iterator[str]:
    """The code portion of each line of ``source`` (comments/strings blanked)."""
    for raw in source.splitlines():
        yield _code_of(raw)


#: cpp directive, comment or blank line carried with the next ``MODULE``: ICON's
#: ``#include "icon_definitions.inc"`` must survive extraction or its macros stay unexpanded.
_PREAMBLE_LINE_RE = re.compile(r"^\s*(?:#|!|$)")

_CPP_OPEN_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b", re.IGNORECASE)
_CPP_MID_RE = re.compile(r"^\s*#\s*(?:else|elif)\b", re.IGNORECASE)


def _balance_cpp(block: str) -> str:
    """Drop the cpp conditionals a block boundary split (a whole-module ``#ifdef``). Their content
    stays: the module was already build-selected."""
    lines = block.splitlines(keepends=True)
    open_idx: list = []
    drop: set = set()
    for i, ln in enumerate(lines):
        if _CPP_OPEN_RE.match(ln):
            open_idx.append(i)
        elif _CPP_ENDIF_RE.match(ln):
            if open_idx:
                open_idx.pop()
            else:
                drop.add(i)  # orphan #endif
        elif _CPP_MID_RE.match(ln) and not open_idx:
            drop.add(i)  # orphan #else / #elif
    drop.update(open_idx)  # unmatched #if openers
    if not drop:
        return block
    return "".join(ln for i, ln in enumerate(lines) if i not in drop)


class ModuleBlock(NamedTuple):
    name: str
    text: str


def _module_blocks(text: str) -> Iterator[ModuleBlock]:
    """One block per top-level ``module`` of ``text``, with its contiguous preamble (see
    :data:`_PREAMBLE_LINE_RE`)."""
    lines = text.splitlines(keepends=True)
    codes = list(scan_code_lines(text))
    n = len(lines)
    i = 0
    last_end = 0  # next-after the previous module's END MODULE (or 0)
    while i < n:
        m = MODULE_OPEN_RE.match(codes[i])
        if not m:
            i += 1
            continue
        name = m.group(1).lower()
        start = i
        while start > last_end and _PREAMBLE_LINE_RE.match(lines[start - 1]):
            start -= 1
        i += 1
        depth = 0
        in_iface = 0
        while i < n:
            c = codes[i]
            if _INTERFACE_OPEN_RE.match(c):
                in_iface += 1
            elif _INTERFACE_END_RE.match(c):
                in_iface = max(0, in_iface - 1)
            elif in_iface == 0 and PROC_OPEN_RE.match(c):
                depth += 1
            elif in_iface == 0 and depth > 0 and PROC_END_ANY_RE.match(c):
                depth -= 1
            elif depth == 0 and is_module_end(c, name):
                break
            i += 1
        end = min(i, n - 1)
        yield ModuleBlock(name, _balance_cpp("".join(lines[start : end + 1])))
        last_end = end + 1
        i = end + 1


def _used_modules(text: str) -> list:
    """Lowercased non-intrinsic modules ``USE``-d in ``text``, in order, without duplicates."""
    seen, out = set(), []
    for code in scan_code_lines(text):
        m = USE_RE.match(code)
        if not m:
            continue
        nm = m.group(1).lower()
        if nm in INTRINSIC_MODULE_NAMES or nm in seen:
            continue
        seen.add(nm)
        out.append(nm)
    return out


_PARENS = r"\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
_PROC_PREFIX = (
    r"(?:recursive|non_recursive|pure|impure|elemental|module"
    r"|(?:integer|real|complex|logical|character|type|class|double\s*precision|double\s*complex)"
    r"(?:\s*\*\s*(?:\d+|" + _PARENS + r"))?(?:\s*" + _PARENS + r")?)"
)
#: ``SUBROUTINE``/``FUNCTION`` opener, capturing the name.
PROC_OPEN_RE = re.compile(
    r"^\s*(?:" + _PROC_PREFIX + r"\s*)*(?:subroutine|function)\s+([A-Za-z]\w*)",
    re.IGNORECASE,
)

_NAMED_PROC_END_RE = re.compile(r"^\s*END\s+(SUBROUTINE|FUNCTION)\b", re.IGNORECASE)

#: A ``CONTAINS`` line opening a scope's internal-subprogram part.
_CONTAINS_RE = re.compile(r"^\s*CONTAINS\b", re.IGNORECASE)

#: Nested procedure declarations of an ``INTERFACE`` block are spec, not body.
_INTERFACE_OPEN_RE = re.compile(r"^\s*(?:ABSTRACT\s+)?INTERFACE\b", re.IGNORECASE)
_INTERFACE_END_RE = re.compile(r"^\s*END\s*INTERFACE\b", re.IGNORECASE)

#: Statement legal before a procedure's first executable one. A leading ``&`` keeps continuations.
_SPEC_LINE_RE = re.compile(
    r"^\s*(?:&|USE\b|IMPLICIT\b|INTEGER\b|REAL\b|DOUBLE\s+PRECISION\b|COMPLEX\b|LOGICAL\b|"
    r"CHARACTER\b|TYPE\b|CLASS\b|PROCEDURE\b|INTERFACE\b|END\s+INTERFACE\b|END\s+TYPE\b|"
    r"MODULE\s+PROCEDURE\b|PARAMETER\b|DIMENSION\b|ALLOCATABLE\b|POINTER\b|TARGET\b|"
    r"INTENT\b|OPTIONAL\b|SAVE\b|EXTERNAL\b|INTRINSIC\b|COMMON\b|DATA\b|NAMELIST\b|"
    r"IMPORT\b|VALUE\b|VOLATILE\b|ASYNCHRONOUS\b|SEQUENCE\b|GENERIC\b|ENUM\b|ENUMERATOR\b|"
    r"EQUIVALENCE\b|BIND\b|CONTIGUOUS\b)",
    re.IGNORECASE,
)


#: ``interface <generic>``. Operators and assignment have no name a user can register.
_GENERIC_INTERFACE_RE = re.compile(r"^\s*interface\s+([A-Za-z]\w*)\s*$", re.IGNORECASE)
_SPECIFIC_LIST_RE = re.compile(r"^\s*(?:module\s+)?procedure\b\s*(?:::)?(.*)$", re.IGNORECASE)
#: ``generic [, access] :: <name> => <binding>, ...`` of a derived type.
_GENERIC_BINDING_RE = re.compile(r"^\s*generic\b[^:]*::\s*([A-Za-z]\w*)\s*=>(.*)$", re.IGNORECASE)
#: ``procedure [(iface)] [, attr] :: <binding> [=> <procedure>], ...`` of a derived type.
_TYPE_BINDING_RE = re.compile(r"^\s*procedure\b\s*(?:\([^)]*\))?([^:]*)::(.*)$", re.IGNORECASE)


def _statements(source: str) -> Iterator[str]:
    """The statements of ``source``: continuations joined, ``;`` split, comments, strings and cpp lines dropped."""
    continued = ""
    for code in scan_code_lines(source):
        code = code.strip()
        if not code or code.startswith("#"):
            continue
        statement = continued + code.removeprefix("&")
        if statement.endswith("&"):
            continued = statement[:-1]
            continue
        continued = ""
        yield from statement.split(";")


def _listed_names(listing: str) -> list[str]:
    return [name for item in listing.split(",") if (name := item.strip().lower())]


def with_generic_specifics(source: str, names: Iterable[str]) -> set[str]:
    """The lower-cased ``names`` plus the specifics ``source`` declares for every generic among them, through a
    generic ``INTERFACE`` or a type-bound ``GENERIC`` (``sync_patch_array`` -> ``sync_patch_array_3d_dp``)."""
    targets = {n.lower() for n in names}
    specifics: dict[str, set[str]] = {}
    bound_generics: dict[str, set[str]] = {}
    bound_procedures: dict[str, set[str]] = {}
    generic: str | None = None
    for stmt in _statements(source):
        if m := _GENERIC_INTERFACE_RE.match(stmt):
            generic = m.group(1).lower()
        elif _INTERFACE_END_RE.match(stmt):
            generic = None
        elif generic is not None:
            if m := _SPECIFIC_LIST_RE.match(stmt):
                specifics.setdefault(generic, set()).update(_listed_names(m.group(1)))
            elif m := PROC_OPEN_RE.match(stmt):
                specifics.setdefault(generic, set()).add(m.group(1).lower())
        elif m := _GENERIC_BINDING_RE.match(stmt):
            bound_generics.setdefault(m.group(1).lower(), set()).update(_listed_names(m.group(2)))
        elif (m := _TYPE_BINDING_RE.match(stmt)) and "deferred" not in m.group(1).lower():
            for item in _listed_names(m.group(2)):
                binding, arrow, procedure = (part.strip() for part in item.partition("=>"))
                bound_procedures.setdefault(binding, set()).add(procedure if arrow else binding)
    found = set(targets)
    for name in targets:
        found |= specifics.get(name, set())
        for binding in bound_generics.get(name, set()):
            found |= bound_procedures.get(binding, set())
    return found


#: Directives that survive in a dropped body: they keep the conditionals balanced and the macros defined.
_STUB_KEPT_DIRECTIVES = frozenset({"if", "ifdef", "ifndef", "elif", "else", "endif", "define", "undef"})


def _cpp_directives(lines: Sequence[str]) -> list[str | None]:
    """Per line, the cpp directive it belongs to (backslash continuations included), else ``None``."""
    out: list[str | None] = []
    current: str | None = None
    for line in lines:
        if current is None and (m := re.match(r"\s*#\s*(\w*)", line)):
            current = m.group(1)
        out.append(current)
        if not line.rstrip().endswith("\\"):
            current = None
    return out


def _stub_procedure_bodies(text: str, names: Iterable[str]) -> str:
    """Empty the executable body of every procedure in ``names`` and of the specifics of a generic among them,
    keeping opener, spec part and ``END`` so call sites stay legal and halo/MPI/I/O internals never enter the TU."""
    targets = with_generic_specifics(text, names)
    if not targets:
        return text

    lines = text.splitlines(keepends=True)
    codes = list(scan_code_lines(text))
    directives = _cpp_directives(lines)
    out: list = []
    i, n = 0, len(lines)
    while i < n:
        m = PROC_OPEN_RE.match(codes[i])
        if not m or m.group(1).lower() not in targets:
            out.append(lines[i])
            i += 1
            continue
        out.append(lines[i])
        continued = codes[i].rstrip().endswith("&")
        i += 1
        while i < n:
            c = codes[i]
            if directives[i] is not None:
                out.append(lines[i])
                i += 1
                continue
            if _INTERFACE_OPEN_RE.match(c):
                depth_if = 0
                while i < n:
                    ci = codes[i]
                    out.append(lines[i])
                    i += 1
                    if _INTERFACE_OPEN_RE.match(ci):
                        depth_if += 1
                    elif _INTERFACE_END_RE.match(ci):
                        depth_if -= 1
                        if depth_if == 0:
                            break
                continue
            if c.strip():
                if not continued:
                    if PROC_END_ANY_RE.match(c) or _CONTAINS_RE.match(c) or PROC_OPEN_RE.match(c):
                        break
                    if not _SPEC_LINE_RE.match(c):
                        break  # first executable statement
                continued = c.rstrip().endswith("&")
            out.append(lines[i])
            i += 1
        # Drop the body, keep the matching END (not an internal subprogram's).
        depth = 1
        while i < n:
            c = codes[i]
            if directives[i] in _STUB_KEPT_DIRECTIVES:
                out.append(lines[i])
            if PROC_OPEN_RE.match(c):
                depth += 1
            elif PROC_END_ANY_RE.match(c):
                depth -= 1
                if depth == 0:
                    out.append(lines[i])
                    i += 1
                    break
            i += 1
    return "".join(out)


#: Suffixes of the files a module search reads.
SOURCE_SUFFIXES = (".f90", ".F90", ".incf")
#: Suffix of a translation unit the bridge writes: a later build into the same directory must not read it.
GENERATED_TU_SUFFIX = ".dace_tu.F90"


def _fortran_files(path: str | Path) -> list[Path]:
    """``path`` itself if it is a file, else every Fortran source below it that the bridge did not write."""
    path = Path(path)
    if path.is_file():
        return [path]
    found = [f for suffix in SOURCE_SUFFIXES for f in path.rglob(f"*{suffix}")]
    return sorted(f for f in found if not f.name.endswith(GENERATED_TU_SUFFIX))


def read_sources(search_dirs: Sequence[str | Path]) -> Iterator[tuple[Path, str]]:
    """``(path, text)`` of every readable Fortran source under ``search_dirs``."""
    for d in search_dirs:
        for f in _fortran_files(d):
            try:
                text = f.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            yield f, text


def merge_used_modules(
    source: str,
    *,
    search_dirs: Sequence[str | Path] = (),
    external_functions: Iterable[ExternalFunction] = (),
    do_not_emit: Iterable[str] = (),
) -> str:
    """Splice every ``USE``-d module's source (transitively, dependencies first) in front of ``source``.

    Pass-through when nothing external resolves, and idempotent.

    :param source: Fortran source text.
    :param search_dirs: directories or files holding module sources.
    :param external_functions: procedures kept as EMITted external calls. Their bodies are stubbed empty.
    :param do_not_emit: procedures whose calls are DROPped. Their bodies are stubbed empty.
    """
    from dace_fortran.external_functions import dont_inline_names, validate_registry

    validate_registry(external_functions, do_not_emit)
    dont_inline = dont_inline_names(external_functions, do_not_emit)

    in_source = {nm for nm, _ in _module_blocks(source)}
    index: dict = {}
    for _, txt in read_sources(search_dirs):
        for nm, blk in _module_blocks(txt):
            if nm not in in_source:
                index.setdefault(nm, blk)

    # Post-order DFS (dependencies first). A ``USE`` cycle's back-edge is silently dropped.
    order: list = []
    placed = set(in_source)
    stack = [(nm, False) for nm in reversed(_used_modules(source))]
    while stack:
        nm, expanded = stack.pop()
        if nm in placed or nm not in index:
            continue
        if expanded:
            placed.add(nm)
            order.append(index[nm])
            continue
        stack.append((nm, True))
        for dep in reversed(_used_modules(index[nm])):
            if dep not in placed and dep in index:
                stack.append((dep, False))

    if not order:
        return _stub_procedure_bodies(source, dont_inline) if dont_inline else source
    # A block whose last line lacks ``\n`` must not glue onto the next ``MODULE``.
    parts = []
    for blk in order:
        parts.append(blk)
        if not blk.endswith("\n"):
            parts.append("\n")
    parts.append("\n")
    parts.append(source)
    merged = "".join(parts)
    return _stub_procedure_bodies(merged, dont_inline) if dont_inline else merged


# ``EXTERNAL`` declaration. ``names`` is the raw comma-separated list.
_EXTERNAL_DECL_RE = re.compile(
    r"^(?P<indent>\s*)EXTERNAL\s*(?:::\s*)?(?P<names>[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*$",
    re.IGNORECASE,
)


def _index_procedures_in_modules(search_dirs: Sequence[str | Path]) -> dict[str, str]:
    """``{procedure: module}`` (lowercased) for every procedure declared in a module under ``search_dirs``."""
    index: dict = {}
    for _, txt in read_sources(search_dirs):
        for mod_name, blk in _module_blocks(txt):
            for code in scan_code_lines(blk):
                m = PROC_OPEN_RE.match(code)
                if m:
                    index.setdefault(m.group(1).lower(), mod_name)
    return index


# Attribute-less type declaration, the shape of the ``REAL(8) :: dscale`` companion of
# ``EXTERNAL dscale``: flang rejects it once ``dscale`` is USE-associated.
_FUNC_RESULT_TYPE_DECL_RE = re.compile(
    r"^\s*(?P<type>(?:REAL|INTEGER|LOGICAL|COMPLEX|DOUBLE\s+PRECISION)"
    r"(?:\s*\(\s*[^)]*\s*\))?)\s*"
    r"(?:::\s*)?"
    r"(?P<names>[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*$",
    re.IGNORECASE,
)


_DECL_ATTRIBUTE_RE = re.compile(
    r"\b(intent|parameter|dimension|allocatable|pointer|target|save|optional|public|private|value)\b", re.IGNORECASE
)


class ProcScope(NamedTuple):
    start: int
    end: int
    name: str


def _procedure_scopes(lines: Sequence[str]) -> list[ProcScope]:
    """Line ranges of the procedures in ``lines``: each runs from its opener to the next opener or its ``END``."""
    scopes: list[ProcScope] = []
    opener: tuple[int, str] | None = None
    for i, raw in enumerate(lines):
        code = _code_of(raw)
        match = PROC_OPEN_RE.match(code)
        if match:
            if opener is not None:
                scopes.append(ProcScope(opener[0], i, opener[1]))
            opener = (i, match.group(1).lower())
        elif opener is not None and _NAMED_PROC_END_RE.match(code):
            scopes.append(ProcScope(opener[0], i + 1, opener[1]))
            opener = None
    if opener is not None:
        scopes.append(ProcScope(opener[0], len(lines), opener[1]))
    return scopes


def _scope_already_uses(scope_lines: Iterable[str], mod_name: str) -> bool:
    """Whether ``scope_lines`` already has a ``USE <mod_name>``."""
    target = mod_name.lower()
    for raw in scope_lines:
        m = USE_RE.match(_code_of(raw))
        if m and m.group(1).lower() == target:
            return True
    return False


def _statement_end(lines: Sequence[str], start: int) -> int:
    """Index of the line after the free-form statement that opens on line ``start``, continuation lines included."""
    for i in range(start, len(lines)):
        code = _code_of(lines[i]).strip()
        # Comment, blank and cpp lines may stand between the lines of one statement.
        if code and not code.startswith("#") and not code.endswith("&"):
            return i + 1
    return len(lines)


def replace_external_with_modules(source: str, *, search_dirs: Sequence[str | Path] = ()) -> str:
    """Replace ``EXTERNAL <name>, ...`` with ``USE <module>, ONLY: ...`` for procedures defined in a module
    under ``search_dirs``: an implicit-interface call loses type and shape information in the bridge.

    An ``EXTERNAL`` line with any unresolved name stays verbatim, since that means a source file is
    missing. Idempotent.

    :param source: Fortran source text.
    :param search_dirs: directories or files holding module sources.
    """
    if not search_dirs:
        return source
    index = _index_procedures_in_modules(search_dirs)
    if not index:
        return source

    lines = source.splitlines(keepends=True)

    delete_idx: set[int] = set()
    insert_at_idx: dict = {}  # line index -> synthesised USE lines
    for opener_idx, end_idx, _ in _procedure_scopes(lines):
        scope_lines = lines[opener_idx:end_idx]
        per_mod_names: dict = {}
        resolved: set = set()
        for li, raw in enumerate(scope_lines, start=opener_idx):
            m = _EXTERNAL_DECL_RE.match(_code_of(raw))
            if not m:
                continue
            names = [n.strip() for n in m.group("names").split(",")]
            if any(n.lower() not in index for n in names):
                continue
            for n in names:
                per_mod_names.setdefault(index[n.lower()], []).append(n)
                resolved.add(n.lower())
            delete_idx.add(li)
        if not per_mod_names:
            continue
        # Drop result declarations naming only resolved externals. A mixed line stays.
        for li, raw in enumerate(scope_lines, start=opener_idx):
            code = _code_of(raw)
            if _DECL_ATTRIBUTE_RE.search(code):
                continue
            m = _FUNC_RESULT_TYPE_DECL_RE.match(code)
            if m and all(n.strip().lower() in resolved for n in m.group("names").split(",")):
                delete_idx.add(li)
        opener = lines[opener_idx]
        indent = opener[: len(opener) - len(opener.lstrip())] + "  "
        synth_use_lines = [
            f"{indent}USE {mod}, ONLY: {', '.join(names)}\n"
            for mod, names in per_mod_names.items()
            if not _scope_already_uses(scope_lines, mod)
        ]
        if synth_use_lines:
            insert_at_idx[_statement_end(lines, opener_idx)] = synth_use_lines

    if not delete_idx and not insert_at_idx:
        return source

    out = []
    for i, raw in enumerate(lines):
        if i in insert_at_idx:
            out.extend(insert_at_idx[i])
        if i in delete_idx:
            continue
        out.append(raw)
    return "".join(out)


# ``CHARACTER[(...)], INTENT(IN) ::`` dummy, a candidate string enum.
_CHARACTER_INTENT_IN_RE = re.compile(
    r"^(?P<lead>\s*)CHARACTER(?:\s*\(\s*[^)]+\s*\))?\s*"
    r",\s*INTENT\s*\(\s*IN\s*\)\s*"
    r"::\s*(?P<names>[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*$",
    re.IGNORECASE,
)


def _line_clip_comment(raw: str) -> str:
    """``raw`` up to its comment. Unlike :func:`_code_of`, string contents stay."""
    cut, _ = _scan_line(raw)
    return raw[:cut]


_CASE_LITERAL_RE = re.compile(r"^(\s*CASE\s*\(\s*)['\"]([^'\"]*)['\"](\s*\))", re.IGNORECASE)
_END_SELECT_RE = re.compile(r"^\s*END\s+SELECT\b", re.IGNORECASE)


class EnumPatterns(NamedTuple):
    var_eq: re.Pattern[str]  # ``var == 'lit'``: group 1 = up to the literal, group 2 = literal
    eq_var: re.Pattern[str]  # ``'lit' == var``: group 1 = literal, group 2 = the rest
    select: re.Pattern[str]  # ``SELECT CASE (var)``


def _enum_patterns(var: str) -> EnumPatterns:
    name = re.escape(var)
    return EnumPatterns(
        re.compile(rf"(\b{name}\b\s*(?:==|\.EQ\.)\s*)['\"]([^'\"]*)['\"]", re.IGNORECASE),
        re.compile(rf"['\"]([^'\"]*)['\"](\s*(?:==|\.EQ\.)\s*\b{name}\b)", re.IGNORECASE),
        re.compile(rf"^\s*SELECT\s+CASE\s*\(\s*{name}\s*\)", re.IGNORECASE),
    )


def _scan_string_enum_uses(scope_body: str, var: str) -> dict:
    """``{lowercase_literal: int}`` over the literals ``var`` is compared with in ``scope_body``,
    numbered in order of first appearance (comparisons first, then ``CASE`` labels)."""
    patterns = _enum_patterns(var)
    mapping: dict = {}
    codes = [_line_clip_comment(line) for line in scope_body.splitlines()]
    for code in codes:
        for m in patterns.var_eq.finditer(code):
            mapping.setdefault(m.group(2).lower(), len(mapping))
        for m in patterns.eq_var.finditer(code):
            mapping.setdefault(m.group(1).lower(), len(mapping))

    in_block = False
    for code in codes:
        if not in_block:
            in_block = bool(patterns.select.match(code))
        elif _END_SELECT_RE.match(code):
            in_block = False
        elif cm := _CASE_LITERAL_RE.match(code):
            mapping.setdefault(cm.group(2).lower(), len(mapping))
    return mapping


def rewrite_string_enum_to_integer(source: str) -> tuple:
    """Turn ``CHARACTER, INTENT(IN)`` dummies used as enum switches into ``INTEGER`` ones (QE's
    ``addusxx_g`` ``flag``).

    Only single-name declarations and bare ``SELECT CASE (var)``. Call sites are not rewritten: the
    bindings layer converts the string at the SDFG boundary. Idempotent.

    :param source: Fortran source text.
    :returns: ``(rewritten_source, {proc: {arg: {literal_lower: int}}})``.
    """
    lines = source.splitlines(keepends=True)

    enum_maps: dict = {}
    new_lines: dict = {}  # line index -> replacement

    for opener_idx, end_idx, proc_name in _procedure_scopes(lines):
        scope_lines = lines[opener_idx:end_idx]
        scope_body = "".join(scope_lines)

        decl_targets: list = []  # (line_idx, var_name, lead_indent)
        for li, raw in enumerate(scope_lines, start=opener_idx):
            m = _CHARACTER_INTENT_IN_RE.match(_code_of(raw))
            if not m:
                continue
            names = [n.strip() for n in m.group("names").split(",")]
            if len(names) != 1:
                continue  # mixed-decl line
            decl_targets.append((li, names[0], m.group("lead")))

        for li, var, lead in decl_targets:
            mapping = _scan_string_enum_uses(scope_body, var)
            if not mapping:
                continue

            enum_maps.setdefault(proc_name, {})[var] = dict(mapping)
            new_lines[li] = f"{lead}INTEGER, INTENT(IN) :: {var}\n"
            patterns = _enum_patterns(var)

            def _replace_var_eq(m: re.Match[str]) -> str:
                key = m.group(2).lower()
                return f"{m.group(1)}{mapping[key]}" if key in mapping else m.group(0)

            def _replace_eq_var(m: re.Match[str]) -> str:
                key = m.group(1).lower()
                return f"{mapping[key]}{m.group(2)}" if key in mapping else m.group(0)

            in_block = False
            for lj, raw in enumerate(scope_lines, start=opener_idx):
                if lj == li:
                    continue  # already rewritten above
                clipped = _line_clip_comment(raw)
                if not clipped.strip():
                    continue

                if not in_block and patterns.select.match(clipped):
                    in_block = True
                elif in_block and _END_SELECT_RE.match(clipped):
                    in_block = False

                new_line = raw
                cm = _CASE_LITERAL_RE.match(clipped) if in_block else None
                if cm and cm.group(2).lower() in mapping:
                    # Keeps the trailing comment past the match.
                    new_line = cm.group(1) + str(mapping[cm.group(2).lower()]) + cm.group(3) + raw[cm.end() :]
                new_line = patterns.var_eq.sub(_replace_var_eq, new_line)
                new_line = patterns.eq_var.sub(_replace_eq_var, new_line)

                if new_line != raw:
                    new_lines[lj] = new_line

    if not enum_maps:
        return source, {}
    return "".join(new_lines.get(i, raw) for i, raw in enumerate(lines)), enum_maps


def fparser_merge(
    source: str,
    *,
    search_dirs: Sequence[str | Path] = (),
    entry: str | None = None,
    external_names: Iterable[str] = (),
    keep_acc_directives: bool = False,
) -> str:
    """Single-TU merge through the fparser inliner (the regex :func:`merge_used_modules` stays default).

    :param source: Fortran source text.
    :param search_dirs: directories or files holding module sources.
    :param entry: restricts pruning to its USE-closure, ``None`` keeps every top-level subprogram.
    :param external_names: procedures stubbed empty so their internals never enter the TU.
    :param keep_acc_directives: carry ``!$acc`` lines through the merge.
    """
    from dace_fortran.fparser_inliner import (
        decode_acc_directives,
        encode_acc_directives,
        inline_to_ast,
        strip_builtin_stub_modules,
    )

    src_map: dict[str, str] = {}
    for f, text in read_sources(search_dirs):
        src_map.setdefault(str(f), text)
    # A multi-file build already stages the root file: injecting it twice duplicates every procedure.
    if not any(txt == source for txt in src_map.values()):
        src_map["__entry__.f90"] = source
    # fparser requires every USE-d module, hence the intrinsic stubs, stripped again below so flang uses
    # its own. ``optimize=False``: flang/the bridge constant-fold, and the optimizer is fragile on
    # inlined calls.
    acc_table = None
    if keep_acc_directives:
        src_map, acc_table = encode_acc_directives(src_map)
    ast = inline_to_ast(src_map, entry, include_builtins=True, optimize=False, do_not_emit=external_names)
    ast = strip_builtin_stub_modules(ast)
    text = ast.tofortran()
    if acc_table is not None:
        text = decode_acc_directives(text, acc_table)
    return text


def preprocess_fortran_source(
    source: str,
    *,
    search_dirs: Sequence[str | Path] = (),
    merge: bool = True,
    merge_engine: MergeEngine = MergeEngine.REGEX,
    merge_entry: str | None = None,
    external_names: Iterable[str] = (),
    if_intvar: bool = False,
    kind_map: dict | None = None,
    kind_passthrough: bool = False,
    keep_acc_directives: bool = False,
) -> str:
    """All source preprocessing before flang, in this order: module merge, OpenMP/ACC stripping, kind
    normalisation, then the opt-in ``IF (intvar)`` rewrite.

    :param source: Fortran source text.
    :param search_dirs: directories or files holding module sources.
    :param merge: splice ``USE``-d modules into one TU.
    :param merge_engine: regex splicer or :func:`fparser_merge`.
    :param merge_entry: pruning entry, fparser engine only.
    :param external_names: procedures stubbed empty by either merge engine.
    :param if_intvar: apply :func:`preprocess_fortran`.
    :param kind_map: see :func:`normalize_kind_parameters`.
    :param kind_passthrough: skip kind normalisation.
    :param keep_acc_directives: fparser engine only: keep ``!$acc`` in the merged text for bindings-side
        readers. The stripping step still removes every sentinel from the flang-bound text.
    """
    if merge:
        if merge_engine is MergeEngine.FPARSER:
            source = fparser_merge(
                source,
                search_dirs=search_dirs,
                entry=merge_entry,
                external_names=external_names,
                keep_acc_directives=keep_acc_directives,
            )
        elif merge_engine is MergeEngine.REGEX:
            source = merge_used_modules(source, search_dirs=search_dirs, do_not_emit=external_names)
        else:
            raise ValueError(f"merge_engine must be a MergeEngine, got {merge_engine!r}")
    source = strip_openmp_directives(source)
    source = normalize_kind_parameters(source, kind_map=kind_map, passthrough=kind_passthrough)
    if if_intvar:
        source = preprocess_fortran(source)
    return source
