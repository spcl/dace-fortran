# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No class assigns an attribute that its ``__slots__`` do not name. Python raises only when the assignment runs."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "dace_fortran"


def _slots(node: ast.ClassDef) -> set[str] | None:
    for stmt in node.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__slots__" for t in stmt.targets):
            return {c.value for c in ast.walk(stmt.value) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return None


def _undeclared(tree: ast.Module) -> list[str]:
    """``Class.attribute`` for each such assignment, in the classes without a base."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.bases or (slots := _slots(node)) is None:
            continue
        setters = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
        stored = [n for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)]
        own = [n.attr for n in stored if isinstance(n.value, ast.Name) and n.value.id == "self"]
        found += [f"{node.name}.{name}" for name in own if name not in slots | setters]
    return found


def test_every_assigned_attribute_has_a_slot() -> None:
    found = {str(p.relative_to(PACKAGE)): _undeclared(ast.parse(p.read_text())) for p in PACKAGE.rglob("*.py")}
    assert {path: names for path, names in found.items() if names} == {}


def test_an_undeclared_attribute_is_found() -> None:
    source = 'class A:\n    __slots__ = ("x",)\n    def f(self):\n        self.x = 1\n        self.y = 2\n'
    assert _undeclared(ast.parse(source)) == ["A.y"]
