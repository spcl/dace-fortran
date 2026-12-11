# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared serde helpers for the binding-side snapshot types.

Covers the two chores every frozen dataclass here repeats: tuple<->list
conversion of its fields (JSON has no tuples) and indented-JSON file
round-trips.  Field lists, nested-object mappings, and enum conversions
stay explicit at each call site -- these helpers only move the
mechanical parts.
"""

from __future__ import annotations

import json
from typing import Any


def tuples_to_lists(d: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Convert tuple-valued entries of ``d`` to lists, in place; returns ``d``."""
    for name in fields:
        d[name] = list(d[name])
    return d


def lists_to_tuples(d: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Convert list-valued entries of ``d`` back to tuples, in place.

    Missing keys become ``()`` so ``from_dict`` tolerates older payloads
    that predate a field; returns ``d``.
    """
    for name in fields:
        d[name] = tuple(d.get(name, []))
    return d


def dump_json(payload: dict[str, Any], path: str) -> None:
    """Write ``payload`` to ``path`` as indented JSON."""
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def load_json(path: str) -> dict[str, Any]:
    """Load a JSON object previously written by :func:`dump_json`."""
    with open(path) as fh:
        return json.load(fh)
