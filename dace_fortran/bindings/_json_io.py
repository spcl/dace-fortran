# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""JSON round-trip for ``to_dict``/``from_dict`` dataclasses (one implementation, not one per class)."""

from __future__ import annotations

import json
from typing import Self


class JsonRoundTrip:
    """``to_json``/``from_json`` in terms of the subclass's ``to_dict``/``from_dict``."""

    def to_json(self, path: str) -> None:
        """Write this object to ``path`` as indented JSON."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)  # type: ignore[attr-defined]

    @classmethod
    def from_json(cls, path: str) -> Self:
        """Load an object previously written by :meth:`to_json`."""
        with open(path) as fh:
            return cls.from_dict(json.load(fh))  # type: ignore[attr-defined]
