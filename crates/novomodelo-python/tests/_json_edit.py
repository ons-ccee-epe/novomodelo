"""Read-modify-write of a UTF-8 JSON file, shared by the test modules."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import Any


def edit_json(path: pathlib.Path, edit: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    edit(value)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
