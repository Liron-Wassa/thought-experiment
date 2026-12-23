"""Serialise typed result models to strict JSON (no NaN/Infinity)."""

import json
import math
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import cast

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


def to_jsonable(value: object) -> JsonValue:
    """Recursively convert dataclasses, enums, paths, sequences and scalars to JSON values."""
    if isinstance(value, Enum):  # before str/int: StrEnum members are also str
        return to_jsonable(value.value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be written to JSON: {value}")
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, list | tuple):
        items = cast(list[object] | tuple[object, ...], value)
        return [to_jsonable(item) for item in items]
    raise TypeError(f"Cannot serialise {type(value).__name__} to JSON.")


def write_json(value: object, path: Path) -> None:
    """Write ``value`` as indented, strict JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(value), indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
