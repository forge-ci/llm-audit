"""Edge-only JSON wire decoding helpers.

All untyped JSON objects from transcript JSONL, report JSONL, and health state
files are validated into frozen domain dataclasses through :class:`WireMap` at
the boundary so no internal code handles untyped dictionaries.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class WireMap:
    """Read-only typed accessor over a single JSON object at an edge parser."""

    _data: Mapping[str, JsonValue]

    def has(self, key: str) -> bool:
        return key in self._data

    def raw(self, key: str) -> JsonValue:
        return self._data.get(key)

    def text(self, key: str, default: str = "") -> str:
        value = self._data.get(key)
        return value if isinstance(value, str) else default

    def coerce_text(self, key: str, default: str = "") -> str:
        value = self._data.get(key)
        if value is None or value == "":
            return default
        return str(value)

    def optional_text(self, key: str) -> str | None:
        value = self._data.get(key)
        return value if isinstance(value, str) else None

    def integer(self, key: str, default: int = 0) -> int:
        value = self._data.get(key)
        if isinstance(value, bool):
            return int(value)
        return int(value) if isinstance(value, int | float) else default

    def number(self, key: str) -> float | None:
        value = self._data.get(key)
        if isinstance(value, bool):
            return None
        return float(value) if isinstance(value, int | float) else None

    def flag(self, key: str) -> bool:
        return bool(self._data.get(key))

    def child(self, key: str) -> WireMap | None:
        value = self._data.get(key)
        return WireMap(value) if isinstance(value, Mapping) else None

    def items(self, key: str) -> list[JsonValue]:
        value = self._data.get(key)
        return list(value) if isinstance(value, list) else []

    def child_list(self, key: str) -> list[WireMap]:
        value = self._data.get(key)
        if not isinstance(value, list):
            return []
        return [WireMap(item) for item in value if isinstance(item, Mapping)]

    def str_list(self, key: str) -> tuple[str, ...]:
        value = self._data.get(key)
        if not isinstance(value, list):
            return ()
        return tuple(item for item in value if isinstance(item, str))

    def int_map(self, key: str) -> dict[str, int]:
        value = self._data.get(key)
        if not isinstance(value, Mapping):
            return {}
        return {
            str(k): int(v)
            for k, v in value.items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        }

    def child_map(self, key: str) -> dict[str, WireMap]:
        value = self._data.get(key)
        if not isinstance(value, Mapping):
            return {}
        return {str(k): WireMap(v) for k, v in value.items() if isinstance(v, Mapping)}


def parse_json_object(text: str) -> WireMap | None:
    """Parse one JSON object string into a :class:`WireMap`, or ``None``."""
    try:
        loaded: JsonValue = json.loads(text)
    except ValueError:
        return None
    if not isinstance(loaded, dict):
        return None
    return WireMap(loaded)


__all__ = ["JsonValue", "WireMap", "parse_json_object"]
