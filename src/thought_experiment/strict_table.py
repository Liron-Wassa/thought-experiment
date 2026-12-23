"""Strictly typed accessor over parsed TOML/JSON objects.

Rejects wrong types, and (via :meth:`finish`) unknown keys. Besides optional-with-default getters
(used for config files) it offers ``require_*`` / ``nullable_*`` getters for formats where every
key must be present and a missing value must be written explicitly as ``null`` (experiment
metadata).
"""

from typing import NoReturn, cast


class StrictTable:
    def __init__(self, data: dict[str, object], where: str, error: type[ValueError]) -> None:
        self._data = data
        self._where = where
        self._error = error
        self._used: set[str] = set()

    @classmethod
    def from_object(cls, value: object, where: str, error: type[ValueError]) -> "StrictTable":
        if not isinstance(value, dict):
            raise error(f"[{where}] must be an object/table.")
        return cls(cast(dict[str, object], value), where, error)

    def _fail(self, message: str) -> NoReturn:
        raise self._error(f"[{self._where}] {message}")

    def has(self, key: str) -> bool:
        return key in self._data

    def _take(self, key: str) -> object | None:
        self._used.add(key)
        return self._data.get(key)

    def _require(self, key: str) -> object | None:
        if key not in self._data:
            self._fail(f"missing required key {key!r} (write null if the value is unknown).")
        return self._take(key)

    # --- optional keys with defaults (config files) -------------------------------------

    def get_float(self, key: str, default: float) -> float:
        value = self._take(key)
        if value is None:
            return default
        return self._as_float(key, value)

    def get_opt_float(self, key: str, default: float | None) -> float | None:
        return default if not self.has(key) else self.get_float(key, 0.0)

    def get_int(self, key: str, default: int) -> int:
        value = self._take(key)
        if value is None:
            return default
        return self._as_int(key, value)

    def get_str(self, key: str, default: str) -> str:
        value = self._take(key)
        if value is None:
            return default
        return self._as_str(key, value)

    def sub(self, key: str) -> "StrictTable | None":
        value = self._take(key)
        if value is None:
            return None
        if not isinstance(value, dict):
            self._fail(f"{key} must be a table.")
        return StrictTable(cast(dict[str, object], value), key, self._error)

    # --- required keys (metadata files) -------------------------------------------------

    def require_str(self, key: str) -> str:
        return self._as_str(key, self._require(key))

    def require_int(self, key: str) -> int:
        return self._as_int(key, self._require(key))

    def require_float(self, key: str) -> float:
        return self._as_float(key, self._require(key))

    def nullable_str(self, key: str) -> str | None:
        value = self._require(key)
        return None if value is None else self._as_str(key, value)

    def require_bool(self, key: str) -> bool:
        value = self._require(key)
        if not isinstance(value, bool):
            self._fail(f"{key} must be true or false.")
        return value

    def nullable_int(self, key: str) -> int | None:
        value = self._require(key)
        return None if value is None else self._as_int(key, value)

    def require_table(self, key: str) -> "StrictTable":
        value = self._require(key)
        return StrictTable.from_object(value, f"{self._where}.{key}", self._error)

    def nullable_table(self, key: str) -> "StrictTable | None":
        value = self._require(key)
        if value is None:
            return None
        return StrictTable.from_object(value, f"{self._where}.{key}", self._error)

    def nullable_float(self, key: str) -> float | None:
        value = self._require(key)
        return None if value is None else self._as_float(key, value)

    def nullable_bool(self, key: str) -> bool | None:
        value = self._require(key)
        if value is None or isinstance(value, bool):
            return value
        self._fail(f"{key} must be true, false or null.")

    def require_str_list(self, key: str) -> list[str]:
        value = self._require(key)
        if not isinstance(value, list):
            self._fail(f"{key} must be a list of strings.")
        items = cast(list[object], value)
        if not all(isinstance(item, str) for item in items):
            self._fail(f"{key} must be a list of strings.")
        return cast(list[str], items)

    def require_int_list(self, key: str) -> list[int]:
        value = self._require(key)
        if not isinstance(value, list):
            self._fail(f"{key} must be a list of integers.")
        items = cast(list[object], value)
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in items):
            self._fail(f"{key} must be a list of integers.")
        return cast(list[int], items)

    def require_table_list(self, key: str) -> list["StrictTable"]:
        value = self._require(key)
        if not isinstance(value, list):
            self._fail(f"{key} must be a list of objects.")
        items = cast(list[object], value)
        return [
            StrictTable.from_object(item, f"{self._where}.{key}[{i}]", self._error)
            for i, item in enumerate(items)
        ]

    def finish(self) -> None:
        unknown = sorted(set(self._data) - self._used)
        if unknown:
            self._fail(f"unknown key(s): {', '.join(unknown)}")

    # --- scalar coercion ----------------------------------------------------------------

    def _as_float(self, key: str, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            self._fail(f"{key} must be a number.")
        return float(value)

    def _as_int(self, key: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            self._fail(f"{key} must be an integer.")
        return value

    def _as_str(self, key: str, value: object) -> str:
        if not isinstance(value, str):
            self._fail(f"{key} must be a string.")
        return value
