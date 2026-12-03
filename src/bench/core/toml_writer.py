"""Write a resolved config back out as TOML.

`tomllib` only reads. Handles what the config schema uses: strings, numbers, bools, tables
and arrays of tables.
"""

from __future__ import annotations

import json
import re
from typing import Any

BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        # A JSON string is a valid TOML basic string, control characters escaped, except DEL.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return "[" + ", ".join(_format_scalar(item) for item in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to TOML: {value!r}")


def _format_table(table: dict[str, Any]) -> list[str]:
    return [
        f"{key} = {_format_scalar(value)}"
        for key, value in table.items()
        if not isinstance(value, dict) and not _is_table_array(value)
    ]


def _is_table_array(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(i, dict) for i in value)


def dump_toml(document: dict[str, Any]) -> str:
    """Serialize a resolved config document.

    Top-level scalars come first, then tables, then arrays of tables.
    """
    lines: list[str] = []

    top_level = _format_table(document)
    if top_level:
        lines.extend(top_level)
        lines.append("")

    for key, value in document.items():
        if isinstance(value, dict):
            _write_table(lines, [key], value)
        elif _is_table_array(value):
            for element in value:
                lines.append(f"[[{_format_key(key)}]]")
                lines.extend(_format_table(element))
                lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _format_key(key: str) -> str:
    return key if BARE_KEY.match(key) else _format_scalar(key)


def _write_table(lines: list[str], path: list[str], table: dict[str, Any]) -> None:
    """A table, then each of its sub-tables as [parent.child]. Dropping one would lose a
    parameter from the resolved config without a word."""
    lines.append("[" + ".".join(_format_key(part) for part in path) + "]")
    lines.extend(_format_table(table))
    lines.append("")
    for key, value in table.items():
        if isinstance(value, dict):
            _write_table(lines, [*path, key], value)
        elif _is_table_array(value):
            raise TypeError(f"cannot write an array of tables nested in [{'.'.join(path)}]")
