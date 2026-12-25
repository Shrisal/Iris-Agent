"""Minimal dependency-free YAML subset loader & dumper.

Uses PyYAML if installed, otherwise falls back to a clean pure-Python
parser/emitter supporting nested mappings, lists, booleans, ints, floats,
null, quoted/unquoted strings, inline empty collections, and `#` comments.
"""

from __future__ import annotations

import json
from typing import Any


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s.lower() in ("null", "none", "~"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s == "[]":
        return []
    if s == "{}":
        return {}
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return [_parse_scalar(part) for part in inner.split(",")]
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    try:
        if s.startswith(("0x", "0X")):
            return int(s, 16)
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _split_key_value(content: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    for idx, ch in enumerate(content):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(content) or content[idx + 1].isspace():
                key = content[:idx].strip().strip('"').strip("'")
                val = content[idx + 1 :].strip()
                return key, val
    return None


def _pure_load_yaml(text: str) -> dict[str, Any]:
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip())]:
            raw_line = raw_line.replace("\t", "  ")
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    if not tokens:
        return {}

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        indent, content = tokens[idx]
        if content.startswith("- ") or content == "-":
            items: list[Any] = []
            while idx < len(tokens):
                c_ind, c_txt = tokens[idx]
                if c_ind < min_indent or not (c_txt.startswith("- ") or c_txt == "-"):
                    break
                if c_ind != indent:
                    break
                rest = c_txt[1:].strip()
                idx += 1
                if not rest:
                    if idx < len(tokens) and tokens[idx][0] > c_ind:
                        val, idx = _parse_block(idx, tokens[idx][0])
                    else:
                        val = None
                    items.append(val)
                else:
                    kv = _split_key_value(rest)
                    if kv is not None:
                        k, v_str = kv
                        obj: dict[str, Any] = {}
                        if v_str == "":
                            if idx < len(tokens) and tokens[idx][0] > c_ind:
                                obj[k], idx = _parse_block(idx, tokens[idx][0])
                            else:
                                obj[k] = None
                        else:
                            obj[k] = _parse_scalar(v_str)
                        if idx < len(tokens) and tokens[idx][0] > c_ind:
                            extra, idx = _parse_block(idx, tokens[idx][0])
                            if isinstance(extra, dict):
                                obj.update(extra)
                        items.append(obj)
                    else:
                        items.append(_parse_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            c_ind, c_txt = tokens[idx]
            if c_ind < min_indent or c_ind != indent:
                break
            if c_txt.startswith("- ") or c_txt == "-":
                break
            kv = _split_key_value(c_txt)
            if kv is None:
                idx += 1
                continue
            k, v_str = kv
            idx += 1
            if v_str == "":
                if idx < len(tokens) and tokens[idx][0] > c_ind:
                    mapping[k], idx = _parse_block(idx, tokens[idx][0])
                else:
                    mapping[k] = None
            else:
                mapping[k] = _parse_scalar(v_str)
        return mapping, idx

    result, _ = _parse_block(0, tokens[0][0])
    return result if isinstance(result, dict) else {}


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    s = str(value)
    if s == "":
        return '""'
    needs_quote = (
        s.lower() in ("true", "false", "null", "none", "~")
        or s[0].isspace()
        or s[-1].isspace()
        or any(ch in s for ch in (":", "#", "\n", '"', "'", "[", "]", "{", "}", ","))
    )
    if not needs_quote:
        try:
            float(s)
            needs_quote = True
        except ValueError:
            pass
    if needs_quote:
        return json.dumps(s)
    return s


def _pure_dump_yaml(data: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(data, dict):
        if not data:
            return f"{pad}{{}}"
        lines: list[str] = []
        for key, val in data.items():
            if isinstance(val, dict):
                if not val:
                    lines.append(f"{pad}{key}: {{}}")
                else:
                    lines.append(f"{pad}{key}:")
                    lines.append(_pure_dump_yaml(val, indent + 2))
            elif isinstance(val, list):
                if not val:
                    lines.append(f"{pad}{key}: []")
                else:
                    lines.append(f"{pad}{key}:")
                    lines.append(_pure_dump_yaml(val, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_format_scalar(val)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not data:
            return f"{pad}[]"
        lines = []
        for item in data:
            if isinstance(item, dict) and item:
                sub = _pure_dump_yaml(item, indent + 2).splitlines()
                first = sub[0].lstrip(" ")
                lines.append(f"{pad}- {first}")
                lines.extend(sub[1:])
            elif isinstance(item, (dict, list)):
                lines.append(f"{pad}- {_format_scalar(item) if not isinstance(item, list) else '[]'}")
            else:
                lines.append(f"{pad}- {_format_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_format_scalar(data)}"


def load_yaml(text: str) -> dict[str, Any]:
    """Parse YAML text into a dictionary."""
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(text)
        return parsed if isinstance(parsed, dict) else {}
    except ImportError:
        return _pure_load_yaml(text)


def dump_yaml(data: dict[str, Any]) -> str:
    """Serialize a dictionary into clean YAML text."""
    try:
        import yaml  # type: ignore[import-untyped]

        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    except ImportError:
        return _pure_dump_yaml(data) + "\n"
