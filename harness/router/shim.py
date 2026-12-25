"""Universal Tool-Call Shim.

Supports both:
  1. Native OpenAI-style JSON `tool_calls` on models that support them.
  2. Structured-text `<tool_call>{...}</tool_call>` prompt injection and parser
     fallback for models lacking native tool calling or emitting flaky JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

from harness.router.models import ChatMessage, ToolCall

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_LLAMA_FUNC_TAG_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(\{.*?\})\s*</function>", re.DOTALL | re.IGNORECASE)
_PYTHON_TAG_PREFIX_RE = re.compile(r"<\|python_tag\|>\s*", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_FENCED_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_CONTAINER_ARG_KEYS = frozenset(
    {"paths", "patterns", "commands", "edits", "files", "facts_learned", "pitfalls", "artifacts"}
)


def _repair_json_str(raw: str) -> str:
    """Strip accidental Markdown fences; apply trailing-comma cleanup ONLY on JSONDecodeError."""
    cleaned = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        return cleaned
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        return _TRAILING_COMMA_RE.sub(r"\1", cleaned)


def _unwrap_container_args(args: dict[str, Any]) -> None:
    """Unwrap accidentally stringified JSON lists/dicts strictly for container argument keys."""
    for k, v in list(args.items()):
        if (
            k in _CONTAINER_ARG_KEYS
            and isinstance(v, str)
            and len(v) >= 2
            and v.lstrip()[:1] in ("{", "[")
        ):
            inner = _safe_json_loads(v, fallback=None)
            if isinstance(inner, (dict, list)):
                args[k] = inner


class ToolCallShim:
    """Translates tool definitions and parses tool calls uniformly."""

    @staticmethod
    def build_shim_system_prompt(tools: list[dict[str, Any]]) -> str:
        """Render tool schemas as concise structured-text instructions."""
        lines = [
            "You can call tools by outputting one or more XML-wrapped JSON blocks:",
            '<tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>',
            "Rules:",
            "- Output valid JSON inside <tool_call> tags.",
            "- You may call multiple tools in one turn if independent.",
            "- When you have the final answer or completed the step, call `finish_step` (if available) or respond normally without <tool_call> tags.",
            "",
            "Available tools:",
        ]
        for tool in tools:
            fn = tool.get("function", tool)
            name = fn.get("name", "unknown")
            desc = (fn.get("description") or "").strip().replace("\n", " ")
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            req = set(params.get("required") or [])
            arg_parts = []
            for pname, pspec in props.items():
                ptype = pspec.get("type", "any")
                mark = "*" if pname in req else ""
                arg_parts.append(f"{pname}{mark}: {ptype}")
            args_sig = ", ".join(arg_parts)
            lines.append(f"- {name}({args_sig}): {desc}")
        return "\n".join(lines)

    @staticmethod
    def inject_shim_instructions(
        messages: list[ChatMessage],
        tools: list[dict[str, Any]],
    ) -> list[ChatMessage]:
        """Return a new message list with tool-shim instructions appended to system prompt."""
        if not tools:
            return list(messages)
        shim_text = ToolCallShim.build_shim_system_prompt(tools)
        out = [ChatMessage(**vars(m)) for m in messages]
        # Convert any role="tool" messages into role="user" observations for non-native models.
        for msg in out:
            if msg.role == "tool":
                label = msg.name or msg.tool_call_id or "tool"
                msg.role = "user"
                msg.content = f"[Tool Result: {label}]\n{msg.content}"
                msg.name = None
                msg.tool_call_id = None
            elif msg.role == "assistant" and msg.tool_calls:
                # Flatten prior native tool calls into text so the model stays consistent.
                rendered = []
                for tc in msg.tool_calls:
                    fn = tc.get("function", {})
                    rendered.append(
                        f'<tool_call>{json.dumps({"name": fn.get("name"), "arguments": _safe_json_loads(fn.get("arguments", "{}"))})}</tool_call>'
                    )
                msg.content = (msg.content + "\n" if msg.content else "") + "\n".join(rendered)
                msg.tool_calls = None

        if out and out[0].role == "system":
            out[0].content = f"{out[0].content}\n\n{shim_text}"
        else:
            out.insert(0, ChatMessage(role="system", content=shim_text))
        return out

    @staticmethod
    def parse_native_tool_calls(
        raw_tool_calls: list[dict[str, Any]] | None,
        *,
        finish_reason: str = "stop",
    ) -> list[ToolCall]:
        """Parse OpenAI-style `message.tool_calls` without silently swallowing bad JSON."""
        if not raw_tool_calls:
            return []
        parsed: list[ToolCall] = []
        trunc_msg = (
            "Tool call arguments were truncated or invalid JSON (likely too large for one call). "
            "Split multi-file edits into smaller individual edit_file calls."
        )
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            call_id = str(tc.get("id") or f"call_{idx + 1}")
            raw_args = fn.get("arguments", "{}")
            parse_error: str | None = None
            if isinstance(raw_args, str):
                repaired = _repair_json_str(raw_args)
                try:
                    loaded = json.loads(repaired) if repaired else {}
                    args = loaded if isinstance(loaded, dict) else {}
                    if not isinstance(loaded, dict):
                        parse_error = trunc_msg
                    else:
                        _unwrap_container_args(args)
                except json.JSONDecodeError as exc:
                    args = {}
                    parse_error = f"{trunc_msg} (JSONError: {exc.msg})"
            elif isinstance(raw_args, dict):
                args = dict(raw_args)
                _unwrap_container_args(args)
            else:
                args = {}
                parse_error = trunc_msg
            if finish_reason == "length" and parse_error is None and not args:
                parse_error = trunc_msg
            parsed.append(
                ToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=args,
                    source="native",
                    parse_error=parse_error,
                )
            )
        return parsed

    @staticmethod
    def parse_text_tool_calls(
        content: str,
        *,
        allowed_names: set[str] | None = None,
    ) -> tuple[str, list[ToolCall]]:
        """Extract `<tool_call>{...}</tool_call>` or fenced JSON tool blocks from text.

        Supports:
          1. `{"name"|"tool": ..., "arguments"|"args": ...}`
          2. `{"function": {"name": ..., "arguments": ...}}`
          3. `{"tool_calls": [{"name"|"function": ...}, ...]}`
        Returns `(cleaned_content, tool_calls)`.
        """
        if not content:
            return content, []

        def _extract_one(obj: dict[str, Any], idx_num: int, strict_shape: bool) -> ToolCall | None:
            fn_obj = obj.get("function") if isinstance(obj.get("function"), dict) else None
            if fn_obj is not None:
                name = str(fn_obj.get("name") or "").strip()
                args_raw = fn_obj.get("arguments")
            else:
                if strict_shape and not any(k in obj for k in ("arguments", "args", "parameters")):
                    return None
                name = str(obj.get("name") or obj.get("tool") or "").strip()
                args_raw = obj.get("arguments")
                if args_raw is None:
                    args_raw = obj.get("args")
                if args_raw is None:
                    args_raw = obj.get("parameters")
            if not name:
                return None
            if allowed_names is not None and strict_shape and name not in allowed_names:
                return None
            if isinstance(args_raw, str):
                args_parsed = _safe_json_loads(_repair_json_str(args_raw), fallback={})
            elif isinstance(args_raw, dict):
                args_parsed = args_raw
            else:
                args_parsed = {}
            if not isinstance(args_parsed, dict):
                args_parsed = {}
            else:
                args_parsed = dict(args_parsed)
                _unwrap_container_args(args_parsed)
            return ToolCall(call_id=f"shim_{idx_num}", name=name, arguments=args_parsed, source="shim")

        calls: list[ToolCall] = []
        low_content = content.lower()
        next_idx = 1
        if "<tool_call>" in low_content or "```" in content:
            pattern = _TOOL_CALL_TAG_RE if "<tool_call>" in low_content else _FENCED_JSON_BLOCK_RE
            strict = pattern is _FENCED_JSON_BLOCK_RE
            for match in pattern.finditer(content):
                blob = _repair_json_str(match.group(1))
                data = _safe_json_loads(blob, fallback=None)
                if not isinstance(data, dict):
                    continue
                if isinstance(data.get("tool_calls"), list):
                    for item in data["tool_calls"]:
                        if isinstance(item, dict):
                            tc = _extract_one(item, next_idx, strict_shape=strict)
                            if tc is not None:
                                calls.append(tc)
                                next_idx += 1
                else:
                    tc = _extract_one(data, next_idx, strict_shape=strict)
                    if tc is not None:
                        calls.append(tc)
                        next_idx += 1
            if calls:
                return pattern.sub("", content).strip(), calls

        # Llama-3 `<function=NAME>{...}</function>` format
        if "<function=" in low_content:
            for match in _LLAMA_FUNC_TAG_RE.finditer(content):
                fn_name = match.group(1).strip()
                if allowed_names is not None and fn_name not in allowed_names:
                    continue
                args_obj = _safe_json_loads(_repair_json_str(match.group(2)), fallback=None)
                if isinstance(args_obj, dict):
                    _unwrap_container_args(args_obj)
                    calls.append(ToolCall(call_id=f"shim_{next_idx}", name=fn_name, arguments=args_obj, source="shim"))
                    next_idx += 1
            if calls:
                return _LLAMA_FUNC_TAG_RE.sub("", content).strip(), calls

        # Llama-3 `<|python_tag|>{...}` format
        if "<|python_tag|>" in low_content:
            m_pt = _PYTHON_TAG_PREFIX_RE.search(content)
            if m_pt is not None:
                tail = content[m_pt.end() :].replace("<|eom_id|>", "").replace("<|eot_id|>", "").strip()
                dec = json.JSONDecoder()
                try:
                    obj, end_i = dec.raw_decode(tail)
                    if isinstance(obj, dict):
                        tc = _extract_one(obj, next_idx, strict_shape=True)
                        if tc is not None:
                            calls.append(tc)
                            cleaned = (content[: m_pt.start()] + tail[end_i:]).strip()
                            return cleaned, calls
                except json.JSONDecodeError:
                    pass

        # Raw top-level JSON tool-call objects when allowed_names is provided
        if allowed_names and "{" in content and any(k in content for k in ('"arguments"', '"parameters"', '"args"')):
            dec = json.JSONDecoder()
            spans_to_remove: list[tuple[int, int]] = []
            pos = 0
            while pos < len(content):
                brace = content.find("{", pos)
                if brace == -1:
                    break
                try:
                    obj, end_pos = dec.raw_decode(content, brace)
                except json.JSONDecodeError:
                    pos = brace + 1
                    continue
                if isinstance(obj, dict):
                    tc = _extract_one(obj, next_idx, strict_shape=True)
                    if tc is not None:
                        calls.append(tc)
                        next_idx += 1
                        spans_to_remove.append((brace, end_pos))
                pos = max(end_pos, brace + 1)
            if calls:
                cleaned = content
                for s_i, e_i in reversed(spans_to_remove):
                    cleaned = cleaned[:s_i] + cleaned[e_i:]
                return cleaned.strip(), calls

        return content, []


def _safe_json_loads(raw: Any, fallback: Any = None) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return {} if fallback is None else fallback
    try:
        return json.loads(_repair_json_str(raw))
    except json.JSONDecodeError:
        return {} if fallback is None else fallback
