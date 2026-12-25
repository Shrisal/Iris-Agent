"""ToolRegistry supporting always-mounted core tools and lazy capability groups."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor


@dataclass
class ToolSpec:
    """Metadata and callable for a registered harness tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    group: str = "core"
    read_only: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Manages core and lazy-mounted tools so unused schemas cost zero tokens."""

    def __init__(self, redactor: SecretRedactor | None = None) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._groups: dict[str, list[str]] = {}
        self._mounted_groups: set[str] = {"core"}
        self.disabled_tools: set[str] = set()
        self.redactor = redactor or DEFAULT_REDACTOR

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        members = self._groups.setdefault(spec.group, [])
        if spec.name not in members:
            members.append(spec.name)

    def mount_group(self, group_name: str) -> list[str]:
        """Lazily mount a capability group and return its tool names."""
        if group_name not in self._groups:
            return []
        self._mounted_groups.add(group_name)
        return list(self._groups[group_name])

    def unmount_lazy_groups(self) -> None:
        """Reset mounted groups back to `core` (e.g., when a step scratchpad resets)."""
        self._mounted_groups = {"core"}

    def available_groups(self) -> dict[str, list[str]]:
        return {g: list(names) for g, names in self._groups.items()}

    def mounted_groups(self) -> set[str]:
        return set(self._mounted_groups)

    def get_tool(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def get_schemas(
        self,
        *,
        allowed_names: set[str] | None = None,
        include_groups: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas only for mounted (or requested) tools."""
        active_groups = include_groups if include_groups is not None else self._mounted_groups
        schemas: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if spec.group not in active_groups:
                continue
            if allowed_names is not None and spec.name not in allowed_names:
                continue
            if spec.name in self.disabled_tools:
                continue
            schemas.append(spec.to_openai_schema())
        return schemas

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool safely and scrub any secrets from its string output."""
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'."
        if name in self.disabled_tools:
            return f"Error: tool '{name}' is currently disabled via /tools."
        try:
            result = spec.handler(**arguments)
            if inspect.isawaitable(result):
                result = await result
            text = str(result)
        except TypeError as exc:
            text = f"Error invoking tool '{name}': invalid arguments ({exc})."
        except Exception as exc:  # noqa: BLE001
            text = f"Error executing tool '{name}': {exc}"
        return self.redactor.redact_text(text)
