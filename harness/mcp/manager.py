"""MCPManager — coordinates MCPConfigStore, MCPToolIndex, and lazy ToolRegistry mounting."""

from __future__ import annotations

import asyncio
from typing import Any

from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.mcp.client import MCPClient, MCPClientError
from harness.mcp.config import MCPConfigStore, MCPServerConfig
from harness.mcp.index import MCPToolIndex
from harness.tools.registry import ToolRegistry, ToolSpec


class MCPManager:
    """Manages connected MCP servers and registers their tools lazily at 0 Turn-1 token cost."""

    def __init__(
        self,
        config_store: MCPConfigStore,
        index: MCPToolIndex,
        *,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.config_store = config_store
        self.index = index
        self.redactor = redactor or DEFAULT_REDACTOR
        self._clients: dict[str, MCPClient] = {}

    def list_servers(self) -> list[MCPServerConfig]:
        return list(self.config_store.load().values())

    def format_briefing_index(self) -> str:
        return self.index.format_briefing_index()

    def _get_or_create_client(self, cfg: MCPServerConfig) -> MCPClient:
        existing = self._clients.get(cfg.name)
        if existing is not None:
            return existing
        client = MCPClient(cfg, redactor=self.redactor)
        self._clients[cfg.name] = client
        return client

    async def test_server(self, name: str) -> dict[str, Any]:
        """Connect to a configured MCP server, index its tools, and disconnect cleanly."""
        cfg = self.config_store.get_server(name)
        if cfg is None:
            return {"ok": False, "server": name, "error": f"Unknown MCP server '{name}'."}
        client = MCPClient(cfg, redactor=self.redactor)
        try:
            info = await client.connect()
            tools = await client.list_tools()
            count = self.index.upsert_server_tools(name, tools)
            return {
                "ok": True,
                "server": name,
                "transport": cfg.transport,
                "tool_count": count,
                "tools": [str(t.get("name")) for t in tools[:20]],
                "server_info": info.get("serverInfo", {}) if isinstance(info, dict) else {},
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "server": name, "transport": cfg.transport, "error": str(exc)}
        finally:
            await client.close()

    async def call_server_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> str:
        cfg = self.config_store.get_server(server_name)
        if cfg is None:
            return f"Error: MCP server '{server_name}' is not configured."
        if not cfg.enabled:
            return f"Error: MCP server '{server_name}' is disabled."
        client = self._get_or_create_client(cfg)
        try:
            if not client.is_connected:
                await client.connect()
            return await client.call_tool(tool_name, arguments)
        except (MCPClientError, Exception) as exc:  # noqa: BLE001
            return f"Error invoking MCP tool '{server_name}.{tool_name}': {exc}"

    async def close_all(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        if clients:
            await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

    def register_lazy_tools(self, registry: ToolRegistry) -> int:
        """Register cached MCP tools under unmounted ``mcp:<server>`` capability groups.

        Returns the total number of MCP tool wrappers registered.
        """
        servers = self.config_store.load()
        enabled_names = {n for n, cfg in servers.items() if cfg.enabled}
        registered = 0
        for tool in self.index.list_server_tools():
            srv = tool["server_name"]
            if enabled_names and srv not in enabled_names:
                continue
            raw_name = tool["name"]
            group = f"mcp:{srv}"
            reg_name = f"mcp_{srv}_{raw_name}".replace("-", "_").replace(".", "_")

            async def _handler(_srv: str = srv, _tool: str = raw_name, **kwargs: Any) -> str:
                return await self.call_server_tool(_srv, _tool, kwargs)

            registry.register(
                ToolSpec(
                    name=reg_name,
                    description=f"[MCP:{srv}] {tool['description'] or raw_name}",
                    parameters=tool["inputSchema"] or {"type": "object", "properties": {}},
                    handler=_handler,
                    group=group,
                    read_only=bool(tool["read_only"]),
                )
            )
            registered += 1

        if servers or registered:
            def _search_mcp(query: str, mount: bool = True) -> str:
                hits = self.index.search(query, limit=8)
                if not hits:
                    return f"No indexed MCP tools matched '{query}'."
                lines: list[str] = []
                mounted: list[str] = []
                for h in hits:
                    grp = f"mcp:{h['server_name']}"
                    if mount and grp in registry.available_groups() and grp not in mounted:
                        registry.mount_group(grp)
                        mounted.append(grp)
                    desc_short = h["description"][:100]
                    lines.append(f"- {grp} / {h['tool_name']}: {desc_short}")
                if mounted:
                    lines.append(f"Mounted groups: {', '.join(mounted)}")
                return "\n".join(lines)

            registry.register(
                ToolSpec(
                    name="search_mcp_tools",
                    description="Search indexed MCP tools by keyword and lazily mount matching MCP server groups.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keyword or capability query."},
                            "mount": {"type": "boolean", "description": "Mount matching mcp:<server> group(s)."},
                        },
                        "required": ["query"],
                    },
                    handler=_search_mcp,
                    group="core",
                    read_only=True,
                )
            )
        return registered

    def auto_mount_for_query(self, query: str, registry: ToolRegistry, max_servers: int = 2) -> list[str]:
        """Auto-mount top matching ``mcp:<server>`` groups via local FTS5 match."""
        if not query or not self.index.server_counts():
            return []
        hits = self.index.search(query, limit=6)
        available = registry.available_groups()
        mounted: list[str] = []
        for h in hits:
            grp = f"mcp:{h['server_name']}"
            if grp in available and grp not in mounted:
                registry.mount_group(grp)
                mounted.append(grp)
                if len(mounted) >= max_servers:
                    break
        return mounted
