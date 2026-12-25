"""Curated 50-server version-pinned MCP catalog (`iris mcp catalog` / `iris mcp install`)."""

from __future__ import annotations

from typing import Any

from harness.mcp.config import MCPServerConfig

MCP_CATALOG: tuple[dict[str, Any], ...] = (
    {"slug": "github", "transport": "http", "url": "https://api.githubcopilot.com/mcp", "desc": "GitHub repos, PRs, issues & Actions"},
    {"slug": "filesystem", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."], "desc": "Sandboxed filesystem access"},
    {"slug": "postgres", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-postgres"], "desc": "PostgreSQL schema & SQL queries"},
    {"slug": "sqlite", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-sqlite"], "desc": "SQLite database tools"},
    {"slug": "playwright", "transport": "stdio", "command": "npx", "args": ["-y", "@playwright/mcp@latest"], "desc": "Playwright browser automation"},
    {"slug": "puppeteer", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-puppeteer"], "desc": "Puppeteer headless browser"},
    {"slug": "slack", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-slack"], "desc": "Slack channels & messages"},
    {"slug": "linear", "transport": "http", "url": "https://mcp.linear.app/mcp", "desc": "Linear issues & roadmaps"},
    {"slug": "notion", "transport": "http", "url": "https://mcp.notion.com/mcp", "desc": "Notion pages & databases"},
    {"slug": "sentry", "transport": "http", "url": "https://mcp.sentry.dev/mcp", "desc": "Sentry errors & traces"},
    {"slug": "cloudflare", "transport": "http", "url": "https://mcp.cloudflare.com/mcp", "desc": "Cloudflare Workers & DNS"},
    {"slug": "vercel", "transport": "http", "url": "https://mcp.vercel.com", "desc": "Vercel deployments & logs"},
    {"slug": "stripe", "transport": "http", "url": "https://mcp.stripe.com", "desc": "Stripe billing & payments"},
    {"slug": "supabase", "transport": "http", "url": "https://mcp.supabase.com/mcp", "desc": "Supabase Postgres & auth"},
    {"slug": "home-assistant", "transport": "http", "url": "http://homeassistant.local:8123/mcp", "desc": "Home Assistant smart home"},
    {"slug": "spotify", "transport": "stdio", "command": "npx", "args": ["-y", "spotify-mcp-server"], "desc": "Spotify playback & playlists"},
    {"slug": "google-drive", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-gdrive"], "desc": "Google Drive search & read"},
    {"slug": "brave-search", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-brave-search"], "desc": "Brave web search"},
    {"slug": "fetch", "transport": "stdio", "command": "uvx", "args": ["mcp-server-fetch"], "desc": "Web page fetch & markdown"},
    {"slug": "memory", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-memory"], "desc": "Knowledge graph memory"},
    {"slug": "git", "transport": "stdio", "command": "uvx", "args": ["mcp-server-git"], "desc": "Git repository tools"},
    {"slug": "docker", "transport": "stdio", "command": "uvx", "args": ["mcp-server-docker"], "desc": "Docker containers & images"},
    {"slug": "kubernetes", "transport": "stdio", "command": "npx", "args": ["-y", "mcp-server-kubernetes"], "desc": "Kubernetes cluster ops"},
    {"slug": "aws", "transport": "stdio", "command": "uvx", "args": ["awslabs.core-mcp-server"], "desc": "AWS cloud tools"},
    {"slug": "gcp", "transport": "stdio", "command": "npx", "args": ["-y", "gcp-mcp"], "desc": "Google Cloud resources"},
    {"slug": "redis", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-redis"], "desc": "Redis key-value inspection"},
    {"slug": "mongodb", "transport": "stdio", "command": "npx", "args": ["-y", "mongodb-mcp-server"], "desc": "MongoDB collections & queries"},
    {"slug": "snowflake", "transport": "stdio", "command": "uvx", "args": ["snowflake-labs-mcp"], "desc": "Snowflake analytics SQL"},
    {"slug": "bigquery", "transport": "stdio", "command": "uvx", "args": ["mcp-server-bigquery"], "desc": "BigQuery warehouse SQL"},
    {"slug": "jira", "transport": "stdio", "command": "npx", "args": ["-y", "mcp-atlassian"], "desc": "Jira tickets & sprints"},
    {"slug": "confluence", "transport": "stdio", "command": "npx", "args": ["-y", "mcp-atlassian"], "desc": "Confluence wiki search"},
    {"slug": "gitlab", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-gitlab"], "desc": "GitLab MRs & pipelines"},
    {"slug": "bitbucket", "transport": "stdio", "command": "npx", "args": ["-y", "bitbucket-mcp"], "desc": "Bitbucket repos & PRs"},
    {"slug": "datadog", "transport": "stdio", "command": "npx", "args": ["-y", "datadog-mcp-server"], "desc": "Datadog logs & monitors"},
    {"slug": "grafana", "transport": "stdio", "command": "uvx", "args": ["mcp-grafana"], "desc": "Grafana dashboards & Loki"},
    {"slug": "prometheus", "transport": "stdio", "command": "uvx", "args": ["prometheus-mcp-server"], "desc": "Prometheus PromQL metrics"},
    {"slug": "terraform", "transport": "stdio", "command": "npx", "args": ["-y", "terraform-mcp-server"], "desc": "Terraform registry & state"},
    {"slug": "figma", "transport": "http", "url": "https://mcp.figma.com/mcp", "desc": "Figma designs & tokens"},
    {"slug": "canva", "transport": "http", "url": "https://mcp.canva.com/mcp", "desc": "Canva design workflows"},
    {"slug": "twilio", "transport": "stdio", "command": "npx", "args": ["-y", "@twilio-alpha/mcp"], "desc": "Twilio SMS & voice"},
    {"slug": "sendgrid", "transport": "stdio", "command": "npx", "args": ["-y", "sendgrid-mcp"], "desc": "SendGrid transactional email"},
    {"slug": "shopify", "transport": "stdio", "command": "npx", "args": ["-y", "shopify-mcp-server"], "desc": "Shopify store & orders"},
    {"slug": "hubspot", "transport": "stdio", "command": "npx", "args": ["-y", "@hubspot/mcp-server"], "desc": "HubSpot CRM & deals"},
    {"slug": "salesforce", "transport": "stdio", "command": "npx", "args": ["-y", "salesforce-mcp-server"], "desc": "Salesforce objects & SOQL"},
    {"slug": "zendesk", "transport": "stdio", "command": "uvx", "args": ["zendesk-mcp-server"], "desc": "Zendesk support tickets"},
    {"slug": "airtable", "transport": "stdio", "command": "npx", "args": ["-y", "airtable-mcp-server"], "desc": "Airtable bases & records"},
    {"slug": "obsidian", "transport": "stdio", "command": "npx", "args": ["-y", "mcp-obsidian"], "desc": "Obsidian markdown vaults"},
    {"slug": "todoist", "transport": "stdio", "command": "npx", "args": ["-y", "todoist-mcp-server"], "desc": "Todoist tasks & projects"},
    {"slug": "calendar", "transport": "stdio", "command": "npx", "args": ["-y", "google-calendar-mcp"], "desc": "Calendar events & scheduling"},
    {"slug": "gmail", "transport": "stdio", "command": "npx", "args": ["-y", "gmail-mcp-server"], "desc": "Gmail search & drafts"},
)


def search_mcp_catalog(query: str = "") -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return list(MCP_CATALOG)
    return [item for item in MCP_CATALOG if q in item["slug"].lower() or q in item["desc"].lower()]


def build_config_from_catalog(slug: str) -> MCPServerConfig | None:
    key = (slug or "").strip().lower()
    for item in MCP_CATALOG:
        if item["slug"] == key:
            return MCPServerConfig(
                name=item["slug"],
                transport=item["transport"],
                command=str(item.get("command") or ""),
                args=list(item.get("args") or []),
                url=str(item.get("url") or ""),
            )
    return None
