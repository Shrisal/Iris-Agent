"""26 verified first-party lazy plugin definitions shipped with Iris Agent."""

from __future__ import annotations

from typing import Any

BUILTIN_PLUGINS: tuple[dict[str, Any], ...] = (
    # Developer & DevOps (10)
    {"name": "github", "category": "devops", "description": "GitHub PRs, issues, Actions logs, releases & code search.", "env_allowlist": ["GITHUB_TOKEN"], "allowed_domains": ["api.github.com", "github.com"]},
    {"name": "gitlab", "category": "devops", "description": "GitLab merge requests, pipelines & issue triage.", "env_allowlist": ["GITLAB_TOKEN"], "allowed_domains": ["gitlab.com"]},
    {"name": "git-workflow", "category": "devops", "description": "Conventional commits, rebases, bisect & worktree helpers.", "env_allowlist": [], "allowed_domains": []},
    {"name": "docker-ops", "category": "devops", "description": "Container builds, logs, compose stacks & image audits.", "env_allowlist": [], "allowed_domains": []},
    {"name": "kubernetes", "category": "devops", "description": "Pod diagnostics, rollout status & manifest linting.", "env_allowlist": ["KUBECONFIG"], "allowed_domains": []},
    {"name": "postgres-sqlite", "category": "devops", "description": "Read-only schema inspection, EXPLAIN plans & SQL queries.", "env_allowlist": ["DATABASE_URL"], "allowed_domains": []},
    {"name": "ci-healer", "category": "devops", "description": "Diagnose failing CI logs and propose minimal patches.", "env_allowlist": [], "allowed_domains": []},
    {"name": "security-auditor", "category": "devops", "description": "Dependency audits, secret scans & SSRF/AST checks.", "env_allowlist": [], "allowed_domains": []},
    {"name": "sentry-logs", "category": "devops", "description": "Sentry issue stack traces, regression alerts & triage.", "env_allowlist": ["SENTRY_AUTH_TOKEN"], "allowed_domains": ["sentry.io"]},
    {"name": "vercel-cloudflare", "category": "devops", "description": "Edge deployments, Workers logs & preview URLs.", "env_allowlist": ["VERCEL_TOKEN", "CLOUDFLARE_API_TOKEN"], "allowed_domains": ["api.vercel.com", "api.cloudflare.com"]},
    # Productivity & Knowledge (8)
    {"name": "obsidian", "category": "productivity", "description": "Markdown vault search, backlinks, daily notes & canvas.", "env_allowlist": [], "allowed_domains": []},
    {"name": "notion", "category": "productivity", "description": "Notion databases, specs, meeting notes & page search.", "env_allowlist": ["NOTION_API_KEY"], "allowed_domains": ["api.notion.com"]},
    {"name": "linear", "category": "productivity", "description": "Linear issues, cycles, roadmaps & PR linking.", "env_allowlist": ["LINEAR_API_KEY"], "allowed_domains": ["api.linear.app"]},
    {"name": "jira", "category": "productivity", "description": "Jira tickets, sprints, JQL queries & transitions.", "env_allowlist": ["JIRA_API_TOKEN"], "allowed_domains": ["atlassian.net"]},
    {"name": "google-workspace", "category": "productivity", "description": "Docs, Sheets, Slides, Drive & Calendar workflows.", "env_allowlist": ["GOOGLE_API_KEY"], "allowed_domains": ["googleapis.com"]},
    {"name": "pdf-docx-xlsx", "category": "productivity", "description": "Extract tables, summaries & diffs from office docs.", "env_allowlist": [], "allowed_domains": []},
    {"name": "arxiv-research", "category": "productivity", "description": "Search arXiv papers, fetch abstracts & synthesize notes.", "env_allowlist": [], "allowed_domains": ["export.arxiv.org"]},
    {"name": "calendar-briefing", "category": "productivity", "description": "Daily agenda digest & meeting prep checklists.", "env_allowlist": [], "allowed_domains": []},
    # Smart Home, Media & Personal Assistant (8)
    {"name": "home-assistant", "category": "smart-home", "description": "Guarded Home Assistant entity inspection & scene control.", "env_allowlist": ["HASS_TOKEN"], "allowed_domains": []},
    {"name": "spotify", "category": "media", "description": "Spotify playback control, queue, search & playlist curation.", "env_allowlist": ["SPOTIFY_ACCESS_TOKEN"], "allowed_domains": ["api.spotify.com"]},
    {"name": "weather-news", "category": "assistant", "description": "Local forecasts & concise morning headline briefings.", "env_allowlist": [], "allowed_domains": ["api.open-meteo.com"]},
    {"name": "rss-digest", "category": "assistant", "description": "Subscribe, fetch & summarize RSS/Atom feeds.", "env_allowlist": [], "allowed_domains": []},
    {"name": "system-monitor", "category": "assistant", "description": "CPU, RAM, disk, GPU & process diagnostics across OSes.", "env_allowlist": [], "allowed_domains": []},
    {"name": "email-triage", "category": "assistant", "description": "IMAP/SMTP inbox digests, labels & draft replies.", "env_allowlist": ["IMAP_PASSWORD"], "allowed_domains": []},
    {"name": "bookmark-vault", "category": "assistant", "description": "Tag, search & archive web bookmarks locally in SQLite.", "env_allowlist": [], "allowed_domains": []},
    {"name": "timer-focus", "category": "assistant", "description": "Focus timers, reminders & session check-ins.", "env_allowlist": [], "allowed_domains": []},
)
