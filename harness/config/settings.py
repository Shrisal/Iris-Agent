"""Policy definitions and runtime settings for Iris Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RoleBudgets:
    """Maximum context/output token budgets per agent role."""

    planner_max_context_tokens: int = 3_000
    planner_max_output_tokens: int = 1_000
    executor_max_context_tokens: int = 12_000
    executor_max_output_tokens: int = 3_000
    verifier_max_context_tokens: int = 8_000
    verifier_max_output_tokens: int = 800
    librarian_max_context_tokens: int = 6_000
    librarian_max_output_tokens: int = 1_000
    knowledge_briefing_max_tokens: int = 1_200
    step_receipt_max_tokens: int = 250


@dataclass
class HarnessConfig:
    """Central harness policy and runtime configuration."""

    # Hard guardrails
    sandbox_mode: bool = True

    # Per-token price ceilings (expressed in USD per 1,000,000 tokens for Lock 1/2/3)
    max_input_price_per_million: float = 0.40
    max_output_price_per_million: float = 1.20
    max_request_fee: float = 0.0
    max_image_fee: float = 0.0

    # Persistent Spend Ledger circuit breakers (configurable; set unlimited_budget=True to lift caps)
    unlimited_budget: bool = False
    single_task_cap_usd: float = 0.05
    daily_cap_usd: float = 0.25
    monthly_soft_warn_usd: float = 0.75
    monthly_hard_cap_usd: float = 1.20
    annual_budget_usd: float = 10.00
    benchmark_run_cap_usd: float = 0.15

    # Pinned model & provider support
    active_provider: str = "openrouter"
    preferred_model_id: str | None = None
    role_model_overrides: dict[str, str] = field(default_factory=dict)
    provider_base_urls: dict[str, str] = field(default_factory=dict)

    # Provider endpoints
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    provider_sort: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "llama3.2"
    ollama_num_ctx: int = 8_192
    enable_ollama_fallback: bool = False

    # OpenRouter in-place exponential backoff retries & cooldowns
    max_retries: int = 3
    retry_backoff_secs: tuple[float, ...] = (3.0, 8.0, 18.0)
    requests_per_minute: float = 30.0
    burst_capacity: float = 6.0
    rate_limit_cooldown_sec: float = 30.0
    error_cooldown_sec: float = 20.0
    policy_cooldown_sec: float = 300.0
    http_timeout_sec: float = 60.0

    # Execution & token economics
    fold_after_turns: int = 2
    fold_min_chars: int = 650
    fold_threshold_tokens: int = 3_200
    max_executor_turns_per_step: int = 14
    max_plan_steps: int = 3

    # Paths
    workspace_dir: Path = field(default_factory=Path.cwd)
    data_dir: Path | None = None

    # Budgets
    budgets: RoleBudgets = field(default_factory=RoleBudgets)

    # Catalog cache TTL
    catalog_ttl_sec: float = 600.0

    def __post_init__(self) -> None:
        self.workspace_dir = Path(self.workspace_dir).resolve()
        if self.data_dir is None:
            self.data_dir = self.workspace_dir / ".harness_data"
        else:
            self.data_dir = Path(self.data_dir).resolve()

    @property
    def db_path(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "knowledge.db"

    @property
    def cards_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "cards"

    @property
    def skills_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "skills"

    @property
    def compiled_tools_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "compiled_tools"

    @property
    def obs_cache_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "obs_cache"
