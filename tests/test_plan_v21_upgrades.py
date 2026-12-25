"""Offline deterministic regression tests for Plan_v21 upgrades."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from harness.config.settings import HarnessConfig
from harness.context.cache import ObservationCache
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import LLMResponse, ToolCall
from harness.router.shim import ToolCallShim
from harness.tools.core_tools import register_core_tools
from harness.tools.registry import ToolRegistry


def _make_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry()
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs")
    register_core_tools(reg, tmp_path, obs, sandbox_mode=True, enable_harness_enhancements=True)
    return reg


def test_unreachable_tail_auto_heal_and_unlocked_shrink(tmp_path: Path) -> None:
    etl = tmp_path / "etl.py"
    etl.write_text(
        "def run_etl(path='events.csv'):\n"
        "    valid_rows = 0\n"
        "    rejected_rows = 0\n"
        "    total = 0\n"
        "    return {'valid_rows': valid_rows, 'rejected_rows': rejected_rows, 'total': total}\n",
        encoding="utf-8",
    )
    reg = _make_registry(tmp_path)
    edit_res = asyncio.run(
        reg.execute(
            "edit_file",
            {
                "path": "etl.py",
                "target": "    valid_rows = 0",
                "replacement": (
                    "    valid_rows = 1\n"
                    "    rejected_rows = 2\n"
                    "    return {'valid_rows': valid_rows, 'rejected_rows': rejected_rows, 'total': 10}"
                ),
            },
        )
    )
    assert "auto-heal-tail" in edit_res, edit_res
    updated = etl.read_text(encoding="utf-8")
    assert updated.count("return {") == 1, updated

    # File with >=40 lines containing unreachable dead code should allow clean shorter write_file
    bloated = tmp_path / "bloated.py"
    bloated_lines = ["def f():", "    return 1"] + [f"    x = {i}" for i in range(44)]
    bloated.write_text("\n".join(bloated_lines) + "\n", encoding="utf-8")
    clean_res = asyncio.run(
        reg.execute(
            "write_file",
            {
                "path": "bloated.py",
                "content": "def f():\n    return 1\n",
                "overwrite": False,
            },
        )
    )
    assert clean_res.startswith("Wrote "), clean_res

    # Unhealable dead code introduced inside a multi-branch/non-tail edit should rollback
    mod = tmp_path / "mod.py"
    mod.write_text(
        "def g(x):\n"
        "    if x:\n"
        "        a = 1\n"
        "        b = 2\n"
        "        return a + b\n"
        "    return 0\n",
        encoding="utf-8",
    )
    rb = asyncio.run(
        reg.execute(
            "edit_file",
            {
                "path": "mod.py",
                "target": "        a = 1",
                "replacement": "        return 99\n        a = 1",
            },
        )
    )
    assert "unreachable dead code" in rb.lower() or "auto-heal-tail" in rb.lower(), rb


def test_testcase_extra_arg_warning_and_strict_runner_check(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    bad_test = (
        "import unittest\n\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    def test_refunds(self, reconcile):\n"
        "        self.assertIsNotNone(reconcile)\n"
    )
    w_bad = asyncio.run(reg.execute("write_file", {"path": "test_reconcile.py", "content": bad_test}))
    assert "[AST Bug Warning:" in w_bad and "extra required parameter" in w_bad, w_bad

    good_patched = (
        "import unittest\n"
        "from unittest.mock import patch\n\n"
        "class TestReconcile(unittest.TestCase):\n"
        "    @patch('builtins.open')\n"
        "    def test_refunds(self, mock_open):\n"
        "        self.assertIsNotNone(mock_open)\n"
    )
    w_ok = asyncio.run(
        reg.execute("write_file", {"path": "test_patched.py", "content": good_patched, "overwrite": True})
    )
    assert "extra required parameter" not in w_ok, w_ok

    # `python -c "from test_reconcile import ..."` must NOT satisfy requires_unittest
    calls: list[LLMResponse] = [
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[
                ToolCall(
                    call_id="c1",
                    name="write_file",
                    arguments={"path": "test_demo.py", "content": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n"},
                ),
                ToolCall(
                    call_id="c2",
                    name="run_command",
                    arguments={"commands": ['python -c "from test_demo import T; print(1)"']},
                ),
            ],
        ),
        LLMResponse(content="Done!", model_id="mock", provider="openrouter", cost_usd=0.0),
        LLMResponse(content="Done after running unittest.", model_id="mock", provider="openrouter", cost_usd=0.0),
    ]
    seen_prompts: list[str] = []

    class _FakeRouter:
        async def chat(self, role, messages, tools=None, max_tokens=1024, temperature=0.2, on_token=None):
            seen_prompts.append(messages[-1].content)
            return calls.pop(0)

    cfg = HarnessConfig(workspace_dir=tmp_path, max_executor_turns_per_step=6)
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs2")
    folder = ObservationFolder(obs)
    ex = DisposableExecutor(cfg, _FakeRouter(), reg, folder)  # type: ignore[arg-type]
    step = PlanStep(
        index=1,
        objective="Add unittest tests covering refunds and --dry-run.",
        acceptance_criteria="tests pass",
        profile=ProfileName.BUILDER,
    )
    receipt = asyncio.run(ex.execute_step(step))
    assert receipt.turns_used == 3, receipt.turns_used
    assert any("python -m unittest" in p for p in seen_prompts), seen_prompts


def test_persistent_unresolved_ast_bug_warning_survives_exit0_command(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    (tmp_path / "reconcile.py").write_text("x = 1\n", encoding="utf-8")
    bad_code = (
        "def f(status):\n"
        "    net = 0\n"
        "    if status == 'REFUNDED':\n"
        "        net += 1\n"
        "    else:\n"
        "        net += 1\n"
        "    return net\n"
    )
    calls = [
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[
                ToolCall(
                    call_id="c1",
                    name="write_file",
                    arguments={"path": "reconcile.py", "content": bad_code, "overwrite": True},
                )
            ],
        ),
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[ToolCall(call_id="c2", name="run_command", arguments={"commands": ['python -c "print(0)"']})],
        ),
        LLMResponse(content="All fixed!", model_id="mock", provider="openrouter", cost_usd=0.0),
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[
                ToolCall(
                    call_id="c3",
                    name="write_file",
                    arguments={"path": "reconcile.py", "content": "def f(status):\n    return 0 if status == 'REFUNDED' else 1\n", "overwrite": True},
                )
            ],
        ),
        LLMResponse(content="Fixed after nudge.", model_id="mock", provider="openrouter", cost_usd=0.0),
    ]
    seen_user: list[str] = []

    class _FakeRouter:
        async def chat(self, role, messages, tools=None, max_tokens=1024, temperature=0.2, on_token=None):
            seen_user.append(messages[-1].content)
            return calls.pop(0)

    cfg = HarnessConfig(workspace_dir=tmp_path, max_executor_turns_per_step=8)
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs3")
    ex = DisposableExecutor(cfg, _FakeRouter(), reg, ObservationFolder(obs))  # type: ignore[arg-type]
    receipt = asyncio.run(
        ex.execute_step(
            PlanStep(index=1, objective="Fix reconcile.py.", acceptance_criteria="ok", profile=ProfileName.BUILDER)
        )
    )
    assert receipt.turns_used == 5, receipt.turns_used
    assert any("[AST Bug Warning:" in m and "reconcile.py" in m for m in seen_user), seen_user


def test_llama_shim_formats_and_dropped_native_call_nudge(tmp_path: Path) -> None:
    allowed = {"write_file", "edit_file", "run_command"}

    _, tcs_params = ToolCallShim.parse_text_tool_calls(
        '```json\n{"name": "write_file", "parameters": {"path": "a.py", "content": "x=1"}}\n```',
        allowed_names=allowed,
    )
    assert len(tcs_params) == 1 and tcs_params[0].name == "write_file" and tcs_params[0].arguments["path"] == "a.py"

    _, tcs_fn = ToolCallShim.parse_text_tool_calls(
        '<function=write_file>{"path": "b.py", "content": "y=2"}</function>',
        allowed_names=allowed,
    )
    assert len(tcs_fn) == 1 and tcs_fn[0].name == "write_file" and tcs_fn[0].arguments["path"] == "b.py"

    _, tcs_pt = ToolCallShim.parse_text_tool_calls(
        '<|python_tag|>{"name": "write_file", "parameters": {"path": "c.py", "content": "z=3"}}<|eom_id|>',
        allowed_names=allowed,
    )
    assert len(tcs_pt) == 1 and tcs_pt[0].name == "write_file" and tcs_pt[0].arguments["path"] == "c.py"

    _, tcs_raw = ToolCallShim.parse_text_tool_calls(
        'I will update the file: {"name": "edit_file", "arguments": {"path": "d.py", "target": "a", "replacement": "b"}}',
        allowed_names=allowed,
    )
    assert len(tcs_raw) == 1 and tcs_raw[0].name == "edit_file" and tcs_raw[0].arguments["path"] == "d.py"

    # Dropped native tool call (empty content + completion_tokens >= 40) triggers <tool_call> nudge
    reg = _make_registry(tmp_path)
    calls = [
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[ToolCall(call_id="r1", name="read_files", arguments={"paths": ["README.md"]})],
        ),
        LLMResponse(
            content="",
            completion_tokens=180,
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
        ),
        LLMResponse(
            content="",
            model_id="mock",
            provider="openrouter",
            cost_usd=0.0,
            tool_calls=[
                ToolCall(
                    call_id="w1",
                    name="write_file",
                    arguments={"path": "app.py", "content": "OK = True\n", "overwrite": True},
                )
            ],
        ),
        LLMResponse(content="ok", model_id="mock", provider="openrouter", cost_usd=0.0),
    ]
    seen_user: list[str] = []

    class _FakeRouter:
        async def chat(self, role, messages, tools=None, max_tokens=1024, temperature=0.2, on_token=None):
            seen_user.append(messages[-1].content)
            return calls.pop(0)

    (tmp_path / "README.md").write_text("hi\n", encoding="utf-8")
    cfg = HarnessConfig(workspace_dir=tmp_path, max_executor_turns_per_step=6)
    obs = ObservationCache(persist_dir=tmp_path / ".harness_data" / "obs4")
    ex = DisposableExecutor(cfg, _FakeRouter(), reg, ObservationFolder(obs))  # type: ignore[arg-type]
    receipt = asyncio.run(
        ex.execute_step(
            PlanStep(index=1, objective="Fix app.py.", acceptance_criteria="ok", profile=ProfileName.BUILDER)
        )
    )
    assert receipt.turns_used == 4, receipt.turns_used
    assert any("<tool_call>" in m and "not received" in m for m in seen_user), seen_user


def test_bounded_log_range_auto_digests_with_line_offset(tmp_path: Path) -> None:
    log_p = tmp_path / "app.log"
    lines = [f"2026-01-01 00:00:{i % 60:02d} INFO req={i} ok" for i in range(1, 501)]
    lines[349] = "2026-01-01 00:05:50 ERROR ValueError: bad rounding at line 350"
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reg = _make_registry(tmp_path)
    out = asyncio.run(
        reg.execute("read_files", {"paths": ["app.log"], "start_line": 100, "end_line": 450})
    )
    assert "digest" in out.lower(), out[:200]
    assert "350: 2026-01-01 00:05:50 ERROR" in out, out
    assert len(out) <= 3_800, len(out)
