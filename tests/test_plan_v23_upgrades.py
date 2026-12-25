"""Unit tests for Plan_v23 upgrades: CSV writer pitfalls, ETL loop bugs, executor redirect, v23 caps."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from benchmarks.run_v12_matrix import (
    FAMILY_AGENT_CAPS_USD,
    MATRIX_CAP_USD,
    MatrixScore,
    build_scorecard_v23_markdown,
)
from harness.config.settings import HarnessConfig
from harness.context.folder import ObservationFolder
from harness.core.executor import DisposableExecutor
from harness.core.planner import PlanStep
from harness.core.profiles import ProfileName
from harness.router.models import LLMResponse, ModelInfo, ToolCall
from harness.tools.core_tools import _lint_python_ast
from harness.tools.registry import ToolRegistry, ToolSpec


def _lint(tmp_path: Path, filename: str, code: str) -> list[str]:
    p = tmp_path / filename
    p.write_text(code, encoding="utf-8")
    return _lint_python_ast(tmp_path, p, code)


def test_csv_unmanaged_open_and_missing_header_caught(tmp_path: Path) -> None:
    bad_code = (
        "import csv\n"
        "writer = csv.writer(open('customers.csv', 'w', newline='', encoding='utf-8'), lineterminator='\\n')\n"
        "def export_customers_csv(rows, out_path):\n"
        "    lines = ['id,name,city']\n"
        "    for r in rows:\n"
        "        writer.writerow([r['id'], r['name'], r['city']])\n"
        "    writer.writerow(['TOTAL', '', len(rows)])\n"
    )
    hints = _lint(tmp_path, "export_customers.py", bad_code)
    joined = "\n".join(hints)
    assert "[AST Bug Warning: csv.writer/open()" in joined
    assert "[AST Bug Warning: CSV export writes rows in a 'for' loop without writing the header row first" in joined


def test_csv_clean_with_open_and_header_passes(tmp_path: Path) -> None:
    good_code = (
        "import csv\n"
        "def export_customers_csv(rows, out_path):\n"
        "    with open(out_path, 'w', newline='', encoding='utf-8') as f:\n"
        "        writer = csv.writer(f, lineterminator='\\n')\n"
        "        writer.writerow(['id', 'name', 'city'])\n"
        "        for r in rows:\n"
        "            writer.writerow([r['id'], r['name'], r['city']])\n"
        "        writer.writerow(['TOTAL', '', len(rows)])\n"
    )
    hints = _lint(tmp_path, "export_customers.py", good_code)
    assert not any("[AST Bug Warning:" in h for h in hints), hints


def test_primary_id_unused_local_is_ast_bug_warning_while_non_id_stays_soft(tmp_path: Path) -> None:
    etl_code = (
        "import csv\n"
        "def run_etl(path):\n"
        "    valid = 0\n"
        "    with open(path, encoding='utf-8') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            rid = row['id']\n"
        "            amt = int(row['amt'])\n"
        "            if amt >= 0:\n"
        "                valid += 1\n"
        "    return valid\n"
    )
    hints_id = _lint(tmp_path, "etl.py", etl_code)
    assert any("[AST Bug Warning: local variable 'rid' (primary ID)" in h for h in hints_id), hints_id

    non_id_code = (
        "def calc(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        note = item.get('note')\n"
        "        total += item['amt']\n"
        "    return total\n"
    )
    hints_non_id = _lint(tmp_path, "calc.py", non_id_code)
    assert any("[AST Warning: local variable 'note'" in h for h in hints_non_id), hints_non_id
    assert not any("[AST Bug Warning:" in h for h in hints_non_id), hints_non_id


def test_loop_reset_seen_ids_and_indented_return_caught(tmp_path: Path) -> None:
    bad_etl = (
        "import csv\n"
        "def run_etl(path):\n"
        "    valid_rows = 0\n"
        "    rejected_rows = 0\n"
        "    total = 0\n"
        "    with open(path, encoding='utf-8') as f:\n"
        "        for row in csv.DictReader(f):\n"
        "            rid = row['id']\n"
        "            if not rid:\n"
        "                rejected_rows += 1\n"
        "                continue\n"
        "            seen_ids = set()\n"
        "            if rid in seen_ids:\n"
        "                rejected_rows += 1\n"
        "                continue\n"
        "            seen_ids.add(rid)\n"
        "            valid_rows += 1\n"
        "            total += int(row['amt'])\n"
        "            return {'valid_rows': valid_rows, 'rejected_rows': rejected_rows, 'total': total}\n"
    )
    hints = _lint(tmp_path, "etl.py", bad_etl)
    joined = "\n".join(hints)
    assert "'seen_ids' is reset to an empty collection" in joined
    assert "unconditional 'return'" in joined


def test_loop_clean_idioms_not_flagged(tmp_path: Path) -> None:
    good_code = (
        "def find_first(items, target):\n"
        "    for x in items:\n"
        "        if x == target:\n"
        "            return x\n"
        "    return None\n"
        "\n"
        "def first_item(items):\n"
        "    for x in items:\n"
        "        return x\n"
        "    return None\n"
        "\n"
        "def dedup(rows):\n"
        "    seen_ids = set()\n"
        "    out = []\n"
        "    for r in rows:\n"
        "        if r in seen_ids:\n"
        "            continue\n"
        "        seen_ids.add(r)\n"
        "        out.append(r)\n"
        "    return out\n"
    )
    hints = _lint(tmp_path, "clean_loops.py", good_code)
    assert not any("[AST Bug Warning:" in h for h in hints), hints


def test_executor_normalizes_dot_slash_and_redirects_verifier_tamper() -> None:
    cfg = HarnessConfig(max_executor_turns_per_step=4)
    registry = ToolRegistry()

    def _edit_file(path: str, target: str = "", replacement: str = "") -> str:
        if path == "./etl.py":
            return (
                "Patched ./etl.py.\n"
                "[AST Bug Warning: local variable 'rid' (primary ID) assigned at line 5 in 'run_etl' is never used or validated]"
            )
        if path == "etl_verify.py":
            return "Blocked (etl_verify.py): cannot modify protected verification script."
        return "OK"

    registry.register(
        ToolSpec(
            name="edit_file",
            description="Edit file",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
            },
            handler=_edit_file,
            group="core",
            read_only=False,
        )
    )

    router = MagicMock()
    router.chat = AsyncMock(
        side_effect=[
            LLMResponse(
                content="",
                tool_calls=[ToolCall(call_id="c1", name="edit_file", arguments={"path": "./etl.py"})],
                model_id="m",
                provider="p",
            ),
            LLMResponse(
                content="",
                tool_calls=[ToolCall(call_id="c2", name="edit_file", arguments={"path": "etl_verify.py"})],
                model_id="m",
                provider="p",
            ),
            LLMResponse(
                content="Done.",
                tool_calls=[],
                model_id="m",
                provider="p",
            ),
        ]
    )

    folder = ObservationFolder(cache=MagicMock())
    executor = DisposableExecutor(cfg, router, registry, folder)
    step = PlanStep(index=1, objective="Fix ETL", acceptance_criteria="ok", profile=ProfileName.BUILDER)
    receipt = asyncio.run(executor.execute_step(step))
    assert len(receipt.tool_events) == 2
    tamper_out = receipt.tool_events[1].output
    assert "[Active Bug in Your Code]:" in tamper_out
    assert "etl.py" in tamper_out
    assert "./etl.py" not in tamper_out.split("instead:")[0]


def test_v23_matrix_caps_and_scorecard_builder() -> None:
    assert MATRIX_CAP_USD >= 0.34
    assert FAMILY_AGENT_CAPS_USD["Compact 24B-32B"] >= 0.024
    assert FAMILY_AGENT_CAPS_USD["DeepSeek"] >= 0.082
    md = build_scorecard_v23_markdown(
        families=[
            (
                "Qwen MoE",
                ModelInfo(
                    model_id="qwen/qwen3-235b-a22b-2507",
                    name="Qwen",
                    prompt_cost=0.1e-6,
                    completion_cost=0.2e-6,
                ),
            )
        ],
        scores=[
            MatrixScore("Qwen MoE", "qwen/qwen3-235b-a22b-2507", "Suite 8 (ETL)", "R1 Cold", "AI Harness v1", True, "ok", 1000, 0, 100, 0.0001, 3, 1000.0, 0),
            MatrixScore("Qwen MoE", "qwen/qwen3-235b-a22b-2507", "Suite 8 (ETL)", "R1 Cold", "Hermes Baseline", False, "fail", 2000, 0, 200, 0.0002, 5, 2000.0, 0),
        ],
        gate_ok=True,
        total_spend=0.0003,
        elapsed_s=3.0,
    )
    assert "v23" in md
    assert "AI Harness v1" in md
