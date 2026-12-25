"""Phase 4 verification: SQLite FTS5 + local embeddings, Briefing Cards, Pitfalls, SKILL.md lazy loader."""

from __future__ import annotations

from pathlib import Path

from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.librarian import KnowledgeRetriever
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillManager
from harness.knowledge.store import KnowledgeStore


def test_hybrid_search_cards_pitfalls_and_speed(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    cards = BriefingCardManager(store, tmp_path / "cards")
    pitfalls = PitfallLedger(store)
    skills = SkillManager(tmp_path / "skills", tmp_path / "compiled", store=store)
    retriever = KnowledgeRetriever(cards, pitfalls, skills)

    cards.upsert_card(
        scope="workspace:demo",
        title="Router Architecture",
        content="Billing firewall checks price ceilings and spend caps before every OpenRouter call.",
        confidence=0.9,
    )
    # Confirm Markdown artifact was written and syncs back cleanly
    md_files = list((tmp_path / "cards").glob("*.md"))
    assert len(md_files) == 1
    assert cards.sync_from_disk() == 1

    pitfalls.record_pitfall(
        trigger="powershell command chaining",
        error_signature="The token '&&' is not a valid statement separator",
        correct_action="Use ';' instead of '&&' in Windows PowerShell 5.1.",
        scope="os:windows",
    )

    skills.save_skill(
        name="preflight_check",
        description="Run live OpenRouter catalog discovery check",
        body="# Preflight\n\nStep 1: Verify API_KEY.\nStep 2: Run /preflight." + (" detail" * 200),
        triggers=["preflight", "openrouter", "catalog"],
    )

    briefing, elapsed_ms = retriever.build_briefing(
        query="powershell command chaining OpenRouter firewall",
        workspace_name="demo",
        max_tokens=1200,
    )
    assert "Pitfalls" in briefing
    assert "Use ';'" in briefing
    assert "Router Architecture" in briefing
    assert "preflight_check" in briefing
    # Full skill body must NOT be injected during index discovery!
    assert "Step 1: Verify API_KEY" not in briefing
    assert elapsed_ms < 200.0  # comfortably sub-20ms in practice; generous CI guard

    # Full body loads strictly on demand
    body = skills.load_body("preflight_check")
    assert body is not None and "Step 1: Verify API_KEY" in body
    store.close()
