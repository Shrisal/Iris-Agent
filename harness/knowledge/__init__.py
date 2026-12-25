"""4-Layer Local Knowledge & Continuous Learning Engine."""

from harness.knowledge.embeddings import LocalEmbedder, cosine_similarity
from harness.knowledge.store import KnowledgeRecord, KnowledgeStore
from harness.knowledge.cards import BriefingCardManager
from harness.knowledge.pitfalls import PitfallLedger
from harness.knowledge.skills import SkillInfo, SkillManager
from harness.knowledge.librarian import Librarian, KnowledgeRetriever

__all__ = [
    "BriefingCardManager",
    "KnowledgeRecord",
    "KnowledgeRetriever",
    "KnowledgeStore",
    "Librarian",
    "LocalEmbedder",
    "PitfallLedger",
    "SkillInfo",
    "SkillManager",
    "cosine_similarity",
]
