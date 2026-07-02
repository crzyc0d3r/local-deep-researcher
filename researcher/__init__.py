"""A self-hostable deep research stack: multi-stage retrieval, three-phase
orchestration, and an optional voice layer, all runnable offline."""

from .corpus import default_corpus
from .llm import LLMClient
from .orchestrator import DeepResearcher
from .retrieval import HybridIndex, RetrievalPipeline
from .voice import VoiceLayer

__all__ = [
    "default_corpus",
    "LLMClient",
    "DeepResearcher",
    "HybridIndex",
    "RetrievalPipeline",
    "VoiceLayer",
]
