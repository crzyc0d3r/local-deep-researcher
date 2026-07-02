"""The 6-stage retrieval pipeline.

A single retrieval "pass" is not enough for deep research: one query, one
search, one dump into the LLM produces reports that miss connecting facts
and cite near-duplicates as independent evidence. This module implements
the multi-stage retrieval that fixes that:

1. Query generation   - expand one query into parallel variants.
2. Search + recombine - hybrid (vector + BM25) retrieval fused by
                        Reciprocal Rank Fusion, adjacent chunks merged.
3. LLM selection      - keep only genuinely relevant chunks (this is
                        where hallucinations are kept out).
4. Context expansion  - pull neighbouring chunks for kept documents.
5. Prompt building    - assemble selected sections + citations.
6. Answer synthesis   - grounded answer with inline citations.

Everything runs against a local, in-memory corpus so the demo works with
no external services. The scoring is deliberately simple (lexical), but
the *structure* mirrors a production hybrid-search deep-research stack.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .llm import LLMClient

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _WORD.findall(text.lower())


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    source: str = "web"  # "web" or an internal source name

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.chunk_id}"


@dataclass
class Scored:
    chunk: Chunk
    score: float


@dataclass
class RetrievalTrace:
    """Records what each stage did, for inspection and testing."""

    query_variants: List[str] = field(default_factory=list)
    fused: List[str] = field(default_factory=list)
    selected: List[str] = field(default_factory=list)
    expanded: List[str] = field(default_factory=list)


class HybridIndex:
    """A tiny hybrid index: BM25 lexical + a cosine over bag-of-words.

    Real systems use dense embeddings for the vector arm; here the
    "vector" arm is TF cosine so the whole thing runs offline. Both arms
    return ranked lists that stage 2 fuses with RRF.
    """

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._toks = [tokenize(c.text) for c in self.chunks]
        self._len = [len(t) for t in self._toks]
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 0.0
        self._df: Counter = Counter()
        for toks in self._toks:
            for term in set(toks):
                self._df[term] += 1
        self._n = len(self.chunks)
        self._tf = [Counter(t) for t in self._toks]
        # neighbour lookup for context expansion
        self._by_doc: Dict[str, List[int]] = defaultdict(list)
        for i, c in enumerate(self.chunks):
            self._by_doc[c.doc_id].append(i)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def bm25(self, query: str, top: int) -> List[Scored]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = self._idf(term)
                freq = tf[term]
                denom = freq + self.k1 * (
                    1 - self.b + self.b * self._len[i] / (self._avgdl or 1)
                )
                s += idf * (freq * (self.k1 + 1)) / (denom or 1)
            if s > 0:
                scored.append(Scored(self.chunks[i], s))
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top]

    def vector(self, query: str, top: int) -> List[Scored]:
        q = Counter(tokenize(query))
        qnorm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for i, tf in enumerate(self._tf):
            dot = sum(q[t] * tf[t] for t in q if t in tf)
            dnorm = math.sqrt(sum(v * v for v in tf.values())) or 1.0
            sim = dot / (qnorm * dnorm)
            if sim > 0:
                scored.append(Scored(self.chunks[i], sim))
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top]

    def neighbours(self, chunk: Chunk) -> List[Chunk]:
        idxs = self._by_doc[chunk.doc_id]
        out = []
        for i in idxs:
            c = self.chunks[i]
            if abs(c.chunk_id - chunk.chunk_id) == 1:
                out.append(c)
        return out


def reciprocal_rank_fusion(
    ranked_lists: List[List[Scored]], k: int = 60
) -> List[Scored]:
    """Fuse ranked lists so a doc ranked well by either arm surfaces."""
    agg: Dict[str, float] = defaultdict(float)
    lookup: Dict[str, Chunk] = {}
    for lst in ranked_lists:
        for rank, scored in enumerate(lst):
            agg[scored.chunk.key] += 1.0 / (k + rank + 1)
            lookup[scored.chunk.key] = scored.chunk
    fused = [Scored(lookup[key], score) for key, score in agg.items()]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


class RetrievalPipeline:
    def __init__(self, index: HybridIndex, llm: LLMClient):
        self.index = index
        self.llm = llm

    def run(self, query: str, per_arm: int = 8, keep: int = 6) -> Dict:
        trace = RetrievalTrace()

        # Stage 1: query generation (parallel variants).
        variants = self.llm.expand_query(query)
        trace.query_variants = variants

        # Stage 2: hybrid search + Reciprocal Rank Fusion.
        ranked_lists: List[List[Scored]] = []
        for v in variants:
            ranked_lists.append(self.index.bm25(v, per_arm))
            ranked_lists.append(self.index.vector(v, per_arm))
        fused = reciprocal_rank_fusion(ranked_lists)
        trace.fused = [s.chunk.key for s in fused]

        # Stage 3: LLM relevance selection (the anti-hallucination gate).
        candidates = [s.chunk for s in fused[: max(keep * 2, keep)]]
        selected = self.llm.select_relevant(query, candidates, keep=keep)
        trace.selected = [c.key for c in selected]

        # Stage 4: context expansion via adjacent chunks.
        expanded: List[Chunk] = []
        seen = set()
        for c in selected:
            for chunk in [c, *self.index.neighbours(c)]:
                if chunk.key not in seen:
                    seen.add(chunk.key)
                    expanded.append(chunk)
        trace.expanded = [c.key for c in expanded]

        # Stage 5 + 6: build a cited prompt and synthesize an answer.
        answer, citations = self.llm.synthesize(query, expanded)

        return {
            "answer": answer,
            "citations": citations,
            "chunks": expanded,
            "trace": trace,
        }
