"""LLM client with an offline deterministic fallback.

The whole point of this project is a *self-hosted* research stack, so the
default backend is a local Ollama server. If Ollama is not reachable, the
client falls back to a deterministic mock so the demo and tests run
anywhere with no network and no API keys.

The mock is not a language model - it uses simple lexical heuristics - but
it implements the same interface the pipeline calls, so the orchestration
logic is exercised end to end.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Sequence, Tuple

try:  # requests is optional; only needed to talk to a real backend.
    import requests
except Exception:  # pragma: no cover
    requests = None


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class LLMClient:
    """Talks to Ollama when available, else uses a deterministic mock."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        force_mock: bool = False,
    ):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3")
        self.base_url = base_url or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.force_mock = force_mock
        self.online = (not force_mock) and self._probe()

    def _probe(self) -> bool:
        if requests is None:
            return False
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def _generate(self, prompt: str) -> str:
        """Raw completion via Ollama (only used when online)."""
        r = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json().get("response", "")

    # -- Stage 1: query expansion ------------------------------------
    def expand_query(self, query: str) -> List[str]:
        if self.online:
            prompt = (
                "Rewrite the research query into 3 diverse search queries "
                "(a semantic rephrase, a keyword form, and a broader form). "
                "Return one per line.\nQuery: " + query
            )
            try:
                lines = [l.strip() for l in self._generate(prompt).splitlines()]
                variants = [query] + [l for l in lines if l][:3]
                return list(dict.fromkeys(variants))
            except Exception:
                pass
        return self._mock_expand(query)

    @staticmethod
    def _mock_expand(query: str) -> List[str]:
        toks = _tokens(query)
        variants = [query]
        if len(toks) > 2:
            variants.append(" ".join(toks[:2]))          # broader
            variants.append(" ".join(sorted(set(toks)))) # keyword bag
        else:
            variants.append(" ".join(toks))
        return list(dict.fromkeys(variants))

    # -- Stage 3: relevance selection --------------------------------
    def select_relevant(self, query, candidates: Sequence, keep: int) -> List:
        if self.online:
            listing = "\n".join(f"[{i}] {c.text}" for i, c in enumerate(candidates))
            prompt = (
                f"Query: {query}\nReturn a JSON list of the indices of the "
                f"chunks that are actually relevant (max {keep}).\n{listing}"
            )
            try:
                idxs = json.loads(re.search(r"\[.*\]", self._generate(prompt), re.S).group())
                picked = [candidates[i] for i in idxs if 0 <= i < len(candidates)]
                if picked:
                    return picked[:keep]
            except Exception:
                pass
        return self._mock_select(query, candidates, keep)

    @staticmethod
    def _mock_select(query, candidates: Sequence, keep: int) -> List:
        q = set(_tokens(query))
        scored = []
        for c in candidates:
            overlap = len(q & set(_tokens(c.text)))
            if overlap > 0:
                scored.append((overlap, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:keep]]

    # -- Stages 5 + 6: prompt build + grounded synthesis -------------
    def synthesize(self, query, chunks: Sequence) -> Tuple[str, List[dict]]:
        citations = [
            {"n": i + 1, "doc_id": c.doc_id, "source": c.source, "text": c.text}
            for i, c in enumerate(chunks)
        ]
        if self.online:
            context = "\n".join(f"[{c['n']}] {c['text']}" for c in citations)
            prompt = (
                "Answer the question using ONLY the sources. Cite with [n].\n"
                f"Question: {query}\nSources:\n{context}"
            )
            try:
                return self._generate(prompt).strip(), citations
            except Exception:
                pass
        return self._mock_synthesize(query, citations), citations

    @staticmethod
    def _mock_synthesize(query, citations: List[dict]) -> str:
        if not citations:
            return f"No grounded evidence was found for: {query}"
        lines = [f"Findings for: {query}", ""]
        for c in citations:
            snippet = c["text"].strip()
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            lines.append(f"- {snippet} [{c['n']}]")
        return "\n".join(lines)
