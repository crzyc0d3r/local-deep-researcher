"""Three-phase deep-research orchestration.

This mirrors the phase separation that distinguishes deep research from a
single retrieval loop:

* Phase 1 - Clarification: for short/ambiguous queries, generate a few
  follow-up questions; detailed queries skip this.
* Phase 2 - Planning: decompose the query into exploration directions.
  The planner has NO retrieval access - it produces a plan, not answers.
* Phase 3 - Iterative execution: for each direction, run the 6-stage
  retrieval pipeline, then a mandatory reflection step decides coverage,
  gaps, and whether to continue.

The separation matters: the planner never searches, and each research
step gets a self-contained brief, so context does not leak across stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .llm import LLMClient
from .retrieval import RetrievalPipeline


@dataclass
class Reflection:
    covered: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    done: bool = False


@dataclass
class ResearchReport:
    query: str
    clarifications: List[str]
    plan: List[str]
    findings: List[Dict]  # one per executed direction
    reflections: List[Reflection]
    markdown: str


class DeepResearcher:
    def __init__(
        self,
        retrieval: RetrievalPipeline,
        llm: LLMClient,
        max_directions: int = 6,
        max_cycles: int = 8,
    ):
        self.retrieval = retrieval
        self.llm = llm
        self.max_directions = max_directions
        self.max_cycles = max_cycles

    # -- Phase 1 -----------------------------------------------------
    def clarify(self, query: str) -> List[str]:
        # Detailed queries (long, or already scoped) skip clarification.
        if len(query.split()) >= 8:
            return []
        return [
            f"What time range should '{query}' cover?",
            f"Which sources matter most for '{query}' (web vs internal)?",
        ]

    # -- Phase 2 -----------------------------------------------------
    def plan(self, query: str) -> List[str]:
        """Decompose into exploration directions. No retrieval here."""
        base = query.strip().rstrip("?")
        directions = [
            f"{base}: core definition and mechanics",
            f"{base}: evidence and concrete examples",
            f"{base}: limitations, contradictions, or trade-offs",
            f"{base}: comparison with alternatives",
        ]
        return directions[: self.max_directions]

    # -- Phase 3 -----------------------------------------------------
    def _reflect(self, plan: List[str], done_directions: List[str]) -> Reflection:
        covered = list(done_directions)
        gaps = [d for d in plan if d not in done_directions]
        return Reflection(covered=covered, gaps=gaps, done=not gaps)

    def run(self, query: str) -> ResearchReport:
        clarifications = self.clarify(query)
        plan = self.plan(query)

        findings: List[Dict] = []
        reflections: List[Reflection] = []
        done: List[str] = []

        for cycle, direction in enumerate(plan):
            if cycle >= self.max_cycles:
                break
            # Each direction is a self-contained brief for a research agent.
            result = self.retrieval.run(direction)
            findings.append({"direction": direction, **result})
            done.append(direction)
            reflection = self._reflect(plan, done)
            reflections.append(reflection)
            if reflection.done:
                break

        markdown = self._compose(query, clarifications, plan, findings)
        return ResearchReport(
            query=query,
            clarifications=clarifications,
            plan=plan,
            findings=findings,
            reflections=reflections,
            markdown=markdown,
        )

    def _compose(self, query, clarifications, plan, findings) -> str:
        """Merge per-direction answers into one report with unified,
        renumbered citations."""
        lines = [f"# Research report: {query}", ""]
        if clarifications:
            lines.append("## Clarifying questions considered")
            lines += [f"- {c}" for c in clarifications]
            lines.append("")
        lines.append("## Plan")
        lines += [f"- {d}" for d in plan]
        lines.append("")

        unified: List[dict] = []
        seen_text: Dict[str, int] = {}
        lines.append("## Findings")
        for f in findings:
            lines.append(f"\n### {f['direction']}")
            body = f["answer"]
            # Renumber this direction's citations into the global set,
            # de-duplicating identical evidence.
            local_map = {}
            for cit in f["citations"]:
                text = cit["text"]
                if text in seen_text:
                    n = seen_text[text]
                else:
                    n = len(unified) + 1
                    seen_text[text] = n
                    unified.append({**cit, "n": n})
                local_map[cit["n"]] = n
            for old, new in sorted(local_map.items(), reverse=True):
                body = body.replace(f"[{old}]", f"[[{new}]]")
            body = body.replace("[[", "[").replace("]]", "]")
            lines.append(body)

        lines.append("\n## Sources")
        for cit in unified:
            lines.append(f"[{cit['n']}] ({cit['source']}) {cit['text']}")
        return "\n".join(lines)
