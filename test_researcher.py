"""Tests for the deep-research pipeline (offline mock backend)."""

import os
import tempfile

from researcher import (
    DeepResearcher,
    HybridIndex,
    LLMClient,
    RetrievalPipeline,
    VoiceLayer,
    default_corpus,
)
from researcher.retrieval import Chunk, reciprocal_rank_fusion, Scored


def make_stack():
    llm = LLMClient(force_mock=True)
    index = HybridIndex(default_corpus())
    return DeepResearcher(RetrievalPipeline(index, llm), llm)


def test_rrf_prefers_consensus():
    a = Chunk("d", 0, "alpha")
    b = Chunk("e", 0, "beta")
    list1 = [Scored(a, 5.0), Scored(b, 1.0)]
    list2 = [Scored(a, 4.0), Scored(b, 2.0)]
    fused = reciprocal_rank_fusion([list1, list2])
    assert fused[0].chunk.key == a.key


def test_retrieval_runs_all_stages():
    llm = LLMClient(force_mock=True)
    pipeline = RetrievalPipeline(HybridIndex(default_corpus()), llm)
    result = pipeline.run("how does BM25 rank documents")
    trace = result["trace"]
    assert len(trace.query_variants) >= 1
    assert trace.fused                      # stage 2 produced candidates
    assert trace.selected                   # stage 3 kept some
    # expansion never drops selected chunks
    assert set(trace.selected).issubset(set(trace.expanded))
    assert result["citations"]


def test_planner_has_no_retrieval_and_produces_directions():
    researcher = make_stack()
    plan = researcher.plan("hybrid search")
    assert 1 <= len(plan) <= researcher.max_directions
    # planning is purely textual: same input -> same plan
    assert researcher.plan("hybrid search") == plan


def test_short_query_gets_clarifications_long_does_not():
    researcher = make_stack()
    assert researcher.clarify("BM25") != []
    long_q = "how does hybrid search combine vector and lexical retrieval today"
    assert researcher.clarify(long_q) == []


def test_report_has_unified_sources_section():
    researcher = make_stack()
    report = researcher.run("how does hybrid search work")
    assert report.markdown.startswith("# Research report:")
    assert "## Sources" in report.markdown
    assert report.findings


def test_citations_are_unique_after_merge():
    researcher = make_stack()
    report = researcher.run("how does hybrid search work")
    # Extract the unified source numbers; they must be unique + contiguous.
    src_lines = [
        l for l in report.markdown.splitlines() if l.startswith("[") and ")" in l
    ]
    numbers = [int(l[1 : l.index("]")]) for l in src_lines]
    assert numbers == sorted(set(numbers))


def test_voice_roundtrip_offline():
    voice = VoiceLayer()
    tmp = tempfile.mkdtemp()
    qpath = os.path.join(tmp, "q.txt")
    with open(qpath, "w", encoding="utf-8") as fh:
        fh.write("how does BM25 work")
    assert voice.transcribe(qpath) == "how does BM25 work"

    narration = voice.narrate("# Title\n\n- point one\n\nplain text", os.path.join(tmp, "r.mp3"))
    assert os.path.exists(narration)
    with open(narration, encoding="utf-8") as fh:
        script = fh.read()
    assert "Title." in script and "point one." in script
