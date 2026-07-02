# local-deep-researcher

A fully self-hostable deep-research stack you can run on your own
infrastructure: **three-phase orchestration** (clarify -> plan -> iterate
with reflection), a **six-stage retrieval pipeline** over a hybrid
(vector + BM25) index, and an **optional voice layer** for spoken queries
and narrated reports. It runs offline out of the box and upgrades to a
local LLM when one is available.

## Why build this

Hosted deep-research tools send your queries and connected documents to
someone else's cloud. For regulated, IP-sensitive, or data-residency-bound
work that is a non-starter. The fix is to own the whole stack. This
project is an original, minimal implementation of that architecture,
inspired by these open-source building blocks:

- **Onyx** — open-source retrieval / deep-research platform: https://github.com/onyx-dot-app/onyx
- **CrewAI** — multi-agent orchestration: https://github.com/crewAIInc/crewAI
- **Voxtral** — Mistral's open audio model family for the voice layer: https://huggingface.co/mistralai
- **Ollama** — local LLM inference: https://ollama.com

The single-pass "search then dump into the LLM" pattern fails on anything
requiring synthesis: it misses connecting facts, cites near-duplicates as
independent evidence, and never surfaces contradictions. The staged design
here is what fixes each of those.

## What it does

Given a query (typed or spoken), it:

1. **Clarifies** short/ambiguous queries with follow-up questions
   (detailed queries skip this).
2. **Plans** the query into independent exploration directions. The
   planner has no retrieval access, so it produces a plan, not answers.
3. **Iterates**: each direction runs the full retrieval pipeline, then a
   reflection step tracks coverage and gaps and decides whether to
   continue.
4. **Composes** one report, merging and renumbering citations across
   directions and de-duplicating identical evidence.
5. **Narrates** the report through the voice layer.

### The six-stage retrieval pipeline (`retrieval.py`)

1. Query generation — one query becomes parallel variants.
2. Search + recombination — hybrid BM25 + vector retrieval fused with
   Reciprocal Rank Fusion; adjacent chunks merged.
3. LLM selection — keep only relevant chunks (the anti-hallucination gate).
4. Context expansion — pull neighbouring chunks for kept documents.
5. Prompt building — assemble selected sections with citations.
6. Answer synthesis — grounded answer with inline `[n]` citations.

## Code map

| File | Responsibility |
|------|----------------|
| `researcher/retrieval.py` | The 6-stage pipeline: `HybridIndex` (BM25 + TF-cosine), `reciprocal_rank_fusion`, `RetrievalPipeline`, and the `RetrievalTrace` that records each stage. |
| `researcher/orchestrator.py` | `DeepResearcher`: phase 1 clarify, phase 2 plan (no retrieval), phase 3 iterate + reflect, and report composition with unified renumbered citations. |
| `researcher/llm.py` | `LLMClient` — talks to a local Ollama server when reachable; otherwise a deterministic offline mock implementing the same interface (expand / select / synthesize). |
| `researcher/voice.py` | `VoiceLayer` — transcribe a spoken query and narrate a report; text fallback so no audio deps are needed. Swap in a real Voxtral-backed backend. |
| `researcher/corpus.py` | A small built-in mixed web/internal corpus so the demo runs with zero setup. |
| `researcher/__init__.py` | Public exports. |
| `run.py` | End-to-end CLI: (optional voice in) -> research -> `report.md` -> narration. |
| `test_researcher.py` | Pytest suite covering RRF, all retrieval stages, planner isolation, clarification logic, citation merging, and the voice round-trip. |

## Architecture / data flow

```mermaid
flowchart TD
    A[Query<br/>typed or spoken] --> V1[Voice: transcribe]
    V1 --> C{Phase 1: clarify?<br/>short/ambiguous}
    C --> PL[Phase 2: plan<br/>directions, no retrieval]
    PL --> LOOP[Phase 3: for each direction]

    subgraph Retrieval pipeline per direction
        Q[1. query variants] --> S[2. hybrid search + RRF]
        S --> SEL[3. LLM relevance selection]
        SEL --> EXP[4. context expansion]
        EXP --> PB[5. prompt build + citations]
        PB --> SYN[6. grounded synthesis]
    end

    LOOP --> Q
    SYN --> REF{Reflection:<br/>gaps remain?}
    REF -->|yes| LOOP
    REF -->|no| COMP[Compose report<br/>merge + renumber citations]
    COMP --> OUT[report.md]
    OUT --> V2[Voice: narrate]
    V2 --> MP3[narration]
```

## Run it

```bash
pip install -r requirements.txt        # requests + pytest (both optional for core)

python run.py "how does hybrid search work in a deep research pipeline"
python run.py --voice-in query.txt     # spoken-query stand-in
python run.py --mock                   # force the offline mock backend
pytest -q
```

### Using a local LLM

Start Ollama and pull a model, then point the client at it:

```bash
ollama pull llama3
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=llama3
python run.py "..."
```

If the server is unreachable the client transparently uses the offline
mock, so the demo never hard-fails.

## Notes on self-hosting

- No API keys are required for the demo. If you wire in a hosted provider,
  pass its key via an environment variable (e.g. `OPENAI_API_KEY`) and
  never commit secrets.
- The built-in corpus and lexical scoring are stand-ins for a production
  connector layer and dense embeddings. The value here is the *pipeline
  structure*, which maps directly onto a real Onyx + CrewAI + Voxtral
  deployment.
