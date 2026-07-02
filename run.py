"""End-to-end demo: (optional voice in) -> deep research -> report -> narration.

Usage:
    python run.py "how does hybrid search work in deep research systems"
    python run.py --voice-in query.txt
    python run.py                      # uses a default query

If an Ollama server is running (OLLAMA_BASE_URL, default localhost:11434)
the pipeline uses it; otherwise it falls back to a deterministic offline
mock so it always runs.
"""

import argparse
import os

from researcher import (
    DeepResearcher,
    HybridIndex,
    LLMClient,
    RetrievalPipeline,
    VoiceLayer,
    default_corpus,
)

DEFAULT_QUERY = "how does hybrid search work in a deep research pipeline"


def main():
    parser = argparse.ArgumentParser(description="Local deep researcher")
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--voice-in", help="Path to a text/audio query file")
    parser.add_argument("--mock", action="store_true", help="Force offline mock LLM")
    parser.add_argument("--out", default="report.md", help="Report output path")
    args = parser.parse_args()

    llm = LLMClient(force_mock=args.mock)
    print(f"LLM backend: {'ollama (' + llm.model + ')' if llm.online else 'offline mock'}\n")

    voice = VoiceLayer()
    query = args.query
    if args.voice_in:
        query = voice.transcribe(args.voice_in)
        print(f"Transcribed query: {query}\n")

    index = HybridIndex(default_corpus())
    pipeline = RetrievalPipeline(index, llm)
    researcher = DeepResearcher(pipeline, llm)

    report = researcher.run(query)

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(report.markdown)
    print(report.markdown)
    print(f"\nReport written to {args.out}")

    narration_path = voice.narrate(report.markdown, "report.mp3")
    print(f"Narration written to {narration_path}")
    print(f"(directions explored: {len(report.findings)})")


if __name__ == "__main__":
    main()
