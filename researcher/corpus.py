"""A tiny built-in corpus so the demo runs with zero setup.

Documents are split into small chunks tagged with a source, mixing "web"
and "internal" origins to show the unified-search idea: one query spans
both. In a real deployment this is replaced by a connector layer that
indexes web results plus internal sources with per-document permissions.
"""

from typing import List

from .retrieval import Chunk

_DOCS = {
    ("d1", "web"): [
        "Reciprocal Rank Fusion combines several ranked result lists into "
        "one by summing 1/(k+rank) contributions, so a document ranked "
        "highly by any single retriever surfaces in the fused list.",
        "RRF is robust because it needs no score calibration between the "
        "vector and lexical retrievers; only the ranks matter.",
    ],
    ("d2", "web"): [
        "BM25 is a lexical ranking function that rewards rare query terms "
        "via inverse document frequency and applies diminishing returns to "
        "term frequency, controlled by the k1 parameter.",
        "BM25 normalizes for document length with the b parameter so long "
        "documents do not dominate purely by containing more words.",
    ],
    ("d3", "internal-confluence"): [
        "Our internal migration plan moves the PostgreSQL cluster to AWS "
        "in three phases, with the read replicas cut over last.",
        "The migration decision was recorded in the architecture review "
        "and depends on the networking team finishing the VPC peering.",
    ],
    ("d4", "internal-slack"): [
        "In the thread, the team agreed the migration deadline is the end "
        "of Q3, but a later message moved it to mid-Q4 without updating the "
        "planning doc, so the two sources now conflict.",
    ],
    ("d5", "web"): [
        "Deep research systems separate gathering, analysis, and writing "
        "into isolated stages so raw search noise does not leak into the "
        "final report.",
        "A reflection step after each retrieval decides what is covered, "
        "what gaps remain, and whether another cycle is worthwhile.",
    ],
    ("d6", "web"): [
        "Hybrid search pairs dense vector similarity with sparse lexical "
        "matching; the vector arm handles paraphrase while the lexical arm "
        "handles exact terms like error codes.",
    ],
}


def default_corpus() -> List[Chunk]:
    chunks: List[Chunk] = []
    for (doc_id, source), texts in _DOCS.items():
        for i, text in enumerate(texts):
            chunks.append(Chunk(doc_id=doc_id, chunk_id=i, text=text, source=source))
    return chunks
