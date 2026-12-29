"""Streamlit-independent helpers for document ingestion and UI queries."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .core import generate, ingest
from .reranking import rerank
from .search import search
from .validation import insufficient_answer, validate_answer


def ingest_uploads(uploads):
    """Parse (filename, bytes) pairs and keep only chunks in memory."""
    if not uploads:
        raise ValueError("Upload at least one document")
    names = set()
    chunks = []
    with TemporaryDirectory(prefix="rag-studio-") as directory:
        for name, content in uploads:
            name = Path(name.replace("\\", "/")).name
            if not name or name in names or Path(name).suffix.lower() not in {".pdf", ".txt", ".md"}:
                raise ValueError("Use unique PDF, TXT or Markdown filenames")
            names.add(name)
            path = Path(directory) / name
            path.write_bytes(content)
            chunks.extend(replace(c, source=name) for c in ingest([path]))
    if not chunks:
        raise ValueError("No readable text found in the uploaded documents")
    return chunks


def run_query(chunks, question, method="tfidf", k=3, candidates=20, constant=60,
              min_similarity=None, reranker=None, model=None):
    if not question.strip():
        raise ValueError("Enter a question")
    if k < 1 or candidates < k:
        raise ValueError("Candidate count must be at least top-k")
    start = perf_counter()
    hits = search(chunks, question, candidates if reranker else k, method,
                  constant, candidates, min_similarity)
    retrieval_ms = (perf_counter() - start) * 1000
    rerank_ms = 0.0
    if reranker:
        start = perf_counter()
        hits = rerank(question, hits, reranker, k)
        rerank_ms = (perf_counter() - start) * 1000
    answer = None
    if model:
        try:
            answer = (validate_answer(generate(question, [(h.score, h.chunk) for h in hits], model), hits)
                      if hits else insufficient_answer())
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            answer = {"answer": None, "status": "generation_unavailable", "message": str(exc)}
    return {"hits": [h.as_dict() for h in hits], "answer": answer,
            "retrieval_ms": retrieval_ms, "rerank_ms": rerank_ms,
            "insufficient": not hits or (answer is not None and answer["status"] in
                                          {"insufficient_evidence", "empty_answer", "missing_citations", "invalid_citations"})}
