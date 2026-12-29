"""Reproducible, chunk-level retrieval evaluation."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from .core import ingest
from .search import chunk_key, search
from .reranking import rerank


def load_dataset(path: Path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    documents = data["documents"]
    cases = data["cases"]
    if not documents or not cases:
        raise ValueError("Dataset needs documents and cases")
    chunks = []
    for document in documents:
        chunks.extend(replace(c, source=document) for c in ingest([path.parent / document]))
    keys = {chunk_key(c) for c in chunks}
    for case in cases:
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError("Each case needs a nonempty question")
        relevant = {(r["source"], r["page"], r["chunk"]) for r in case["relevant"]}
        if not relevant or not relevant <= keys:
            raise ValueError(f"Missing relevant chunks for: {case['question']}")
    return chunks, cases


def metrics(ranked_keys: list[tuple], relevant: set[tuple], k: int) -> dict[str, float]:
    if k < 1 or not relevant:
        raise ValueError("Require k >= 1 and at least one relevant chunk")
    seen = set()
    unique = []
    for key in ranked_keys:
        if key not in seen:
            unique.append(key)
            seen.add(key)
    matches = [key in relevant for key in unique[:k]]
    count = sum(matches)
    rr = next((1 / rank for rank, match in enumerate(matches, 1) if match), 0.0)
    return {"precision": count / k, "recall": count / len(relevant), "mrr": rr}


def evaluate(chunks, cases, methods=("tfidf", "semantic", "hybrid"), k=3,
             candidate_k=20, constant=60, reranker=None, min_similarity=None):
    if not cases or k < 1 or candidate_k < k or constant < 1:
        raise ValueError("Require cases, candidate_k >= k >= 1 and constant >= 1")
    results = {}
    for method in methods:
        baseline, improved = [], []
        rerank_error = None
        try:
            for case in cases:
                relevant = {(r["source"], r["page"], r["chunk"]) for r in case["relevant"]}
                start = perf_counter()
                candidates = search(chunks, case["question"], candidate_k, method,
                                    constant, candidate_k, min_similarity)
                retrieval_ms = (perf_counter() - start) * 1000
                def record(hits, total_ms, rerank_ms):
                    values = metrics([chunk_key(h.chunk) for h in hits], relevant, k)
                    return {**values, "latency_ms": total_ms, "rerank_ms": rerank_ms}
                baseline.append(record(candidates[:k], retrieval_ms, 0.0))
                if reranker is not None and rerank_error is None:
                    try:
                        start = perf_counter()
                        hits = rerank(case["question"], candidates, reranker, k)
                        rerank_ms = (perf_counter() - start) * 1000
                        improved.append(record(hits, retrieval_ms + rerank_ms, rerank_ms))
                    except (ImportError, OSError, RuntimeError) as exc:
                        rerank_error = str(exc)
            def average(rows):
                return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
            results[method] = {"baseline": average(baseline)}
            if rerank_error is not None:
                results[method]["rerank_unavailable"] = rerank_error
            elif reranker is not None:
                results[method]["reranked"] = average(improved)
        except (ImportError, OSError, RuntimeError) as exc:
            results[method] = {"unavailable": str(exc)}
    return results


def report(results, k, candidate_k, constant):
    lines = [f"Retrieval evaluation | K={k} | candidates={candidate_k} | RRF constant={constant}",
             "Timings may include model loading and preparation. Reranking time may include first-use model loading.",
             "", "| Method | Stage | Precision@K | Recall@K | MRR@K | Avg ms | Rerank ms |",
             "|---|---|---:|---:|---:|---:|---:|"]
    notes = []
    for method, stages in results.items():
        if "unavailable" in stages:
            notes.append(f"{method}: unavailable — {stages['unavailable']}")
            continue
        for stage, values in stages.items():
            if stage == "rerank_unavailable":
                notes.append(f"{method} reranking: unavailable — {values}")
                continue
            lines.append(f"| {method} | {stage} | {values['precision']:.3f} | "
                         f"{values['recall']:.3f} | {values['mrr']:.3f} | "
                         f"{values['latency_ms']:.2f} | {values['rerank_ms']:.2f} |")
    return "\n".join(lines + (["", *notes] if notes else []))
