"""Rank fusion and retrieval orchestration."""
from dataclasses import dataclass, field
from .core import Chunk, retrieve, semantic_retrieve


def chunk_key(chunk: Chunk) -> tuple[str, int, int]:
    return chunk.source, chunk.page, chunk.index


@dataclass
class Hit:
    chunk: Chunk
    score: float
    method_scores: dict[str, float] = field(default_factory=dict)
    method_ranks: dict[str, int] = field(default_factory=dict)
    rerank_score: float | None = None

    def as_dict(self) -> dict:
        return {"source": self.chunk.source, "page": self.chunk.page,
                "chunk": self.chunk.index, "text": self.chunk.text,
                "score": self.score, "method_scores": self.method_scores,
                "method_ranks": self.method_ranks, "rerank_score": self.rerank_score}


def reciprocal_rank_fusion(rankings: dict[str, list[tuple[float, Chunk]]],
                           k: int = 3, constant: int = 60) -> list[Hit]:
    if k < 1 or constant < 1:
        raise ValueError("k and RRF constant must be positive")
    hits: dict[tuple[str, int, int], Hit] = {}
    for method, ranking in rankings.items():
        seen = set()
        for rank, (score, chunk) in enumerate(ranking, 1):
            key = chunk_key(chunk)
            if key in seen:
                continue
            seen.add(key)
            hit = hits.setdefault(key, Hit(chunk, 0.0))
            hit.score += 1 / (constant + rank)
            hit.method_scores[method] = score
            hit.method_ranks[method] = rank
    return sorted(hits.values(), key=lambda h: (-h.score, chunk_key(h.chunk)))[:k]


def search(chunks: list[Chunk], question: str, k: int = 3, method: str = "tfidf",
           constant: int = 60, candidate_k: int = 20,
           min_similarity: float | None = None) -> list[Hit]:
    if k < 1 or candidate_k < k:
        raise ValueError("Require candidate_k >= k >= 1")
    if min_similarity is not None and not -1 <= min_similarity <= 1:
        raise ValueError("Minimum similarity must be between -1 and 1")
    def filtered(ranking):
        return [(score, chunk) for score, chunk in ranking
                if min_similarity is None or score >= min_similarity]
    if method == "hybrid":
        rankings = {"tfidf": filtered(retrieve(chunks, question, candidate_k)),
                    "semantic": filtered(semantic_retrieve(chunks, question, candidate_k))}
        return reciprocal_rank_fusion(rankings, k, constant)
    if method not in {"tfidf", "semantic"}:
        raise ValueError(f"Unknown retrieval method: {method}")
    ranking = filtered((retrieve if method == "tfidf" else semantic_retrieve)(chunks, question, candidate_k))
    seen = set()
    hits = []
    for rank, (score, chunk) in enumerate(ranking, 1):
        key = chunk_key(chunk)
        if key not in seen:
            seen.add(key)
            hits.append(Hit(chunk, score, {method: score}, {method: rank}))
    return hits[:k]
