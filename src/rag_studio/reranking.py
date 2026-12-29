"""Optional reranking interfaces and a locally cached Cross-Encoder."""
from dataclasses import replace
from typing import Protocol
from .search import Hit

DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage in input order."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 8):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def score(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("Install reranking with pip install -e '.[semantic]'") from exc
            try:
                self._model = CrossEncoder(self.model_name, local_files_only=True)
            except OSError as exc:
                raise RuntimeError(
                    f"Model {self.model_name} is unavailable locally. Download it explicitly "
                    "using huggingface_hub.snapshot_download before reranking."
                ) from exc
        scores = self._model.predict([(question, text) for text in passages],
                                     batch_size=self.batch_size, show_progress_bar=False)
        return [float(score) for score in scores]


def rerank(question: str, candidates: list[Hit], reranker: Reranker, k: int) -> list[Hit]:
    if k < 1:
        raise ValueError("k must be positive")
    if not candidates:
        return []
    scores = reranker.score(question, [hit.chunk.text for hit in candidates])
    if len(scores) != len(candidates):
        raise ValueError("Reranker must return one score per candidate")
    scored = [replace(hit, rerank_score=score) for hit, score in zip(candidates, scores)]
    return sorted(scored, key=lambda hit: -hit.rerank_score)[:k]
