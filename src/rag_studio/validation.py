"""Citation validation and structured answer metadata.

Reference validation checks identifiers and coverage, not factual entailment.
"""
import re
from .search import Hit

CITATION = re.compile(r"\[(-?\d+)\]")


def validate_answer(text: str, hits: list[Hit]) -> dict:
    ids = [int(match) for match in CITATION.findall(text)]
    invalid = sorted({i for i in ids if i < 1 or i > len(hits)})
    # Associate citations immediately after punctuation with the preceding sentence.
    normalized = re.sub(r"([.!?])\s*((?:\[-?\d+\]\s*)+)",
                        lambda m: " " + m.group(2).strip() + m.group(1) + " ", text)
    segments = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", normalized) if s.strip()]
    claims = []
    for segment in segments:
        refs = list(dict.fromkeys(int(i) for i in CITATION.findall(segment)))
        content = CITATION.sub("", segment).strip()
        # Punctuation, whitespace, symbols and citation IDs alone are not an answer.
        # Keep numeric answers such as "42 [1]" and Unicode letters.
        if any(char.isalnum() for char in content):
            claims.append({"text": content, "citation_ids": refs})
    missing = any(not claim["citation_ids"] for claim in claims)
    status = ("insufficient_evidence" if not hits else
              "invalid_citations" if invalid else
              "empty_answer" if not claims else
              "missing_citations" if not ids or missing else "valid_references")
    sources = [{"citation_id": i, **hit.as_dict()} for i, hit in enumerate(hits, 1)]
    return {"answer": text if status == "valid_references" else None,
            "status": status, "faithfulness_status": "not_evaluated", "invalid_citation_ids": invalid,
            "claims": claims if status == "valid_references" else [],
            "sources": sources,
            "message": None if status == "valid_references" else
            "Cannot answer reliably based on the available documents."}


def insufficient_answer() -> dict:
    return {"answer": None, "status": "insufficient_evidence", "invalid_citation_ids": [],
            "faithfulness_status": "not_evaluated",
            "claims": [], "sources": [],
            "message": "Cannot answer based on the available documents."}
