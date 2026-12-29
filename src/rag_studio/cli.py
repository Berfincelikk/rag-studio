"""Command-line interface."""
import argparse
import json
from pathlib import Path
from .core import generate, ingest, load_index, save_index
from .search import search
from .reranking import CrossEncoderReranker, DEFAULT_MODEL, rerank
from .validation import insufficient_answer, validate_answer
from .evaluation import evaluate, load_dataset, report


def search_options(parser):
    parser.add_argument("-k", type=int, default=3, help="Final result count")
    parser.add_argument("--candidates", type=int, default=20, help="Candidate pool per retriever")
    parser.add_argument("--rrf-constant", type=int, default=60)
    parser.add_argument("--min-similarity", type=float, default=None,
                        help="Minimum original retrieval cosine score")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--rerank-model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)


def main():
    parser = argparse.ArgumentParser(description="Local document question answering")
    parser.add_argument("--index", type=Path, default=Path(".data/index.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("ingest", help="Build an index from files or directories")
    add.add_argument("paths", nargs="+", type=Path)
    ask = sub.add_parser("ask", help="Retrieve evidence or generate an answer")
    ask.add_argument("question")
    modes = ask.add_mutually_exclusive_group()
    modes.add_argument("--semantic", action="store_true")
    modes.add_argument("--hybrid", action="store_true")
    ask.add_argument("--model", help="Local Ollama model name for generated answers")
    search_options(ask)
    ev = sub.add_parser("evaluate", help="Compare retrieval methods on a labeled dataset")
    ev.add_argument("--dataset", type=Path, default=Path("examples/evaluation.json"))
    search_options(ev)
    args = parser.parse_args()
    try:
        if args.command == "ingest":
            files = []
            for path in args.paths:
                if path.is_dir():
                    files.extend(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"})
                else:
                    files.append(path)
            chunks = ingest(list(dict.fromkeys(files)))
            if not chunks:
                parser.error("No readable text found")
            save_index(chunks, args.index)
            print(f"Indexed {len(chunks)} chunks into {args.index}")
            return
        if args.k < 1 or args.candidates < args.k or args.rrf_constant < 1:
            raise ValueError("Require candidates >= k >= 1 and RRF constant >= 1")
        if args.min_similarity is not None and not -1 <= args.min_similarity <= 1:
            raise ValueError("Minimum similarity must be between -1 and 1")
        ranker = CrossEncoderReranker(args.rerank_model, args.batch_size) if args.rerank else None
        if args.command == "evaluate":
            chunks, cases = load_dataset(args.dataset)
            results = evaluate(chunks, cases, k=args.k, candidate_k=args.candidates,
                               constant=args.rrf_constant, reranker=ranker,
                               min_similarity=args.min_similarity)
            print(report(results, args.k, args.candidates, args.rrf_constant))
            return
        chunks = load_index(args.index)
        method = "hybrid" if args.hybrid else "semantic" if args.semantic else "tfidf"
        count = args.candidates if ranker else args.k
        hits = search(chunks, args.question, count, method, args.rrf_constant,
                      args.candidates, args.min_similarity)
        if ranker:
            hits = rerank(args.question, hits, ranker, args.k)
        if args.model:
            if hits:
                text = generate(args.question, [(h.score, h.chunk) for h in hits], args.model)
                result = validate_answer(text, hits)
            else:
                result = insufficient_answer()
        else:
            result = {"status": "found" if hits else "no_match",
                      "evidence": [h.as_dict() for h in hits]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
