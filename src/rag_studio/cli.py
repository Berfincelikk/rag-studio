"""Command-line interface."""
import argparse
import json
from pathlib import Path
from .core import answer, generate, ingest, load_index, retrieve, save_index, semantic_retrieve


def main():
    parser = argparse.ArgumentParser(description="Local document question answering")
    parser.add_argument("--index", type=Path, default=Path(".data/index.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("ingest", help="Build an index from files or directories")
    add.add_argument("paths", nargs="+", type=Path)
    ask = sub.add_parser("ask", help="Retrieve evidence for a question")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=3)
    ask.add_argument("--semantic", action="store_true")
    ask.add_argument("--model", help="Local Ollama model name for generated answers")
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
        else:
            chunks = load_index(args.index)
            if args.semantic or args.model:
                hits = (semantic_retrieve if args.semantic else retrieve)(chunks, args.question, args.k)
                result = {"answer": generate(args.question, hits, args.model) if args.model and hits else None,
                          "evidence": [{"source": c.source, "page": c.page, "chunk": c.index,
                                        "score": round(s, 4), "text": c.text} for s, c in hits]}
            else:
                result = answer(chunks, args.question, args.k)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
