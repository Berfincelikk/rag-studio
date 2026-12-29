# RAG Studio

A local document question-answering project built with Python. Index Markdown,
text and PDF files, retrieve relevant passages, and optionally generate
source-cited answers with a local Ollama model.

## How it works

1. Read documents, preserving PDF page numbers.
2. Split text into overlapping chunks.
3. Rank chunks with TF-IDF cosine similarity or multilingual sentence embeddings.
4. Return evidence with source, page and score. Optionally send the evidence
   to a local language model to produce an answer.

The default mode runs without an API key or third-party Python packages.
It returns passages, so it can be used to inspect retrieval independently.

## Quick start

Requires Python 3.11 or newer. From the repository directory,

**PowerShell**
~~~powershell
$env:PYTHONPATH = "src"
python -m rag_studio.cli ingest examples
python -m rag_studio.cli ask "When is the Atlas weekly review?" -k 1
python -m unittest discover -s tests -v
~~~

**macOS / Linux**
~~~bash
export PYTHONPATH=src
python -m rag_studio.cli ingest examples
python -m rag_studio.cli ask "When is the Atlas weekly review?" -k 1
python -m unittest discover -s tests -v
~~~

The example evidence states that the Atlas review is Thursday at 14:00 UTC.
The index is saved in .data/index.json.

## Install as a command

~~~bash
python -m venv .venv
~~~

Activate the environment, then run

~~~bash
python -m pip install -e ".[pdf,semantic]"
rag-studio ingest examples
rag-studio ask "When is the Atlas weekly review?" --semantic -k 1
~~~

PDF support uses pypdf. Semantic retrieval downloads a multilingual
sentence-transformers model on first use and recomputes embeddings at query
time. For large collections, persist vectors and use a vector index.

For generated answers, start Ollama and install a model of your choice.
Pass its installed name, for example

~~~bash
rag-studio ask "When is the Atlas weekly review?" --model llama3.2 -k 1
~~~

Combine --semantic and --model to use embedding retrieval and generation.
The model runs through the local Ollama endpoint. Verify generated claims
against the returned evidence.

## Project layout

~~~text
src/rag_studio/core.py   Loading, chunking, retrieval and generation
src/rag_studio/cli.py    Command-line interface
examples/               Fictional sample documents
tests/                  Standard-library unit tests
.github/workflows/      Automated tests
~~~

## Current limitations

- Scanned PDFs need OCR before ingestion.
- Keyword retrieval can miss paraphrases and return weak matches.
- Semantic mode always ranks available passages, even for unrelated questions.
- Generated citations are requested in the prompt and are not automatically verified.
- The JSON index stores document text locally. Keep sensitive documents out of Git.

## Next steps

- Add a small labeled evaluation dataset and measure retrieval recall.
- Persist embeddings for faster repeated queries.
- Add an interactive interface and track latency and answer faithfulness.
