# RAG Studio

## Project Overview

RAG Studio is a local document question-answering system that allows users to upload their own documents, retrieve relevant information, and ask natural language questions with source references.

It supports a command-line workflow and an optional Streamlit interface.
Possible uses include educational materials and lecture notes, academic
research, business reports, technical manuals, and personal notes. These are
examples of document collections the system can work with.

## Key Features

- PDF, TXT and Markdown ingestion with overlapping text chunks
- TF-IDF, multilingual semantic search and hybrid retrieval
- Optional Cross-Encoder reranking
- Source, page and chunk metadata for retrieved passages
- Optional local Ollama generation with citation reference validation
- CLI and Streamlit interfaces
- Retrieval evaluation with Precision@K, Recall@K and MRR@K

## How It Works

1. The loader extracts text and splits it into overlapping chunks.
2. The CLI's ingest command writes chunks to a JSON index. The Streamlit
   interface parses uploads in a temporary directory and keeps chunks in the
   current session.
3. A retrieval method ranks chunks for the question. Optional reranking
   scores the retrieved candidates again.
4. The interface displays passages and their source metadata. If Ollama
   generation is enabled, the selected passages are sent to the local model.
5. Citation validation checks reference IDs and sentence coverage. It does
   not establish whether the answer is factually supported by the sources.

## Supported File Formats

| Format | Handling |
|---|---|
| PDF | Text extraction with pypdf, preserving page numbers. Scanned PDFs require OCR before ingestion. |
| TXT | UTF-8 text, with optional UTF-8 BOM. |
| Markdown | UTF-8 Markdown treated as text, with optional UTF-8 BOM. |

PDF support is included in the UI extra. For CLI PDF ingestion, install the
PDF extra as shown below.

## Retrieval Methods

| Method | How it works |
|---|---|
| TF-IDF | Ranks chunks by cosine similarity between word-weighted vectors. This is the default. |
| Semantic Search | Encodes the question and chunks with a multilingual Sentence Transformer and ranks their vector similarities. |
| Hybrid Search | Combines TF-IDF and semantic rankings using Reciprocal Rank Fusion (RRF). |
| Reranking | Optionally scores question–passage pairs with a Cross-Encoder and selects the final top-k. |

RRF adds 1 / (constant + rank) for each ranking that contains a chunk.
It matches chunks across rankings by source, page and chunk index, then
combines the matching chunk's rank contributions into a single score.
The CLI's --rrf-constant defaults to 60. The --min-similarity option filters
original retrieval scores before fusion and reranking. Its CLI default is
unset, while Streamlit starts at 0.15. Score distributions differ by method,
so thresholds should be evaluated on representative questions.

## Installation

Use Python 3.11 or newer. From the repository root, create a virtual environment.

~~~bash
python -m venv .venv
~~~

Activate it for your platform.

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

~~~bash
source .venv/bin/activate
~~~

Install the base package for the CLI and TF-IDF retrieval.

~~~bash
python -m pip install -e .
~~~

Optional extras can be installed as needed.

~~~bash
python -m pip install -e ".[pdf]"
python -m pip install -e ".[ui]"
python -m pip install -e ".[semantic]"
~~~

## Quick Start

Index the example documents and retrieve a passage.

~~~bash
rag-studio ingest examples/atlas.md examples/orbit.md
rag-studio ask "When is the Atlas weekly review?" -k 1
~~~

The default index is .data/index.json. Set a different path with the global
--index option before the command.

~~~bash
rag-studio --index .data/custom.json ingest examples/atlas.md
rag-studio --index .data/custom.json ask "When is the Atlas weekly review?" -k 1
~~~

## Streamlit Interface

Install the UI extra and launch from the repository root.

~~~bash
python -m pip install -e ".[ui]"
streamlit run app.py
~~~

Upload PDF, TXT or Markdown files, select **Index documents**, and submit a
question. The interface displays retrieved passages, source metadata and
timing. Optional generation and retrieval settings are available in the sidebar.

Uploads are parsed through a temporary directory and chunks are retained in
the Streamlit session. The UI does not use the CLI's JSON index. Session data
including uploaded documents and the in-memory index is lost when the session
ends. The UI does not create a persistent document library.

## Optional Semantic Search and Reranking

Install Sentence Transformers before using semantic search, hybrid search or
reranking.

~~~bash
python -m pip install -e ".[semantic]"
~~~

The semantic model is
[sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
The default reranker is
[cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).
Its model card lists approximately 0.1 billion parameters and FP32 weights,
roughly 400 MB for weights alone. Runtime memory and disk use vary. Around
2 GB of free RAM is an initial CPU planning estimate, not a measured minimum.

Models are loaded from the local cache. Download the models you choose
explicitly before use. Downloads require internet access and disk space.

~~~bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', allow_patterns=['config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','1_Pooling/config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'])"
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])"
~~~

~~~bash
rag-studio ask "When is the Atlas weekly review?" --semantic
rag-studio ask "When is the Atlas weekly review?" --hybrid --rrf-constant 60
rag-studio ask "When is the Atlas weekly review?" --hybrid --rerank --candidates 20 -k 3
~~~

Reranking adds model inference time and can improve or worsen ordering.
Compare it against the original ranking on your own labeled questions.

## Local LLM Integration with Ollama

Start Ollama locally and install a model. Pass its installed name with
--model to generate an answer from the retrieved passages.

~~~bash
rag-studio ask "When is the Atlas weekly review?" --model llama3.2 --min-similarity 0.15
~~~

In Streamlit, enable **Generate with Ollama** and enter the model name.
The application calls the local Ollama endpoint. Citation validation checks
reference IDs and detected sentence coverage. A valid reference can still
accompany a claim that the source contradicts. The response reports
faithfulness_status as not_evaluated because semantic claim support is not
checked.

## Evaluation

~~~bash
rag-studio evaluate --dataset examples/evaluation.json -k 3
rag-studio evaluate --dataset examples/evaluation.json -k 3 --rerank --candidates 20
~~~

The dataset identifies relevant chunks by source, page and chunk index.

- **Precision@K** is the number of relevant results divided by K.
- **Recall@K** is the fraction of labeled relevant chunks retrieved.
- **MRR@K** averages the reciprocal rank of the first relevant result, with
  zero for misses.

The report includes average retrieval latency and reranking time. Retrieval
timing can include model loading, document and query encoding, and ranking.
Reranking time can include model loading on first use. These timings do not
separately measure model initialization or warm query latency. Methods with
unavailable dependencies are reported as unavailable.

A previous local run with K=3, 20 candidates and RRF constant 60 produced:

| Method | Precision@K | Recall@K | MRR@K |
|---|---:|---:|---:|
| TF-IDF | 0.333 | 1.000 | 1.000 |
| Semantic | Unavailable | Unavailable | Unavailable |
| Hybrid | Unavailable | Unavailable | Unavailable |

Sentence Transformers was unavailable for that run. The bundled corpus has
only two chunks and four questions, so these results are a smoke test.
They do not establish that any method generally outperforms the others.

## Limitations

- Scanned PDFs require OCR before ingestion.
- Citation validation does not verify factual correctness or claim support.
  Empty, punctuation-only or citation-only answers can be rejected with
  `empty_answer`. This content check does not evaluate semantic support.
  Sentence splitting is heuristic.
- Similarity thresholds cannot establish answerability on their own.
- Semantic search recomputes document embeddings and loads the model per
  query. Model loading and reranking can add latency.
- Local model output can be inaccurate. Review source passages and deployment
  settings for your own use case. Local execution alone does not guarantee
  privacy or security.

## Project Structure

~~~text
app.py                       Streamlit entry point
pyproject.toml               Package configuration and optional dependencies
src/rag_studio/
  cli.py                     CLI commands
  core.py                    Loading, chunking, retrieval and Ollama calls
  search.py                  Search orchestration and RRF
  reranking.py               Cross-Encoder adapter
  validation.py              Citation reference checks
  evaluation.py              Retrieval metrics and reports
  ui_helpers.py              Upload and query helpers
  __init__.py
examples/
  atlas.md                   Example document
  orbit.md                   Example document
  evaluation.json            Labeled evaluation questions
tests/                       Unit and interface tests
.github/workflows/tests.yml  Automated test workflow
~~~

Run the test suite from the repository root.

~~~bash
python -m unittest discover -s tests -v
~~~

## Future Improvements

The following are possible extensions and are not currently implemented.

- Document summarization
- Automatic question generation
- Persistent embedding indexes
- Claim-level faithfulness evaluation
