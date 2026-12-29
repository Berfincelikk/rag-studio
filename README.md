# RAG Studio

A local document question-answering workbench with a Python CLI and an optional
Streamlit interface. Retrieve passages from PDF, TXT and Markdown files, inspect
their provenance, and optionally generate answers through local Ollama.

## Architecture

~~~text
Documents → loading → overlapping chunks → JSON index / UI session
                                           ↓
                     TF-IDF / semantic search / hybrid RRF
                                           ↓
                                 optional reranking
                                           ↓
                         evidence + optional Ollama answer
                                           ↓
                        citation validation and source mapping
~~~

- **core.py** handles loading, chunking, TF-IDF, embeddings and Ollama calls.
- **search.py** provides a common result format and reciprocal rank fusion.
- **reranking.py** defines the reranker interface and Cross-Encoder adapter.
- **validation.py** checks numeric citation IDs and maps claims to chunks.
- **evaluation.py** measures retrieval against labeled chunks.
- **cli.py** and **app.py** provide command-line and Streamlit entry points.
- **ui_helpers.py** connects uploads and UI requests to the shared components.

## Quick start

Python 3.11 or newer is required. From the repository root,

~~~bash
python -m venv .venv
~~~

Activate the environment using the command for your platform.

~~~powershell
.venv\Scripts\Activate.ps1
~~~

~~~bash
source .venv/bin/activate
~~~

Install the package and try the dependency-free TF-IDF workflow.

~~~bash
python -m pip install -e .
rag-studio ingest examples/atlas.md examples/orbit.md
rag-studio ask "When is the Atlas weekly review?" -k 1
~~~

The default index is .data/index.json. The CLI accepts an alternative index
with the global --index option before the command.

## Streamlit

~~~bash
python -m pip install -e ".[ui]"
streamlit run app.py
~~~

Upload files and select Index documents. The interface parses uploads in a
temporary local directory and retains chunks in the Streamlit session. It does
not write uploads into the repository. Session data is lost when the session
ends. PDF extraction requires pypdf, included in the UI extra.

For generated answers, start Ollama locally and install a model. Enable
Generate with Ollama and enter its installed model name. Retrieval remains
visible if generation fails.

## Semantic search and reranking

Install the optional dependencies first.

~~~bash
python -m pip install -e ".[semantic]"
~~~

The semantic model is
[sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
The optional reranker is
[cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).
Its model card lists approximately 0.1 billion parameters and FP32 weights,
or roughly 400 MB for weights alone. Allow additional disk space and RAM for
the runtime. Around 2 GB of free RAM is an initial CPU planning estimate, not a
measured minimum. Batch size and device affect memory use.

Models load from the local cache. Download only the models you choose using
these explicit commands. Downloads require internet access and disk space.

~~~bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])"
~~~

Select a retrieval method or enable reranking in the UI. CLI examples follow.

~~~bash
rag-studio ask "When is the Atlas weekly review?" --semantic
rag-studio ask "When is the Atlas weekly review?" --hybrid --rrf-constant 60
rag-studio ask "When is the Atlas weekly review?" --hybrid --rerank --candidates 20 -k 3
rag-studio ask "When is the Atlas weekly review?" --model llama3.2 --min-similarity 0.15
~~~

Hybrid search combines ranks using 1 / (constant + rank). It deduplicates
chunks by source, page and chunk index. Original method scores and ranks remain
available in the result. Reranking scores question–passage pairs and returns
the final top-k. It adds inference cost and can improve or worsen ordering.

The similarity threshold applies to original retrieval scores before fusion
and reranking. TF-IDF and semantic scores have different distributions. Tune
thresholds on representative labeled questions.

## Evaluation

~~~bash
rag-studio evaluate --dataset examples/evaluation.json -k 3
rag-studio evaluate --dataset examples/evaluation.json -k 3 --rerank --candidates 20
~~~

The fixed dataset labels relevant source/page/chunk tuples. Precision@K is
the number of relevant results divided by K. Recall@K is the fraction of
labeled relevant chunks found. MRR@K averages the reciprocal rank of the first
relevant result, with zero for misses. Scores are averaged over questions.
Latency includes retrieval and, when enabled, separately measured reranking.
Initial model loading can dominate the timing.

A local run with K=3, 20 candidates and RRF constant 60 produced

| Method | Precision@K | Recall@K | MRR@K |
|---|---:|---:|---:|
| TF-IDF | 0.333 | 1.000 | 1.000 |
| Semantic | unavailable | unavailable | unavailable |
| Hybrid | unavailable | unavailable | unavailable |

Sentence Transformers was unavailable for that run. No semantic or hybrid
quality results were measured. The tiny example corpus has only two chunks,
so these scores cannot establish a general advantage for any method. Add
representative labeled documents and questions before drawing conclusions.

## Reliability and limitations

Citation validation checks that numeric references exist and that detected
sentence segments contain citations. Invalid or missing references cause the
generated answer to be withheld. Source mappings identify the retrieved chunks.
A valid citation does not prove that the cited passage supports the claim.
Citation-only answers and answers containing only whitespace, punctuation or
symbols are withheld with `empty_answer`. The content check accepts Unicode
letters and digits, including numeric answers. It does not determine whether
arbitrary text is meaningful.

The response includes `faithfulness_status: "not_evaluated"` for all validation
outcomes. The existing `valid_references` status checks reference IDs and
sentence coverage only. For example, a Friday answer citing a Thursday source
can still have valid references. No semantic claim-support check is performed.
Sentence splitting is heuristic and can misclassify abbreviations or formatting.
A similarity threshold can reject weak matches but cannot establish answerability.
Scanned PDFs require OCR. The current semantic implementation recomputes
embeddings per query, which can be slow. Local model output may be inaccurate.

## Tests

~~~bash
python -m unittest discover -s tests -v
~~~

The standard-library tests cover retrieval, fusion, evaluation, reranking,
citation handling and UI helpers. Streamlit startup is tested when installed.
Model-dependent behavior is exercised with fakes in unit tests.
