"""Local RAG Studio interface. Launch with: streamlit run app.py"""
import streamlit as st

from rag_studio.reranking import CrossEncoderReranker, DEFAULT_MODEL
from rag_studio.ui_helpers import ingest_uploads, run_query
from rag_studio.evaluation import evaluate, load_dataset, report
from pathlib import Path

st.set_page_config(page_title="RAG Studio", layout="wide")
st.title("RAG Studio")
st.caption("Local document search and source-grounded question answering")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("PDF, TXT or Markdown", type=["pdf", "txt", "md"],
                               accept_multiple_files=True)
    if st.button("Index documents", disabled=not uploads):
        try:
            with st.spinner("Reading documents..."):
                st.session_state["chunks"] = ingest_uploads([(f.name, f.getvalue()) for f in uploads])
                st.session_state.pop("result", None)
                st.session_state.pop("result_settings", None)
            st.success("Documents indexed in this session.")
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            st.error(str(exc))
    chunks = st.session_state.get("chunks", [])
    st.caption(f"{len(chunks)} chunks indexed")
    st.header("Search settings")
    method = st.selectbox("Retrieval method", ["tfidf", "semantic", "hybrid"],
                          format_func={"tfidf": "TF-IDF", "semantic": "Semantic", "hybrid": "Hybrid"}.__getitem__)
    k = st.number_input("Top-k", min_value=1, max_value=50, value=3)
    use_rerank = st.checkbox("Enable reranking")
    candidates = st.number_input("Candidates", min_value=int(k), max_value=200,
                                 value=max(20, int(k)))
    constant = st.number_input("RRF constant", min_value=1, value=60)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.15, 0.01)
    if method != "tfidf" or use_rerank:
        st.info("Semantic search and reranking require Sentence Transformers and cached model weights. "
                "See the README for explicit download instructions.")
    model_ok = st.checkbox("Semantic model is installed locally") if method != "tfidf" else True
    generate_answer = st.checkbox("Generate with Ollama")
    model = st.text_input("Ollama model", value="llama3.2", disabled=not generate_answer)

settings = (method, int(k), use_rerank, int(candidates), int(constant), threshold,
            generate_answer, model.strip() if generate_answer else None)
if st.session_state.get("result_settings") != settings:
    st.session_state.pop("result", None)
    st.session_state.pop("result_settings", None)

st.subheader("Ask a question")
with st.form("question"):
    question = st.text_input("Question about your documents")
    submitted = st.form_submit_button("Search", disabled=not chunks or not model_ok)
if submitted:
    st.session_state.pop("result", None)
    try:
        with st.spinner("Retrieving passages..."):
            st.session_state["result"] = run_query(
                chunks, question, method, int(k), int(candidates), int(constant), threshold,
                CrossEncoderReranker(DEFAULT_MODEL) if use_rerank else None,
                model.strip() if generate_answer and model.strip() else None)
            st.session_state["result_settings"] = settings
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        st.error(f"Unable to complete the request. Check model installation and local Ollama availability. {exc}")

result = st.session_state.get("result")
if result:
    if result["insufficient"]:
        st.warning("Evidence is insufficient to answer reliably. Try a more specific question or review the passages.")
    answer = result["answer"]
    st.subheader("Generated answer")
    if answer and answer["answer"]:
        st.write(answer["answer"])
        st.caption(f"Citation status: {answer['status']}. Valid references do not establish factual accuracy.")
    elif answer:
        st.caption(f"Answer withheld · {answer['status']}")
        if answer["status"] == "generation_unavailable":
            st.warning("Ollama generation is unavailable. Check that the local service and model are running.")
    else:
        st.caption("Generation is disabled.")
    st.subheader("Retrieved passages")
    for i, hit in enumerate(result["hits"], 1):
        with st.expander(f"[{i}] {hit['source']} · page {hit['page']} · chunk {hit['chunk']}"):
            st.caption(f"Retrieval score: {hit['score']:.4f}")
            if hit["rerank_score"] is not None:
                st.caption(f"Rerank score: {hit['rerank_score']:.4f}")
            st.text(hit["text"])
    st.subheader("Timing")
    col1, col2 = st.columns(2)
    col1.metric("Retrieval", f"{result['retrieval_ms']:.1f} ms")
    col2.metric("Reranking", f"{result['rerank_ms']:.1f} ms")

with st.expander("Evaluation"):
    st.caption("Evaluate the bundled Atlas and Orbit examples. These results describe the sample dataset.")
    if st.button("Evaluate sample dataset", disabled=not model_ok):
        try:
            with st.spinner("Evaluating sample dataset..."):
                sample = Path(__file__).parent / "examples" / "evaluation.json"
                sample_chunks, cases = load_dataset(sample)
                ranker = CrossEncoderReranker(DEFAULT_MODEL) if use_rerank else None
                scores = evaluate(sample_chunks, cases, methods=(method,), k=int(k),
                                  candidate_k=int(candidates), constant=int(constant),
                                  reranker=ranker, min_similarity=threshold)
                st.code(report(scores, int(k), int(candidates), int(constant)), language="text")
        except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
            st.error(str(exc))
    st.code("rag-studio evaluate --dataset examples/evaluation.json -k 3", language="bash")
