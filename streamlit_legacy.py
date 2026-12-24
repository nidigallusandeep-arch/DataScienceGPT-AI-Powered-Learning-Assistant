"""DataScienceGPT V2: searchable roadmap and Groq-powered RAG tutor."""

import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_core import (
    EMBEDDING_MODEL,
    read_zip,
    make_chunks,
    build_index,
    build_keyword_index,
    hybrid_retrieve,
    keyword_retrieve,
    ask_question,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "data" / "Data_Science_GenAI_Master_Roadmap_With_Definitions.zip"
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="DataScienceGPT", page_icon="📚", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1080px; padding-top: 2.4rem;}
div[data-testid="stChatMessage"] {
    border: 1px solid rgba(128,128,128,.18);
    border-radius: 14px; padding: 1rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def get_secret(name, default=""):
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


if "messages" not in st.session_state:
    st.session_state.messages = []
if "kb" not in st.session_state:
    st.session_state.kb = None
if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = None


def build_knowledge_base(blob, digest, retrieval_mode):
    """Index local text first so search still works without Hugging Face."""
    documents, warnings = read_zip(blob)
    chunks = make_chunks(documents)
    if not chunks:
        raise ValueError("The dataset contains no searchable text.")
    lexical = build_keyword_index(chunks)
    vector_index, embedder = None, None
    fallback = False
    if retrieval_mode == "Hybrid (semantic + keyword)":
        try:
            embedder = get_embedding_model()
            vector_index = build_index(chunks, embedder)
        except Exception:
            fallback = True
            embedder = None
            warnings.append(
                "Semantic embeddings could not be loaded. Keyword search is still available. "
                "Use the Rebuild button to retry when Hugging Face is accessible."
            )
    return {
        "digest": digest,
        "mode": retrieval_mode,
        "documents": len({source for source, _ in documents}),
        "chunks": chunks,
        "keyword_index": lexical,
        "vector_index": vector_index,
        "embedder": embedder,
        "fallback": fallback,
        "warnings": warnings,
    }


def ensure_knowledge_base(blob, digest, retrieval_mode, force=False):
    current = st.session_state.kb
    if (not force and current and current["digest"] == digest
            and current["mode"] == retrieval_mode):
        return current
    new_kb = build_knowledge_base(blob, digest, retrieval_mode)
    st.session_state.kb = new_kb
    return new_kb


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"View retrieved sources ({len(sources)})"):
        for i, source in enumerate(sources, 1):
            st.markdown(f"**[S{i}] {source['heading']}**")
            st.caption(source["source"])
            st.text(source["text"])
            st.divider()


def show_message(msg):
    with st.chat_message(msg["role"]):
        if msg.get("notice"):
            st.info(msg["notice"])
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("sources", []))


def error_message(error):
    status = getattr(error, "status_code", None)
    if status == 401:
        return "Groq authentication failed. Enter your correct API key."
    if status == 403:
        return "Groq denied access. Check your API key and account permissions."
    if status == 404:
        return "Groq model is unavailable. Enter an available chat model ID."
    if status == 429:
        return "Groq rate limit reached. Wait briefly and search again."
    if status == 400:
        return "Groq rejected this request. Check the model ID or reduce retrieved passages."
    if type(error).__name__ in {"APIConnectionError", "APITimeoutError"}:
        return "Could not connect to Groq. Check your internet connection and try again."
    return "The AI answer failed. Check your Groq connection, key and model."


def local_excerpt_answer(sources):
    if not sources:
        return "No matching passages were found. Try a more specific topic."
    sections = [
        "Here are the **matching passages from your knowledge base**. "
        "These are document excerpts, not an AI-generated explanation."
    ]
    for i, source in enumerate(sources[:3], 1):
        sections.append(f"### {source['heading']} [S{i}]\n\n{source['text']}")
    return "\n\n".join(sections)


with st.sidebar:
    st.header("DataScienceGPT")
    st.caption("Dataset and AI settings")

    dataset_mode = st.radio("Knowledge base", ["Built-in roadmap", "Upload a ZIP"])
    upload = None
    if dataset_mode == "Upload a ZIP":
        upload = st.file_uploader("Upload knowledge base", type=["zip"])

    if dataset_mode == "Built-in roadmap":
        blob = DEFAULT_ZIP.read_bytes() if DEFAULT_ZIP.is_file() else None
        if blob is None:
            st.warning("Built-in ZIP missing. Place the original roadmap ZIP in data/ or upload it.")
    else:
        blob = upload.getvalue() if upload is not None else None

    digest = hashlib.sha256(blob).hexdigest() if blob else None
    if digest != st.session_state.active_dataset:
        st.session_state.active_dataset = digest
        st.session_state.kb = None
        st.session_state.messages = []

    api_key = st.text_input("Groq API key", value=get_secret("GROQ_API_KEY"),
                            type="password")
    model = st.text_input("Groq model ID", value=get_secret("GROQ_MODEL", "openai/gpt-oss-20b"))
    answer_style = st.selectbox("Answer style",
                                ["Simple explanation", "Deep explanation", "Interview answer"])
    language = st.selectbox("Language", ["English", "Telugu", "Hindi", "English + Telugu"])
    retrieval_mode = st.radio("Search engine",
                             ["Hybrid (semantic + keyword)", "Keyword (fast, offline)"], index=1)
    top_k = st.slider("Number of sources", 3, 10, 6)
    st.caption("API key is optional for local search. AI answers require Groq.")
    st.caption("Groq receives selected excerpts, recent messages and your question.")

    rebuild = st.button("Build / rebuild knowledge base", use_container_width=True,
                        disabled=blob is None)

    if rebuild:
        try:
            with st.spinner("Indexing the roadmap..."):
                ensure_knowledge_base(blob, digest, retrieval_mode, force=True)
        except Exception as exc:
            st.error(f"Indexing failed ({type(exc).__name__}). Check the ZIP file and packages.")

    status = st.empty()
    metrics = st.empty()

    def update_status():
        kb = st.session_state.kb
        if kb and kb["digest"] == digest and kb["mode"] == retrieval_mode:
            engine = kb["vector_index"]["engine"] + " + BM25" if kb["vector_index"] else "BM25"
            if kb["fallback"]:
                status.warning("Keyword fallback ready • semantic model unavailable")
            else:
                status.success(f"Ready • {engine}")
            with metrics.container():
                st.metric("Documents / pages", kb["documents"])
                st.metric("Searchable text chunks", len(kb["chunks"]))
                if kb["warnings"]:
                    with st.expander("Indexing notes"):
                        for warning in kb["warnings"]:
                            st.text(warning)
        else:
            status.info("Search will automatically build the knowledge base.")
            metrics.empty()

    update_status()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


st.title("DataScienceGPT")
st.caption("Search and learn Data Science, Machine Learning, Generative AI and RAG.")

# Always-visible input, with a real submit button and Enter-to-search support.
with st.form("search_form", clear_on_submit=True):
    question = st.text_input("Ask your question", placeholder="What is Machine Learning?",
                             max_chars=1500, label_visibility="collapsed")
    submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

if not st.session_state.messages:
    st.caption("Try: What is Python? | Explain Regression | RAG workflow | SQL joins")

for msg in st.session_state.messages:
    show_message(msg)

if submitted:
    question = question.strip()
    if not question:
        st.warning("Please enter a question.")
    elif blob is None:
        st.warning("Select the built-in roadmap or upload a dataset ZIP first.")
    else:
        previous = list(st.session_state.messages)
        user_message = {"role": "user", "content": question}
        st.session_state.messages.append(user_message)
        show_message(user_message)

        with st.chat_message("assistant"):
            sources = []
            notice = None
            try:
                with st.spinner("Searching the knowledge base..."):
                    kb = ensure_knowledge_base(blob, digest, retrieval_mode)
                    update_status()

                    try:
                        sources = hybrid_retrieve(
                            question, kb["chunks"], kb["vector_index"],
                            kb["keyword_index"], kb["embedder"], top_k
                        )
                    except Exception:
                        sources = keyword_retrieve(question, kb["chunks"],
                                                   kb["keyword_index"], top_k)

                if not sources:
                    answer = "No matching passages found. Please try a more specific question."
                elif not api_key.strip():
                    notice = "Local search succeeded. Add a Groq API key for a generated AI answer."
                    answer = local_excerpt_answer(sources)
                elif not model.strip():
                    notice = "Please enter a Groq chat model ID."
                    answer = local_excerpt_answer(sources)
                else:
                    try:
                        with st.spinner("Generating your answer..."):
                            answer = ask_question(
                                question, sources, api_key.strip(), model.strip(),
                                answer_style, language, previous
                            )
                    except Exception as error:
                        notice = error_message(error) + " Local search results are shown below."
                        answer = local_excerpt_answer(sources)
            except Exception as exc:
                notice = f"Knowledge base search failed ({type(exc).__name__})."
                answer = "Check the dataset ZIP and installed packages, then retry."
            if notice:
                st.info(notice)
            st.markdown(answer)
            show_sources(sources)
            st.session_state.messages.append({
                "role": "assistant", "content": answer,
                "notice": notice, "sources": sources
            })
