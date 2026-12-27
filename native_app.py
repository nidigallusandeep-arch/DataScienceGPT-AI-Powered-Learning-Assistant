"""Native Streamlit interface: same real streaming engine as the notebook."""
import streamlit as st
from assistant import (
    LANGUAGES, STYLES, MAX_QUESTION, get_config, load_roadmap, load_uploads,
    stream_answer, finish_answer, safe_error,
)

st.set_page_config(page_title="DataScienceGPT", page_icon="📚", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1080px; padding-top: 2rem; padding-bottom: 5rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(110, 140, 125, .2);}
[data-testid="stSidebar"] .stButton button {border-radius: 10px;}
.stChatMessage {border-radius: 15px; padding: 1rem;}
.stButton button {transition: border-color .15s, box-shadow .15s; border-radius: 12px;}
.stButton button:hover {box-shadow: 0 3px 12px rgba(8,122,108,.12);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def roadmap(semantic):
    return load_roadmap(semantic)


def get_secret(name, fallback):
    try:
        return str(st.secrets.get(name, fallback))
    except Exception:
        return fallback


if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_kb" not in st.session_state:
    st.session_state.uploaded_kb = None

env_key, env_model = get_config()
with st.sidebar:
    st.title("DataScienceGPT")
    st.caption("Your AI learning workspace")
    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.rerun()
    language = st.selectbox("Language", list(LANGUAGES))
    style = st.selectbox("Response style", list(STYLES), index=1)
    with st.expander("AI settings"):
        entered_key = st.text_input("Groq API key", type="password",
                                    placeholder="Use configured key or enter your own")
        api_key = entered_key.strip() or get_secret("GROQ_API_KEY", env_key).strip()
        model = st.text_input("Model ID", value=get_secret("GROQ_MODEL", env_model)).strip()
        budget = st.select_slider("Answer token budget", options=[1200, 2400, 3000, 4000], value=3000)
        st.caption("One model request per question. Larger answers can use more quota.")
        if not api_key:
            st.info("Configure GROQ_API_KEY in .env, Streamlit secrets, or above.")
    with st.expander("Knowledge base", expanded=True):
        source_type = st.radio("Reference collection", ["Built-in roadmap", "Uploaded documents"])
        semantic = st.checkbox("Optional semantic search (requires model download)", value=False)
        k = st.slider("Relevant passages", 1, 5, 3)
        if source_type == "Uploaded documents":
            files = st.file_uploader("Select documents", type=["zip", "pdf", "txt", "md", "docx", "py"], accept_multiple_files=True)
            st.caption("Relevant excerpts are sent to Groq while answering. Do not upload confidential data.")
            if st.button("Index uploaded documents", use_container_width=True):
                try:
                    with st.spinner("Reading documents…"):
                        st.session_state.uploaded_kb = load_uploads([(f.name, f.getvalue()) for f in files], semantic)
                except Exception:
                    st.session_state.uploaded_kb = None
                    st.error("Unable to index these documents. Check their file format and readable text.")
            if st.button("Clear uploaded index", use_container_width=True):
                st.session_state.uploaded_kb = None
        try:
            with st.spinner("Preparing knowledge base…"):
                kb = roadmap(semantic) if source_type == "Built-in roadmap" else st.session_state.uploaded_kb
            if kb is not None:
                st.success(f"Knowledge base ready · {kb.documents} source records")
                st.caption(f"{len(kb.chunks)} passages · {kb.engine}")
                for warning in kb.warnings[:3]:
                    st.warning(warning)
            else:
                st.info("Index documents to use RAG. General AI answers are still available.")
        except Exception:
            st.warning("Knowledge base unavailable. General AI answers are still available.")
            kb = None
    st.divider()
    st.caption("Live generation via Groq. General AI knowledge is not a live internet search.")

st.title("DataScienceGPT")
st.caption("Learn, practice and explore with your AI tutor.")


def show_sources(rows):
    if not rows:
        return
    with st.expander(f"Sources · {len(rows)} cited passage(s)"):
        for row in rows:
            st.markdown(f"**[{row['id']}] {row['heading']}**")
            st.caption(row["source"])
            # Avoid evaluating Markdown from private uploads as UI instructions.
            st.text(row["text"])


def show_turn(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("error"):
            st.error(message["error"])
        show_sources(message.get("sources", []))


for message in st.session_state.messages:
    show_turn(message)

suggestion = None
if not st.session_state.messages:
    st.header("What would you like to learn?")
    topics = [
        ("Python", "Explain Python programming with an example."),
        ("SQL", "Explain SQL joins with sample tables."),
        ("Statistics", "Explain probability and hypothesis testing."),
        ("Machine Learning", "Explain confusion matrix, precision, recall and F1-score."),
        ("Deep Learning", "How do neural networks learn?"),
        ("Generative AI", "Explain LLMs and transformers."),
        ("RAG", "Explain RAG architecture step by step."),
        ("Interview prep", "Give five data science interview questions with answers."),
    ]
    columns = st.columns(2)
    for i, (title, question) in enumerate(topics):
        if columns[i % 2].button(title, key=f"topic_{i}", use_container_width=True):
            suggestion = question

retry = False
if st.session_state.messages and st.session_state.messages[-1].get("error"):
    retry = st.button("Retry last answer")
typed = st.chat_input("Ask anything about data science or another topic…", max_chars=MAX_QUESTION)
question = typed or suggestion
if retry and not question:
    # The failed assistant turn is replaced; the user question remains unchanged.
    st.session_state.messages.pop()
    question = st.session_state.messages[-1]["content"]
    st.session_state.pending_question = question
    st.rerun()

pending = st.session_state.pop("pending_question", None)
if pending and not question:
    question = pending
    already_shown = True
else:
    already_shown = False

if question and question.strip():
    question = question.strip()
    if not already_shown:
        user_message = {"role": "user", "content": question}
        st.session_state.messages.append(user_message)
        show_turn(user_message)
    # Search only the question being asked, not earlier conversation turns.
    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = ""
        error = None
        sources = []
        cited = []
        try:
            placeholder.caption("Retrieving knowledge and preparing an answer…")
            sources = kb.retrieve(question, k) if kb else []
            for delta in stream_answer(question, sources, api_key, model, language, style, budget):
                answer += delta
                placeholder.markdown(answer + " ▌")
            answer, cited = finish_answer(answer, sources, language)
        except Exception as exc:
            error = safe_error(exc)
        if error:
            if answer:
                placeholder.markdown("**Incomplete response**\n\n" + answer)
            else:
                placeholder.empty()
            st.error(error)
        else:
            placeholder.markdown(answer)
            show_sources(cited)
        st.session_state.messages.append({
            "role": "assistant", "content": ("**Incomplete response**\n\n" + answer) if error and answer else answer,
            "sources": cited, "error": error,
        })
        # Refresh the controls so retry / welcome and chat states are accurate.
        st.rerun()
