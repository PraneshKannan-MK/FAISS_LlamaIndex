"""
app.py  —  PolicyPal: HR Policy Q&A Bot
Streamlit UI powered by LlamaIndex + Ollama (fully local, no OpenAI)
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    load_index_from_storage,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL    = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
EMBED_MODEL  = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
INDEX_DIR    = os.getenv("INDEX_DIR", "./index_store")
APP_TITLE    = os.getenv("APP_TITLE", "PolicyPal")

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📋",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Header card */
    .header-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #1a2744 100%);
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
        border: 1px solid #2d4a7a;
    }
    .header-card h1 {
        color: #e8f0fe;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }
    .header-card p {
        color: #8ab4f8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Chat bubbles */
    .chat-user {
        background: #1e3a5f;
        border-radius: 14px 14px 4px 14px;
        padding: 12px 16px;
        margin: 8px 0 8px 40px;
        color: #e8f0fe;
        font-size: 0.95rem;
        border: 1px solid #2d4a7a;
    }
    .chat-bot {
        background: #1a1f2e;
        border-radius: 14px 14px 14px 4px;
        padding: 14px 18px;
        margin: 8px 40px 8px 0;
        color: #cdd9f5;
        font-size: 0.95rem;
        border: 1px solid #2a3050;
        line-height: 1.65;
    }
    .chat-label-user {
        text-align: right;
        font-size: 0.75rem;
        color: #8ab4f8;
        margin-bottom: 2px;
    }
    .chat-label-bot {
        font-size: 0.75rem;
        color: #5c7ab8;
        margin-bottom: 2px;
    }

    /* Source pills */
    .source-pill {
        display: inline-block;
        background: #1e3a5f;
        color: #8ab4f8;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.75rem;
        margin: 3px 4px 3px 0;
        border: 1px solid #2d4a7a;
    }

    /* Suggested questions */
    .suggest-box {
        background: #141824;
        border: 1px solid #2a3050;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }
    .suggest-box p {
        color: #8ab4f8;
        font-size: 0.82rem;
        margin: 0 0 8px 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Hide streamlit branding */
    #MainMenu, footer { visibility: hidden; }

    /* Hide sidebar completely */
    section[data-testid="stSidebar"] { display: none; }
    [data-testid="collapsedControl"] { display: none; }

    /* Status badge */
    .status-badge {
        display: inline-block;
        background: #0d3321;
        color: #34d399;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        border: 1px solid #065f46;
    }
</style>
""", unsafe_allow_html=True)


# ── Load index (cached) ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_query_engine():
    embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url=OLLAMA_URL)
    llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL, request_timeout=120.0)

    Settings.embed_model = embed_model
    Settings.llm = llm

    # Load persisted FAISS index
    vector_store = FaissVectorStore.from_persist_dir(INDEX_DIR)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=INDEX_DIR,
    )
    index = load_index_from_storage(storage_context)

    query_engine = index.as_query_engine(
        similarity_top_k=4,
        response_mode="compact",
    )
    return query_engine


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-card">
    <h1>📋 PolicyPal</h1>
    <p>Your AI-powered HR Policy Assistant &nbsp;·&nbsp; Powered by LlamaIndex + Ollama &nbsp;·&nbsp;
    <span class="status-badge">● Local &amp; Private</span></p>
</div>
""", unsafe_allow_html=True)


# ── Load engine ────────────────────────────────────────────────────────────────
if not os.path.exists(INDEX_DIR):
    st.error("⚠️ Index not found! Please run `python ingest.py` first.")
    st.stop()

with st.spinner("Loading policy index..."):
    try:
        query_engine = load_query_engine()
    except Exception as e:
        st.error(f"Failed to load index: {e}\nPlease run `python ingest.py` first.")
        st.stop()


# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# ── Suggested questions ────────────────────────────────────────────────────────
SUGGESTED = [
    "What are the maternity/paternity leave policies?",
    "How does the company handle severance packages?",
    "What equipment and tools does the company provide?",
    "How are performance reviews conducted?",
    "What is the remote work / work from home policy?",
]

# Show suggested questions only when chat is empty
if not st.session_state.messages:
    st.markdown('<div class="suggest-box"><p>💡 Try asking</p>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTED):
        with cols[i % 2]:
            if st.button(q, key=f"suggest_{i}", use_container_width=True):
                # Set pending query — will be processed below
                st.session_state.pending_query = q
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# ── Render chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-label-user">You</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-label-bot">PolicyPal</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chat-bot">{msg["content"]}</div>', unsafe_allow_html=True)

        # Show sources if available
        if msg.get("sources"):
            pills = "".join(
                f'<span class="source-pill">📄 {s}</span>' for s in msg["sources"]
            )
            st.markdown(f'<div style="margin: 4px 0 12px 0">{pills}</div>', unsafe_allow_html=True)


# ── Input box ──────────────────────────────────────────────────────────────────
st.divider()
user_input = st.chat_input("Ask about leave, benefits, remote work, severance...")

# ── Unified query handler ──────────────────────────────────────────────────────
# Pick up either chat input OR pending suggested question
query_to_process = None
if user_input:
    query_to_process = user_input
elif "pending_query" in st.session_state and st.session_state.pending_query:
    query_to_process = st.session_state.pending_query
    st.session_state.pending_query = None  # Clear after consuming

if query_to_process:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query_to_process})
    st.markdown(f'<div class="chat-label-user">You</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chat-user">{query_to_process}</div>', unsafe_allow_html=True)

    # Query the index
    with st.spinner("Searching policies..."):
        try:
            response = query_engine.query(query_to_process)
            answer = str(response)

            # Extract source file names
            sources = []
            if hasattr(response, "source_nodes"):
                for node in response.source_nodes:
                    fname = node.metadata.get("file_name", "")
                    if fname and fname not in sources:
                        sources.append(fname)

        except Exception as e:
            answer = f"Sorry, I ran into an error: {e}"
            sources = []

    # Add bot message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

    # Render bot response
    st.markdown(f'<div class="chat-label-bot">PolicyPal</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chat-bot">{answer}</div>', unsafe_allow_html=True)

    if sources:
        pills = "".join(f'<span class="source-pill">📄 {s}</span>' for s in sources)
        st.markdown(f'<div style="margin: 4px 0 12px 0">{pills}</div>', unsafe_allow_html=True)


# ── Floating clear button (top right of main area) ─────────────────────────────
if st.session_state.messages:
    col1, col2 = st.columns([6, 1])
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()