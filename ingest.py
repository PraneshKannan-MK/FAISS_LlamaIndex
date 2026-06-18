"""
ingest.py
Reads all .md files from ./data, builds a FAISS vector index, and saves it to ./index_store.
Run this once before starting the Streamlit app.
"""

import os
from dotenv import load_dotenv

load_dotenv()

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
import faiss

DATA_DIR   = os.getenv("DATA_DIR", "./data")
INDEX_DIR  = os.getenv("INDEX_DIR", "./index_store")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_URL  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

def build_index():
    print("🔧 Setting up embedding model...")
    embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_URL,
    )
    Settings.embed_model = embed_model
    Settings.llm = None  # LLM not needed during ingestion

    print(f"📂 Loading documents from {DATA_DIR}/ ...")
    docs = SimpleDirectoryReader(
        input_dir=DATA_DIR,
        required_exts=[".md"],
        recursive=False,
    ).load_data()

    if not docs:
        print("❌ No documents found! Run download_data.py first.")
        return

    print(f"   Found {len(docs)} document(s). Splitting into chunks...")

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents(docs)
    print(f"   Created {len(nodes)} chunks.")

    print("🧠 Building FAISS index...")
    # Detect embedding dimension by encoding a test string
    test_embed = embed_model.get_text_embedding("test")
    dim = len(test_embed)
    print(f"   Embedding dimension: {dim}")

    faiss_index = faiss.IndexFlatL2(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True,
    )

    os.makedirs(INDEX_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=INDEX_DIR)
    print(f"\n✅ Index saved to {INDEX_DIR}/")
    print("👉 Now run: streamlit run app.py")

if __name__ == "__main__":
    build_index()
