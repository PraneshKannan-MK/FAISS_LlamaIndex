# 📋 PolicyPal — HR Policy Q&A Bot

An AI-powered HR Policy Assistant built with **LlamaIndex + Ollama + Streamlit**.
Runs 100% locally — no OpenAI key needed.

---

## 🗂️ Project Structure

```
hr-policy-bot/
├── data/                  ← HR policy .md files (auto-filled by download_data.py)
├── index_store/           ← FAISS vector index (auto-created by ingest.py)
├── download_data.py       ← Step 1: Clone basecamp/handbook into ./data
├── ingest.py              ← Step 2: Build vector index from docs
├── app.py                 ← Step 3: Streamlit chat UI
├── requirements.txt       ← Python dependencies
├── .env                   ← Ollama config (model names, URL)
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Pull Ollama models
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 3. Download HR policy documents
```bash
python download_data.py
```

### 4. Build the vector index
```bash
python ingest.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## 🔧 Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_LLM_MODEL` | `qwen2.5:3b` | LLM for answering questions |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model for indexing |
| `DATA_DIR` | `./data` | Folder with .md policy files |
| `INDEX_DIR` | `./index_store` | Where FAISS index is saved |

---

## 💡 Data Source

**[basecamp/handbook](https://github.com/basecamp/handbook)** — The real 37signals (Basecamp) employee handbook, open-sourced. Covers benefits, remote work, severance, career growth, and more.

---

## 🧠 How It Works

```
User Question
     ↓
Embed with nomic-embed-text (Ollama)
     ↓
FAISS Similarity Search → Top 4 relevant policy chunks
     ↓
LLM (qwen2.5:3b via Ollama) generates answer with context
     ↓
Answer + Source files shown in chat UI
```
