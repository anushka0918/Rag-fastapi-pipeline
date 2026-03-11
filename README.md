# 🧠 LLMOps — Biomedical RAG Pipeline

A **Retrieval-Augmented Generation (RAG)** pipeline for lung cancer research. Fetches real biomedical data from 4 APIs, builds a searchable vector knowledge base, and lets you ask questions answered by **Google Gemini** — grounded in your own data.

---

## 🎯 What Does This Do?

Instead of asking an AI to guess from general knowledge, this system answers questions using **real, up-to-date cancer research data** that you pull yourself. Ask things like:

- *"What are the latest EGFR-targeted therapies for NSCLC?"*
- *"What does TCGA-LUAD clinical data show about patient survival?"*
- *"What genomic mutations are most common in lung adenocarcinoma?"*

This pattern is called **RAG (Retrieval-Augmented Generation)** — the gold standard for building AI systems that answer from a custom knowledge base.

---

## 🏗️ Architecture

```text
                    ┌─────────────────────────────────┐
                    │        ingestion.py             │
                    │                                 │
  PubMed  ──────────►  fetch_ncbi()                   │
  cBioPortal ───────►  fetch_cbio()             data_raw/
  GDC ──────────────►  fetch_gdc()        ──► build_knowledge_base()
  CGC ──────────────►  fetch_cgc()                    │
                    │        ↓                        │
                    │   Embed with BAAI/bge-small storage/ (vector index)
                    └────────────────────┬────────────┘
                                         │
                    ┌────────────────────▼────────────┐
                    │          main.py                │
                    │       (FastAPI Server)          │
   UI (index.html) ─►  POST /query                    │
                    │ → Embed question & Find top-5   │
                    │ → Send context to Gemini        │
                    │ → Return grounded answer        │
                    └─────────────────────────────────┘
```

> **Key rule:** The embedding model used in `ingestion.py` and `query.py` **must be identical** — both use `BAAI/bge-small-en-v1.5`. Mismatching them breaks retrieval.

---

## 📁 Project Structure

```
llmops/
│
├── ingestion.py          ← Phase 1: fetch data + build vector index
├── main.py               ← Phase 2: FastAPI backend server
├── static/
│   └── index.html        ← The beautiful Pastel Purple UI
├── .env                  ← Secret API keys (never commit to Git!)
├── .gitignore            ← Ignores .env, .venv/, storage/ etc.
│
├── data_raw/             ← Raw documents fetched from APIs
│   ├── research/         ← PubMed abstracts (.txt)
│   ├── clinical_stats/   ← TCGA-LUAD patient data (.md)
│   ├── genomics/         ← GDC + CGC metadata (.json)
│   └── guidelines/       ← Drop NCCN PDFs here manually
│
├── storage/              ← Persisted LlamaIndex vector index
│   ├── default__vector_store.json  ← Embedding vectors (281 KB)
│   ├── docstore.json               ← Document text chunks (187 KB)
│   ├── index_store.json            ← Index registry (3 KB)
│   ├── graph_store.json            ← (unused)
│   └── image__vector_store.json    ← (unused)
│
└── .venv/                ← Isolated Python virtual environment
```

---

## ⚙️ Setup

### 1. Prerequisites
- Python 3.10+
- A `.env` file with the following keys:

```ini
NCBI_EMAIL="your@email.com"
CGC_TOKEN="your_cgc_token"
GEMINI_API_KEY="your_gemini_api_key"
OPENAI_API_KEY="optional_not_used"
```

### 2. Create & activate virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
.venv\Scripts\pip install biopython pybioportal "llama-index>=0.10" pandas tabulate requests python-dotenv llama-index-embeddings-huggingface sentence-transformers llama-index-core google-genai fastapi[all] uvicorn
```

---

## 🚀 Running the Pipeline

### Phase 1 — Build the Knowledge Base

```powershell
.venv\Scripts\python.exe ingestion.py
```

Expected output:
```
✅ Saved 10 NCBI abstracts.
✅ Saved cBioPortal data for luad_tcga.
✅ Saved GDC project summary.
✅ Saved N CGC file records to ./data_raw/genomics/cgc_files.json.
🚀 Knowledge base is live in ./storage
```

> Only re-run this when you want to refresh data or add new documents (e.g., drop PDFs into `data_raw/guidelines/`).

### Phase 2 — Start the Server and UI

Instead of dropping into a command-line script, run the full API and Frontend:

```powershell
.venv\Scripts\uvicorn main:app --reload
```

Then open your browser and go to: **[http://localhost:8000](http://localhost:8000)**

You will see the **NSCLC Knowledge Hub** chat interface. Type any question into the chat and instantly get a response grounded in the ingested biomedical data.

---

## 🔄 `ingestion.py` — Function Reference

### `fetch_ncbi_to_disk(query, max_results)`
- **Source:** NCBI PubMed via Biopython's `Entrez` module
- **Default query:** `"Non-Small Cell Lung Cancer"`, 10 results
- **Output:** `data_raw/research/pubmed_<PMID>.txt` — one file per abstract
- **How it works:** Calls `esearch` to get PubMed IDs, then `efetch` to download each abstract as plain text

### `fetch_cbio_to_disk(study_id)`
- **Source:** cBioPortal (The Cancer Genome Atlas)
- **Default study:** `luad_tcga` — 585 LUAD patients from TCGA
- **Output:** `data_raw/clinical_stats/luad_tcga_summary.md` — top 50 patients as a Markdown table
- **Why Markdown?** LLMs understand Markdown tables natively better than raw CSV

### `fetch_gdc_summary_to_disk()`
- **Source:** NCI Genomic Data Commons public REST API (no auth needed)
- **Endpoint:** `https://api.gdc.cancer.gov/projects/TCGA-LUAD`
- **Output:** `data_raw/genomics/gdc_luad_summary.json`
- **Content:** Project name, primary site, disease types, release status

### `fetch_cgc_files_to_disk(project)`
- **Source:** Seven Bridges Cancer Genomics Cloud API
- **Auth:** `CGC_TOKEN` from `.env`
- **Project:** `sharma_anushkaaaa/nsclc-data`
- **Output:** `data_raw/genomics/cgc_files.json` — up to 50 file records

### `build_knowledge_base()`
- **Reader:** `SimpleDirectoryReader("./data_raw", recursive=True)` — reads all `.txt`, `.md`, `.json`, `.pdf`
- **Embedding:** `BAAI/bge-small-en-v1.5` (local HuggingFace model, free, no API needed)
- **Index:** `VectorStoreIndex` — chunks docs → embeds each chunk → stores vectors
- **Output:** `./storage/` — 31 embedded nodes, persisted to disk

---

## 💬 `query.py` — How It Works

```
Your question
    │
    ▼
Embed question → 384-number vector (BAAI/bge-small-en-v1.5)
    │
    ▼
Compare against 31 stored node vectors → pick top-5 most similar chunks
    │
    ▼
Build prompt: "Context: [5 chunks] ... Question: [yours]"
    │
    ▼
Send to Gemini 2.5 Flash → get answer grounded in your data
```

`similarity_top_k=5` controls how many document chunks are retrieved per query.

---

## 🗃️ What's in `./storage/`?

| File | Contents |
|---|---|
| `default__vector_store.json` | 384-dim float vectors for all 31 nodes |
| `docstore.json` | Original text of every document chunk |
| `index_store.json` | Maps index UUID → list of node IDs |
| `graph_store.json` | Knowledge graph (not yet used) |
| `image__vector_store.json` | Image embeddings (not yet used) |

Think of it as a library: `docstore.json` = the books; `default__vector_store.json` = the card catalogue that lets you find the right book by meaning.

---

## ⚠️ Common Warnings Explained

| Message | Cause | Action |
|---|---|---|
| `unauthenticated requests to the HF Hub` | No `HF_TOKEN` set | Add `HF_TOKEN=...` to `.env` (optional) |
| `LLM is explicitly disabled. Using MockLLM` | `Settings.llm = None` during indexing | Expected — LLM only needed at query time |
| `insufficient_quota` (OpenAI) | OpenAI credits exhausted | Already fixed — using local HuggingFace embeddings |
| `429 Too Many Requests` (Gemini) | Free-tier daily quota hit | Wait 24 hours or upgrade plan |

---

## 📦 Package Reference

| Package | Purpose |
|---|---|
| `biopython` | NCBI Entrez API wrapper for PubMed access |
| `pybioportal` | cBioPortal Python client |
| `requests` | HTTP client for GDC + CGC REST APIs |
| `pandas` | DataFrame for clinical data manipulation |
| `tabulate` | Enables `df.to_markdown()` |
| `python-dotenv` | Loads `.env` into `os.environ` |
| `llama-index` | Core RAG framework |
| `llama-index-embeddings-huggingface` | HuggingFace embedding plugin for LlamaIndex |
| `sentence-transformers` | Runs the `BAAI/bge-small-en-v1.5` model locally |
| `llama-index-llms-gemini` | Gemini LLM plugin for LlamaIndex |
| `google-generativeai` | Google's official Gemini Python SDK |

---

## 🔮 Next Steps

- [ ] Drop NCCN clinical guidelines PDFs into `data_raw/guidelines/` and re-run `ingestion.py`
- [ ] Add more PubMed queries (e.g., `"ALK rearrangement NSCLC"`) for broader coverage
- [ ] Build a Streamlit/Gradio web UI on top of `query.py`
- [ ] Add a `reranker` for more precise retrieval
