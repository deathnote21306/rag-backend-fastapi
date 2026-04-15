<h1 align="center">AI-Chatbot Assistant — Chat with Your PDFs</h1>

<p align="center">
  <strong>Drop in a PDF. Ask it anything. Get answers grounded in what the document actually says.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-005571?style=flat" />
  <img src="https://img.shields.io/badge/Groq-LLM-F55036?style=flat" />
</p>

---

## What is this?

A retrieval-augmented generation (RAG) chatbot that lets anyone have a real conversation with a PDF. You upload a document — a textbook chapter, a research paper, a contract, lecture notes — and the app turns it into a searchable knowledge base. When you ask a question, the model answers using passages it pulled from *your* document, not from its training data.

No hardcoded secrets. No backend account setup. You paste your own API key into the UI, upload your file, and start chatting. Every session is isolated — indexed text lives in its own folder and disappears when you reset.

---

## Why I built it

Large language models are brilliant generalists and terrible specialists. Ask one about the specific clause on page 47 of a PDF sitting on your desktop and it will happily make something up. I wanted to close that gap — to build, end to end, the pipeline that actually makes an LLM *useful* on private documents.

This project is me learning the RAG stack the hard way: writing the chunker, wiring the embedder, persisting the FAISS index, managing sessions, and handing the retrieved context to the model with a prompt that refuses to hallucinate. The result is small enough to read in an afternoon and honest enough to run on a laptop.

---

## How it works

```
  ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐
  │ PDF file │ -> │  Chunk +     │ -> │ FAISS vector │ -> │ Session  │
  │ upload   │    │  embed       │    │ index (disk) │    │ storage  │
  └──────────┘    └──────────────┘    └──────────────┘    └──────────┘
                                                                │
  ┌──────────┐    ┌──────────────┐    ┌──────────────┐          │
  │ Question │ -> │ Embed query  │ -> │ Top-k chunk  │ <────────┘
  └──────────┘    └──────────────┘    │ retrieval    │
                                      └──────┬───────┘
                                             │
                                      ┌──────▼───────┐    ┌──────────┐
                                      │ Groq LLM +   │ -> │ Grounded │
                                      │ context prompt│    │ answer   │
                                      └──────────────┘    └──────────┘
```

**Step by step:**

1. **Ingestion** — `PyPDFLoader` reads the upload and strips it down to text.
2. **Chunking** — `RecursiveCharacterTextSplitter` slices it into ~1000-character windows with 200-character overlap so context isn't broken mid-sentence.
3. **Embedding** — Each chunk is turned into a 384-dim vector with `all-MiniLM-L6-v2` (sentence-transformers). Fast, local, free.
4. **Indexing** — Vectors are stored in a FAISS index on disk, one per session, so uploads persist across requests but stay isolated.
5. **Retrieval** — A question gets embedded the same way, and FAISS returns the top-k most similar chunks.
6. **Grounded generation** — Those chunks become the context for a prompt sent to Groq's `llama-3.1-8b-instant`. The prompt explicitly tells the model to answer *only* from the context and to flag gaps if the context is thin.

The frontend is intentionally plain HTML/CSS/JS served by FastAPI itself — no framework, no build step.

---

## Tech stack

| Layer | Tool |
|---|---|
| API | FastAPI + Uvicorn |
| PDF parsing | LangChain `PyPDFLoader` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector store | FAISS (CPU), persisted per session |
| LLM | Groq (`llama-3.1-8b-instant`) via `langchain-groq` |
| Frontend | Static HTML/CSS/JS |

---

## Install & run locally

```bash
git clone https://github.com/deathnote21306/rag-backend-fastapi.git
cd rag-backend-fastapi
python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # optional — only needed for backend-side key fallback
uvicorn app:app --reload
```

Open <http://localhost:8000>, paste a Groq API key (starts with `gsk_`), drop in a PDF, and start asking.

**Configuration (`.env`):**

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Optional backend fallback for local dev |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Any Groq chat model |
| `MAX_PDF_SIZE_MB` | `20` | Upload cap |
| `CORS_ORIGINS` | localhost:3000/5173/8000 | Comma-separated allowed origins |

---

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Serves the UI |
| `POST` | `/api/upload` | Upload + index a PDF, returns a `session_id` |
| `POST` | `/api/chat` | Ask a question against a session |
| `POST` | `/api/reset/{session_id}` | Wipe an indexed session |
| `GET` | `/api/health` | Liveness probe |

---

## Project layout

```
app.py                        FastAPI routes, upload handling, session lifecycle
src/rag/embeddings.py         Chunking + sentence-transformer embeddings
src/rag/vectorstore.py        FAISS index persistence and query
src/rag/search.py             Retrieval + grounded prompt construction for Groq
static/                       Minimal HTML/CSS/JS frontend
docs/                         GitHub Pages build of the UI
vector_store/sessions/        Per-session indexes (created at runtime)
```

---

## Design decisions worth noting

- **User-provided keys.** No secrets in the repo, no backend account. Keys live in the browser or (optionally) the user's local `.env`.
- **Per-session isolation.** Each upload gets its own directory. A reset endpoint deletes it cleanly — no shared-state bugs, no leaking one user's PDF into another's answers.
- **CPU-only by design.** `faiss-cpu` and MiniLM keep the footprint small enough to run on a laptop with no GPU.
- **Refusal over hallucination.** The prompt tells the model to say *what's missing* rather than guess when retrieval comes up empty.

---

## Troubleshooting

- **Missing API key** — paste it in the UI, or set `GROQ_API_KEY` in `.env`.
- **Weak or empty answers** — the PDF may be a scanned image (no extractable text), or the question is too broad. Try a more specific question.
- **CORS errors** — add your frontend origin to `CORS_ORIGINS` in `.env`.
- **Dependency issues** — make sure the venv is activated and re-run `pip install -r requirements.txt`.

---

## Screenshots

UI screenshots live in `docs/screenshots/`. Add yours there and they'll render above.

---

Built by [William](https://deathnote21306.github.io/) while learning to stop asking LLMs to lie politely.
