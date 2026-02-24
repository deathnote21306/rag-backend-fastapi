# AI Chatbot (PDF RAG)

A minimal Retrieval-Augmented Generation (RAG) app that lets users:
1. enter their own API key,
2. upload a PDF,
3. index it locally,
4. chat with an LLM using document-grounded context.

The app is designed so anyone who clones the repo can run it locally without hardcoded secrets.

## Tech Stack

- Backend: Python, FastAPI
- RAG pipeline: LangChain loaders/splitter, sentence-transformers, FAISS
- LLM provider: Groq (`langchain-groq`)
- Frontend: lightweight static HTML/CSS/JS served by FastAPI

## Requirements

- Python 3.10+
- pip

## Quick Start (copy/paste)

```bash
git clone <your-repo-url>
cd "ai chatbot"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --reload
```

Open: [http://localhost:8000](http://localhost:8000)

## GitHub Pages (UI)

This repo now includes a GitHub Pages workflow that publishes the UI from `/docs`.

After you push to `main`:

1. In your GitHub repo, go to **Settings -> Pages**.
2. Set **Build and deployment** source to **GitHub Actions**.
3. Wait for the **Deploy UI to GitHub Pages** workflow to finish.
4. Your UI will be available at:
   - `https://<your-github-username>.github.io/<repo-name>/`

Important:
- GitHub Pages hosts only the frontend UI.
- You still need a running backend API URL (FastAPI app), and the Pages UI has a `Backend URL` input for that.
- Your backend must allow your Pages origin in `CORS_ORIGINS`.

## How To Use

1. Enter API key in the UI (`gsk_...`).
2. Upload a PDF and wait for statuses: `Uploading` -> `Indexing` -> `Ready`.
3. Ask questions in chat.
4. Click `Reset / New document` to clear the current session and upload a new file.

## Security Notes

- API keys are user-provided and are not committed to the repo.
- Keys are not written to backend files.
- UI supports optional browser `localStorage` key persistence with an explicit warning and a `Clear key` button.
- For backend-only local dev, you can set `GROQ_API_KEY` in `.env` (optional fallback).

## Configuration

See `.env.example`:

- `GROQ_API_KEY` (optional fallback for backend dev)
- `GROQ_MODEL` (default: `llama-3.1-8b-instant`)
- `MAX_PDF_SIZE_MB` (default: `20`)
- `CORS_ORIGINS` (comma-separated local origins)

## API Endpoints

- `GET /` -> UI
- `POST /api/upload` -> upload + index PDF
- `POST /api/chat` -> ask question for a session
- `POST /api/reset/{session_id}` -> clear indexed session data
- `GET /api/health` -> health check

## Project Structure

- `app.py` - FastAPI app + routes
- `src/rag/vectorstore.py` - embedding index persistence/query
- `src/rag/search.py` - retrieval + LLM response
- `src/rag/embeddings.py` - chunking/embedding generation
- `static/` - minimal frontend UI
- `docs/` - GitHub Pages UI build
- `.github/workflows/deploy-pages.yml` - Pages deployment workflow

## Troubleshooting

- Missing dependencies:
  - Re-run `pip install -r requirements.txt` in activated venv.
- CORS errors in dev:
  - Ensure frontend origin is in `CORS_ORIGINS` (if using a separate dev server).
- `Missing API key` error:
  - Enter key in UI, or set `GROQ_API_KEY` in `.env` for backend fallback.
- Large PDF upload fails:
  - Increase `MAX_PDF_SIZE_MB` in `.env`.
- Empty/weak answers:
  - PDF may have poor extractable text (scanned image PDFs), or ask more specific questions.

## Screenshots

Add screenshots for GitHub visitors:

- `docs/screenshots/api-key-upload-chat.png` (UI overview)
- `docs/screenshots/indexing-ready.png` (upload/index status)

(Placeholders only; add real images when available.)
