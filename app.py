
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel, Field

from src.rag.search import RAGSearch
from src.rag.vectorstore import VectorStore

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SESSIONS_DIR = BASE_DIR / "vector_store" / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
MAX_PDF_SIZE_MB = int(os.getenv("MAX_PDF_SIZE_MB", "20"))
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024

app = FastAPI(title="PDF RAG Chatbot")

cors_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=3, max_length=120)
    question: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=10)
    api_key: Optional[str] = None


def _safe_session_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,120}", value):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")
    return value


def _extract_api_key(authorization: Optional[str], body_key: Optional[str]) -> Optional[str]:
    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if body_key and body_key.strip():
        return body_key.strip()
    env_key = os.getenv("GROQ_API_KEY")
    return env_key.strip() if env_key else None


@app.get("/")
def home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...), session_id: Optional[str] = Form(default=None)) -> dict:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    if file.content_type and file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=400, detail="Invalid file type. Upload a PDF.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > MAX_PDF_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF is too large. Max size is {MAX_PDF_SIZE_MB}MB.",
        )

    resolved_session_id = _safe_session_id(session_id) if session_id else uuid.uuid4().hex
    session_dir = SESSIONS_DIR / resolved_session_id
    if session_dir.exists():
        shutil.rmtree(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = session_dir / "document.pdf"
    with open(pdf_path, "wb") as f:
        f.write(file_bytes)

    try:
        documents = PyPDFLoader(str(pdf_path)).load()
        store = VectorStore(str(session_dir / "vector_store"))
        store.build_from_documents(documents)
    except Exception as exc:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}") from exc

    return {
        "status": "ready",
        "session_id": resolved_session_id,
        "file_name": filename,
        "chunks_indexed": len(store.metadata),
    }


@app.post("/api/chat")
def chat(request: ChatRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    session_id = _safe_session_id(request.session_id)
    api_key = _extract_api_key(authorization, request.api_key)
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Provide a Bearer token or set GROQ_API_KEY for backend dev.",
        )

    store_path = SESSIONS_DIR / session_id / "vector_store"
    if not store_path.exists():
        raise HTTPException(status_code=404, detail="Session not found. Upload a PDF first.")

    try:
        rag = RAGSearch(persist_path=str(store_path))
        answer = rag.search_and_summarize(request.question.strip(), api_key=api_key, top_k=request.top_k)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Indexed data not found for this session.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc

    return {"answer": answer}


@app.post("/api/reset/{session_id}")
def reset_session(session_id: str) -> dict:
    safe_id = _safe_session_id(session_id)
    session_dir = SESSIONS_DIR / safe_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    return {"status": "cleared", "session_id": safe_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
