import os
from dotenv import load_dotenv
from src.rag.vectorstore import VectorStore
from langchain_groq import ChatGroq

load_dotenv()

class RAGSearch:
    def __init__(
        self,
        persist_path: str = "vector_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.vector_store = VectorStore(persist_path, embedding_model, chunk_size, chunk_overlap)
        faiss_path = os.path.join(persist_path, "faiss_index.bin")
        meta_path = os.path.join(persist_path, "metadata.pkl")
        if os.path.exists(faiss_path) and os.path.exists(meta_path):
            self.vector_store.load()
        else:
            raise FileNotFoundError(f"No vector store found in {persist_path}.")
    
    def search_and_summarize(self, query: str, api_key: str | None = None, top_k: int = 5) -> str:
        results = self.vector_store.query(query, top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context :
            return "No relevant information found."

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise RuntimeError("Missing API key. Provide it in the request or set GROQ_API_KEY.")

        llm = ChatGroq(
            api_key=resolved_key,
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=0,
        )
        prompt = (
            f"Answer the question using only the provided context.\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "If the context is insufficient, say what is missing."
        )
        response = llm.invoke(prompt)
        return response.content
