import os
from dotenv import load_dotenv
from src.vectorstore import VectorStore
from langchain_groq import ChatGroq

load_dotenv()

class RAGSearch:
    def __init__(self, persist_path: str = "vector_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.vector_store = VectorStore(persist_path, embedding_model, chunk_size, chunk_overlap)
        faiss_path = os.path.join(persist_path, "faiss_index.bin")
        meta_path = os.path.join(persist_path, "metadata.pkl")
        if not os.path.exists(faiss_path) or not os.path.exists(meta_path):
            from data_loader import load_all_documents
            documents = load_all_documents("/Users/bird/Documents/ai chatbot/data")
            self.vector_store.build_from_documents(documents)
        else:
            self.vector_store.load()
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise RuntimeError("Missing GROQ_API_KEY in environment or .env file")

        self.llm = ChatGroq(api_key=groq_api_key, model="llama-3.1-8b-instant", temperature=0)
        print(f"[info] Groq LLM initialized.")
    
    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vector_store.query(query, top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context :
            return "No relevant information found."
        prompt = f"""Summarize the following information in relation to the question: {query}\n\nContext:\n{context}"""
        response = self.llm.invoke(prompt)
        return response.content
