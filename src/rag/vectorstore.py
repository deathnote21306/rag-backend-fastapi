import numpy as np
import faiss
from typing import List, Tuple
import pickle
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from src.embeddings import EmbeddingGenerator

class VectorStore:
    def __init__(self, persist_path: str = "vector_store",embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.persist_path = Path(persist_path)
        os.makedirs(self.persist_path, exist_ok=True)
        self.index = None
        self.metadata = []
        self.emdedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[info]loaded embedding model: {embedding_model}")
    
    def build_from_documents(self, documents: List[str]):
        embedder = EmbeddingGenerator(model_name=self.emdedding_model, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = embedder.split_documents(documents)
        embeddings = embedder.generate_embeddings(documents)
        metadatas = [{"text": chunk.page_content} for chunk in chunks]
        self.add_embeddings(np.array(embeddings).astype(np.float32), metadatas)
        self.save()
        print(f"[info] Vector store built and saved to {self.persist_path}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[any]=None):
        dimension = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[info] Added {embeddings.shape[0]} embeddings to the index.")
    
    def save(self):
        faiss_path = os.path.join(self.persist_path, "faiss_index.bin")
        meta_path = os.path.join(self.persist_path, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[info] Saved FAISS index and metadata to {self.persist_path}")
    
    def load(self):
        faiss_path = os.path.join(self.persist_path, "faiss_index.bin")
        meta_path = os.path.join(self.persist_path, "metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[info] Loaded FAISS index and metadata from {self.persist_path}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            result = {
                "metadata": self.metadata[idx],
                "distance": dist
            }
            results.append(result)
        return results
    
    def query(self, query_text: str, top_k: int = 5):
        print(f"[info] Queryin vector store for: {query_text}")
        query_embedding = self.model.encode([query_text]).astype(np.float32)
        results = self.search(query_embedding, top_k)
        return results