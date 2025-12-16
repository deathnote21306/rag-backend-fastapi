from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from src.data_loader import load_all_documents

class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.model = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"Initialized EmbeddingGenerator with model: {model_name}")
    
    def split_documents(self, documents: List[str]) -> List[str]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split documents into {len(chunks)} chunks.")
        return chunks
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        chunks = self.split_documents(texts)
        print(f"Generating embeddings for {len([chunk.page_content for chunk in chunks])} chunks...")
        embeddings = self.model.encode([chunk.page_content for chunk in chunks], show_progress_bar=True)
        print(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings