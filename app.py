from src.data_loader import load_all_documents
from src.vectorstore import VectorStore
from src.search import RAGSearch

if __name__ == "__main__":
    directory_path = "/Users/bird/Documents/ai chatbot/data"
    #documents = load_all_documents(directory_path)
    store = VectorStore("vector_store")
    #store.build_from_documents(documents)
    store.load()
    #print(store.query("What can you tell me about physical activity and cardiovascular diseases?",top_k = 3))
    rag_search = RAGSearch()
    query = "What are the benefits of regular exercise on mental health?"
    summary = rag_search.search_and_summarize(query, top_k=5)
    print("Summary Response:", summary)