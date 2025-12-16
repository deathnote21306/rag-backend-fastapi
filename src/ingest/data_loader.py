from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import TextLoader, CSVLoader, PyPDFLoader

def load_all_documents(directory: str) -> List[Any]:
    """
    Load all documents from the specified directory using appropriate loaders
    based on file extensions.

    Args:
        directory (str): The path to the directory containing documents.    
    """
    loaders = {
        '.txt': TextLoader,
        '.csv': CSVLoader,
        '.pdf': PyPDFLoader,
    }

    all_documents = []
    dir_path = Path(directory)

    for file_path in dir_path.iterdir():
        if file_path.suffix in loaders:
            loader_class = loaders[file_path.suffix]
            loader = loader_class(str(file_path))
            documents = loader.load()
            all_documents.extend(documents)

    return all_documents