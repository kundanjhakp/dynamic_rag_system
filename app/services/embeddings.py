import os
from typing import List
from threading import Lock
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.schema import Document as LangchainDocument
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np

class LocalSentenceTransformerEmbeddings(Embeddings):
    """Embeddings class using local sentence-transformers model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=True)
        # Ensure embeddings are Python lists
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode([text])
        return embedding[0].tolist()


class EmbeddingService:
    def __init__(self):
        # Initialize local embeddings
        self.embeddings = LocalSentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        self.chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

        self.lock = Lock()
        self.vector_store = None
        self._initialize_vector_store()

    def _initialize_vector_store(self):
        """Initialize ChromaDB vector store with persistence check."""
        if os.path.exists(self.chroma_db_path):
            print(f"Loading existing ChromaDB from {self.chroma_db_path}")
        else:
            print(f"Creating new ChromaDB at {self.chroma_db_path}")

        try:
            self.vector_store = Chroma(
                persist_directory=self.chroma_db_path,
                embedding_function=self.embeddings
            )
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            self.vector_store = Chroma(
                persist_directory=self.chroma_db_path,
                embedding_function=self.embeddings
            )

    def add_documents(self, documents: List[dict]) -> bool:
        """Add documents to the vector store."""
        try:
            langchain_docs = []
            for doc in documents:
                content = doc.get('content', '')
                chunks = self.text_splitter.split_text(content)
                for i, chunk in enumerate(chunks):
                    langchain_docs.append(
                        LangchainDocument(
                            page_content=chunk,
                            metadata={
                                'title': doc.get('title', ''),
                                'source': doc.get('source', ''),
                                'chunk_id': i,
                                **doc.get('metadata', {})
                            }
                        )
                    )

            with self.lock:
                self.vector_store.add_documents(langchain_docs)
                self.vector_store.persist()

            return True
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False

    def get_retriever(self, search_type: str = "similarity", k: int = 5):
        """Return a retriever object from the vector store"""

        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
    )

