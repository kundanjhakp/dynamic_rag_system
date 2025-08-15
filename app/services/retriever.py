import time
from typing import List, Dict, Any
from langchain.schema import Document
from .embeddings import EmbeddingService

class DocumentRetriever:
    def __init__(self):
        self.embedding_service = EmbeddingService()

    def retrieve_documents(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Retrieve relevant documents for a given query"""
        start_time = time.time()
        
        try:

            retriever = self.embedding_service.get_retriever(
                search_type="similarity",  
                k=max_results
            )

            # Retrieve relevant documents
            retrieved_docs = retriever.get_relevant_documents(query)
            
            retrieval_time = time.time() - start_time
            
            # Format retrieved documents
            sources = []
            for doc in retrieved_docs:
                sources.append({
                    'content': doc.page_content,
                    'title': doc.metadata.get('title', 'Unknown'),
                    'source': doc.metadata.get('source', 'Unknown'),
                    'chunk_id': doc.metadata.get('chunk_id', 0)
                })
            
            return {
                'documents': retrieved_docs,  
                'sources': sources,          
                'retrieval_time': retrieval_time
            }

        except Exception as e:
            print(f"Error retrieving documents: {e}")
            return {
                'documents': [],
                'sources': [],
                'retrieval_time': time.time() - start_time
            }

    def add_documents_to_store(self, documents: List[dict]) -> bool:
        """Add new documents to the vector store"""
        return self.embedding_service.add_documents(documents)
