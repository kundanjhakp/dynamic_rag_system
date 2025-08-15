import os
import time
from typing import List, Dict, Any
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from .retriever import DocumentRetriever

class ResponseGenerator:
    def __init__(self):
        self.retriever_service = DocumentRetriever()
        
        # Setup local FLAN-T5 pipeline
        self.llm = None
        self._setup_local_pipeline()
        
        # Setup prompt template for QA
        self._setup_qa_chain()

    def _setup_local_pipeline(self):
        """Setup local Hugging Face pipeline for text generation"""
        try:
            pipe = pipeline(
                "text2text-generation",
                model="google/flan-t5-small", 
                max_length=512,
                temperature=0.7,
                device=-1  # CPU
            )
            self.llm = HuggingFacePipeline(pipeline=pipe)
            print("✅ Local FLAN-T5 pipeline initialized successfully.")
        except Exception as e:
            print(f"Error setting up local pipeline: {e}")
            self.llm = None

    def _setup_qa_chain(self):
        """Setup the RetrievalQA prompt template"""
        prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context provided, just say that you don't know, 
don't try to make up an answer.

Context:
{context}

Question: {question}

Answer:"""
        
        self.prompt = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )

    def _simple_context_response(self, retrieved_docs, question: str) -> str:
        """Fallback method to provide basic context-based response"""
        if not retrieved_docs:
            return "I don't have enough context to answer your question."
        
        context_text = " ".join([doc.page_content for doc in retrieved_docs])
        return f"Based on the provided context: {context_text[:300]}..."

    def _format_context_and_question(self, retrieved_docs, question: str) -> str:
        """Format context and question for the LLM"""
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    
    def generate_response(self, query: str, max_results: int = 5) -> dict:
        start_time = time.time()
        try:
            # 1️⃣ Retrieve relevant docs
            retrieval_result = self.retriever_service.retrieve_documents(query, max_results)
            retrieved_docs = retrieval_result['documents']

            if not retrieved_docs:
                return {
                    'query': query,
                    'response': "I don't have any relevant documents to answer your question.",
                    'sources': [],
                    'retrieval_time': retrieval_result['retrieval_time']
                }

            context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
            formatted_prompt = f"Answer the question based on the following context:\n\n{context_text}\n\nQuestion: {query}\nAnswer:"

            if self.llm:
                response_text = self.llm(formatted_prompt).strip()
            else:
                response_text = self._simple_context_response(retrieved_docs, query)

            return {
                'query': query,
                'response': response_text,
                'sources': retrieval_result['sources'],
                'retrieval_time': retrieval_result['retrieval_time']
            }

        except Exception as e:
            print(f"Error generating response: {e}")
            return {
                'query': query,
                'response': f"Error generating response: {str(e)}",
                'sources': [],
                'retrieval_time': time.time() - start_time
            }


    def add_documents_to_store(self, documents: List[dict]) -> bool:
        """Add new documents to the vector store"""
        return self.retriever_service.add_documents_to_store(documents)
