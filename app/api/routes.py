import os
import traceback
from fastapi import APIRouter, HTTPException, UploadFile, File
from typing import List
from ..models import QueryRequest, QueryResponse, Document
from ..services import ResponseGenerator, DocumentRetriever
from app.services.embeddings import EmbeddingService
import PyPDF2
import docx
from io import BytesIO

router = APIRouter()

# Initialize services
embedding_service = EmbeddingService()  
response_generator = ResponseGenerator()
document_retriever = DocumentRetriever()

@router.post("/ingest", response_model=dict)
async def ingest_documents(documents: List[Document]):
    """Ingest documents into the vector store"""
    try:
        doc_dicts = [doc.dict() for doc in documents]
        success = document_retriever.add_documents_to_store(doc_dicts)

        if success:
            return {"message": f"Successfully ingested {len(documents)} documents"}
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest documents")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error ingesting documents: {str(e)}")


@router.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Ingest documents from uploaded file with chunking."""
    try:
        content = await file.read()

        # Extract text based on file type
        if file.filename.endswith('.pdf'):
            text = extract_text_from_pdf(content)
        elif file.filename.endswith('.docx'):
            text = extract_text_from_docx(content)
        elif file.filename.endswith('.txt'):
            text = content.decode('utf-8')
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")

        # Prepare document format for embedding service
        document = {
            'title': file.filename,
            'content': text,
            'source': file.filename,
            'metadata': {'file_type': file.content_type}
        }

        success = embedding_service.add_documents([document])

        if success:
            return {"message": f"Successfully ingested file: {file.filename}"}
        else:
            print(" ERROR during file ingestion")
            traceback.print_exc() 
            raise HTTPException(status_code=500, detail="Failed to ingest file")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error ingesting file: {str(e)}")


def extract_text_from_pdf(content: bytes) -> str:
    """Extract text from PDF content."""
    try:
        pdf_reader = PyPDF2.PdfReader(BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF: {str(e)}")


def extract_text_from_docx(content: bytes) -> str:
    """Extract text from DOCX content."""
    try:
        doc = docx.Document(BytesIO(content))
        text = "\n".join([p.text for p in doc.paragraphs])
        return text.strip()
    except Exception as e:
        raise ValueError(f"Error extracting text from DOCX: {str(e)}")


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents and generate response"""
    try:
        result = response_generator.generate_response(
            request.query,
            request.max_results
        )
        return QueryResponse(
        query=result['query'],
        response=result['response']
    )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "RAG Document Retrieval System"}
