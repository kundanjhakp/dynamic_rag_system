# RAG Document Retrieval System

A document retrieval system built with FastAPI, LangChain, ChromaDB, and huggingface models. This system implements Retrieval-Augmented Generation (RAG) to provide intelligent responses based on your document collection.

## Features

- **Document Ingestion**: Support for PDF, DOCX, and TXT files
- **Vector Storage**: ChromaDB for efficient similarity search
- **Smart Retrieval**: Context-aware document retrieval
- **Response Generation**: GPT-powered response generation
- **REST API**: Complete API for external integration
- **Dockerized**: Ready for deployment with Docker

## API

### 1. Health Check
- **Endpoint**: `/api/v1/health`
- **Method**: `GET`
- **Description**: Checks if the API is running.

### 2. 
- **Endpoint**: `/api/v1/ingest/file`
- **Method**: `POST`
- **Description**: For injecting any document for creating knowledge base

### 3. 
- **Endpoint**: `/api/v1/query`
- **Method**: `POST`
- **Description**: For asking any query from RAG 