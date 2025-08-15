from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class Document(BaseModel):
    id: Optional[str] = None
    title: str
    content: str
    source: str
    metadata: Optional[dict] = {}
    created_at: Optional[datetime] = None

class QueryRequest(BaseModel):
    query: str
    max_results: Optional[int] = 5

class QueryResponse(BaseModel):
    query: str
    response: str
    # sources: List[dict]
    # retrieval_time: float