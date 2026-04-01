"""
API Schema definitions for the Multi-Agent RAG system.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class InputType(str, Enum):
    """Input type enumeration."""
    TEXT = "text"
    AUDIO = "audio"


class AgentType(str, Enum):
    """Agent type enumeration."""
    ROUTER = "router"
    RAG = "rag"
    REFINEMENT = "refinement"
    AUDIO = "audio"


# Request Models
class QueryRequest(BaseModel):
    """Request model for text queries."""
    query: str = Field(..., description="The query text in Soliga or English")
    top_k: Optional[int] = Field(5, description="Number of contexts to retrieve")
    include_sources: Optional[bool] = Field(True, description="Include source documents")


class AudioQueryRequest(BaseModel):
    """Request model for audio queries."""
    audio_base64: str = Field(..., description="Base64 encoded audio data")
    language: Optional[str] = Field("kn", description="Language code (kn for Kannada/Soliga)")
    top_k: Optional[int] = Field(5, description="Number of contexts to retrieve")


class IngestRequest(BaseModel):
    """Request model for ingesting parallel texts."""
    soliga_texts: List[str] = Field(..., description="List of Soliga texts")
    english_texts: List[str] = Field(..., description="List of English translations")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata")


class FederatedTrainingRequest(BaseModel):
    """Request model for federated training."""
    num_rounds: Optional[int] = Field(3, description="Number of training rounds")
    local_epochs: Optional[int] = Field(1, description="Local epochs per round")


# Response Models
class DocumentResult(BaseModel):
    """Retrieved document result."""
    id: str = Field(..., description="Document ID")
    soliga_text: str = Field(..., description="Soliga text")
    english_text: str = Field(..., description="English translation")
    score: float = Field(..., description="Relevance score")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Document metadata")


class QueryResponse(BaseModel):
    """Response model for queries."""
    query: str = Field(..., description="Original query")
    response: str = Field(..., description="Generated response")
    detected_language: str = Field(..., description="Detected input language")
    sources: Optional[List[DocumentResult]] = Field(None, description="Source documents")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class RetrievalResponse(BaseModel):
    """Response model for retrieval-only requests."""
    query: str
    documents: List[DocumentResult]
    total_found: int


class IngestResponse(BaseModel):
    """Response model for ingestion."""
    success: bool
    documents_added: int
    message: str


class FederatedTrainingResponse(BaseModel):
    """Response model for federated training."""
    success: bool
    rounds_completed: int
    final_loss: Optional[float]
    message: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    ollama_status: str = Field(..., description="Ollama LLM status")
    vector_store_status: str = Field(..., description="Vector store status")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error info")
    code: Optional[str] = Field(None, description="Error code")