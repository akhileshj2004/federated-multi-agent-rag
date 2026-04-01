"""
FastAPI Application for Multi-Agent RAG System.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    IngestRequest,
    IngestResponse,
    HealthResponse,
)


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Multi-Agent RAG with Federated Learning",
        description="Soliga-English translation and RAG system with FL-enhanced model",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routes
    app.include_router(router, prefix="/api/v1", tags=["rag"])
    
    @app.get("/")
    async def root():
        return {
            "message": "Multi-Agent RAG API",
            "docs": "/docs",
            "health": "/api/v1/health",
        }
    
    return app


# Export for uvicorn
app = create_app()

__all__ = [
    "app",
    "create_app",
    "router",
    "QueryRequest",
    "QueryResponse",
    "IngestRequest",
    "IngestResponse",
    "HealthResponse",
]