"""
FastAPI Routes for Multi-Agent RAG System.
"""

import time
from typing import List, Optional

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    AudioQueryRequest,
    IngestRequest,
    IngestResponse,
    RetrievalResponse,
    DocumentResult,
    FederatedTrainingRequest,
    FederatedTrainingResponse,
    HealthResponse,
    ErrorResponse,
)
from src.agents.orchestrator_agent import MultiAgentOrchestrator
from src.rag.vector_store import VectorStore
from src.rag.retriever import ParallelTextRetriever
from src.models.sarvam_wrapper import SarvamLLM
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("api")
router = APIRouter()

# Lazy-loaded components
_orchestrator: Optional[MultiAgentOrchestrator] = None
_vector_store: Optional[VectorStore] = None


def get_orchestrator() -> MultiAgentOrchestrator:
    """Get or create the orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = MultiAgentOrchestrator()
    return _orchestrator


def get_vector_store() -> VectorStore:
    """Get or create the vector store instance."""
    global _vector_store
    if _vector_store is None:
        settings = get_settings()
        _vector_store = VectorStore(persist_directory=settings.chroma_persist_dir)
    return _vector_store


@router.post("/query", response_model=QueryResponse)
async def handle_query(request: QueryRequest):
    """
    Process a text query through the multi-agent system.
    Supports both Soliga and English inputs.
    """
    start_time = time.time()
    
    try:
        orchestrator = get_orchestrator()
        
        # Process query through agent pipeline
        result = orchestrator.process(
            query=request.query,
            top_k=request.top_k,
        )
        
        # Build source documents if requested
        sources = None
        if request.include_sources and result.get("contexts"):
            sources = [
                DocumentResult(
                    id=ctx.get("id", f"doc_{i}"),
                    soliga_text=ctx.get("soliga", ""),
                    english_text=ctx.get("english", ""),
                    score=ctx.get("score", 0.0),
                    metadata=ctx.get("metadata"),
                )
                for i, ctx in enumerate(result.get("contexts", []))
            ]
        
        processing_time = (time.time() - start_time) * 1000
        
        return QueryResponse(
            query=request.query,
            response=result.get("response", ""),
            detected_language=result.get("language", "unknown"),
            sources=sources,
            processing_time_ms=processing_time,
        )
        
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrieve", response_model=RetrievalResponse)
async def handle_retrieve(request: QueryRequest):
    """
    Retrieve relevant documents without generation.
    """
    try:
        vector_store = get_vector_store()
        retriever = ParallelTextRetriever(vector_store=vector_store)
        
        results = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
        )
        
        documents = [
            DocumentResult(
                id=r.get("id", f"doc_{i}"),
                soliga_text=r.get("soliga", ""),
                english_text=r.get("english", ""),
                score=r.get("score", 0.0),
                metadata=r.get("metadata"),
            )
            for i, r in enumerate(results)
        ]
        
        return RetrievalResponse(
            query=request.query,
            documents=documents,
            total_found=len(documents),
        )
        
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest", response_model=IngestResponse)
async def handle_ingest(request: IngestRequest):
    """
    Ingest parallel text data into the vector store.
    """
    try:
        if len(request.soliga_texts) != len(request.english_texts):
            raise HTTPException(
                status_code=400,
                detail="Soliga and English text lists must have same length"
            )
        
        vector_store = get_vector_store()
        
        # Add parallel texts
        vector_store.add_parallel_texts(
            soliga_texts=request.soliga_texts,
            english_texts=request.english_texts,
            metadata=request.metadata,
        )
        
        return IngestResponse(
            success=True,
            documents_added=len(request.soliga_texts),
            message=f"Successfully ingested {len(request.soliga_texts)} parallel text pairs",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/train", response_model=FederatedTrainingResponse)
async def handle_federated_training(
    request: FederatedTrainingRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start federated learning training (simulation mode).
    Training runs in background.
    """
    try:
        from src.federated.client import MockFederatedServer, FederatedLoRAClient, load_local_data
        
        settings = get_settings()
        
        # Load training data
        soliga_texts, english_texts = load_local_data(settings.data_dir)
        
        if not soliga_texts:
            raise HTTPException(
                status_code=400,
                detail="No training data found"
            )
        
        # Create mock federation
        server = MockFederatedServer(num_rounds=request.num_rounds)
        
        # Create single client for simulation
        client = FederatedLoRAClient(
            client_id="api_client",
            soliga_texts=soliga_texts,
            english_texts=english_texts,
        )
        server.add_client(client)
        
        # Run training (could be moved to background)
        results = server.run_federated_training()
        
        return FederatedTrainingResponse(
            success=True,
            rounds_completed=results["num_rounds"],
            final_loss=results["metrics"][-1]["avg_loss"] if results["metrics"] else None,
            message="Federated training completed successfully",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Check health of all system components.
    """
    settings = get_settings()
    
    # Check Ollama
    ollama_status = "unknown"
    try:
        llm = SarvamLLM()
        response = llm.generate("test", max_tokens=1)
        ollama_status = "healthy" if response else "degraded"
    except Exception:
        ollama_status = "unhealthy"
    
    # Check vector store
    vs_status = "unknown"
    try:
        vs = get_vector_store()
        count = vs.collection.count()
        vs_status = "healthy"
    except Exception:
        vs_status = "unhealthy"
    
    overall = "healthy" if ollama_status == "healthy" and vs_status == "healthy" else "degraded"
    
    return HealthResponse(
        status=overall,
        ollama_status=ollama_status,
        vector_store_status=vs_status,
        version="1.0.0",
    )


@router.get("/stats")
async def get_stats():
    """
    Get system statistics.
    """
    try:
        vs = get_vector_store()
        doc_count = vs.collection.count()
        
        return {
            "documents_indexed": doc_count,
            "model": get_settings().ollama_model,
            "embedding_model": get_settings().embedding_model,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))