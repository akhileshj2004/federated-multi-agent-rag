"""
Multi-Agent System for Soliga-English RAG.

Agents:
- RouterAgent: Detects input language (Soliga/English)
- RAGAgent: Retrieves parallel text context from ChromaDB
- RefinementAgent: Generates responses using Sarvam LLM
- AudioAgent: Captures and transcribes speech
- OrchestratorAgent: Coordinates the workflow using LangGraph
"""

from .base_agent import (
    BaseAgent,
    AgentState,
    AgentType,
)
from .router_agent import (
    RouterAgent,
    create_router_agent,
)
from .retrieval_agent import (
    RAGAgent,
    RetrievalAgent,
    create_rag_agent,
)
from .generation_agent import (
    RefinementAgent,
    GenerationAgent,
    create_refinement_agent,
)
from .audio_agent import (
    AudioAgent,
    create_audio_agent,
    capture_speech,
    transcribe_audio_file,
)
from .orchestrator_agent import (
    OrchestratorAgent,
    SimpleOrchestrator,
    create_orchestrator,
)

__all__ = [
    # Base
    "BaseAgent",
    "AgentState",
    "AgentType",
    # Router
    "RouterAgent",
    "create_router_agent",
    # RAG
    "RAGAgent",
    "RetrievalAgent",
    "create_rag_agent",
    # Refinement
    "RefinementAgent",
    "GenerationAgent",
    "create_refinement_agent",
    # Audio
    "AudioAgent",
    "create_audio_agent",
    "capture_speech",
    "transcribe_audio_file",
    # Orchestrator
    "OrchestratorAgent",
    "SimpleOrchestrator",
    "create_orchestrator",
]