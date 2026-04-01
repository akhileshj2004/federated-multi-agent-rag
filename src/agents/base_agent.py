"""
Base Agent class for the Multi-Agent RAG System.
Provides common functionality for all agents.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from enum import Enum
import time

from src.utils.logger import get_logger

logger = get_logger("base_agent")


class AgentType(Enum):
    """Types of agents in the system."""
    ROUTER = "router"
    RAG = "rag"
    REFINEMENT = "refinement"
    AUDIO = "audio"
    ORCHESTRATOR = "orchestrator"


@dataclass
class AgentState:
    """State object passed between agents in the workflow."""
    
    # Input
    query: str = ""
    source_language: str = "unknown"  # "soliga", "english", or "unknown"
    
    # Audio input (optional)
    audio_text: Optional[str] = None
    
    # RAG context
    retrieved_contexts: list = field(default_factory=list)
    formatted_context: str = ""
    
    # Generation
    response: str = ""
    translation: Optional[str] = None
    
    # Metadata
    timestamps: Dict[str, float] = field(default_factory=dict)
    errors: list = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return {
            "query": self.query,
            "source_language": self.source_language,
            "audio_text": self.audio_text,
            "retrieved_contexts": self.retrieved_contexts,
            "formatted_context": self.formatted_context,
            "response": self.response,
            "translation": self.translation,
            "timestamps": self.timestamps,
            "errors": self.errors,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentState":
        """Create state from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    Defines the interface that all agents must implement.
    """
    
    def __init__(
        self,
        agent_id: str,
        agent_type: AgentType,
        description: str = "",
    ):
        """
        Initialize the agent.
        
        Args:
            agent_id: Unique identifier for this agent
            agent_type: Type of agent
            description: Human-readable description
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.description = description
        self._initialized = False
        
        logger.info(f"Agent created: {agent_id} ({agent_type.value})")
    
    @abstractmethod
    def process(self, state: AgentState) -> AgentState:
        """
        Process the input state and return updated state.
        
        Args:
            state: Current agent state
        
        Returns:
            Updated agent state
        """
        pass
    
    def __call__(self, state: AgentState) -> AgentState:
        """
        Make the agent callable for use in LangGraph.
        
        Args:
            state: Current agent state
        
        Returns:
            Updated agent state
        """
        start_time = time.time()
        
        try:
            logger.debug(f"[{self.agent_id}] Processing...")
            result = self.process(state)
            
            # Record timestamp
            result.timestamps[f"{self.agent_id}_completed"] = time.time()
            
            elapsed = time.time() - start_time
            logger.debug(f"[{self.agent_id}] Completed in {elapsed:.3f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"[{self.agent_id}] Error: {e}")
            state.errors.append({
                "agent": self.agent_id,
                "error": str(e),
                "timestamp": time.time(),
            })
            return state
    
    def log(self, message: str, level: str = "info") -> None:
        """
        Log a message with the agent's context.
        
        Args:
            message: Message to log
            level: Log level (debug, info, warning, error)
        """
        log_func = getattr(logger, level, logger.info)
        log_func(f"[{self.agent_id}] {message}")
    
    def validate_state(self, state: AgentState) -> bool:
        """
        Validate that the state has required fields.
        Override in subclasses for specific validation.
        
        Args:
            state: State to validate
        
        Returns:
            True if valid
        """
        return state.query is not None
    
    @property
    def name(self) -> str:
        """Get the agent name."""
        return f"{self.agent_type.value}_{self.agent_id}"