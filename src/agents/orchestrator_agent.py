"""
Multi-Agent Orchestrator using LangGraph.
Coordinates Router, RAG, and Refinement agents in a workflow.
"""

from typing import Dict, Any, Optional, Callable, TypedDict
from dataclasses import asdict

from langgraph.graph import StateGraph, END

from src.agents.base_agent import AgentState, AgentType
from src.agents.router_agent import RouterAgent
from src.agents.retrieval_agent import RAGAgent
from src.agents.generation_agent import RefinementAgent
from src.utils.logger import get_logger

logger = get_logger("orchestrator")


class GraphState(TypedDict):
    """State dictionary for LangGraph workflow."""
    query: str
    source_language: str
    audio_text: Optional[str]
    retrieved_contexts: list
    formatted_context: str
    response: str
    translation: Optional[str]
    timestamps: Dict[str, float]
    errors: list
    metadata: Dict[str, Any]


class OrchestratorAgent:
    """
    Multi-Agent Orchestrator using LangGraph.
    
    Workflow:
    1. Router Agent: Detect input language
    2. RAG Agent: Retrieve relevant parallel context
    3. Refinement Agent: Generate response using Sarvam LLM
    
    The workflow adapts based on detected language.
    """
    
    def __init__(
        self,
        router_agent: Optional[RouterAgent] = None,
        rag_agent: Optional[RAGAgent] = None,
        refinement_agent: Optional[RefinementAgent] = None,
    ):
        """
        Initialize the orchestrator with agents.
        
        Args:
            router_agent: Language detection agent
            rag_agent: Context retrieval agent
            refinement_agent: Response generation agent
        """
        self.router_agent = router_agent or RouterAgent()
        self.rag_agent = rag_agent or RAGAgent()
        self.refinement_agent = refinement_agent or RefinementAgent()
        
        # Build the workflow graph
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()
        
        logger.info("Orchestrator initialized with LangGraph workflow")
    
    def _build_workflow(self) -> StateGraph:
        """
        Build the LangGraph workflow.
        
        Returns:
            Compiled StateGraph
        """
        # Create the graph
        workflow = StateGraph(GraphState)
        
        # Add nodes for each agent
        workflow.add_node("router", self._router_node)
        workflow.add_node("rag", self._rag_node)
        workflow.add_node("refinement", self._refinement_node)
        
        # Define the edges
        workflow.set_entry_point("router")
        
        # Router -> RAG (always retrieve context)
        workflow.add_edge("router", "rag")
        
        # RAG -> Refinement (always generate response)
        workflow.add_edge("rag", "refinement")
        
        # Refinement -> END
        workflow.add_edge("refinement", END)
        
        return workflow
    
    def _state_to_agent_state(self, state: GraphState) -> AgentState:
        """Convert GraphState to AgentState."""
        return AgentState(
            query=state.get("query", ""),
            source_language=state.get("source_language", "unknown"),
            audio_text=state.get("audio_text"),
            retrieved_contexts=state.get("retrieved_contexts", []),
            formatted_context=state.get("formatted_context", ""),
            response=state.get("response", ""),
            translation=state.get("translation"),
            timestamps=state.get("timestamps", {}),
            errors=state.get("errors", []),
            metadata=state.get("metadata", {}),
        )
    
    def _agent_state_to_state(self, agent_state: AgentState) -> GraphState:
        """Convert AgentState to GraphState."""
        return agent_state.to_dict()
    
    def _router_node(self, state: GraphState) -> GraphState:
        """Router node in the workflow."""
        agent_state = self._state_to_agent_state(state)
        result = self.router_agent(agent_state)
        return self._agent_state_to_state(result)
    
    def _rag_node(self, state: GraphState) -> GraphState:
        """RAG node in the workflow."""
        agent_state = self._state_to_agent_state(state)
        result = self.rag_agent(agent_state)
        return self._agent_state_to_state(result)
    
    def _refinement_node(self, state: GraphState) -> GraphState:
        """Refinement node in the workflow."""
        agent_state = self._state_to_agent_state(state)
        result = self.refinement_agent(agent_state)
        return self._agent_state_to_state(result)
    
    def process(self, query: str, audio_text: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a query through the multi-agent workflow.
        
        Args:
            query: User query text
            audio_text: Optional text from audio input
        
        Returns:
            Final state with response
        """
        # Use audio text as query if provided
        if audio_text and not query:
            query = audio_text
        
        # Initialize state
        initial_state: GraphState = {
            "query": query,
            "source_language": "unknown",
            "audio_text": audio_text,
            "retrieved_contexts": [],
            "formatted_context": "",
            "response": "",
            "translation": None,
            "timestamps": {},
            "errors": [],
            "metadata": {},
        }
        
        logger.info(f"Processing query: {query[:50]}...")
        
        # Run the workflow
        try:
            final_state = self.app.invoke(initial_state)
            logger.info("Workflow completed successfully")
            return final_state
            
        except Exception as e:
            logger.error(f"Workflow error: {e}")
            initial_state["errors"].append({"error": str(e)})
            initial_state["response"] = "An error occurred while processing your request."
            return initial_state
    
    def __call__(self, query: str, **kwargs) -> Dict[str, Any]:
        """Make orchestrator callable."""
        return self.process(query, **kwargs)
    
    def get_response(self, query: str, **kwargs) -> str:
        """
        Get just the response text.
        
        Args:
            query: User query
            **kwargs: Additional arguments
        
        Returns:
            Response text
        """
        result = self.process(query, **kwargs)
        return result.get("response", "")


class SimpleOrchestrator:
    """
    Simplified orchestrator without LangGraph dependency.
    Use this if LangGraph is not available.
    """
    
    def __init__(self):
        self.router = RouterAgent()
        self.rag = RAGAgent()
        self.refinement = RefinementAgent()
    
    def process(self, query: str) -> Dict[str, Any]:
        """Process query through agents sequentially."""
        state = AgentState(query=query)
        
        # Step 1: Route
        state = self.router(state)
        
        # Step 2: Retrieve
        state = self.rag(state)
        
        # Step 3: Generate
        state = self.refinement(state)
        
        return state.to_dict()


# Factory function
def create_orchestrator(use_langgraph: bool = True) -> OrchestratorAgent:
    """
    Create an orchestrator instance.
    
    Args:
        use_langgraph: Whether to use LangGraph (default True)
    
    Returns:
        Orchestrator instance
    """
    if use_langgraph:
        try:
            return OrchestratorAgent()
        except ImportError:
            logger.warning("LangGraph not available, using simple orchestrator")
            return SimpleOrchestrator()
    return SimpleOrchestrator()