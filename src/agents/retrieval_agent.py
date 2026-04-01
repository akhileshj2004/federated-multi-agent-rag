"""
RAG Agent for retrieving relevant Soliga-English parallel context.
Queries the ChromaDB vector store and formats context for the LLM.
"""

from typing import List, Dict, Any, Optional

from src.agents.base_agent import BaseAgent, AgentState, AgentType
from src.rag.retriever import ParallelTextRetriever, get_retriever
from src.rag.reranker import get_reranker, BaseReranker
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("rag_agent")


class RAGAgent(BaseAgent):
    """
    RAG Agent that retrieves relevant parallel text context.
    Queries ChromaDB for Soliga-English pairs matching the query.
    """
    
    def __init__(
        self,
        agent_id: str = "rag",
        retriever: Optional[ParallelTextRetriever] = None,
        reranker: Optional[BaseReranker] = None,
        top_k: int = None,
    ):
        """
        Initialize the RAG Agent.
        
        Args:
            agent_id: Unique identifier
            retriever: Retriever instance
            reranker: Optional reranker for improving results
            top_k: Number of results to retrieve
        """
        super().__init__(
            agent_id=agent_id,
            agent_type=AgentType.RAG,
            description="Retrieves parallel text context from ChromaDB",
        )
        
        settings = get_settings()
        
        self.retriever = retriever
        self.reranker = reranker or get_reranker("keyword")
        self.top_k = top_k or settings.RAG_TOP_K
        
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy initialization of retriever."""
        if not self._initialized:
            if self.retriever is None:
                try:
                    self.retriever = get_retriever()
                    self._initialized = True
                except Exception as e:
                    logger.error(f"Failed to initialize retriever: {e}")
                    raise
            else:
                self._initialized = True
    
    def process(self, state: AgentState) -> AgentState:
        """
        Retrieve relevant context for the query.
        
        Args:
            state: Current agent state with query
        
        Returns:
            Updated state with retrieved_contexts and formatted_context
        """
        self._ensure_initialized()
        
        query = state.query.strip()
        
        if not query:
            self.log("Empty query, skipping retrieval", "warning")
            return state
        
        try:
            # Retrieve parallel texts
            results = self.retriever.retrieve(
                query=query,
                top_k=self.top_k * 2,  # Get more for reranking
            )
            
            # Rerank results
            if results and self.reranker:
                results = self.reranker.rerank(
                    results=results,
                    query=query,
                    top_k=self.top_k,
                )
            
            # Store results
            state.retrieved_contexts = results
            
            # Format context for LLM
            state.formatted_context = self._format_context(
                results=results,
                source_language=state.source_language,
            )
            
            # Add metadata
            state.metadata["retrieval"] = {
                "num_results": len(results),
                "top_score": results[0].get("score", 0) if results else 0,
            }
            
            self.log(f"Retrieved {len(results)} parallel contexts")
            
        except Exception as e:
            self.log(f"Retrieval error: {e}", "error")
            state.errors.append({
                "agent": self.agent_id,
                "error": str(e),
            })
            state.retrieved_contexts = []
            state.formatted_context = ""
        
        return state
    
    def _format_context(
        self,
        results: List[Dict[str, Any]],
        source_language: str,
    ) -> str:
        """
        Format retrieved results as context for the LLM.
        
        Args:
            results: Retrieved parallel text results
            source_language: Detected source language
        
        Returns:
            Formatted context string
        """
        if not results:
            return ""
        
        context_parts = []
        
        for i, result in enumerate(results, 1):
            soliga = result.get("soliga", "")
            english = result.get("english", "")
            score = result.get("score", result.get("reranked_score", 0))
            
            context_parts.append(
                f"Example {i}:\n"
                f"  Soliga: {soliga}\n"
                f"  English: {english}\n"
                f"  (Relevance: {score:.2f})"
            )
        
        # Create header based on language
        if source_language == "soliga":
            header = "Here are relevant Soliga-English translation examples:"
        elif source_language == "english":
            header = "Here are relevant English-Soliga translation examples:"
        else:
            header = "Here are relevant parallel text examples:"
        
        return f"{header}\n\n" + "\n\n".join(context_parts)
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Direct retrieval interface (for use outside the agent workflow).
        
        Args:
            query: Query text
            top_k: Number of results
        
        Returns:
            List of parallel text results
        """
        self._ensure_initialized()
        return self.retriever.retrieve(query, top_k or self.top_k)


# Alias for backward compatibility
RetrievalAgent = RAGAgent


# Factory function
def create_rag_agent(**kwargs) -> RAGAgent:
    """Create a new RAG Agent instance."""
    return RAGAgent(**kwargs)