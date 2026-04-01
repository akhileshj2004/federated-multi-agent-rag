"""
Ranking Agent for reranking retrieval results.
Note: This functionality is now integrated into the RAG Agent via rerankers.
This module is kept for backward compatibility.
"""

from typing import List, Dict, Any, Optional

from src.rag.reranker import (
    BaseReranker,
    KeywordReranker,
    CombinedReranker,
    get_reranker,
)
from src.utils.logger import get_logger

logger = get_logger("ranking_agent")


class RankingAgent:
    """
    Ranking Agent for reranking retrieval results.
    Wraps the reranker module for backward compatibility.
    """
    
    def __init__(
        self,
        reranker: Optional[BaseReranker] = None,
        threshold: float = 0.5,
    ):
        """
        Initialize the Ranking Agent.
        
        Args:
            reranker: Reranker instance to use
            threshold: Minimum score threshold
        """
        self.reranker = reranker or get_reranker("keyword")
        self.threshold = threshold
    
    def rank_contexts(
        self,
        contexts: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rank/rerank the given contexts based on the query.
        
        Args:
            contexts: List of context dictionaries
            query: Query string
            top_k: Maximum results to return
        
        Returns:
            Ranked contexts
        """
        if not contexts:
            return []
        
        # Use the reranker
        ranked = self.reranker.rerank(
            results=contexts,
            query=query,
            top_k=top_k,
        )
        
        # Filter by threshold
        filtered = [
            ctx for ctx in ranked
            if ctx.get("score", ctx.get("reranked_score", 0)) >= self.threshold
        ]
        
        logger.debug(f"Ranked {len(contexts)} contexts, kept {len(filtered)}")
        
        return filtered
    
    def rank(self, results: List[Dict[str, Any]], query: str = "") -> List[Dict[str, Any]]:
        """
        Simple rank method for backward compatibility.
        
        Args:
            results: Results to rank
            query: Query for ranking
        
        Returns:
            Ranked results
        """
        return self.rank_contexts(results, query)


# Factory function
def create_ranking_agent(**kwargs) -> RankingAgent:
    """Create a new Ranking Agent instance."""
    return RankingAgent(**kwargs)