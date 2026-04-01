"""
Reranking module for improving retrieval results.
Provides multiple reranking strategies for Soliga-English parallel text.
"""

from typing import List, Dict, Any, Callable, Optional
from abc import ABC, abstractmethod
import re

from src.utils.logger import get_logger

logger = get_logger("reranker")


class BaseReranker(ABC):
    """Abstract base class for rerankers."""
    
    @abstractmethod
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank the results based on the query."""
        pass


class KeywordReranker(BaseReranker):
    """
    Simple keyword-based reranker.
    Boosts results with exact query keyword matches.
    """
    
    def __init__(self, boost_factor: float = 0.2):
        """
        Args:
            boost_factor: How much to boost score for keyword matches (0-1)
        """
        self.boost_factor = boost_factor
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank results by boosting keyword matches.
        
        Args:
            results: List of retrieval results
            query: Original query
            top_k: Number of results to return
        
        Returns:
            Reranked results
        """
        query_words = set(query.lower().split())
        
        for result in results:
            # Get text content
            soliga = result.get('soliga', '').lower()
            english = result.get('english', '').lower()
            combined_text = f"{soliga} {english}"
            
            # Count keyword matches
            text_words = set(combined_text.split())
            matches = len(query_words & text_words)
            
            # Calculate boost
            if query_words:
                match_ratio = matches / len(query_words)
                boost = match_ratio * self.boost_factor
            else:
                boost = 0
            
            # Apply boost to score
            original_score = result.get('score', 0)
            result['reranked_score'] = min(1.0, original_score + boost)
            result['keyword_matches'] = matches
        
        # Sort by reranked score
        results.sort(key=lambda x: x.get('reranked_score', 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results


class CrossEncoderReranker(BaseReranker):
    """
    Cross-encoder based reranker using sentence-transformers.
    More accurate but slower than keyword reranking.
    
    Note: This is a heavier model - use sparingly on GTX 1650.
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",  # Use CPU to save GPU for LLM
    ):
        self.model_name = model_name
        self.device = device
        self._model = None
    
    @property
    def model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading cross-encoder: {self.model_name}")
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                )
            except ImportError:
                logger.warning("CrossEncoder not available, falling back to keyword reranking")
                return None
        return self._model
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank using cross-encoder scores.
        """
        if not self.model:
            # Fallback to keyword reranking
            return KeywordReranker().rerank(results, query, top_k)
        
        # Prepare pairs for cross-encoder
        pairs = []
        for result in results:
            # Use combined text for scoring
            text = f"Soliga: {result.get('soliga', '')} | English: {result.get('english', '')}"
            pairs.append([query, text])
        
        # Get cross-encoder scores
        scores = self.model.predict(pairs)
        
        # Update results with cross-encoder scores
        for result, score in zip(results, scores):
            result['cross_encoder_score'] = float(score)
            # Combine with original score
            original_score = result.get('score', 0)
            result['reranked_score'] = 0.3 * original_score + 0.7 * float(score)
        
        # Sort by reranked score
        results.sort(key=lambda x: x.get('reranked_score', 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results


class RecencyReranker(BaseReranker):
    """
    Reranker that boosts more recent documents.
    Useful if parallel corpus has chronological metadata.
    """
    
    def __init__(self, recency_weight: float = 0.1):
        self.recency_weight = recency_weight
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank by combining relevance with recency."""
        for result in results:
            original_score = result.get('score', 0)
            
            # Use index as proxy for recency (higher index = more recent)
            metadata = result.get('metadata', {})
            index = metadata.get('index', 0)
            
            # Normalize index (assuming max 10000 documents)
            recency_factor = min(index / 10000, 1.0)
            
            # Combine scores
            result['reranked_score'] = (
                original_score * (1 - self.recency_weight) +
                recency_factor * self.recency_weight
            )
        
        results.sort(key=lambda x: x.get('reranked_score', 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results


class CombinedReranker(BaseReranker):
    """
    Combines multiple reranking strategies.
    """
    
    def __init__(
        self,
        rerankers: Optional[List[BaseReranker]] = None,
        weights: Optional[List[float]] = None,
    ):
        """
        Args:
            rerankers: List of rerankers to combine
            weights: Weights for each reranker (must sum to 1.0)
        """
        self.rerankers = rerankers or [KeywordReranker()]
        self.weights = weights or [1.0 / len(self.rerankers)] * len(self.rerankers)
        
        if len(self.rerankers) != len(self.weights):
            raise ValueError("Number of rerankers must match number of weights")
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Combine scores from multiple rerankers."""
        # Initialize combined scores
        for result in results:
            result['combined_score'] = 0
        
        # Apply each reranker
        for reranker, weight in zip(self.rerankers, self.weights):
            # Clone results to avoid mutation
            reranked = reranker.rerank(results.copy(), query)
            
            # Add weighted scores
            for result, reranked_result in zip(results, reranked):
                score = reranked_result.get('reranked_score', reranked_result.get('score', 0))
                result['combined_score'] += score * weight
        
        # Use combined score as final reranked score
        for result in results:
            result['reranked_score'] = result['combined_score']
        
        results.sort(key=lambda x: x.get('reranked_score', 0), reverse=True)
        
        if top_k:
            results = results[:top_k]
        
        return results


# Default reranker factory
def get_reranker(
    strategy: str = "keyword",
    **kwargs,
) -> BaseReranker:
    """
    Get a reranker by strategy name.
    
    Args:
        strategy: 'keyword', 'cross_encoder', 'recency', or 'combined'
        **kwargs: Additional arguments for the reranker
    
    Returns:
        Reranker instance
    """
    rerankers = {
        "keyword": KeywordReranker,
        "cross_encoder": CrossEncoderReranker,
        "recency": RecencyReranker,
        "combined": CombinedReranker,
    }
    
    if strategy not in rerankers:
        logger.warning(f"Unknown strategy '{strategy}', using keyword")
        strategy = "keyword"
    
    return rerankers[strategy](**kwargs)