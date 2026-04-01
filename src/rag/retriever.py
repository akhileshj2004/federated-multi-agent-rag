"""
Retriever for Soliga-English parallel text retrieval.
Provides high-level interface for querying the vector store.
"""

from typing import List, Dict, Any, Optional, Tuple

from src.rag.vector_store import VectorStore, get_vector_store
from src.rag.embeddings import EmbeddingModel, get_embedding_model
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("retriever")


class ParallelTextRetriever:
    """
    Retriever specialized for Soliga-English parallel text.
    Supports bilingual queries and returns aligned translations.
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        top_k: int = None,
        similarity_threshold: float = None,
    ):
        """
        Initialize the retriever.
        
        Args:
            vector_store: Vector store instance
            embedding_model: Embedding model instance
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
        """
        settings = get_settings()
        
        self.vector_store = vector_store or get_vector_store()
        self.embedding_model = embedding_model or get_embedding_model()
        self.top_k = top_k or settings.RAG_TOP_K
        self.similarity_threshold = similarity_threshold or settings.RAG_SIMILARITY_THRESHOLD
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        return_scores: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant parallel texts for a query.
        
        Args:
            query: Query text (can be in Soliga or English)
            top_k: Number of results to return
            return_scores: Whether to include similarity scores
        
        Returns:
            List of parallel text results
        """
        top_k = top_k or self.top_k
        
        results = self.vector_store.query_parallel(
            query_text=query,
            n_results=top_k,
        )
        
        # Filter by similarity threshold
        filtered_results = [
            r for r in results
            if r.get('score', 0) >= self.similarity_threshold
        ]
        
        logger.debug(f"Retrieved {len(filtered_results)} results for query: {query[:50]}...")
        
        return filtered_results
    
    def retrieve_with_context(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve results and format as context string for LLM.
        
        Args:
            query: Query text
            top_k: Number of results
        
        Returns:
            Tuple of (results list, formatted context string)
        """
        results = self.retrieve(query, top_k)
        
        # Format context for LLM
        context_parts = []
        for i, result in enumerate(results, 1):
            soliga = result.get('soliga', '')
            english = result.get('english', '')
            score = result.get('score', 0)
            
            context_parts.append(
                f"[{i}] Soliga: {soliga}\n"
                f"    English: {english}\n"
                f"    (Relevance: {score:.2f})"
            )
        
        context_string = "\n\n".join(context_parts)
        
        return results, context_string
    
    def retrieve_translation(
        self,
        text: str,
        source_language: str = "auto",
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve the best matching translation for a text.
        
        Args:
            text: Text to find translation for
            source_language: 'soliga', 'english', or 'auto'
        
        Returns:
            Best matching translation or None
        """
        results = self.retrieve(text, top_k=1)
        
        if not results:
            return None
        
        best_match = results[0]
        
        # Determine if input is closer to Soliga or English
        if source_language == "auto":
            # Simple heuristic: check for Kannada script
            has_kannada = any('\u0C80' <= c <= '\u0CFF' for c in text)
            source_language = "soliga" if has_kannada else "english"
        
        return {
            "source": text,
            "source_language": source_language,
            "translation": best_match.get(
                "english" if source_language == "soliga" else "soliga"
            ),
            "target_language": "english" if source_language == "soliga" else "soliga",
            "score": best_match.get("score", 0),
            "matched_pair": best_match,
        }
    
    def batch_retrieve(
        self,
        queries: List[str],
        top_k: Optional[int] = None,
    ) -> List[List[Dict[str, Any]]]:
        """
        Batch retrieve for multiple queries.
        
        Args:
            queries: List of query texts
            top_k: Number of results per query
        
        Returns:
            List of results for each query
        """
        return [self.retrieve(q, top_k) for q in queries]


class HybridRetriever:
    """
    Hybrid retriever combining semantic and keyword search.
    """
    
    def __init__(
        self,
        semantic_retriever: Optional[ParallelTextRetriever] = None,
        semantic_weight: float = 0.7,
    ):
        self.semantic_retriever = semantic_retriever or ParallelTextRetriever()
        self.semantic_weight = semantic_weight
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval combining semantic search with keyword matching.
        
        Args:
            query: Query text
            top_k: Number of results
        
        Returns:
            Combined and re-ranked results
        """
        # Get semantic results
        semantic_results = self.semantic_retriever.retrieve(query, top_k * 2)
        
        # Score boost for exact keyword matches
        query_words = set(query.lower().split())
        
        for result in semantic_results:
            soliga_words = set(result.get('soliga', '').lower().split())
            english_words = set(result.get('english', '').lower().split())
            all_words = soliga_words | english_words
            
            # Calculate keyword overlap
            overlap = len(query_words & all_words) / max(len(query_words), 1)
            
            # Combine scores
            semantic_score = result.get('score', 0) * self.semantic_weight
            keyword_score = overlap * (1 - self.semantic_weight)
            result['hybrid_score'] = semantic_score + keyword_score
        
        # Sort by hybrid score
        semantic_results.sort(key=lambda x: x.get('hybrid_score', 0), reverse=True)
        
        return semantic_results[:top_k]


# Convenience function
def get_retriever() -> ParallelTextRetriever:
    """Get a default retriever instance."""
    return ParallelTextRetriever()