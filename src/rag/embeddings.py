"""
Embedding model wrapper optimized for low VRAM (GTX 1650).
Uses sentence-transformers/all-MiniLM-L6-v2 for memory efficiency.
"""

from typing import List, Optional, Union
from pathlib import Path
import numpy as np

from sentence_transformers import SentenceTransformer

from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("embeddings")


class EmbeddingModel:
    """
    Lightweight embedding model using sentence-transformers.
    Optimized for 4GB VRAM - uses CPU by default to save GPU for LLM.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",  # Use CPU to save GPU VRAM for LLM
        cache_dir: Optional[Path] = None,
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name or path of the sentence-transformers model
            device: Device to run on ('cpu' or 'cuda')
            cache_dir: Directory to cache the model
        """
        settings = get_settings()
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device
        self.cache_dir = cache_dir or settings.MODELS_DIR / "embeddings"
        
        logger.info(f"Loading embedding model: {self.model_name} on {self.device}")
        
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            cache_folder=str(self.cache_dir),
        )
        
        # Get embedding dimension
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text or list of texts to encode
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            normalize: Normalize embeddings to unit length
        
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query text.
        
        Args:
            query: Query text to encode
        
        Returns:
            Query embedding as numpy array
        """
        return self.encode(query, batch_size=1)[0]
    
    def encode_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode multiple documents.
        
        Args:
            documents: List of document texts
            batch_size: Batch size for encoding
        
        Returns:
            Document embeddings as numpy array
        """
        return self.encode(
            documents,
            batch_size=batch_size,
            show_progress=len(documents) > 100,
        )
    
    def similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity between query and documents.
        
        Args:
            query_embedding: Query embedding
            document_embeddings: Document embeddings
        
        Returns:
            Similarity scores
        """
        # For normalized embeddings, cosine similarity = dot product
        return np.dot(document_embeddings, query_embedding)


# Singleton instance for global access
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model(
    model_name: Optional[str] = None,
    device: str = "cpu",
) -> EmbeddingModel:
    """
    Get or create the global embedding model instance.
    
    Args:
        model_name: Model name (uses settings default if None)
        device: Device to run on
    
    Returns:
        EmbeddingModel instance
    """
    global _embedding_model
    
    if _embedding_model is None:
        _embedding_model = EmbeddingModel(
            model_name=model_name,
            device=device,
        )
    
    return _embedding_model


# ChromaDB-compatible embedding function
class ChromaEmbeddingFunction:
    """
    Embedding function compatible with ChromaDB's interface.
    """
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None):
        self.model = embedding_model or get_embedding_model()
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Generate embeddings for ChromaDB.
        
        Args:
            input: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(input)
        return embeddings.tolist()