"""
RAG (Retrieval-Augmented Generation) module for Soliga-English parallel text.

Components:
- embeddings: Embedding model wrapper (sentence-transformers)
- vector_store: ChromaDB vector store for parallel texts
- chunker: Text chunking utilities
- retriever: High-level retrieval interface
- reranker: Result reranking
"""

from .embeddings import (
    EmbeddingModel,
    ChromaEmbeddingFunction,
    get_embedding_model,
)
from .vector_store import (
    VectorStore,
    get_vector_store,
)
from .chunker import (
    chunk_text,
    chunk_sentences,
    chunk_by_paragraph,
    chunk_parallel_lines,
    sliding_window_chunks,
    ParallelTextChunker,
)
from .retriever import (
    ParallelTextRetriever,
    HybridRetriever,
    get_retriever,
)
from .reranker import (
    BaseReranker,
    KeywordReranker,
    CrossEncoderReranker,
    CombinedReranker,
    get_reranker,
)

__all__ = [
    # Embeddings
    "EmbeddingModel",
    "ChromaEmbeddingFunction",
    "get_embedding_model",
    # Vector Store
    "VectorStore",
    "get_vector_store",
    # Chunker
    "chunk_text",
    "chunk_sentences",
    "chunk_by_paragraph",
    "chunk_parallel_lines",
    "sliding_window_chunks",
    "ParallelTextChunker",
    # Retriever
    "ParallelTextRetriever",
    "HybridRetriever",
    "get_retriever",
    # Reranker
    "BaseReranker",
    "KeywordReranker",
    "CrossEncoderReranker",
    "CombinedReranker",
    "get_reranker",
]