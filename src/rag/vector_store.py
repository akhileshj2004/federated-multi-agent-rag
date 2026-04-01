"""
ChromaDB Vector Store for Soliga-English parallel data.
Stores embeddings with metadata for efficient retrieval.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import uuid

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config.settings import get_settings
from src.rag.embeddings import ChromaEmbeddingFunction, get_embedding_model
from src.utils.logger import get_logger

logger = get_logger("vector_store")


class VectorStore:
    """
    ChromaDB-based vector store for parallel text storage and retrieval.
    Designed for Soliga-English parallel corpus.
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_function: Optional[ChromaEmbeddingFunction] = None,
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the collection
            embedding_function: Custom embedding function
        """
        settings = get_settings()
        
        self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        
        # Initialize ChromaDB client with persistence
        logger.info(f"Initializing ChromaDB at: {self.persist_directory}")
        
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        
        # Initialize embedding function
        self.embedding_function = embedding_function or ChromaEmbeddingFunction()
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        
        logger.info(f"Collection '{self.collection_name}' initialized with {self.collection.count()} documents")
    
    def add_parallel_texts(
        self,
        soliga_texts: List[str],
        english_texts: List[str],
        ids: Optional[List[str]] = None,
        additional_metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """
        Add parallel Soliga-English text pairs to the store.
        
        Args:
            soliga_texts: List of Soliga texts
            english_texts: List of corresponding English texts
            ids: Optional list of document IDs
            additional_metadata: Optional additional metadata per document
        
        Returns:
            List of document IDs
        """
        if len(soliga_texts) != len(english_texts):
            raise ValueError("Soliga and English texts must have same length")
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(soliga_texts))]
        
        # Create combined documents for embedding
        # We embed the combined text to capture both languages
        documents = [
            f"Soliga: {soliga}\nEnglish: {english}"
            for soliga, english in zip(soliga_texts, english_texts)
        ]
        
        # Create metadata
        metadatas = []
        for i, (soliga, english) in enumerate(zip(soliga_texts, english_texts)):
            meta = {
                "soliga": soliga,
                "english": english,
                "type": "parallel_text",
                "index": i,
            }
            if additional_metadata and i < len(additional_metadata):
                meta.update(additional_metadata[i])
            metadatas.append(meta)
        
        # Add to collection
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
        
        logger.info(f"Added {len(documents)} parallel text pairs")
        return ids
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Add general documents to the store.
        
        Args:
            documents: List of document texts
            metadatas: Optional list of metadata dicts
            ids: Optional list of document IDs
        
        Returns:
            List of document IDs
        """
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(documents))]
        
        if metadatas is None:
            metadatas = [{"type": "document"} for _ in range(len(documents))]
        
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
        
        logger.info(f"Added {len(documents)} documents")
        return ids
    
    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Query the vector store for similar documents.
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            where: Optional filter conditions
            include: What to include in results
        
        Returns:
            Query results dictionary
        """
        include = include or ["documents", "metadatas", "distances"]
        
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
            include=include,
        )
        
        return results
    
    def query_parallel(
        self,
        query_text: str,
        n_results: int = 5,
        source_language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query for parallel text pairs.
        
        Args:
            query_text: Query text (can be in Soliga or English)
            n_results: Number of results to return
            source_language: 'soliga' or 'english' to filter by source
        
        Returns:
            List of parallel text results with scores
        """
        where = {"type": "parallel_text"}
        
        results = self.query(
            query_text=query_text,
            n_results=n_results,
            where=where,
        )
        
        # Format results
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0
                
                formatted_results.append({
                    "soliga": meta.get("soliga", ""),
                    "english": meta.get("english", ""),
                    "combined": doc,
                    "score": 1 - distance,  # Convert distance to similarity
                    "metadata": meta,
                })
        
        return formatted_results
    
    def get_all_documents(self) -> Dict[str, Any]:
        """Get all documents in the collection."""
        return self.collection.get(
            include=["documents", "metadatas"]
        )
    
    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()
    
    def delete(self, ids: List[str]) -> None:
        """Delete documents by ID."""
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} documents")
    
    def reset(self) -> None:
        """Reset the collection (delete all documents)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{self.collection_name}' reset")


# Singleton instance
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get or create the global vector store instance."""
    global _vector_store
    
    if _vector_store is None:
        _vector_store = VectorStore()
    
    return _vector_store