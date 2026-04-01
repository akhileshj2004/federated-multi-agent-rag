"""
Tests for RAG pipeline components.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rag.chunker import ParallelTextChunker, TextChunk
from src.rag.embeddings import ChromaEmbeddingFunction


class TestParallelTextChunker(unittest.TestCase):
    """Tests for ParallelTextChunker."""
    
    def setUp(self):
        self.chunker = ParallelTextChunker(
            chunk_size=100,
            chunk_overlap=20,
        )
    
    def test_chunk_creation(self):
        """Test basic chunk creation."""
        soliga = ["ನಮಸ್ಕಾರ ಹೇಗಿದ್ದೀರಾ"]
        english = ["Hello how are you"]
        
        chunks = self.chunker.chunk_parallel_texts(soliga, english)
        
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].soliga_text, soliga[0])
        self.assertEqual(chunks[0].english_text, english[0])
    
    def test_multiple_pairs(self):
        """Test chunking multiple pairs."""
        soliga = ["text1", "text2", "text3"]
        english = ["trans1", "trans2", "trans3"]
        
        chunks = self.chunker.chunk_parallel_texts(soliga, english)
        
        self.assertEqual(len(chunks), 3)
    
    def test_mismatched_lengths(self):
        """Test error on mismatched lengths."""
        soliga = ["text1", "text2"]
        english = ["trans1"]
        
        with self.assertRaises(ValueError):
            self.chunker.chunk_parallel_texts(soliga, english)


class TestChromaEmbeddingFunction(unittest.TestCase):
    """Tests for ChromaEmbeddingFunction."""
    
    def test_initialization(self):
        """Test embedding function initialization."""
        embed_fn = ChromaEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self.assertIsNotNone(embed_fn.model)
    
    def test_embedding_generation(self):
        """Test embedding generation."""
        embed_fn = ChromaEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        texts = ["Hello world", "Test text"]
        
        embeddings = embed_fn(texts)
        
        self.assertEqual(len(embeddings), 2)
        self.assertEqual(len(embeddings[0]), 384)  # MiniLM dimension


class TestVectorStoreIntegration(unittest.TestCase):
    """Integration tests for VectorStore."""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_add_and_query(self):
        """Test adding and querying documents."""
        from src.rag.vector_store import VectorStore
        
        vs = VectorStore(persist_directory=self.temp_dir)
        
        vs.add_parallel_texts(
            soliga_texts=["ನಮಸ್ಕಾರ"],
            english_texts=["Hello"],
        )
        
        results = vs.query("greeting", n_results=1)
        
        self.assertGreater(len(results["documents"][0]), 0)


if __name__ == '__main__':
    unittest.main()