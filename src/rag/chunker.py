"""
Text chunking utilities for Soliga-English parallel corpus.
Handles sentence-level and character-level chunking with overlap.
"""

from typing import List, Tuple, Generator
import re

from src.config.settings import get_settings


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> List[str]:
    """
    Splits text into chunks of specified size with optional overlap.
    
    Args:
        text: The text to be chunked
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of overlapping characters between chunks
        
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at word boundary
        if end < len(text) and not text[end - 1].isspace():
            last_space = chunk.rfind(' ')
            if last_space > chunk_size // 2:
                chunk = text[start:start + last_space]
                end = start + last_space
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return [c for c in chunks if c]  # Remove empty chunks


def chunk_sentences(text: str, max_sentences: int) -> List[str]:
    """
    Splits text into chunks based on a maximum number of sentences.
    
    Args:
        text: The text to be chunked
        max_sentences: Maximum number of sentences per chunk
        
    Returns:
        List of text chunks
    """
    # Split on sentence boundaries (handles ., !, ?)
    sentence_pattern = r'(?<=[.!?])\s+'
    sentences = re.split(sentence_pattern, text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    for i in range(0, len(sentences), max_sentences):
        chunk = ' '.join(sentences[i:i + max_sentences])
        if chunk:
            chunks.append(chunk)
    
    return chunks


def chunk_by_paragraph(text: str) -> List[str]:
    """
    Splits text into chunks based on paragraphs.
    
    Args:
        text: The text to be chunked
        
    Returns:
        List of text chunks
    """
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def chunk_parallel_lines(
    soliga_lines: List[str],
    english_lines: List[str],
    chunk_size: int = 5,
) -> List[Tuple[List[str], List[str]]]:
    """
    Chunk parallel text lines into groups.
    Useful for creating context windows of parallel sentences.
    
    Args:
        soliga_lines: List of Soliga text lines
        english_lines: List of corresponding English lines
        chunk_size: Number of line pairs per chunk
        
    Returns:
        List of tuples containing (soliga_chunk, english_chunk)
    """
    if len(soliga_lines) != len(english_lines):
        raise ValueError("Soliga and English lines must have same length")
    
    chunks = []
    for i in range(0, len(soliga_lines), chunk_size):
        soliga_chunk = soliga_lines[i:i + chunk_size]
        english_chunk = english_lines[i:i + chunk_size]
        chunks.append((soliga_chunk, english_chunk))
    
    return chunks


def sliding_window_chunks(
    text: str,
    window_size: int = 256,
    step_size: int = 128,
) -> Generator[str, None, None]:
    """
    Generate overlapping chunks using a sliding window.
    
    Args:
        text: Text to chunk
        window_size: Size of each window in characters
        step_size: Step size between windows
        
    Yields:
        Text chunks
    """
    start = 0
    while start < len(text):
        chunk = text[start:start + window_size]
        if chunk.strip():
            yield chunk.strip()
        start += step_size


class ParallelTextChunker:
    """
    Chunker specifically designed for Soliga-English parallel texts.
    Maintains alignment between source and target texts.
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.RAG_CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.RAG_CHUNK_OVERLAP
    
    def chunk_parallel_file(
        self,
        soliga_path: str,
        english_path: str,
    ) -> List[Tuple[str, str]]:
        """
        Load and align parallel text files.
        Each line in soliga file corresponds to same line in english file.
        
        Args:
            soliga_path: Path to Soliga text file
            english_path: Path to English text file
            
        Returns:
            List of (soliga_text, english_text) tuples
        """
        with open(soliga_path, 'r', encoding='utf-8') as f:
            soliga_lines = [line.strip() for line in f if line.strip()]
        
        with open(english_path, 'r', encoding='utf-8') as f:
            english_lines = [line.strip() for line in f if line.strip()]
        
        # Ensure alignment
        min_len = min(len(soliga_lines), len(english_lines))
        
        return list(zip(soliga_lines[:min_len], english_lines[:min_len]))
    
    def create_context_windows(
        self,
        parallel_pairs: List[Tuple[str, str]],
        window_size: int = 3,
    ) -> List[dict]:
        """
        Create context windows from parallel pairs.
        Each window contains surrounding context for better retrieval.
        
        Args:
            parallel_pairs: List of (soliga, english) tuples
            window_size: Number of sentences before/after to include
            
        Returns:
            List of context window dictionaries
        """
        windows = []
        
        for i, (soliga, english) in enumerate(parallel_pairs):
            # Get context
            start = max(0, i - window_size)
            end = min(len(parallel_pairs), i + window_size + 1)
            
            context_soliga = [p[0] for p in parallel_pairs[start:end]]
            context_english = [p[1] for p in parallel_pairs[start:end]]
            
            windows.append({
                'soliga': soliga,
                'english': english,
                'context_soliga': ' | '.join(context_soliga),
                'context_english': ' | '.join(context_english),
                'index': i,
            })
        
        return windows