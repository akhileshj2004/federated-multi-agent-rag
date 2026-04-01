"""
Data Ingestion Script for Soliga-English Parallel Corpus.
Loads parallel text files and ingests them into ChromaDB vector store.
"""

import sys
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import get_settings
from rag.vector_store import VectorStore
from rag.embeddings import get_embedding_model
from rag.chunker import ParallelTextChunker
from utils.logger import setup_logger, get_logger

# Setup logger
settings = get_settings()
setup_logger(log_level=settings.LOG_LEVEL, log_dir=settings.LOGS_DIR)
logger = get_logger("ingest")


def load_parallel_files(
    soliga_path: Path,
    english_path: Path,
) -> List[Tuple[str, str]]:
    """
    Load parallel text files and return aligned pairs.
    
    Args:
        soliga_path: Path to Soliga text file
        english_path: Path to English text file
    
    Returns:
        List of (soliga_text, english_text) tuples
    """
    logger.info(f"Loading Soliga file: {soliga_path}")
    logger.info(f"Loading English file: {english_path}")
    
    # Read files
    with open(soliga_path, 'r', encoding='utf-8') as f:
        soliga_lines = [line.strip() for line in f if line.strip()]
    
    with open(english_path, 'r', encoding='utf-8') as f:
        english_lines = [line.strip() for line in f if line.strip()]
    
    # Ensure alignment
    if len(soliga_lines) != len(english_lines):
        logger.warning(
            f"Line count mismatch! Soliga: {len(soliga_lines)}, English: {len(english_lines)}"
        )
        min_len = min(len(soliga_lines), len(english_lines))
        soliga_lines = soliga_lines[:min_len]
        english_lines = english_lines[:min_len]
    
    logger.info(f"Loaded {len(soliga_lines)} parallel sentence pairs")
    
    return list(zip(soliga_lines, english_lines))


def ingest_parallel_corpus(
    soliga_path: Optional[Path] = None,
    english_path: Optional[Path] = None,
    batch_size: int = 100,
    reset_collection: bool = False,
) -> int:
    """
    Ingest parallel corpus into ChromaDB.
    
    Args:
        soliga_path: Path to Soliga text file (uses default if None)
        english_path: Path to English text file (uses default if None)
        batch_size: Number of pairs to ingest at a time
        reset_collection: Whether to reset the collection before ingesting
    
    Returns:
        Number of pairs ingested
    """
    settings = get_settings()
    
    # Default paths
    if soliga_path is None:
        soliga_path = settings.raw_data_dir / "text_train.soliga"
    if english_path is None:
        english_path = settings.raw_data_dir / "text_train.eng"
    
    # Validate files exist
    if not soliga_path.exists():
        logger.error(f"Soliga file not found: {soliga_path}")
        return 0
    if not english_path.exists():
        logger.error(f"English file not found: {english_path}")
        return 0
    
    # Load data
    parallel_pairs = load_parallel_files(soliga_path, english_path)
    
    if not parallel_pairs:
        logger.error("No parallel pairs loaded!")
        return 0
    
    # Initialize embedding model first (to ensure it's loaded)
    logger.info("Initializing embedding model...")
    embedding_model = get_embedding_model()
    logger.info(f"Embedding dimension: {embedding_model.embedding_dim}")
    
    # Initialize vector store
    logger.info("Initializing vector store...")
    vector_store = VectorStore()
    
    if reset_collection:
        logger.warning("Resetting collection...")
        vector_store.reset()
    
    # Check existing count
    existing_count = vector_store.count()
    logger.info(f"Existing documents in collection: {existing_count}")
    
    # Ingest in batches
    total_ingested = 0
    
    logger.info(f"Ingesting {len(parallel_pairs)} parallel pairs in batches of {batch_size}...")
    
    for i in tqdm(range(0, len(parallel_pairs), batch_size), desc="Ingesting"):
        batch = parallel_pairs[i:i + batch_size]
        
        soliga_texts = [pair[0] for pair in batch]
        english_texts = [pair[1] for pair in batch]
        
        # Add to vector store
        ids = vector_store.add_parallel_texts(
            soliga_texts=soliga_texts,
            english_texts=english_texts,
            additional_metadata=[{"batch": i // batch_size} for _ in batch],
        )
        
        total_ingested += len(ids)
    
    # Verify
    final_count = vector_store.count()
    logger.info(f"Ingestion complete! Total documents: {final_count}")
    logger.info(f"Documents added: {total_ingested}")
    
    return total_ingested


def verify_ingestion() -> None:
    """Verify the ingestion by running test queries."""
    logger.info("Verifying ingestion with test queries...")
    
    vector_store = VectorStore()
    count = vector_store.count()
    
    if count == 0:
        logger.warning("No documents in the collection!")
        return
    
    logger.info(f"Collection contains {count} documents")
    
    # Test query in English
    test_queries = [
        "forest",
        "honey",
        "tradition",
    ]
    
    for query in test_queries:
        results = vector_store.query_parallel(query, n_results=2)
        logger.info(f"\nQuery: '{query}'")
        for result in results:
            logger.info(f"  Soliga: {result['soliga']}")
            logger.info(f"  English: {result['english']}")
            logger.info(f"  Score: {result['score']:.4f}")


def main():
    """Main ingestion function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest parallel corpus into ChromaDB")
    parser.add_argument(
        "--soliga",
        type=Path,
        help="Path to Soliga text file",
    )
    parser.add_argument(
        "--english",
        type=Path,
        help="Path to English text file",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for ingestion",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset collection before ingesting",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run verification queries after ingestion",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("📚 Soliga-English Parallel Corpus Ingestion")
    print("=" * 60)
    print()
    
    # Run ingestion
    count = ingest_parallel_corpus(
        soliga_path=args.soliga,
        english_path=args.english,
        batch_size=args.batch_size,
        reset_collection=args.reset,
    )
    
    if count > 0 and args.verify:
        print()
        verify_ingestion()
    
    print()
    print("=" * 60)
    print(f"✅ Ingestion complete! {count} parallel pairs added.")
    print("=" * 60)


if __name__ == "__main__":
    main()
