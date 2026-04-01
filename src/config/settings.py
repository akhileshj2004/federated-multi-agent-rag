"""
Configuration settings for the Federated Multi-Agent RAG System.
Optimized for GTX 1650 (4GB VRAM) and 8GB RAM.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Base Paths
    BASE_DIR: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )
    DATA_DIR: Optional[Path] = Field(default=None)
    MODELS_DIR: Optional[Path] = Field(default=None)
    LOGS_DIR: Optional[Path] = Field(default=None)
    
    # Ollama Configuration
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434")
    OLLAMA_MODEL: str = Field(default="sarvam:2b-instruct-q4_K_M")
    OLLAMA_TIMEOUT: int = Field(default=120)
    
    # Embedding Model Configuration
    EMBEDDING_MODEL: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DEVICE: str = Field(default="cuda")  # or "cpu"
    EMBEDDING_BATCH_SIZE: int = Field(default=32)
    
    # ChromaDB Configuration
    CHROMA_PERSIST_DIR: str = Field(default="./chroma_db")
    CHROMA_COLLECTION_NAME: str = Field(default="soliga_english_parallel")
    
    # Audio Configuration
    AUDIO_SAMPLE_RATE: int = Field(default=16000)
    AUDIO_CHUNK_SIZE: int = Field(default=1024)
    AUDIO_LANGUAGE: str = Field(default="kn")  # Kannada for Soliga
    
    # Federated Learning Configuration
    FL_SERVER_ADDRESS: str = Field(default="localhost:8080")
    FL_NUM_ROUNDS: int = Field(default=10)
    FL_LOCAL_EPOCHS: int = Field(default=3)
    FL_BATCH_SIZE: int = Field(default=4)  # Small batch for 4GB VRAM
    FL_LEARNING_RATE: float = Field(default=1e-4)
    FL_CLIENT_ID: str = Field(default="client_1")
    
    # LoRA Configuration (Memory-efficient for 4GB VRAM)
    LORA_R: int = Field(default=8)
    LORA_ALPHA: int = Field(default=16)
    LORA_DROPOUT: float = Field(default=0.1)
    LORA_TARGET_MODULES: list = Field(
        default=["q_proj", "v_proj"]  # Minimal modules for VRAM efficiency
    )
    
    # Memory Optimization
    USE_4BIT_QUANTIZATION: bool = Field(default=True)
    USE_GRADIENT_CHECKPOINTING: bool = Field(default=True)
    MAX_MEMORY_MB: int = Field(default=3500)  # Leave buffer for GTX 1650
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FORMAT: str = Field(
        default="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
    )
    
    # RAG Configuration
    RAG_TOP_K: int = Field(default=5)
    RAG_SIMILARITY_THRESHOLD: float = Field(default=0.5)
    RAG_CHUNK_SIZE: int = Field(default=256)
    RAG_CHUNK_OVERLAP: int = Field(default=50)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
    
    def model_post_init(self, __context):
        """Set default paths after validation."""
        # Set default paths relative to BASE_DIR
        if self.DATA_DIR is None:
            object.__setattr__(self, 'DATA_DIR', self.BASE_DIR / "data")
        if self.MODELS_DIR is None:
            object.__setattr__(self, 'MODELS_DIR', self.BASE_DIR / "models")
        if self.LOGS_DIR is None:
            object.__setattr__(self, 'LOGS_DIR', self.BASE_DIR / "logs")
    
    @property
    def raw_data_dir(self) -> Path:
        """Path to raw data directory."""
        return self.DATA_DIR / "raw"
    
    @property
    def processed_data_dir(self) -> Path:
        """Path to processed data directory."""
        return self.DATA_DIR / "processed"
    
    @property
    def checkpoints_dir(self) -> Path:
        """Path to model checkpoints directory."""
        return self.MODELS_DIR / "checkpoints"
    
    def get_device(self) -> str:
        """Get the appropriate device based on availability."""
        import torch
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Memory-aware configuration for GTX 1650
class MemoryOptimizedConfig:
    """Configuration specifically optimized for 4GB VRAM."""
    
    # Quantization settings for BitsAndBytes
    BNB_CONFIG = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True,
    }
    
    # Batch sizes for different operations
    INFERENCE_BATCH_SIZE = 1
    TRAINING_BATCH_SIZE = 2
    EMBEDDING_BATCH_SIZE = 16
    
    # Sequence lengths
    MAX_INPUT_LENGTH = 512
    MAX_OUTPUT_LENGTH = 256
    
    # Gradient accumulation to simulate larger batches
    GRADIENT_ACCUMULATION_STEPS = 8
    
    @staticmethod
    def get_torch_dtype():
        """Get appropriate torch dtype."""
        import torch
        return torch.float16
    
    @staticmethod
    def clear_memory():
        """Clear GPU memory cache."""
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()