"""
Model module for Sarvam LLM and fine-tuning components.

Components:
- SarvamLLM: Ollama wrapper for Sarvam 2B model
- LoRAFineTuner: LoRA-based fine-tuning for 4GB VRAM
- ParallelTextDataset: Dataset for translation fine-tuning
"""

from .sarvam_wrapper import (
    SarvamLLM,
    SarvamWrapper,
    get_sarvam_llm,
)
from .fine_tuner import (
    LoRAFineTuner,
    ParallelTextDataset,
    TrainingExample,
    clear_gpu_memory,
)

__all__ = [
    # LLM
    "SarvamLLM",
    "SarvamWrapper",
    "get_sarvam_llm",
    # Fine-tuning
    "LoRAFineTuner",
    "ParallelTextDataset",
    "TrainingExample",
    "clear_gpu_memory",
]