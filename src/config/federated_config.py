"""
Federated Learning Configuration for Memory-Constrained Environments.
Optimized for GTX 1650 (4GB VRAM) with LoRA fine-tuning.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class LoRAConfig:
    """LoRA (Low-Rank Adaptation) configuration for memory-efficient fine-tuning."""
    
    r: int = 8  # Rank of the low-rank matrices
    alpha: int = 16  # Scaling factor
    dropout: float = 0.1  # Dropout probability
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    bias: str = "none"  # Bias training: "none", "all", or "lora_only"
    task_type: str = "CAUSAL_LM"


@dataclass
class QuantizationConfig:
    """4-bit quantization config for BitsAndBytes."""
    
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingConfig:
    """Training configuration optimized for low VRAM."""
    
    batch_size: int = 2  # Very small for 4GB VRAM
    gradient_accumulation_steps: int = 8  # Effective batch = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = 500
    local_epochs: int = 3
    
    # Sequence lengths
    max_input_length: int = 256
    max_output_length: int = 128
    
    # Memory optimization
    gradient_checkpointing: bool = True
    fp16: bool = True
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100


@dataclass
class FederatedConfig:
    """Federated Learning configuration."""
    
    # Server settings
    server_address: str = "localhost:8080"
    num_rounds: int = 10
    min_fit_clients: int = 2
    min_available_clients: int = 2
    
    # Client settings
    client_id: str = "client_1"
    num_clients: int = 3
    
    # Aggregation
    aggregation_method: str = "FedAvg"  # FedAvg, FedProx, etc.
    fraction_fit: float = 1.0  # Fraction of clients for training
    fraction_evaluate: float = 0.5  # Fraction for evaluation
    
    # Privacy (Differential Privacy)
    use_differential_privacy: bool = False
    privacy_budget: float = 1.0  # Epsilon
    delta: float = 1e-5
    max_grad_norm: float = 1.0
    
    # Model paths
    model_save_path: str = "./models/checkpoints"
    global_model_path: str = "./models/global"
    
    # LoRA config
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    
    # Quantization config
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    
    # Training config
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    def get_flower_client_config(self) -> dict:
        """Get configuration dict for Flower client."""
        return {
            "server_address": self.server_address,
            "client_id": self.client_id,
            "local_epochs": self.training.local_epochs,
            "batch_size": self.training.batch_size,
            "learning_rate": self.training.learning_rate,
        }
    
    def get_flower_server_config(self) -> dict:
        """Get configuration dict for Flower server."""
        return {
            "num_rounds": self.num_rounds,
            "min_fit_clients": self.min_fit_clients,
            "min_available_clients": self.min_available_clients,
            "fraction_fit": self.fraction_fit,
            "fraction_evaluate": self.fraction_evaluate,
        }


def get_federated_config() -> FederatedConfig:
    """Get default federated learning configuration."""
    return FederatedConfig()


def get_memory_optimized_config() -> FederatedConfig:
    """Get configuration optimized for 4GB VRAM (GTX 1650)."""
    return FederatedConfig(
        lora=LoRAConfig(
            r=4,  # Lower rank for memory
            alpha=8,
            target_modules=["q_proj", "v_proj"],  # Minimal modules
        ),
        training=TrainingConfig(
            batch_size=1,  # Minimum batch
            gradient_accumulation_steps=16,
            max_input_length=128,  # Shorter sequences
            max_output_length=64,
        ),
    )