"""
LoRA Fine-Tuner optimized for GTX 1650 (4GB VRAM).
Uses PEFT and BitsAndBytes for memory-efficient fine-tuning.
"""

from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader

from src.config.settings import get_settings
from src.config.federated_config import (
    get_federated_config,
    LoRAConfig,
    QuantizationConfig,
    TrainingConfig,
)
from src.utils.logger import get_logger

logger = get_logger("fine_tuner")


@dataclass
class TrainingExample:
    """Single training example for fine-tuning."""
    input_text: str
    target_text: str
    metadata: Optional[Dict[str, Any]] = None


class ParallelTextDataset(Dataset):
    """
    Dataset for Soliga-English parallel text training.
    Creates input-output pairs for translation fine-tuning.
    """
    
    def __init__(
        self,
        examples: List[TrainingExample],
        tokenizer,
        max_input_length: int = 256,
        max_output_length: int = 128,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        
        # Create prompt
        prompt = f"Translate: {example.input_text}\nTranslation:"
        full_text = f"{prompt} {example.target_text}"
        
        # Tokenize full sequence for causal LM training
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_input_length + self.max_output_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Create labels (same as input_ids for causal LM)
        labels = encoding["input_ids"].clone()
        
        # Mask padding tokens in labels
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": labels.squeeze(),
        }


class LoRAFineTuner:
    """
    LoRA-based fine-tuner optimized for 4GB VRAM.
    Uses PEFT for parameter-efficient fine-tuning.
    """
    
    def __init__(
        self,
        model_name: str = None,
        lora_config: LoRAConfig = None,
        quant_config: QuantizationConfig = None,
        training_config: TrainingConfig = None,
        output_dir: str = None,
    ):
        """
        Initialize the fine-tuner.
        
        Args:
            model_name: HuggingFace model name or path
            lora_config: LoRA configuration
            quant_config: Quantization configuration
            training_config: Training configuration
            output_dir: Output directory for checkpoints
        """
        settings = get_settings()
        fl_config = get_federated_config()
        
        self.model_name = model_name or "sarvamai/sarvam-2b-v0.5"
        self.lora_config = lora_config or fl_config.lora
        self.quant_config = quant_config or fl_config.quantization
        self.training_config = training_config or fl_config.training
        self.output_dir = Path(output_dir or settings.checkpoints_dir)
        
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        
        logger.info(f"LoRA Fine-Tuner initialized for {self.model_name}")
    
    def load_model(self) -> None:
        """Load the base model with 4-bit quantization."""
        try:
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
            from peft import (
                LoraConfig,
                get_peft_model,
                prepare_model_for_kbit_training,
            )
            
            logger.info("Loading model with 4-bit quantization...")
            
            # BitsAndBytes config for 4-bit quantization
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=self.quant_config.load_in_4bit,
                bnb_4bit_quant_type=self.quant_config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=self.quant_config.bnb_4bit_use_double_quant,
            )
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with quantization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )
            
            # Prepare for k-bit training
            self.model = prepare_model_for_kbit_training(self.model)
            
            # Enable gradient checkpointing for memory efficiency
            if self.training_config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
            
            # Apply LoRA
            lora_config = LoraConfig(
                r=self.lora_config.r,
                lora_alpha=self.lora_config.alpha,
                lora_dropout=self.lora_config.dropout,
                target_modules=self.lora_config.target_modules,
                bias=self.lora_config.bias,
                task_type=self.lora_config.task_type,
            )
            
            self.peft_model = get_peft_model(self.model, lora_config)
            
            # Log trainable parameters
            trainable_params, total_params = self._count_parameters()
            logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} "
                       f"({100 * trainable_params / total_params:.2f}%)")
            
        except ImportError as e:
            logger.error(f"Required packages not installed: {e}")
            logger.error("Install with: pip install peft bitsandbytes transformers accelerate")
            raise
    
    def _count_parameters(self) -> Tuple[int, int]:
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.peft_model.parameters())
        return trainable, total
    
    def create_dataset(
        self,
        soliga_texts: List[str],
        english_texts: List[str],
    ) -> ParallelTextDataset:
        """
        Create a training dataset from parallel texts.
        
        Args:
            soliga_texts: List of Soliga texts
            english_texts: List of English translations
        
        Returns:
            Dataset for training
        """
        if self.tokenizer is None:
            self.load_model()
        
        examples = []
        for soliga, english in zip(soliga_texts, english_texts):
            # Create bidirectional examples
            examples.append(TrainingExample(
                input_text=soliga,
                target_text=english,
            ))
            examples.append(TrainingExample(
                input_text=english,
                target_text=soliga,
            ))
        
        return ParallelTextDataset(
            examples=examples,
            tokenizer=self.tokenizer,
            max_input_length=self.training_config.max_input_length,
            max_output_length=self.training_config.max_output_length,
        )
    
    def train(
        self,
        dataset: ParallelTextDataset,
        num_epochs: int = None,
    ) -> Dict[str, float]:
        """
        Train the model using LoRA.
        
        Args:
            dataset: Training dataset
            num_epochs: Number of epochs (uses config default if None)
        
        Returns:
            Training metrics
        """
        if self.peft_model is None:
            self.load_model()
        
        num_epochs = num_epochs or self.training_config.local_epochs
        
        from transformers import TrainingArguments, Trainer
        
        # Training arguments optimized for 4GB VRAM
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=self.training_config.batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            warmup_steps=self.training_config.warmup_steps,
            fp16=self.training_config.fp16,
            logging_steps=self.training_config.logging_steps,
            save_steps=self.training_config.save_steps,
            save_total_limit=2,
            remove_unused_columns=False,
            report_to="none",
        )
        
        trainer = Trainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=dataset,
        )
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        result = trainer.train()
        
        metrics = {
            "train_loss": result.training_loss,
            "epochs": num_epochs,
            "samples": len(dataset),
        }
        
        logger.info(f"Training completed. Loss: {result.training_loss:.4f}")
        
        return metrics
    
    def get_lora_weights(self) -> Dict[str, torch.Tensor]:
        """
        Get LoRA adapter weights for federated aggregation.
        
        Returns:
            Dictionary of LoRA weight tensors
        """
        if self.peft_model is None:
            raise ValueError("Model not loaded")
        
        lora_weights = {}
        for name, param in self.peft_model.named_parameters():
            if "lora_" in name and param.requires_grad:
                lora_weights[name] = param.data.clone().cpu()
        
        return lora_weights
    
    def set_lora_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """
        Set LoRA adapter weights from federated aggregation.
        
        Args:
            weights: Dictionary of LoRA weight tensors
        """
        if self.peft_model is None:
            raise ValueError("Model not loaded")
        
        with torch.no_grad():
            for name, param in self.peft_model.named_parameters():
                if name in weights:
                    param.data.copy_(weights[name].to(param.device))
    
    def save_adapter(self, path: str = None) -> str:
        """
        Save LoRA adapter weights.
        
        Args:
            path: Save path (uses default if None)
        
        Returns:
            Path where adapter was saved
        """
        if self.peft_model is None:
            raise ValueError("Model not loaded")
        
        save_path = Path(path) if path else self.output_dir / "lora_adapter"
        save_path.mkdir(parents=True, exist_ok=True)
        
        self.peft_model.save_pretrained(str(save_path))
        
        logger.info(f"LoRA adapter saved to {save_path}")
        return str(save_path)
    
    def load_adapter(self, path: str) -> None:
        """
        Load LoRA adapter weights.
        
        Args:
            path: Path to saved adapter
        """
        from peft import PeftModel
        
        if self.model is None:
            self.load_model()
        
        self.peft_model = PeftModel.from_pretrained(
            self.model,
            path,
        )
        
        logger.info(f"LoRA adapter loaded from {path}")


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.debug("GPU memory cleared")