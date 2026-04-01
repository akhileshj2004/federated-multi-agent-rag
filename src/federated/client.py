"""
Federated Learning Client using Flower (flwr).
Implements LoRA-based local training for memory efficiency on 4GB VRAM.
"""

from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path
import pickle

import numpy as np
import flwr as fl
from flwr.common import (
    NDArrays,
    Scalar,
    Parameters,
    FitRes,
    EvaluateRes,
    GetParametersRes,
    Status,
    Code,
)

from src.models.fine_tuner import LoRAFineTuner, clear_gpu_memory
from src.config.settings import get_settings
from src.config.federated_config import get_federated_config
from src.utils.logger import get_logger

logger = get_logger("fl_client")


def weights_to_ndarrays(weights: Dict[str, Any]) -> List[np.ndarray]:
    """Convert weight dict to list of numpy arrays."""
    return [w.numpy() for w in weights.values()]


def ndarrays_to_weights(
    ndarrays: List[np.ndarray],
    weight_names: List[str],
) -> Dict[str, Any]:
    """Convert numpy arrays back to weight dict."""
    import torch
    return {
        name: torch.from_numpy(arr)
        for name, arr in zip(weight_names, ndarrays)
    }


class FederatedLoRAClient(fl.client.NumPyClient):
    """
    Flower client for federated LoRA fine-tuning.
    Optimized for 4GB VRAM with memory-efficient training.
    """
    
    def __init__(
        self,
        client_id: str,
        soliga_texts: List[str],
        english_texts: List[str],
        model_name: str = None,
    ):
        """
        Initialize the federated client.
        
        Args:
            client_id: Unique identifier for this client
            soliga_texts: Local Soliga training texts
            english_texts: Local English translations
            model_name: Model to fine-tune
        """
        self.client_id = client_id
        self.soliga_texts = soliga_texts
        self.english_texts = english_texts
        
        # Initialize fine-tuner
        self.fine_tuner = LoRAFineTuner(model_name=model_name)
        self.weight_names: List[str] = []
        
        logger.info(f"Federated client {client_id} initialized with "
                   f"{len(soliga_texts)} training samples")
    
    def get_parameters(self, config: Dict[str, Scalar] = None) -> NDArrays:
        """
        Get current LoRA weights as numpy arrays.
        
        Returns:
            List of numpy arrays containing LoRA weights
        """
        if self.fine_tuner.peft_model is None:
            self.fine_tuner.load_model()
        
        weights = self.fine_tuner.get_lora_weights()
        self.weight_names = list(weights.keys())
        
        return weights_to_ndarrays(weights)
    
    def set_parameters(self, parameters: NDArrays) -> None:
        """
        Set LoRA weights from aggregated numpy arrays.
        
        Args:
            parameters: List of numpy arrays containing LoRA weights
        """
        if self.fine_tuner.peft_model is None:
            self.fine_tuner.load_model()
        
        if not self.weight_names:
            # Get weight names from current model
            weights = self.fine_tuner.get_lora_weights()
            self.weight_names = list(weights.keys())
        
        weights_dict = ndarrays_to_weights(parameters, self.weight_names)
        self.fine_tuner.set_lora_weights(weights_dict)
    
    def fit(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Train locally on client data.
        
        Args:
            parameters: Initial LoRA weights from server
            config: Training configuration from server
        
        Returns:
            Tuple of (updated weights, sample count, metrics)
        """
        logger.info(f"Client {self.client_id}: Starting local training round")
        
        # Set aggregated weights
        self.set_parameters(parameters)
        
        # Create dataset
        dataset = self.fine_tuner.create_dataset(
            self.soliga_texts,
            self.english_texts,
        )
        
        # Get epochs from config or use default
        epochs = int(config.get("local_epochs", 1))
        
        # Train locally
        metrics = self.fine_tuner.train(dataset, num_epochs=epochs)
        
        # Get updated weights
        updated_weights = self.get_parameters()
        
        # Clear GPU memory
        clear_gpu_memory()
        
        logger.info(f"Client {self.client_id}: Training completed, "
                   f"loss={metrics['train_loss']:.4f}")
        
        return updated_weights, len(dataset), metrics
    
    def evaluate(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar],
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        Evaluate the model (simplified for translation task).
        
        Args:
            parameters: Model weights to evaluate
            config: Evaluation configuration
        
        Returns:
            Tuple of (loss, sample count, metrics)
        """
        logger.info(f"Client {self.client_id}: Evaluating model")
        
        self.set_parameters(parameters)
        
        # For translation, we'd compute BLEU or similar
        # Here we return a placeholder
        loss = 0.5
        num_samples = len(self.soliga_texts)
        
        return loss, num_samples, {"client_id": self.client_id}


class MockFederatedServer:
    """
    Mock federated server for local testing.
    Simulates FL aggregation without network communication.
    """
    
    def __init__(self, num_rounds: int = 3):
        self.num_rounds = num_rounds
        self.clients: List[FederatedLoRAClient] = []
        self.global_weights: Optional[NDArrays] = None
    
    def add_client(self, client: FederatedLoRAClient) -> None:
        """Add a client to the federation."""
        self.clients.append(client)
        logger.info(f"Added client {client.client_id} to federation")
    
    def run_federated_training(self) -> Dict[str, Any]:
        """
        Run federated training rounds.
        
        Returns:
            Training metrics and final weights
        """
        if not self.clients:
            raise ValueError("No clients in federation")
        
        logger.info(f"Starting federated training with {len(self.clients)} clients")
        
        # Initialize global weights from first client
        self.global_weights = self.clients[0].get_parameters()
        
        all_metrics = []
        
        for round_num in range(1, self.num_rounds + 1):
            logger.info(f"=== Federated Round {round_num}/{self.num_rounds} ===")
            
            round_weights = []
            round_sample_counts = []
            round_metrics = []
            
            # Local training on each client
            for client in self.clients:
                updated_weights, num_samples, metrics = client.fit(
                    self.global_weights,
                    {"local_epochs": 1, "round": round_num},
                )
                round_weights.append(updated_weights)
                round_sample_counts.append(num_samples)
                round_metrics.append(metrics)
            
            # Aggregate weights (FedAvg)
            self.global_weights = self._fedavg(round_weights, round_sample_counts)
            
            avg_loss = np.mean([m["train_loss"] for m in round_metrics])
            logger.info(f"Round {round_num} complete, avg_loss={avg_loss:.4f}")
            
            all_metrics.append({
                "round": round_num,
                "avg_loss": avg_loss,
                "client_metrics": round_metrics,
            })
        
        return {
            "final_weights": self.global_weights,
            "metrics": all_metrics,
            "num_rounds": self.num_rounds,
            "num_clients": len(self.clients),
        }
    
    def _fedavg(
        self,
        weights_list: List[NDArrays],
        sample_counts: List[int],
    ) -> NDArrays:
        """
        Federated averaging of weights.
        
        Args:
            weights_list: List of weight arrays from each client
            sample_counts: Number of samples from each client
        
        Returns:
            Averaged weights
        """
        total_samples = sum(sample_counts)
        
        # Weighted average
        averaged = []
        for i in range(len(weights_list[0])):
            weighted_sum = sum(
                weights[i] * (count / total_samples)
                for weights, count in zip(weights_list, sample_counts)
            )
            averaged.append(weighted_sum)
        
        return averaged


def start_flower_client(
    server_address: str,
    client_id: str,
    soliga_texts: List[str],
    english_texts: List[str],
) -> None:
    """
    Start a Flower client and connect to the server.
    
    Args:
        server_address: Address of the Flower server
        client_id: Unique client identifier
        soliga_texts: Local Soliga training data
        english_texts: Local English translations
    """
    client = FederatedLoRAClient(
        client_id=client_id,
        soliga_texts=soliga_texts,
        english_texts=english_texts,
    )
    
    fl.client.start_numpy_client(
        server_address=server_address,
        client=client,
    )


def load_local_data(data_path: str) -> Tuple[List[str], List[str]]:
    """
    Load local parallel text data.
    
    Args:
        data_path: Path to data directory
    
    Returns:
        Tuple of (soliga_texts, english_texts)
    """
    data_dir = Path(data_path)
    
    soliga_file = data_dir / "text_train.soliga"
    english_file = data_dir / "text_train.eng"
    
    with open(soliga_file, "r", encoding="utf-8") as f:
        soliga_texts = [line.strip() for line in f if line.strip()]
    
    with open(english_file, "r", encoding="utf-8") as f:
        english_texts = [line.strip() for line in f if line.strip()]
    
    return soliga_texts, english_texts