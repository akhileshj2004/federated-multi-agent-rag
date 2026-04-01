"""
Federated Learning Server using Flower (flwr).
Orchestrates federated training rounds and aggregation.
"""

from typing import List, Dict, Tuple, Optional, Any, Callable
from pathlib import Path
import pickle

import numpy as np
import flwr as fl
from flwr.common import (
    Metrics,
    Parameters,
    Scalar,
    FitRes,
    EvaluateRes,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg, Strategy

from src.config.federated_config import get_federated_config
from src.utils.logger import get_logger

logger = get_logger("fl_server")


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Compute weighted average of metrics across clients.
    
    Args:
        metrics: List of (num_samples, metrics_dict) tuples
    
    Returns:
        Weighted average metrics
    """
    total_samples = sum(num for num, _ in metrics)
    
    # Weighted average of train_loss
    weighted_loss = sum(
        num * m.get("train_loss", 0.0)
        for num, m in metrics
    ) / total_samples
    
    return {"train_loss": weighted_loss}


class FederatedLoRAStrategy(FedAvg):
    """
    Federated averaging strategy for LoRA weights.
    Extends FedAvg with custom aggregation logic.
    """
    
    def __init__(
        self,
        min_fit_clients: int = 2,
        min_available_clients: int = 2,
        min_evaluate_clients: int = 2,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        initial_parameters: Optional[Parameters] = None,
        on_fit_config_fn: Optional[Callable[[int], Dict[str, Scalar]]] = None,
        checkpoint_dir: str = None,
    ):
        """
        Initialize the strategy.
        
        Args:
            min_fit_clients: Minimum clients for training
            min_available_clients: Minimum available clients
            min_evaluate_clients: Minimum clients for evaluation
            fraction_fit: Fraction of clients to use for training
            fraction_evaluate: Fraction of clients for evaluation
            initial_parameters: Initial model parameters
            on_fit_config_fn: Function to generate fit config per round
            checkpoint_dir: Directory to save checkpoints
        """
        super().__init__(
            min_fit_clients=min_fit_clients,
            min_available_clients=min_available_clients,
            min_evaluate_clients=min_evaluate_clients,
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            initial_parameters=initial_parameters,
            on_fit_config_fn=on_fit_config_fn,
            fit_metrics_aggregation_fn=weighted_average,
        )
        
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.round_metrics: List[Dict[str, Any]] = []
        
        logger.info(f"FederatedLoRAStrategy initialized: min_clients={min_fit_clients}")
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate LoRA weights after training round.
        
        Args:
            server_round: Current round number
            results: Results from clients
            failures: Any failures during training
        
        Returns:
            Tuple of (aggregated parameters, metrics)
        """
        if failures:
            logger.warning(f"Round {server_round}: {len(failures)} client failures")
        
        if not results:
            logger.error(f"Round {server_round}: No successful client results")
            return None, {}
        
        # Standard FedAvg aggregation
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )
        
        # Log round metrics
        logger.info(f"Round {server_round}: Aggregated {len(results)} client updates")
        
        # Save checkpoint
        if self.checkpoint_dir and aggregated_params:
            self._save_checkpoint(server_round, aggregated_params)
        
        self.round_metrics.append({
            "round": server_round,
            "num_clients": len(results),
            "metrics": metrics,
        })
        
        return aggregated_params, metrics
    
    def _save_checkpoint(self, round_num: int, parameters: Parameters) -> None:
        """Save model checkpoint."""
        if not self.checkpoint_dir:
            return
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = self.checkpoint_dir / f"round_{round_num}_params.pkl"
        
        with open(checkpoint_path, "wb") as f:
            pickle.dump(parameters_to_ndarrays(parameters), f)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")


def get_fit_config(local_epochs: int = 1):
    """
    Create a function that returns fit configuration for each round.
    
    Args:
        local_epochs: Number of local epochs per round
    
    Returns:
        Configuration function
    """
    def fit_config_fn(server_round: int) -> Dict[str, Scalar]:
        return {
            "local_epochs": local_epochs,
            "round": server_round,
        }
    
    return fit_config_fn


def start_flower_server(
    server_address: str = "0.0.0.0:8080",
    num_rounds: int = None,
    min_clients: int = None,
    checkpoint_dir: str = None,
) -> None:
    """
    Start the Flower federated learning server.
    
    Args:
        server_address: Server address (host:port)
        num_rounds: Number of federated rounds
        min_clients: Minimum number of clients
        checkpoint_dir: Directory for checkpoints
    """
    fl_config = get_federated_config()
    
    num_rounds = num_rounds or fl_config.num_rounds
    min_clients = min_clients or fl_config.min_clients
    
    # Create strategy
    strategy = FederatedLoRAStrategy(
        min_fit_clients=min_clients,
        min_available_clients=min_clients,
        min_evaluate_clients=min_clients,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        on_fit_config_fn=get_fit_config(fl_config.training.local_epochs),
        checkpoint_dir=checkpoint_dir,
    )
    
    logger.info(f"Starting Flower server at {server_address}")
    logger.info(f"Configuration: {num_rounds} rounds, {min_clients} min clients")
    
    # Start server
    fl.server.start_server(
        server_address=server_address,
        config=ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


class SimulatedFederatedServer:
    """
    Simulated federated server for testing without network.
    Useful for development and single-machine testing.
    """
    
    def __init__(
        self,
        num_rounds: int = 3,
        checkpoint_dir: str = None,
    ):
        self.num_rounds = num_rounds
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.global_parameters: Optional[List[np.ndarray]] = None
        self.round_history: List[Dict[str, Any]] = []
    
    def run_simulation(
        self,
        client_fn: Callable[[str], Any],
        num_clients: int = 2,
    ) -> Dict[str, Any]:
        """
        Run federated simulation.
        
        Args:
            client_fn: Function to create client given client_id
            num_clients: Number of simulated clients
        
        Returns:
            Training results
        """
        logger.info(f"Starting simulation: {num_clients} clients, {self.num_rounds} rounds")
        
        # Create clients
        clients = [client_fn(f"client_{i}") for i in range(num_clients)]
        
        # Initialize with first client's parameters
        self.global_parameters = clients[0].get_parameters()
        
        for round_num in range(1, self.num_rounds + 1):
            logger.info(f"=== Simulation Round {round_num}/{self.num_rounds} ===")
            
            # Collect client updates
            client_updates = []
            client_samples = []
            
            for client in clients:
                new_params, num_samples, metrics = client.fit(
                    self.global_parameters,
                    {"local_epochs": 1, "round": round_num},
                )
                client_updates.append(new_params)
                client_samples.append(num_samples)
            
            # FedAvg aggregation
            self.global_parameters = self._aggregate(client_updates, client_samples)
            
            self.round_history.append({
                "round": round_num,
                "num_clients": num_clients,
            })
            
            # Save checkpoint
            if self.checkpoint_dir:
                self._save_checkpoint(round_num)
        
        return {
            "final_parameters": self.global_parameters,
            "history": self.round_history,
        }
    
    def _aggregate(
        self,
        updates: List[List[np.ndarray]],
        samples: List[int],
    ) -> List[np.ndarray]:
        """FedAvg aggregation."""
        total = sum(samples)
        weights = [s / total for s in samples]
        
        aggregated = []
        for layer_idx in range(len(updates[0])):
            layer_avg = sum(
                w * updates[c][layer_idx]
                for c, w in enumerate(weights)
            )
            aggregated.append(layer_avg)
        
        return aggregated
    
    def _save_checkpoint(self, round_num: int) -> None:
        """Save checkpoint to disk."""
        if not self.checkpoint_dir:
            return
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f"sim_round_{round_num}.pkl"
        
        with open(path, "wb") as f:
            pickle.dump(self.global_parameters, f)


if __name__ == "__main__":
    # Start server when run directly
    start_flower_server()