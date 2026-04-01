"""
Federated Learning Aggregation Strategies.
Implements various aggregation methods for LoRA weights.
"""

from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("aggregator")


class AggregationStrategy(ABC):
    """Abstract base class for aggregation strategies."""
    
    @abstractmethod
    def aggregate(
        self,
        weights: List[List[np.ndarray]],
        sample_counts: List[int],
    ) -> List[np.ndarray]:
        """
        Aggregate weights from multiple clients.
        
        Args:
            weights: List of weight arrays from each client
            sample_counts: Number of samples from each client
        
        Returns:
            Aggregated weights
        """
        pass


class FedAvgAggregator(AggregationStrategy):
    """
    Federated Averaging (FedAvg) aggregation.
    Weights contributions by number of samples.
    """
    
    def aggregate(
        self,
        weights: List[List[np.ndarray]],
        sample_counts: List[int],
    ) -> List[np.ndarray]:
        """
        Aggregate using weighted average based on sample counts.
        
        Args:
            weights: List of weight arrays from each client
            sample_counts: Number of samples from each client
        
        Returns:
            FedAvg aggregated weights
        """
        if not weights:
            raise ValueError("No weights to aggregate")
        
        total_samples = sum(sample_counts)
        num_layers = len(weights[0])
        
        aggregated = []
        for layer_idx in range(num_layers):
            # Weighted average for this layer
            layer_avg = np.zeros_like(weights[0][layer_idx])
            
            for client_idx, client_weights in enumerate(weights):
                weight = sample_counts[client_idx] / total_samples
                layer_avg += weight * client_weights[layer_idx]
            
            aggregated.append(layer_avg)
        
        logger.debug(f"FedAvg: Aggregated {len(weights)} clients, "
                    f"total samples: {total_samples}")
        
        return aggregated


class FedProxAggregator(AggregationStrategy):
    """
    FedProx aggregation with proximal term.
    Better for heterogeneous data distributions.
    """
    
    def __init__(self, mu: float = 0.01):
        """
        Initialize FedProx aggregator.
        
        Args:
            mu: Proximal term coefficient
        """
        self.mu = mu
        self.global_weights: Optional[List[np.ndarray]] = None
    
    def set_global_weights(self, weights: List[np.ndarray]) -> None:
        """Set the current global weights for proximal term."""
        self.global_weights = [w.copy() for w in weights]
    
    def aggregate(
        self,
        weights: List[List[np.ndarray]],
        sample_counts: List[int],
    ) -> List[np.ndarray]:
        """
        FedProx aggregation (reduces to FedAvg without proximal during aggregation).
        The proximal term is applied during local training, not aggregation.
        """
        # FedProx applies proximal term during local training
        # Aggregation is the same as FedAvg
        if not weights:
            raise ValueError("No weights to aggregate")
        
        total_samples = sum(sample_counts)
        num_layers = len(weights[0])
        
        aggregated = []
        for layer_idx in range(num_layers):
            layer_avg = np.zeros_like(weights[0][layer_idx])
            
            for client_idx, client_weights in enumerate(weights):
                weight = sample_counts[client_idx] / total_samples
                layer_avg += weight * client_weights[layer_idx]
            
            aggregated.append(layer_avg)
        
        self.global_weights = aggregated
        return aggregated


class WeightedMedianAggregator(AggregationStrategy):
    """
    Weighted median aggregation.
    More robust to outliers and Byzantine clients.
    """
    
    def aggregate(
        self,
        weights: List[List[np.ndarray]],
        sample_counts: List[int],
    ) -> List[np.ndarray]:
        """
        Aggregate using weighted median (element-wise).
        
        Args:
            weights: List of weight arrays from each client
            sample_counts: Number of samples from each client
        
        Returns:
            Median aggregated weights
        """
        if not weights:
            raise ValueError("No weights to aggregate")
        
        num_layers = len(weights[0])
        aggregated = []
        
        for layer_idx in range(num_layers):
            # Stack all client weights for this layer
            stacked = np.stack([w[layer_idx] for w in weights])
            
            # Compute median along client axis
            layer_median = np.median(stacked, axis=0)
            aggregated.append(layer_median)
        
        logger.debug(f"WeightedMedian: Aggregated {len(weights)} clients")
        
        return aggregated


class LoRAWeightAggregator:
    """
    Specialized aggregator for LoRA adapter weights.
    Handles named weight dictionaries.
    """
    
    def __init__(self, strategy: str = "fedavg"):
        """
        Initialize LoRA weight aggregator.
        
        Args:
            strategy: Aggregation strategy ('fedavg', 'fedprox', 'median')
        """
        self.strategy_name = strategy
        self.strategy = self._get_strategy(strategy)
        self.round_history: List[Dict[str, Any]] = []
    
    def _get_strategy(self, name: str) -> AggregationStrategy:
        """Get aggregation strategy by name."""
        strategies = {
            "fedavg": FedAvgAggregator(),
            "fedprox": FedProxAggregator(),
            "median": WeightedMedianAggregator(),
        }
        
        if name not in strategies:
            raise ValueError(f"Unknown strategy: {name}. "
                           f"Available: {list(strategies.keys())}")
        
        return strategies[name]
    
    def aggregate_lora_weights(
        self,
        client_weights: List[Dict[str, np.ndarray]],
        sample_counts: List[int],
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate LoRA weights from multiple clients.
        
        Args:
            client_weights: List of weight dicts from each client
            sample_counts: Number of samples from each client
        
        Returns:
            Aggregated weight dictionary
        """
        if not client_weights:
            raise ValueError("No client weights to aggregate")
        
        # Get weight names from first client
        weight_names = list(client_weights[0].keys())
        
        # Convert dicts to lists
        weights_lists = [
            [w[name] for name in weight_names]
            for w in client_weights
        ]
        
        # Aggregate
        aggregated_list = self.strategy.aggregate(weights_lists, sample_counts)
        
        # Convert back to dict
        aggregated_dict = {
            name: arr
            for name, arr in zip(weight_names, aggregated_list)
        }
        
        # Record history
        self.round_history.append({
            "num_clients": len(client_weights),
            "total_samples": sum(sample_counts),
            "num_parameters": len(weight_names),
        })
        
        logger.info(f"Aggregated LoRA weights from {len(client_weights)} clients")
        
        return aggregated_dict
    
    def get_stats(self) -> Dict[str, Any]:
        """Get aggregation statistics."""
        return {
            "strategy": self.strategy_name,
            "total_rounds": len(self.round_history),
            "history": self.round_history,
        }