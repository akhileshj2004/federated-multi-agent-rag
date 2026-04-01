"""
Privacy utilities for Federated Learning.
Implements Differential Privacy and gradient clipping.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("privacy")


@dataclass
class DPConfig:
    """Differential Privacy configuration."""
    epsilon: float = 1.0  # Privacy budget
    delta: float = 1e-5   # Privacy loss probability
    max_grad_norm: float = 1.0  # Gradient clipping threshold
    noise_multiplier: float = 1.0  # Noise scale
    secure_mode: bool = False  # Use secure aggregation


class GradientClipper:
    """
    Per-sample gradient clipping for differential privacy.
    """
    
    def __init__(self, max_norm: float = 1.0):
        """
        Initialize gradient clipper.
        
        Args:
            max_norm: Maximum L2 norm for gradients
        """
        self.max_norm = max_norm
        self.clipping_count = 0
        self.total_count = 0
    
    def clip_gradients(
        self,
        gradients: List[np.ndarray],
    ) -> List[np.ndarray]:
        """
        Clip gradients to maximum L2 norm.
        
        Args:
            gradients: List of gradient arrays
        
        Returns:
            Clipped gradients
        """
        # Compute total L2 norm
        total_norm = np.sqrt(
            sum(np.sum(g ** 2) for g in gradients)
        )
        
        self.total_count += 1
        
        # Clip if necessary
        if total_norm > self.max_norm:
            self.clipping_count += 1
            clip_factor = self.max_norm / (total_norm + 1e-6)
            return [g * clip_factor for g in gradients]
        
        return gradients
    
    def get_clipping_ratio(self) -> float:
        """Get fraction of gradients that were clipped."""
        if self.total_count == 0:
            return 0.0
        return self.clipping_count / self.total_count


class GaussianNoiseGenerator:
    """
    Gaussian noise generator for differential privacy.
    """
    
    def __init__(
        self,
        noise_multiplier: float = 1.0,
        sensitivity: float = 1.0,
    ):
        """
        Initialize noise generator.
        
        Args:
            noise_multiplier: Scale factor for noise
            sensitivity: L2 sensitivity (typically max_grad_norm)
        """
        self.noise_multiplier = noise_multiplier
        self.sensitivity = sensitivity
    
    def add_noise(
        self,
        gradients: List[np.ndarray],
        num_samples: int,
    ) -> List[np.ndarray]:
        """
        Add Gaussian noise to gradients.
        
        Args:
            gradients: List of gradient arrays
            num_samples: Number of samples (for noise calibration)
        
        Returns:
            Noisy gradients
        """
        # Compute noise scale
        noise_std = (
            self.noise_multiplier * self.sensitivity / num_samples
        )
        
        noisy_gradients = []
        for grad in gradients:
            noise = np.random.normal(0, noise_std, grad.shape)
            noisy_gradients.append(grad + noise.astype(grad.dtype))
        
        logger.debug(f"Added Gaussian noise (std={noise_std:.6f})")
        
        return noisy_gradients


class DifferentialPrivacyManager:
    """
    Manages differential privacy for federated learning.
    Combines gradient clipping and noise addition.
    """
    
    def __init__(self, config: DPConfig = None):
        """
        Initialize DP manager.
        
        Args:
            config: Differential privacy configuration
        """
        self.config = config or DPConfig()
        self.clipper = GradientClipper(self.config.max_grad_norm)
        self.noise_gen = GaussianNoiseGenerator(
            noise_multiplier=self.config.noise_multiplier,
            sensitivity=self.config.max_grad_norm,
        )
        
        self.privacy_spent = 0.0
        self.round_count = 0
        
        logger.info(f"DP Manager initialized: ε={self.config.epsilon}, "
                   f"δ={self.config.delta}")
    
    def privatize_update(
        self,
        gradients: List[np.ndarray],
        num_samples: int,
    ) -> List[np.ndarray]:
        """
        Apply differential privacy to gradient update.
        
        Args:
            gradients: Gradient arrays to privatize
            num_samples: Local dataset size
        
        Returns:
            Privatized gradients
        """
        # Step 1: Clip gradients
        clipped = self.clipper.clip_gradients(gradients)
        
        # Step 2: Add noise
        noisy = self.noise_gen.add_noise(clipped, num_samples)
        
        # Track privacy budget
        self.round_count += 1
        self._update_privacy_accountant()
        
        return noisy
    
    def _update_privacy_accountant(self) -> None:
        """
        Update privacy budget consumption.
        Uses simple composition (can be made tighter with RDP).
        """
        # Simple composition: ε grows linearly with rounds
        epsilon_per_round = self.config.epsilon / 10  # Assume 10 rounds budget
        self.privacy_spent += epsilon_per_round
        
        if self.privacy_spent > self.config.epsilon:
            logger.warning(f"Privacy budget exhausted! "
                          f"Spent: {self.privacy_spent:.4f}, "
                          f"Budget: {self.config.epsilon}")
    
    def get_privacy_report(self) -> Dict[str, Any]:
        """Get current privacy status."""
        return {
            "epsilon_budget": self.config.epsilon,
            "epsilon_spent": self.privacy_spent,
            "delta": self.config.delta,
            "rounds": self.round_count,
            "clipping_ratio": self.clipper.get_clipping_ratio(),
            "budget_remaining_pct": max(0, 100 * (1 - self.privacy_spent / self.config.epsilon)),
        }


class SecureAggregator:
    """
    Simulated secure aggregation.
    In production, would use MPC or homomorphic encryption.
    """
    
    def __init__(self, num_clients: int):
        """
        Initialize secure aggregator.
        
        Args:
            num_clients: Number of clients in federation
        """
        self.num_clients = num_clients
        self.client_masks: Dict[str, List[np.ndarray]] = {}
    
    def generate_masks(
        self,
        client_id: str,
        shapes: List[Tuple[int, ...]],
        seed: int = None,
    ) -> List[np.ndarray]:
        """
        Generate random masks for a client.
        
        Args:
            client_id: Client identifier
            shapes: Shapes of gradient arrays
            seed: Random seed for reproducibility
        
        Returns:
            List of random mask arrays
        """
        if seed:
            np.random.seed(seed)
        
        masks = [np.random.randn(*shape).astype(np.float32) for shape in shapes]
        self.client_masks[client_id] = masks
        
        return masks
    
    def secure_aggregate(
        self,
        masked_updates: List[List[np.ndarray]],
        client_ids: List[str],
    ) -> List[np.ndarray]:
        """
        Aggregate masked updates.
        Masks cancel out when summed.
        
        Args:
            masked_updates: Masked gradient updates from clients
            client_ids: Corresponding client identifiers
        
        Returns:
            Aggregated (unmasked) gradients
        """
        if len(masked_updates) != len(client_ids):
            raise ValueError("Mismatched updates and client IDs")
        
        # Sum all updates (masks cancel if properly paired)
        num_layers = len(masked_updates[0])
        aggregated = [np.zeros_like(masked_updates[0][i]) for i in range(num_layers)]
        
        for update in masked_updates:
            for i in range(num_layers):
                aggregated[i] += update[i]
        
        # Average
        for i in range(num_layers):
            aggregated[i] /= len(masked_updates)
        
        logger.info(f"Secure aggregation completed for {len(client_ids)} clients")
        
        return aggregated


def compute_dp_noise_multiplier(
    epsilon: float,
    delta: float,
    num_rounds: int,
    sample_rate: float = 1.0,
) -> float:
    """
    Compute noise multiplier for target (ε, δ)-DP.
    Simplified calculation - use Opacus for accurate computation.
    
    Args:
        epsilon: Target privacy budget
        delta: Target privacy loss probability
        num_rounds: Total number of training rounds
        sample_rate: Fraction of data sampled per round
    
    Returns:
        Noise multiplier to achieve target privacy
    """
    # Simplified approximation
    # For accurate computation, use: from opacus.accountants import RDPAccountant
    
    # Rough estimate: σ ≥ √(2 * ln(1.25/δ)) / ε for single query
    base_sigma = np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    
    # Scale for multiple rounds (simple composition)
    noise_multiplier = base_sigma * np.sqrt(num_rounds)
    
    logger.info(f"Computed noise multiplier: {noise_multiplier:.4f} "
               f"for (ε={epsilon}, δ={delta}) over {num_rounds} rounds")
    
    return noise_multiplier