"""
Federated Learning Module.
Provides Flower-based FL with LoRA fine-tuning.
"""

from src.federated.client import (
    FederatedLoRAClient,
    MockFederatedServer,
    start_flower_client,
    load_local_data,
)
from src.federated.server import (
    FederatedLoRAStrategy,
    SimulatedFederatedServer,
    start_flower_server,
)
from src.federated.aggregator import (
    FedAvgAggregator,
    FedProxAggregator,
    WeightedMedianAggregator,
    LoRAWeightAggregator,
)
from src.federated.privacy import (
    DPConfig,
    DifferentialPrivacyManager,
    GradientClipper,
    SecureAggregator,
)

__all__ = [
    # Client
    "FederatedLoRAClient",
    "MockFederatedServer",
    "start_flower_client",
    "load_local_data",
    # Server
    "FederatedLoRAStrategy",
    "SimulatedFederatedServer",
    "start_flower_server",
    # Aggregation
    "FedAvgAggregator",
    "FedProxAggregator",
    "WeightedMedianAggregator",
    "LoRAWeightAggregator",
    # Privacy
    "DPConfig",
    "DifferentialPrivacyManager",
    "GradientClipper",
    "SecureAggregator",
]