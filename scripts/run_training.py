#!/usr/bin/env python
"""
Run Federated Learning Training (Simulated Mode).
Simulates multiple clients on a single machine for testing.

Usage: python scripts/run_training.py --data-dir ./data/raw --rounds 3 --clients 2
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.federated.client import (
    FederatedLoRAClient,
    MockFederatedServer,
    load_local_data,
)
from src.models.fine_tuner import clear_gpu_memory
from src.utils.logger import get_logger

logger = get_logger("training_script")


def split_data_for_clients(
    soliga_texts: list,
    english_texts: list,
    num_clients: int,
) -> list:
    """
    Split data evenly across clients.
    
    Returns:
        List of (soliga_subset, english_subset) tuples
    """
    chunk_size = len(soliga_texts) // num_clients
    client_data = []
    
    for i in range(num_clients):
        start = i * chunk_size
        if i == num_clients - 1:
            # Last client gets remaining data
            end = len(soliga_texts)
        else:
            end = start + chunk_size
        
        client_data.append((
            soliga_texts[start:end],
            english_texts[start:end],
        ))
    
    return client_data


def main():
    parser = argparse.ArgumentParser(
        description="Run Federated Learning Training (Simulated)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/raw",
        help="Directory containing parallel text data",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of federated rounds",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=2,
        help="Number of simulated clients",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default from config)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./checkpoints",
        help="Directory for saving checkpoints",
    )
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("Federated Learning Training (Simulated Mode)")
    logger.info("="*60)
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Rounds: {args.rounds}")
    logger.info(f"Clients: {args.clients}")
    logger.info(f"Output: {args.output_dir}")
    
    # Load data
    try:
        soliga_texts, english_texts = load_local_data(args.data_dir)
        logger.info(f"Loaded {len(soliga_texts)} parallel text pairs")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return
    
    # Split data across clients
    client_data = split_data_for_clients(
        soliga_texts, english_texts, args.clients
    )
    
    # Create mock server
    server = MockFederatedServer(num_rounds=args.rounds)
    
    # Create and register clients
    for i, (soliga, english) in enumerate(client_data):
        client = FederatedLoRAClient(
            client_id=f"client_{i}",
            soliga_texts=soliga,
            english_texts=english,
            model_name=args.model,
        )
        server.add_client(client)
        logger.info(f"Client {i}: {len(soliga)} samples")
    
    # Run training
    logger.info("\nStarting federated training...")
    try:
        results = server.run_federated_training()
        
        logger.info("\n" + "="*60)
        logger.info("Training Complete!")
        logger.info("="*60)
        logger.info(f"Rounds completed: {results['num_rounds']}")
        logger.info(f"Clients participated: {results['num_clients']}")
        
        # Print per-round metrics
        for round_metrics in results['metrics']:
            logger.info(f"  Round {round_metrics['round']}: "
                       f"avg_loss={round_metrics['avg_loss']:.4f}")
        
        # Save final weights
        output_path = Path(args.output_dir) / "final_lora_weights.pkl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        import pickle
        with open(output_path, "wb") as f:
            pickle.dump(results['final_weights'], f)
        
        logger.info(f"\nFinal weights saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    finally:
        clear_gpu_memory()


if __name__ == "__main__":
    main()