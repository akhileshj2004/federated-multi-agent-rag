#!/usr/bin/env python
"""
Start the Federated Learning Server.
Usage: python scripts/start_server.py [--port 8080] [--rounds 5] [--min-clients 2]
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.federated.server import start_flower_server
from src.config.federated_config import get_federated_config
from src.utils.logger import get_logger

logger = get_logger("server_script")


def main():
    parser = argparse.ArgumentParser(
        description="Start Federated Learning Server"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server host address",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Server port",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Number of federated rounds (default from config)",
    )
    parser.add_argument(
        "--min-clients",
        type=int,
        default=None,
        help="Minimum number of clients (default from config)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory for saving checkpoints",
    )
    
    args = parser.parse_args()
    
    server_address = f"{args.host}:{args.port}"
    
    logger.info(f"Starting Flower server at {server_address}")
    logger.info(f"Rounds: {args.rounds or 'from config'}")
    logger.info(f"Min clients: {args.min_clients or 'from config'}")
    
    try:
        start_flower_server(
            server_address=server_address,
            num_rounds=args.rounds,
            min_clients=args.min_clients,
            checkpoint_dir=args.checkpoint_dir,
        )
    except KeyboardInterrupt:
        logger.info("Server shutdown requested")
    except Exception as e:
        logger.error(f"Server error: {e}")
        raise


if __name__ == "__main__":
    main()