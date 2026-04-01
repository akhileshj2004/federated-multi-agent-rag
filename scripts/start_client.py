#!/usr/bin/env python
"""
Start a Federated Learning Client.
Usage: python scripts/start_client.py --client-id client_1 --data-dir ./data/raw
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.federated.client import start_flower_client, load_local_data
from src.utils.logger import get_logger

logger = get_logger("client_script")


def main():
    parser = argparse.ArgumentParser(
        description="Start Federated Learning Client"
    )
    parser.add_argument(
        "--client-id",
        type=str,
        required=True,
        help="Unique client identifier",
    )
    parser.add_argument(
        "--server",
        type=str,
        default="localhost:8080",
        help="Server address (host:port)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/raw",
        help="Directory containing parallel text data",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default from config)",
    )
    
    args = parser.parse_args()
    
    logger.info(f"Starting client {args.client_id}")
    logger.info(f"Connecting to server: {args.server}")
    logger.info(f"Data directory: {args.data_dir}")
    
    # Load local data
    try:
        soliga_texts, english_texts = load_local_data(args.data_dir)
        logger.info(f"Loaded {len(soliga_texts)} parallel text pairs")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return
    
    # Start client
    try:
        start_flower_client(
            server_address=args.server,
            client_id=args.client_id,
            soliga_texts=soliga_texts,
            english_texts=english_texts,
        )
    except KeyboardInterrupt:
        logger.info("Client shutdown requested")
    except Exception as e:
        logger.error(f"Client error: {e}")
        raise


if __name__ == "__main__":
    main()