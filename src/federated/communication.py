"""
Communication utilities for Federated Learning.
Handles serialization and network communication.
"""

from typing import Any, Dict, List, Optional, Tuple
import pickle
import struct
import socket
import json
from pathlib import Path

import numpy as np

from src.utils.logger import get_logger

logger = get_logger("communication")


class MessageType:
    """Message type constants."""
    REGISTER = "register"
    PARAMETERS = "parameters"
    TRAIN_REQUEST = "train_request"
    TRAIN_RESULT = "train_result"
    EVALUATE_REQUEST = "evaluate_request"
    EVALUATE_RESULT = "evaluate_result"
    SHUTDOWN = "shutdown"
    ACK = "ack"


def serialize_weights(weights: List[np.ndarray]) -> bytes:
    """
    Serialize numpy weight arrays to bytes.
    
    Args:
        weights: List of numpy arrays
    
    Returns:
        Serialized bytes
    """
    return pickle.dumps(weights)


def deserialize_weights(data: bytes) -> List[np.ndarray]:
    """
    Deserialize bytes to numpy weight arrays.
    
    Args:
        data: Serialized bytes
    
    Returns:
        List of numpy arrays
    """
    return pickle.loads(data)


def weights_to_json(weights: List[np.ndarray]) -> str:
    """
    Convert weights to JSON-compatible format.
    
    Args:
        weights: List of numpy arrays
    
    Returns:
        JSON string
    """
    serializable = [
        {
            "shape": list(w.shape),
            "dtype": str(w.dtype),
            "data": w.tolist(),
        }
        for w in weights
    ]
    return json.dumps(serializable)


def json_to_weights(json_str: str) -> List[np.ndarray]:
    """
    Convert JSON string back to weights.
    
    Args:
        json_str: JSON string
    
    Returns:
        List of numpy arrays
    """
    data = json.loads(json_str)
    return [
        np.array(w["data"], dtype=w["dtype"]).reshape(w["shape"])
        for w in data
    ]


class TCPCommunication:
    """
    TCP-based communication for federated learning.
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        buffer_size: int = 4096,
    ):
        """
        Initialize TCP communication.
        
        Args:
            host: Server host address
            port: Server port
            buffer_size: Socket buffer size
        """
        self.host = host
        self.port = port
        self.buffer_size = buffer_size
        self.socket: Optional[socket.socket] = None
    
    def connect(self) -> bool:
        """
        Connect to the server.
        
        Returns:
            True if connection successful
        """
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.host, self.port))
            logger.info(f"Connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False
    
    def send_message(self, message: Dict[str, Any]) -> bool:
        """
        Send a message to the server.
        
        Args:
            message: Message dictionary
        
        Returns:
            True if sent successfully
        """
        if not self.socket:
            logger.error("Not connected")
            return False
        
        try:
            # Serialize message
            data = pickle.dumps(message)
            
            # Send length prefix
            length = struct.pack("!I", len(data))
            self.socket.sendall(length)
            
            # Send data
            self.socket.sendall(data)
            
            return True
        except Exception as e:
            logger.error(f"Send failed: {e}")
            return False
    
    def receive_message(self) -> Optional[Dict[str, Any]]:
        """
        Receive a message from the server.
        
        Returns:
            Message dictionary or None on failure
        """
        if not self.socket:
            logger.error("Not connected")
            return None
        
        try:
            # Receive length prefix
            length_data = self._recv_exactly(4)
            if not length_data:
                return None
            
            length = struct.unpack("!I", length_data)[0]
            
            # Receive message data
            data = self._recv_exactly(length)
            if not data:
                return None
            
            return pickle.loads(data)
        except Exception as e:
            logger.error(f"Receive failed: {e}")
            return None
    
    def _recv_exactly(self, num_bytes: int) -> Optional[bytes]:
        """Receive exactly num_bytes from socket."""
        data = b""
        while len(data) < num_bytes:
            chunk = self.socket.recv(min(num_bytes - len(data), self.buffer_size))
            if not chunk:
                return None
            data += chunk
        return data
    
    def close(self) -> None:
        """Close the connection."""
        if self.socket:
            self.socket.close()
            self.socket = None
            logger.info("Connection closed")


class GRPCCommunication:
    """
    Placeholder for gRPC-based communication.
    Flower uses gRPC internally for client-server communication.
    """
    
    def __init__(self, server_address: str):
        """
        Initialize gRPC communication.
        
        Args:
            server_address: Server address (host:port)
        """
        self.server_address = server_address
        logger.info(f"gRPC communication initialized for {server_address}")
        logger.info("Note: Use Flower's built-in gRPC for production")


def save_checkpoint(
    weights: List[np.ndarray],
    path: str,
    metadata: Dict[str, Any] = None,
) -> None:
    """
    Save weights checkpoint to disk.
    
    Args:
        weights: Model weights
        path: Save path
        metadata: Optional metadata
    """
    checkpoint = {
        "weights": weights,
        "metadata": metadata or {},
    }
    
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, "wb") as f:
        pickle.dump(checkpoint, f)
    
    logger.info(f"Checkpoint saved: {path}")


def load_checkpoint(path: str) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Load weights checkpoint from disk.
    
    Args:
        path: Checkpoint path
    
    Returns:
        Tuple of (weights, metadata)
    """
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    
    logger.info(f"Checkpoint loaded: {path}")
    
    return checkpoint["weights"], checkpoint.get("metadata", {})