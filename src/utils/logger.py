"""
Logging utility using Loguru for the Federated Multi-Agent RAG System.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logger(
    log_level: str = "INFO",
    log_dir: Optional[Path] = None,
    log_file: str = "federated_rag.log",
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> logger:
    """
    Configure and return a Loguru logger instance.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        log_file: Name of the log file
        rotation: When to rotate log files
        retention: How long to keep log files
    
    Returns:
        Configured logger instance
    """
    # Remove default handler
    logger.remove()
    
    # Console handler with colored output
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
        level=log_level,
        colorize=True,
    )
    
    # File handler if log_dir is specified
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_dir / log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression="zip",
        )
    
    return logger


def get_logger(name: str = "federated_rag") -> logger:
    """
    Get a logger instance with the given name.
    
    Args:
        name: Logger name for context
    
    Returns:
        Logger instance bound with the name
    """
    return logger.bind(name=name)


# Create default logger instance
default_logger = setup_logger()


class LoggerAdapter:
    """
    Adapter class to provide a familiar logging interface.
    Wraps Loguru logger for compatibility with standard logging patterns.
    """
    
    def __init__(self, name: str = "FederatedRAG"):
        self.name = name
        self._logger = logger.bind(name=name)
    
    def debug(self, message: str, *args, **kwargs):
        """Log debug message."""
        self._logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs):
        """Log info message."""
        self._logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs):
        """Log warning message."""
        self._logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs):
        """Log error message."""
        self._logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs):
        """Log critical message."""
        self._logger.critical(message, *args, **kwargs)
    
    def exception(self, message: str, *args, **kwargs):
        """Log exception with traceback."""
        self._logger.exception(message, *args, **kwargs)


# Backward compatibility alias
Logger = LoggerAdapter