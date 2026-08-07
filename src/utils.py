"""
utils.py
Shared helpers used across the project: logging setup.
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Create (or fetch) a logger that prints timestamped messages to the console.
    Call once per module: logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
