"""
data_loader.py
Responsible for ONE thing: loading the raw loan application CSV.
"""

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)


def load_data(path: str) -> pd.DataFrame:
    """
    Load the raw credit/loan application CSV.

    Raises
    ------
    FileNotFoundError, ValueError
    """
    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded data from '{path}' with shape {df.shape}")
    except FileNotFoundError:
        logger.error(f"Could not find data file at '{path}'")
        raise
    except pd.errors.EmptyDataError:
        logger.error(f"File at '{path}' is empty")
        raise

    if df.empty:
        raise ValueError(f"Data file '{path}' loaded but contains no rows")

    return df
