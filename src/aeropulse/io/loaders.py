"""Data loading utilities for C-MAPSS dataset."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
import structlog

from aeropulse.schemas import Subset

logger = structlog.get_logger()

# Column names for C-MAPSS files
TRAIN_TEST_COLUMNS = (
    ["unit", "cycle"]
    + [f"op{i}" for i in range(1, 4)]  # Operating settings
    + [f"s{i}" for i in range(1, 22)]  # Sensors
)


def load_train_data(data_dir: Path, subset: Subset, use_polars: bool = True):
    """Load training data for a subset.

    Args:
        data_dir: Directory containing raw data files
        subset: Dataset subset (FD001-FD004)
        use_polars: If True, return Polars DataFrame, else Pandas

    Returns:
        DataFrame with training data
    """
    file_path = Path(data_dir) / f"train_{subset.value}.txt"
    logger.info("Loading train data", subset=subset.value, path=str(file_path))

    if use_polars:
        df = pl.read_csv(
            file_path,
            separator=r"\s+",
            has_header=False,
            new_columns=TRAIN_TEST_COLUMNS,
        )
    else:
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            names=TRAIN_TEST_COLUMNS,
        )

    logger.info(f"Loaded {len(df)} rows from {subset.value} train")
    return df


def load_test_data(data_dir: Path, subset: Subset, use_polars: bool = True):
    """Load test data for a subset.

    Args:
        data_dir: Directory containing raw data files
        subset: Dataset subset (FD001-FD004)
        use_polars: If True, return Polars DataFrame, else Pandas

    Returns:
        DataFrame with test data
    """
    file_path = Path(data_dir) / f"test_{subset.value}.txt"
    logger.info("Loading test data", subset=subset.value, path=str(file_path))

    if use_polars:
        df = pl.read_csv(
            file_path,
            separator=r"\s+",
            has_header=False,
            new_columns=TRAIN_TEST_COLUMNS,
        )
    else:
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            names=TRAIN_TEST_COLUMNS,
        )

    logger.info(f"Loaded {len(df)} rows from {subset.value} test")
    return df


def load_rul_truth(data_dir: Path, subset: Subset) -> np.ndarray:
    """Load ground truth RUL for test set.

    Args:
        data_dir: Directory containing raw data files
        subset: Dataset subset (FD001-FD004)

    Returns:
        Array of RUL values (one per test engine)
    """
    file_path = Path(data_dir) / f"RUL_{subset.value}.txt"
    logger.info("Loading RUL truth", subset=subset.value, path=str(file_path))

    rul = np.loadtxt(file_path)
    logger.info(f"Loaded {len(rul)} RUL values for {subset.value}")
    return rul


def load_all_data(
    data_dir: Path,
    subset: Subset,
    use_polars: bool = True,
) -> Tuple[any, any, np.ndarray]:
    """Load all data for a subset (train, test, RUL truth).

    Args:
        data_dir: Directory containing raw data files
        subset: Dataset subset (FD001-FD004)
        use_polars: If True, return Polars DataFrames, else Pandas

    Returns:
        Tuple of (train_df, test_df, rul_truth)
    """
    train_df = load_train_data(data_dir, subset, use_polars)
    test_df = load_test_data(data_dir, subset, use_polars)
    rul_truth = load_rul_truth(data_dir, subset)

    return train_df, test_df, rul_truth


def add_rul_target(
    df,
    rul_cap: int = 125,
    use_polars: bool = True,
):
    """Add RUL target column to training data.

    Args:
        df: Training DataFrame (Polars or Pandas)
        rul_cap: RUL capping threshold
        use_polars: Whether DataFrame is Polars or Pandas

    Returns:
        DataFrame with RUL column added
    """
    if use_polars:
        # Polars implementation
        df = df.with_columns([
            pl.col("cycle").max().over("unit").alias("max_cycle")
        ])
        df = df.with_columns([
            pl.min_horizontal(
                pl.col("max_cycle") - pl.col("cycle"),
                pl.lit(rul_cap)
            ).alias("RUL")
        ])
        df = df.drop("max_cycle")
    else:
        # Pandas implementation
        df = df.copy()
        df["max_cycle"] = df.groupby("unit")["cycle"].transform("max")
        df["RUL"] = np.minimum(df["max_cycle"] - df["cycle"], rul_cap)
        df = df.drop("max_cycle", axis=1)

    logger.info(f"Added RUL target with cap={rul_cap}")
    return df


def get_sensor_columns() -> list[str]:
    """Get list of sensor column names.

    Returns:
        List of sensor column names (s1-s21)
    """
    return [f"s{i}" for i in range(1, 22)]


def get_operating_setting_columns() -> list[str]:
    """Get list of operating setting column names.

    Returns:
        List of operating setting column names (op1-op3)
    """
    return ["op1", "op2", "op3"]
