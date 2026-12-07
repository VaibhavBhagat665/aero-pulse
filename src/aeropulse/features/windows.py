"""Rolling window feature computation with causal constraints."""

import numpy as np
import polars as pl
import structlog
from typing import List

logger = structlog.get_logger()


def rolling_mean(
    df: pl.DataFrame,
    columns: List[str],
    windows: List[int],
    min_periods: int = 3,
) -> pl.DataFrame:
    """Compute causal rolling mean features.

    Args:
        df: Input DataFrame
        columns: Columns to compute rolling mean on
        windows: List of window sizes
        min_periods: Minimum periods for expanding window warm-up

    Returns:
        DataFrame with additional rolling mean columns
    """
    for col in columns:
        for w in windows:
            df = df.with_columns(
                pl.col(col)
                .rolling_mean(window_size=w, min_periods=min_periods)
                .over("unit")
                .alias(f"{col}_mean_{w}")
            )
    
    logger.info(f"Computed rolling mean for {len(columns)} cols × {len(windows)} windows")
    return df


def rolling_std(
    df: pl.DataFrame,
    columns: List[str],
    windows: List[int],
    min_periods: int = 3,
) -> pl.DataFrame:
    """Compute causal rolling standard deviation features.

    Args:
        df: Input DataFrame
        columns: Columns to compute rolling std on
        windows: List of window sizes
        min_periods: Minimum periods for expanding window warm-up

    Returns:
        DataFrame with additional rolling std columns
    """
    for col in columns:
        for w in windows:
            df = df.with_columns(
                pl.col(col)
                .rolling_std(window_size=w, min_periods=min_periods)
                .over("unit")
                .alias(f"{col}_std_{w}")
            )
    
    logger.info(f"Computed rolling std for {len(columns)} cols × {len(windows)} windows")
    return df


def rolling_slope(
    df: pl.DataFrame,
    columns: List[str],
    window: int,
    min_periods: int = 3,
) -> pl.DataFrame:
    """Compute causal rolling OLS slope using FIR kernel.

    Slope computed as: k_i = (i - mean(i)) / sum((i - mean(i))^2)
    Then slope = sum(k_i * x_i) where x is the window values

    Args:
        df: Input DataFrame
        columns: Columns to compute slope on
        window: Window size
        min_periods: Minimum periods

    Returns:
        DataFrame with slope columns
    """
    # Precompute FIR kernel coefficients
    indices = np.arange(window)
    mean_idx = indices.mean()
    numerator = indices - mean_idx
    denominator = np.sum(numerator ** 2)
    kernel = numerator / denominator if denominator > 0 else np.zeros_like(indices)
    
    def compute_slope(arr: np.ndarray) -> np.ndarray:
        """Compute rolling slope for an array."""
        result = np.full(len(arr), np.nan)
        
        for i in range(len(arr)):
            start_idx = max(0, i - window + 1)
            actual_window = i - start_idx + 1
            
            if actual_window >= min_periods:
                window_data = arr[start_idx : i + 1]
                
                # Adjust kernel for shorter windows
                if actual_window < window:
                    idx_temp = np.arange(actual_window)
                    mean_temp = idx_temp.mean()
                    num_temp = idx_temp - mean_temp
                    denom_temp = np.sum(num_temp ** 2)
                    kernel_temp = num_temp / denom_temp if denom_temp > 0 else np.zeros_like(idx_temp)
                    result[i] = np.dot(kernel_temp, window_data)
                else:
                    result[i] = np.dot(kernel, window_data)
        
        return result
    
    for col in columns:
        df = df.with_columns(
            pl.col(col)
            .map_batches(lambda s: compute_slope(s.to_numpy()))
            .over("unit")
            .alias(f"{col}_slope_{window}")
        )
    
    logger.info(f"Computed rolling slope (w={window}) for {len(columns)} columns")
    return df


def compute_all_rolling_features(
    df: pl.DataFrame,
    smoothed_cols: List[str],
    raw_z_cols: List[str],
    windows: List[int] = [5, 10, 20, 30],
    min_periods: int = 3,
) -> pl.DataFrame:
    """Compute all rolling window features.

    Mean and slope on smoothed signals.
    Std on raw regime-Z signals (captures variance).

    Args:
        df: Input DataFrame
        smoothed_cols: Smoothed sensor columns (for mean, slope)
        raw_z_cols: Raw Z-scored columns (for std)
        windows: List of window sizes
        min_periods: Minimum periods

    Returns:
        DataFrame with all rolling features
    """
    logger.info("Computing all rolling window features")
    
    # Mean on smoothed
    df = rolling_mean(df, smoothed_cols, windows, min_periods)
    
    # Std on raw Z-scored
    df = rolling_std(df, raw_z_cols, windows, min_periods)
    
    # Slope on smoothed (for each window)
    for w in windows:
        df = rolling_slope(df, smoothed_cols, window=w, min_periods=min_periods)
    
    return df
