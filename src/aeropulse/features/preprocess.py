"""Causal preprocessing pipeline."""

import numpy as np
import polars as pl
import structlog
from typing import Dict, List, Optional, Tuple

logger = structlog.get_logger()


def forward_fill_causal(
    df: pl.DataFrame,
    columns: List[str],
    max_gap: int = 3,
) -> pl.DataFrame:
    """Causal forward-fill with maximum gap limit.

    Args:
        df: Input DataFrame
        columns: Columns to forward-fill
        max_gap: Maximum consecutive NaN gap to fill

    Returns:
        DataFrame with filled values
    """
    for col in columns:
        # Polars forward_fill with limit
        df = df.with_columns(
            pl.col(col).forward_fill(limit=max_gap).over("unit")
        )
    
    return df


def regime_conditional_ewma_fill(
    df: pl.DataFrame,
    columns: List[str],
    alpha: float = 0.25,
) -> pl.DataFrame:
    """Fill remaining NaNs with regime-conditional running EWMA.

    This is used AFTER forward-fill to handle longer gaps.
    Uses the running EWMA of non-NaN values up to this point.

    Args:
        df: DataFrame with regime column
        columns: Sensor columns to fill
        alpha: EWMA smoothing factor

    Returns:
        DataFrame with NaNs filled
    """
    def ewma_fill_array(arr: np.ndarray, alpha: float) -> np.ndarray:
        """Fill NaNs in array using EWMA of non-NaN values."""
        result = arr.copy()
        ewma = None
        
        for i in range(len(arr)):
            if not np.isnan(arr[i]):
                # Update EWMA with actual value
                if ewma is None:
                    ewma = arr[i]
                else:
                    ewma = alpha * arr[i] + (1 - alpha) * ewma
                result[i] = arr[i]
            else:
                # Fill with current EWMA
                if ewma is not None:
                    result[i] = ewma
                # else: remains NaN (no prior non-NaN values)
        
        return result

    for col in columns:
        # Apply within each (unit, regime) group
        df = df.with_columns(
            pl.col(col)
            .map_batches(lambda s: ewma_fill_array(s.to_numpy(), alpha))
            .over(["unit", "regime"])
            .alias(col)
        )
    
    logger.info(f"Applied regime-conditional EWMA fill to {len(columns)} columns")
    return df


def apply_regime_z_score(
    df: pl.DataFrame,
    sensor_cols: List[str],
    regime_stats: Dict[int, Dict[str, Tuple[float, float]]],
) -> pl.DataFrame:
    """Apply per-regime Z-score normalization.

    Args:
        df: DataFrame with regime and sensor columns
        sensor_cols: List of sensor column names
        regime_stats: Dict mapping regime_id -> {sensor: (mean, std)}

    Returns:
        DataFrame with Z-scored sensors (new columns with _z suffix)
    """
    # Create Z-scored columns
    for sensor in sensor_cols:
        # Build conditional expression for each regime
        expr = pl.when(False).then(pl.lit(0.0))  # Placeholder
        
        for regime_id, stats in regime_stats.items():
            mean, std = stats[sensor]
            expr = expr.when(pl.col("regime") == regime_id).then(
                (pl.col(sensor) - mean) / std
            )
        
        # Fallback: if regime not in stats, use raw value
        expr = expr.otherwise(pl.col(sensor))
        
        df = df.with_columns(expr.alias(f"{sensor}_z"))
    
    logger.info(f"Applied regime Z-score to {len(sensor_cols)} sensors")
    return df


def preprocess_pipeline(
    df: pl.DataFrame,
    sensor_cols: List[str],
    constant_sensors: List[str],
    regime_stats: Optional[Dict[int, Dict[str, Tuple[float, float]]]] = None,
    max_gap: int = 3,
    ewma_alpha: float = 0.25,
) -> pl.DataFrame:
    """Full causal preprocessing pipeline.

    Order:
    1. Drop constant sensors
    2. Causal forward-fill (max gap)
    3. Regime-conditional EWMA fill for remaining NaNs
    4. Regime Z-score normalization (if regime_stats provided)

    Args:
        df: Input DataFrame
        sensor_cols: All sensor columns
        constant_sensors: Sensors to drop
        regime_stats: Per-regime normalization stats (optional)
        max_gap: Max gap for forward-fill
        ewma_alpha: EWMA alpha for filling

    Returns:
        Preprocessed DataFrame
    """
    logger.info("Starting causal preprocessing pipeline")
    
    # Drop constant sensors
    active_sensors = [s for s in sensor_cols if s not in constant_sensors]
    logger.info(f"Active sensors: {len(active_sensors)} (dropped {len(constant_sensors)} constant)")
    
    # Forward-fill with gap limit
    df = forward_fill_causal(df, active_sensors, max_gap=max_gap)
    
    # EWMA fill for remaining NaNs
    df = regime_conditional_ewma_fill(df, active_sensors, alpha=ewma_alpha)
    
    # Apply regime Z-score if stats provided
    if regime_stats is not None:
        df = apply_regime_z_score(df, active_sensors, regime_stats)
    
    # Count remaining NaNs per unit (for FSM)
    df = df.with_columns(
        pl.sum_horizontal([pl.col(s).is_null().cast(pl.Int32) for s in active_sensors])
        .alias("nan_count")
    )
    
    logger.info("Preprocessing pipeline complete")
    return df, active_sensors
