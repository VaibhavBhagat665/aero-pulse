"""Feature engineering module combining all feature types."""

import polars as pl
import structlog
from typing import Dict, List, Optional, Tuple

from aeropulse.features.windows import compute_all_rolling_features

logger = structlog.get_logger()


def add_age_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add age-related features.

    Args:
        df: Input DataFrame with cycle column

    Returns:
        DataFrame with age features added
    """
    df = df.with_columns([
        pl.col("cycle").alias("age"),
        pl.col("cycle").log1p().alias("age_log"),
    ])
    
    logger.info("Added age features")
    return df


def add_physics_ratios(
    df: pl.DataFrame,
    sensor_cols: List[str],
) -> pl.DataFrame:
    """Add physics-based ratio features.

    Computed on raw physical values, then regime-Z normalized.

    Args:
        df: DataFrame with sensor columns
        sensor_cols: List of available sensor names

    Returns:
        DataFrame with ratio features
    """
    ratios_added = []
    
    # P30/Ps30 (s7/s11) - pressure ratio
    if "s7" in sensor_cols and "s11" in sensor_cols:
        df = df.with_columns([
            (pl.col("s7") / (pl.col("s11") + 1e-6)).alias("ratio_P30_Ps30"),
        ])
        ratios_added.append("ratio_P30_Ps30")
    
    # T50 - T30 (s4 - s3) - temperature differential
    if "s4" in sensor_cols and "s3" in sensor_cols:
        df = df.with_columns([
            (pl.col("s4") - pl.col("s3")).alias("diff_T50_T30"),
        ])
        ratios_added.append("diff_T50_T30")
    
    # Nc - Nf (s9 - s8) - speed differential
    if "s9" in sensor_cols and "s8" in sensor_cols:
        df = df.with_columns([
            (pl.col("s9") - pl.col("s8")).alias("diff_Nc_Nf"),
        ])
        ratios_added.append("diff_Nc_Nf")
    
    logger.info(f"Added {len(ratios_added)} physics-based features: {ratios_added}")
    return df, ratios_added


def add_cumulative_features(
    df: pl.DataFrame,
    sensor_cols: List[str],
    key_sensors: List[str] = ["s3", "s7", "s11", "s12"],  # HPC-related
) -> pl.DataFrame:
    """Add cumulative extrema features for key sensors.

    Args:
        df: DataFrame with sensor columns
        sensor_cols: All sensor columns
        key_sensors: Sensors to compute cumulative features for

    Returns:
        DataFrame with cumulative features
    """
    for sensor in key_sensors:
        if sensor in sensor_cols:
            df = df.with_columns([
                pl.col(sensor).cum_max().over("unit").alias(f"{sensor}_cummax"),
                pl.col(sensor).cum_min().over("unit").alias(f"{sensor}_cummin"),
            ])
    
    logger.info(f"Added cumulative features for {len(key_sensors)} sensors")
    return df


def add_anomaly_features(
    df: pl.DataFrame,
    anomaly_col: str = "anomaly_score",
) -> pl.DataFrame:
    """Add anomaly-derived features.

    Assumes anomaly_score column exists from anomaly module.

    Args:
        df: DataFrame with anomaly_score column
        anomaly_col: Name of anomaly score column

    Returns:
        DataFrame with anomaly features
    """
    if anomaly_col not in df.columns:
        logger.warning(f"{anomaly_col} not found, skipping anomaly features")
        return df
    
    # Anomaly slope (10-cycle rolling)
    df = df.with_columns([
        pl.col(anomaly_col)
        .rolling_mean(window_size=10, min_periods=3)
        .over("unit")
        .alias("anomaly_ma10"),
    ])
    
    # Compute slope manually (simple diff approximation)
    df = df.with_columns([
        (pl.col(anomaly_col) - pl.col(anomaly_col).shift(10).over("unit"))
        .over("unit")
        .alias("anomaly_slope10"),
    ])
    
    # Cycles since onset (placeholder - will be filled by anomaly module)
    if "cycles_since_onset" not in df.columns:
        df = df.with_columns([
            pl.lit(-1).alias("cycles_since_onset"),
        ])
    
    logger.info("Added anomaly-derived features")
    return df


def engineer_all_features(
    df: pl.DataFrame,
    sensor_cols: List[str],
    regime_stats: Dict[int, Dict[str, Tuple[float, float]]],
    windows: List[int] = [5, 10, 20, 30],
    min_periods: int = 3,
) -> Tuple[pl.DataFrame, int]:
    """Full feature engineering pipeline.

    Args:
        df: Preprocessed DataFrame (with regime, Z-scored sensors, smoothed sensors)
        sensor_cols: List of active sensor columns
        regime_stats: Per-regime statistics
        windows: Rolling window sizes
        min_periods: Minimum periods for rolling windows

    Returns:
        Tuple of (DataFrame with all features, feature count)
    """
    logger.info("Starting full feature engineering pipeline")
    
    initial_cols = len(df.columns)
    
    # Age features
    df = add_age_features(df)
    
    # Physics-based ratios
    df, ratio_cols = add_physics_ratios(df, sensor_cols)
    
    # Cumulative features
    df = add_cumulative_features(df, sensor_cols)
    
    # Identify smoothed and Z-scored columns
    smoothed_cols = [c for c in df.columns if c.endswith("_smooth")]
    z_cols = [c for c in df.columns if c.endswith("_z") and not c.endswith("_smooth")]
    
    logger.info(f"Found {len(smoothed_cols)} smoothed cols, {len(z_cols)} Z-scored cols")
    
    # Rolling window features (mean, std, slope)
    df = compute_all_rolling_features(
        df,
        smoothed_cols=smoothed_cols,
        raw_z_cols=z_cols,
        windows=windows,
        min_periods=min_periods,
    )
    
    # Anomaly features (if available)
    df = add_anomaly_features(df)
    
    # Count features
    final_cols = len(df.columns)
    n_features = final_cols - initial_cols
    
    logger.info(f"Feature engineering complete: {n_features} new features created")
    logger.info(f"Total columns: {final_cols}")
    
    return df, n_features


def get_feature_columns(df: pl.DataFrame) -> List[str]:
    """Extract list of engineered feature columns (exclude metadata).

    Args:
        df: DataFrame with all columns

    Returns:
        List of feature column names
    """
    exclude_patterns = ["unit", "cycle", "regime", "op1", "op2", "op3", "RUL"]
    exclude_exact = ["nan_count", "max_cycle"]
    
    feature_cols = []
    for col in df.columns:
        # Skip metadata columns
        if col in exclude_exact:
            continue
        if any(col.startswith(pattern) for pattern in exclude_patterns):
            if col not in exclude_patterns:  # Keep derived features like age
                if not any(col == pattern for pattern in exclude_patterns):
                    feature_cols.append(col)
        else:
            feature_cols.append(col)
    
    # Filter out original sensors (keep only derived features)
    feature_cols = [c for c in feature_cols if not (c.startswith("s") and c[1:].isdigit() and len(c) <= 3)]
    
    return feature_cols
