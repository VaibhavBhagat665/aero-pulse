"""Regime detection module for operating condition clustering."""

from typing import Dict, Tuple

import numpy as np
import polars as pl
import structlog
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from aeropulse.schemas import Subset

logger = structlog.get_logger()


class RegimeDetector:
    """Detect and classify operating regimes using K-Means clustering."""

    def __init__(
        self,
        n_regimes: int,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int = 42,
    ):
        """Initialize regime detector.

        Args:
            n_regimes: Number of regimes (1 for single-regime subsets, 6 for multi-regime)
            n_init: Number of K-Means initializations
            max_iter: Maximum K-Means iterations
            random_state: Random seed
        """
        self.n_regimes = n_regimes
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.scaler = StandardScaler()
        self.kmeans: KMeans = None
        self.fitted = False

    def fit(self, df: pl.DataFrame) -> "RegimeDetector":
        """Fit regime detector on operating settings.

        Args:
            df: DataFrame with op1, op2, op3 columns (Polars)

        Returns:
            self
        """
        if self.n_regimes == 1:
            logger.info("Single-regime subset, skipping K-Means")
            self.fitted = True
            return self

        # Extract operating settings
        op_settings = df.select(["op1", "op2", "op3"]).to_numpy()
        
        # Standardize
        op_settings_scaled = self.scaler.fit_transform(op_settings)
        
        # Fit K-Means
        logger.info(f"Fitting K-Means with K={self.n_regimes}")
        self.kmeans = KMeans(
            n_clusters=self.n_regimes,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.kmeans.fit(op_settings_scaled)
        
        # Compute silhouette score for validation
        silhouette = silhouette_score(op_settings_scaled, self.kmeans.labels_)
        logger.info(f"K-Means fitted, silhouette score: {silhouette:.4f}")
        
        # Validate expected number of clusters
        n_unique = len(np.unique(self.kmeans.labels_))
        if n_unique != self.n_regimes:
            logger.warning(
                f"K-Means produced {n_unique} clusters, expected {self.n_regimes}"
            )
        
        self.fitted = True
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """Predict regime labels for operating settings.

        Args:
            df: DataFrame with op1, op2, op3 columns

        Returns:
            Array of regime labels (0-indexed)
        """
        if not self.fitted:
            raise ValueError("RegimeDetector must be fitted before predict")

        if self.n_regimes == 1:
            # Single regime - all zeros
            return np.zeros(len(df), dtype=int)

        # Extract and standardize operating settings
        op_settings = df.select(["op1", "op2", "op3"]).to_numpy()
        op_settings_scaled = self.scaler.transform(op_settings)
        
        # Predict regime labels
        labels = self.kmeans.predict(op_settings_scaled)
        return labels

    def fit_predict(self, df: pl.DataFrame) -> np.ndarray:
        """Fit and predict in one step.

        Args:
            df: DataFrame with op1, op2, op3 columns

        Returns:
            Array of regime labels
        """
        self.fit(df)
        return self.predict(df)

    def get_regime_stats(self, df: pl.DataFrame, sensor_cols: list[str]) -> Dict[int, Dict[str, Tuple[float, float]]]:
        """Compute per-regime statistics (mean, std) for normalization.

        Args:
            df: DataFrame with regime labels and sensor columns
            sensor_cols: List of sensor column names

        Returns:
            Dict mapping regime_id -> {sensor: (mean, std)}
        """
        if not self.fitted:
            raise ValueError("RegimeDetector must be fitted before computing stats")

        regime_stats = {}

        for regime_id in range(self.n_regimes):
            if self.n_regimes == 1:
                # Global statistics
                regime_df = df
            else:
                # Per-regime statistics
                regime_df = df.filter(pl.col("regime") == regime_id)

            stats = {}
            for sensor in sensor_cols:
                mean = regime_df[sensor].mean()
                std = regime_df[sensor].std()
                # Avoid division by zero
                if std == 0 or std is None:
                    std = 1.0
                stats[sensor] = (mean, std)

            regime_stats[regime_id] = stats
            logger.info(f"Computed stats for regime {regime_id}, {len(stats)} sensors")

        return regime_stats


def detect_constant_sensors(
    df: pl.DataFrame,
    sensor_cols: list[str],
    variance_threshold: float = 1e-6,
) -> list[str]:
    """Detect sensors with zero or near-zero variance.

    Args:
        df: DataFrame with sensor columns
        sensor_cols: List of sensor column names
        variance_threshold: Threshold below which sensor is considered constant

    Returns:
        List of constant sensor names
    """
    constant_sensors = []

    for sensor in sensor_cols:
        variance = df[sensor].var()
        nunique = df[sensor].n_unique()
        
        if variance is None or variance < variance_threshold or nunique == 1:
            constant_sensors.append(sensor)
            logger.info(f"Detected constant sensor: {sensor} (var={variance}, nunique={nunique})")

    logger.info(f"Found {len(constant_sensors)} constant sensors: {constant_sensors}")
    return constant_sensors


def get_expected_regimes(subset: Subset) -> int:
    """Get expected number of regimes for a subset.

    Args:
        subset: Dataset subset

    Returns:
        Expected number of regimes (1 or 6)
    """
    multi_regime = {Subset.FD002, Subset.FD004}
    return 6 if subset in multi_regime else 1
