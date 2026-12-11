"""Healthy baseline anomaly detection using Mahalanobis distance and Isolation Forest."""

import numpy as np
import polars as pl
import structlog
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from typing import Dict, Optional, Tuple

logger = structlog.get_logger()


class HealthyBaselineDetector:
    """Label-free anomaly detection fitted on healthy baseline cycles."""

    def __init__(
        self,
        healthy_cycles: int = 30,
        mahal_contamination: float = 0.01,
        iforest_n_estimators: int = 300,
        iforest_contamination: str = "auto",
        onset_persistence: int = 3,
        random_state: int = 42,
    ):
        """Initialize healthy baseline detector.

        Args:
            healthy_cycles: Number of initial cycles considered healthy
            mahal_contamination: Fraction of outliers to trim before Mahalanobis fit
            iforest_n_estimators: Number of trees in Isolation Forest
            iforest_contamination: Contamination parameter for IF
            onset_persistence: Consecutive cycles above threshold for onset
            random_state: Random seed
        """
        self.healthy_cycles = healthy_cycles
        self.mahal_contamination = mahal_contamination
        self.iforest_n_estimators = iforest_n_estimators
        self.iforest_contamination = iforest_contamination
        self.onset_persistence = onset_persistence
        self.random_state = random_state

        # Fitted components
        self.cov_estimator = None
        self.iforest = None
        self.healthy_ecdf_scores = None  # For calibration
        self.calibration_p99 = None
        self.fitted = False

    def fit(self, df: pl.DataFrame, feature_cols: list[str]) -> "HealthyBaselineDetector":
        """Fit anomaly detector on healthy cycles (1-healthy_cycles).

        Args:
            df: DataFrame with cycle and feature columns
            feature_cols: List of feature column names

        Returns:
            self
        """
        logger.info(f"Fitting healthy baseline on cycles 1-{self.healthy_cycles}")

        # Extract healthy cycles
        healthy_df = df.filter(pl.col("cycle") <= self.healthy_cycles)
        X_healthy = healthy_df.select(feature_cols).to_numpy()

        logger.info(f"Healthy data shape: {X_healthy.shape}")

        # Step 1: Robust Mahalanobis distance with Ledoit-Wolf covariance
        logger.info("Fitting robust Mahalanobis distance...")

        # Trim top outliers (using simple mean distance first)
        mean = X_healthy.mean(axis=0)
        distances = np.sqrt(((X_healthy - mean) ** 2).sum(axis=1))
        threshold = np.percentile(distances, (1 - self.mahal_contamination) * 100)
        X_trimmed = X_healthy[distances <= threshold]

        logger.info(f"Trimmed to {len(X_trimmed)} samples (removed top {self.mahal_contamination*100:.1f}%)")

        # Fit Ledoit-Wolf covariance
        self.cov_estimator = LedoitWolf()
        self.cov_estimator.fit(X_trimmed)

        # Step 2: Fit Isolation Forest
        logger.info(f"Fitting Isolation Forest with {self.iforest_n_estimators} trees...")
        self.iforest = IsolationForest(
            n_estimators=self.iforest_n_estimators,
            contamination=self.iforest_contamination,
            random_state=self.random_state,
        )
        self.iforest.fit(X_healthy)

        # Step 3: Compute combined scores on healthy data for calibration
        mahal_scores = self._compute_mahalanobis(X_healthy)
        iforest_scores = -self.iforest.score_samples(X_healthy)  # Negative anomaly score

        # Learn score scales from healthy training rows only.
        self.mahal_min = mahal_scores.min()
        self.mahal_scale = max(float(np.ptp(mahal_scores)), 1e-6)
        self.iforest_min = iforest_scores.min()
        self.iforest_scale = max(float(np.ptp(iforest_scores)), 1e-6)
        combined = self._combine_scores(mahal_scores, iforest_scores)

        # Store healthy ECDF for calibration
        self.healthy_ecdf_scores = np.sort(combined)
        self.calibration_p99 = np.percentile(combined, 99)

        logger.info(f"Healthy score range: [{combined.min():.4f}, {combined.max():.4f}]")
        logger.info(f"Healthy P99: {self.calibration_p99:.4f}")

        self.fitted = True
        return self

    def _compute_mahalanobis(self, X: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance.

        Args:
            X: Feature matrix

        Returns:
            Array of Mahalanobis distances
        """
        mean = self.cov_estimator.location_
        precision = self.cov_estimator.get_precision()
        diff = X - mean
        mahal = np.sqrt(np.sum(diff @ precision * diff, axis=1))
        return mahal

    def _calibrate_score(self, raw_score: float) -> float:
        """Calibrate raw combined score to [0, 1] using healthy ECDF.

        Mapping:
        - Healthy median → ~0.2
        - Healthy P99 → 0.75
        - Beyond healthy max → saturates toward 1.0

        Args:
            raw_score: Raw combined score

        Returns:
            Calibrated score in [0, 1]
        """
        if raw_score <= 0:
            return 0.0

        # Find percentile in healthy distribution
        percentile = np.searchsorted(self.healthy_ecdf_scores, raw_score) / len(self.healthy_ecdf_scores)

        # Map percentiles to desired output range
        # P50 (median) → 0.2, P99 → 0.75
        if percentile <= 0.50:
            # Map [0, 0.50] → [0, 0.2]
            calibrated = 0.4 * percentile
        elif raw_score <= self.healthy_ecdf_scores[-1]:
            calibrated = 0.2 + ((min(percentile, 0.99) - 0.50) / 0.49) * 0.55
        else:
            excess = raw_score - self.healthy_ecdf_scores[-1]
            calibrated = 0.75 + 0.25 * (1 - np.exp(-excess))

        return np.clip(calibrated, 0.0, 1.0)

    def _combine_scores(self, mahal_scores: np.ndarray, iforest_scores: np.ndarray) -> np.ndarray:
        mahal_normalized = (mahal_scores - self.mahal_min) / self.mahal_scale
        iforest_normalized = (iforest_scores - self.iforest_min) / self.iforest_scale
        return (mahal_normalized + iforest_normalized) / 2

    def predict(self, df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Predict anomaly scores (calibrated to [0, 1]).

        Args:
            df: DataFrame with features
            feature_cols: List of feature column names

        Returns:
            Array of calibrated anomaly scores
        """
        if not self.fitted:
            raise ValueError("Detector must be fitted before predict")

        X = df.select(feature_cols).to_numpy()

        # Compute raw scores
        mahal_scores = self._compute_mahalanobis(X)
        iforest_scores = -self.iforest.score_samples(X)

        combined = self._combine_scores(mahal_scores, iforest_scores)

        # Calibrate each score
        calibrated = np.array([self._calibrate_score(score) for score in combined])

        return calibrated

    def detect_onset(self, anomaly_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect anomaly onset (scores above healthy P99 for N consecutive cycles).

        Args:
            anomaly_scores: Array of anomaly scores (per cycle, single unit)

        Returns:
            Tuple of (onset_flags, cycles_since_onset)
                onset_flags: Boolean array indicating onset
                cycles_since_onset: Cycles since onset (-1 if no onset yet)
        """
        threshold = 0.75  # Calibrated P99 level
        onset_flags = np.zeros(len(anomaly_scores), dtype=bool)
        cycles_since_onset = np.full(len(anomaly_scores), -1, dtype=int)

        # Detect first onset (threshold exceeded for persistence cycles)
        onset_idx = None
        for i in range(len(anomaly_scores) - self.onset_persistence + 1):
            window = anomaly_scores[i : i + self.onset_persistence]
            if np.all(window > threshold):
                onset_idx = i
                break

        if onset_idx is not None:
            onset_flags[onset_idx:] = True
            for i in range(onset_idx, len(anomaly_scores)):
                cycles_since_onset[i] = i - onset_idx

        return onset_flags, cycles_since_onset

    def evaluate_onset_detection(
        self,
        df: pl.DataFrame,
        anomaly_col: str = "anomaly_score",
    ) -> Dict[str, float]:
        """Evaluate onset detection performance on training data.

        Args:
            df: DataFrame with anomaly scores and RUL
            anomaly_col: Name of anomaly score column

        Returns:
            Dict with evaluation metrics
        """
        if "RUL" not in df.columns:
            logger.warning("RUL column not found, skipping onset evaluation")
            return {}

        lead_times = []
        false_onset_count = 0
        total_engines = df["unit"].n_unique()

        for unit_id in df["unit"].unique():
            unit_df = df.filter(pl.col("unit") == unit_id).sort("cycle")
            scores = unit_df[anomaly_col].to_numpy()
            ruls = unit_df["RUL"].to_numpy()

            onset_flags, _ = self.detect_onset(scores)

            if onset_flags.any():
                onset_cycle_idx = np.where(onset_flags)[0][0]
                rul_at_onset = ruls[onset_cycle_idx]

                if rul_at_onset > 0:
                    lead_times.append(rul_at_onset)

                # Check for false onset in healthy phase
                if onset_cycle_idx < self.healthy_cycles:
                    false_onset_count += 1

        metrics = {
            "mean_lead_time": np.mean(lead_times) if lead_times else 0,
            "median_lead_time": np.median(lead_times) if lead_times else 0,
            "std_lead_time": np.std(lead_times) if lead_times else 0,
            "false_onset_rate": false_onset_count / total_engines,
            "engines_with_onset": len(lead_times),
        }

        logger.info(f"Onset evaluation: {metrics}")
        return metrics
