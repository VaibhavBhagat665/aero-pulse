"""SHAP-based fault isolator."""

import numpy as np
import shap
import structlog
from typing import Dict, List, Tuple

from aeropulse.schemas import FaultMode

logger = structlog.get_logger()


class FaultIsolator:
    """SHAP-based fault isolation for turbofan engines."""

    def __init__(self):
        """Initialize fault isolator."""
        # Sensor groups for fault modes
        self.sensor_groups = {
            "HPC": ["s3", "s7", "s11", "s12"],  # T30, P30, Ps30, phi
            "FAN": ["s8", "s13", "s15"],  # Nf, NRf, BPR
        }

    def isolate_fault(
        self,
        model,
        X: np.ndarray,
        feature_names: List[str],
        background_samples: np.ndarray,
        n_samples: int = 100,
    ) -> Tuple[FaultMode, List[str]]:
        """Isolate fault using SHAP values.

        Args:
            model: Trained model (LightGBM)
            X: Single sample to explain (1, n_features)
            feature_names: Feature names
            background_samples: Background data for SHAP
            n_samples: Number of background samples to use

        Returns:
            Tuple of (fault_mode, top_3_sensors)
        """
        # Sample background
        if len(background_samples) > n_samples:
            indices = np.random.choice(len(background_samples), n_samples, replace=False)
            background = background_samples[indices]
        else:
            background = background_samples

        # Compute SHAP values
        explainer = shap.TreeExplainer(model.booster, background)
        shap_values = explainer.shap_values(X)

        # Get absolute SHAP values
        abs_shap = np.abs(shap_values[0])

        # Map features to base sensors
        sensor_importance = self._aggregate_by_sensor(abs_shap, feature_names)

        # Get top-3 sensors
        top_sensors = sorted(sensor_importance.items(), key=lambda x: x[1], reverse=True)[:3]
        top_3_names = [s[0] for s in top_sensors]

        # Determine fault mode
        fault_mode = self._determine_fault_mode(top_3_names)

        logger.info(f"Fault isolated: {fault_mode.value}, Top sensors: {top_3_names}")
        return fault_mode, top_3_names

    def _aggregate_by_sensor(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """Aggregate SHAP values by base sensor.

        Args:
            shap_values: SHAP values array
            feature_names: Feature names

        Returns:
            Dict mapping sensor -> aggregated |SHAP|
        """
        sensor_shap = {}

        for i, feat_name in enumerate(feature_names):
            # Parse base sensor from feature name
            base_sensor = self._extract_base_sensor(feat_name)

            if base_sensor:
                if base_sensor not in sensor_shap:
                    sensor_shap[base_sensor] = 0
                sensor_shap[base_sensor] += shap_values[i]

        return sensor_shap

    def _extract_base_sensor(self, feature_name: str) -> str:
        """Extract base sensor name from feature.

        Args:
            feature_name: Feature name (e.g., "s3_smooth_mean_10", "ratio_P30_Ps30")

        Returns:
            Base sensor name (e.g., "s3") or empty string
        """
        # Direct sensor features
        if feature_name.startswith("s") and feature_name[1:].split("_")[0].isdigit():
            return feature_name.split("_")[0]

        # Ratio features map to their component sensors
        if "ratio_P30_Ps30" in feature_name:
            return "s7,s11"  # Map to both
        if "diff_T50_T30" in feature_name:
            return "s3,s4"
        if "diff_Nc_Nf" in feature_name:
            return "s8,s9"

        return ""

    def _determine_fault_mode(self, top_sensors: List[str]) -> FaultMode:
        """Determine fault mode from top sensors.

        Args:
            top_sensors: List of top-3 sensor names

        Returns:
            FaultMode
        """
        hpc_count = sum(1 for s in top_sensors if s in self.sensor_groups["HPC"])
        fan_count = sum(1 for s in top_sensors if s in self.sensor_groups["FAN"])

        if hpc_count >= 2:
            return FaultMode.HPC
        elif fan_count >= 2:
            return FaultMode.FAN
        elif hpc_count >= 1 and fan_count >= 1:
            return FaultMode.DUAL
        else:
            return FaultMode.UNKNOWN
