"""
Data and concept drift detection for production monitoring.

Provides:
- Distribution shift detection (KS test, PSI)
- Concept drift monitoring
- Alerting thresholds
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple

PSI_ALERT_FLOOR = 0.20


def kolmogorov_smirnov_test(reference: np.ndarray, current: np.ndarray, 
                            alpha: float = 0.05) -> Tuple[bool, float]:
    """
    KS test for distribution shift.
    
    Returns:
        (drift_detected, p_value)
    """
    from scipy import stats

    statistic, p_value = stats.ks_2samp(reference, current)
    drift_detected = p_value < alpha
    return drift_detected, p_value


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               n_bins: int = 10) -> float:
    """
    Calculate Population Stability Index (PSI).
    
    PSI < 0.1: No significant shift
    0.1 <= PSI < 0.2: Moderate shift
    PSI >= 0.2: Significant shift
    
    Returns:
        PSI value
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI requires finite values in both windows.")
    if n_bins < 2:
        raise ValueError("PSI requires at least two bins.")

    # Reference quantiles balance the bins. Open tails count values outside the baseline.
    if reference.min() == reference.max():
        center = reference[0]
        cuts = [np.nextafter(center, -np.inf), np.nextafter(center, np.inf)]
    else:
        cuts = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bins = np.r_[-np.inf, cuts, np.inf]
    
    # Calculate distributions
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)
    
    # Convert to percentages
    epsilon = 1e-6
    ref_pct = (ref_counts + epsilon) / (len(reference) + epsilon * len(ref_counts))
    cur_pct = (cur_counts + epsilon) / (len(current) + epsilon * len(cur_counts))
    
    # Calculate PSI
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    
    return psi


def detect_drift(reference_data: pd.DataFrame, current_data: pd.DataFrame,
                feature_cols: list, method: str = 'psi') -> Dict[str, Dict]:
    """
    Detect drift across multiple features.
    
    Returns:
        Dict mapping feature names to drift results
    """
    results = {}
    
    for col in feature_cols:
        ref_values = reference_data[col].replace([np.inf, -np.inf], np.nan).dropna().values
        cur_values = current_data[col].replace([np.inf, -np.inf], np.nan).dropna().values
        if not len(ref_values) or not len(cur_values):
            results[col] = {"drift_detected": None, "severity": "insufficient data"}
            continue
        
        if method == 'psi':
            psi_value = population_stability_index(ref_values, cur_values)
            drift_detected = psi_value >= 0.2
            
            results[col] = {
                'drift_detected': drift_detected,
                'psi': psi_value,
                'severity': 'high' if psi_value >= 0.2 else ('moderate' if psi_value >= 0.1 else 'low')
            }
            
        elif method == 'ks':
            drift_detected, p_value = kolmogorov_smirnov_test(ref_values, cur_values)
            
            results[col] = {
                'drift_detected': drift_detected,
                'p_value': p_value,
                'severity': 'high' if drift_detected else 'low'
            }
    
    return results


def replay_sensor_drift(
    telemetry: pd.DataFrame,
    reference_units: set[int],
    unit_id: int,
    cycle: int,
    window: int = 30,
    min_samples: int = 20,
) -> pd.DataFrame:
    """Compare a selected replay window with the same cycles on reference engines."""
    required = {"unit_id", "cycle"}
    if not required.issubset(telemetry.columns):
        return pd.DataFrame()
    sensors = telemetry.select_dtypes(include="number").columns.difference([*required, "RUL"])
    in_window = telemetry["cycle"].between(cycle - window + 1, cycle)
    current = telemetry.loc[in_window & telemetry["unit_id"].eq(unit_id)]
    reference = telemetry.loc[in_window & telemetry["unit_id"].isin(reference_units - {unit_id})]
    rows = []
    for sensor in sensors:
        valid_current = current.loc[np.isfinite(current[sensor]), ["cycle", sensor]]
        if len(valid_current) < min_samples:
            continue
        matched = reference.loc[reference["cycle"].isin(valid_current["cycle"])]
        matched = matched.loc[np.isfinite(matched[sensor])]
        # Retain only ages represented in both windows, even when a reference fleet is shorter.
        common = valid_current.loc[valid_current["cycle"].isin(matched["cycle"])]
        if len(common) < min_samples or len(matched) < min_samples:
            continue
        # Use reference-to-reference comparisons to avoid treating typical
        # engine variation in a short window as a fleet drift signal.
        baseline_scores = []
        for ref_unit, ref_engine in matched.groupby("unit_id"):
            other_engines = matched.loc[
                matched["unit_id"].ne(ref_unit) & matched["cycle"].isin(ref_engine["cycle"])
            ]
            comparable = ref_engine.loc[ref_engine["cycle"].isin(other_engines["cycle"])]
            if len(comparable) >= min_samples and len(other_engines) >= min_samples:
                baseline_scores.append(population_stability_index(other_engines[sensor], comparable[sensor]))
        if len(baseline_scores) < 2:
            continue
        psi = population_stability_index(matched[sensor], common[sensor])
        baseline_limit = max(baseline_scores)
        rows.append({
            "Sensor": sensor,
            "PSI": psi,
            "Reference variation": baseline_limit,
            "Flagged": psi >= PSI_ALERT_FLOOR and psi > baseline_limit,
            "Engine readings": len(common),
            "Reference readings": len(matched),
        })
    return pd.DataFrame(rows).sort_values("PSI", ascending=False) if rows else pd.DataFrame()


class DriftMonitor:
    """Real-time drift monitoring."""
    
    def __init__(self, reference_data: pd.DataFrame, feature_cols: list):
        self.reference_data = reference_data
        self.feature_cols = feature_cols
        
    def check_drift(self, current_data: pd.DataFrame, method: str = 'psi') -> Dict:
        """Check for drift in current data."""
        return detect_drift(self.reference_data, current_data, self.feature_cols, method)
