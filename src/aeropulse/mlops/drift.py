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
from scipy import stats


def kolmogorov_smirnov_test(reference: np.ndarray, current: np.ndarray, 
                            alpha: float = 0.05) -> Tuple[bool, float]:
    """
    KS test for distribution shift.
    
    Returns:
        (drift_detected, p_value)
    """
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
    # Create bins based on reference distribution
    bins = np.histogram_bin_edges(reference, bins=n_bins)
    
    # Calculate distributions
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)
    
    # Convert to percentages
    ref_pct = (ref_counts / len(reference)) + 1e-10  # Avoid log(0)
    cur_pct = (cur_counts / len(current)) + 1e-10
    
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
        ref_values = reference_data[col].dropna().values
        cur_values = current_data[col].dropna().values
        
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


class DriftMonitor:
    """Real-time drift monitoring."""
    
    def __init__(self, reference_data: pd.DataFrame, feature_cols: list):
        self.reference_data = reference_data
        self.feature_cols = feature_cols
        
    def check_drift(self, current_data: pd.DataFrame, method: str = 'psi') -> Dict:
        """Check for drift in current data."""
        return detect_drift(self.reference_data, current_data, self.feature_cols, method)
