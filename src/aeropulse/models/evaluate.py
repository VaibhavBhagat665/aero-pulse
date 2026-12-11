"""
Model evaluation metrics and utilities for RUL prediction.

Implements NASA-standard PHM metrics:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- Score (asymmetric scoring function from PHM08 challenge)
- Coverage and interval width for conformal predictions
- Regime-specific metrics
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from pathlib import Path
import json


def phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    NASA PHM08 asymmetric scoring function.
    
    Penalizes late predictions (pred > true) more heavily than early ones.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        
    Returns:
        Total score (lower is better)
    """
    errors = y_pred - y_true
    scores = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,  # Early prediction
        np.exp(errors / 10) - 1     # Late prediction (higher penalty)
    )
    return np.sum(scores)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> float:
    """
    Mean Absolute Percentage Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small constant to avoid division by zero
        
    Returns:
        MAPE in percentage
    """
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² coefficient of determination."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """
    Empirical coverage of prediction intervals.
    
    Returns:
        Fraction of true values within [lower, upper]
    """
    in_interval = (y_true >= lower) & (y_true <= upper)
    return np.mean(in_interval)


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Average width of prediction intervals."""
    return np.mean(upper - lower)


def interval_sharpness(lower: np.ndarray, upper: np.ndarray, 
                       coverage_target: float = 0.9) -> float:
    """
    Interval sharpness: width normalized by coverage target.
    
    Lower is better (narrow intervals at target coverage).
    """
    width = interval_width(lower, upper)
    return width / coverage_target


def quantile_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """
    Pinball loss for quantile regression.
    
    Args:
        y_true: True values
        y_pred: Predicted quantile
        quantile: Target quantile level (e.g., 0.05, 0.5, 0.95)
        
    Returns:
        Average pinball loss
    """
    errors = y_true - y_pred
    return np.mean(np.maximum(quantile * errors, (quantile - 1) * errors))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   lower: Optional[np.ndarray] = None,
                   upper: Optional[np.ndarray] = None,
                   regime: Optional[np.ndarray] = None,
                   coverage_target: float = 0.9) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values (point estimates)
        lower: Lower bounds of prediction intervals
        upper: Upper bounds of prediction intervals
        regime: Regime labels for stratified metrics
        coverage_target: Target coverage level for intervals
        
    Returns:
        Dictionary of metric names and values
    """
    metrics = {
        'rmse': rmse(y_true, y_pred),
        'mae': mae(y_true, y_pred),
        'mape': mape(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'phm_score': phm_score(y_true, y_pred),
    }
    
    # Interval metrics
    if lower is not None and upper is not None:
        metrics['coverage'] = coverage(y_true, lower, upper)
        metrics['avg_width'] = interval_width(lower, upper)
        metrics['sharpness'] = interval_sharpness(lower, upper, coverage_target)
        
        # Coverage deviation
        metrics['coverage_deviation'] = abs(metrics['coverage'] - coverage_target)
    
    # Regime-stratified metrics
    if regime is not None:
        for regime_id in np.unique(regime):
            mask = regime == regime_id
            if np.sum(mask) > 0:
                metrics[f'rmse_regime_{regime_id}'] = rmse(y_true[mask], y_pred[mask])
                metrics[f'mae_regime_{regime_id}'] = mae(y_true[mask], y_pred[mask])
                
                if lower is not None and upper is not None:
                    metrics[f'coverage_regime_{regime_id}'] = coverage(
                        y_true[mask], lower[mask], upper[mask]
                    )
    
    return metrics


def compute_per_unit_metrics(df: pd.DataFrame, 
                             y_true_col: str = 'RUL_true',
                             y_pred_col: str = 'RUL_pred',
                             unit_col: str = 'unit_id',
                             lower_col: Optional[str] = None,
                             upper_col: Optional[str] = None) -> pd.DataFrame:
    """
    Compute metrics per engine unit.
    
    Useful for identifying units with poor predictions.
    
    Args:
        df: DataFrame with predictions
        y_true_col: Column name for true RUL
        y_pred_col: Column name for predicted RUL
        unit_col: Column name for unit identifiers
        lower_col: Column name for lower bounds
        upper_col: Column name for upper bounds
        
    Returns:
        DataFrame with per-unit metrics
    """
    results = []
    
    for unit_id in df[unit_col].unique():
        unit_df = df[df[unit_col] == unit_id]
        y_true = unit_df[y_true_col].values
        y_pred = unit_df[y_pred_col].values
        
        unit_metrics = {
            'unit_id': unit_id,
            'n_samples': len(y_true),
            'rmse': rmse(y_true, y_pred),
            'mae': mae(y_true, y_pred),
            'phm_score': phm_score(y_true, y_pred),
            'final_true_rul': y_true[-1],
            'final_pred_rul': y_pred[-1],
            'final_error': y_pred[-1] - y_true[-1]
        }
        
        if lower_col and upper_col:
            lower = unit_df[lower_col].values
            upper = unit_df[upper_col].values
            unit_metrics['coverage'] = coverage(y_true, lower, upper)
            unit_metrics['avg_width'] = interval_width(lower, upper)
        
        results.append(unit_metrics)
    
    return pd.DataFrame(results)


def early_vs_late_error_analysis(y_true: np.ndarray, y_pred: np.ndarray,
                                 rul_threshold: int = 125) -> Dict[str, Dict[str, float]]:
    """
    Analyze prediction errors in early vs late degradation stages.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        rul_threshold: RUL value dividing early vs late life
        
    Returns:
        Dict with 'early_life' and 'late_life' metrics
    """
    early_mask = y_true > rul_threshold
    late_mask = y_true <= rul_threshold
    
    results = {}
    
    if np.sum(early_mask) > 0:
        results['early_life'] = {
            'n_samples': int(np.sum(early_mask)),
            'rmse': rmse(y_true[early_mask], y_pred[early_mask]),
            'mae': mae(y_true[early_mask], y_pred[early_mask]),
            'mean_error': np.mean(y_pred[early_mask] - y_true[early_mask])
        }
    
    if np.sum(late_mask) > 0:
        results['late_life'] = {
            'n_samples': int(np.sum(late_mask)),
            'rmse': rmse(y_true[late_mask], y_pred[late_mask]),
            'mae': mae(y_true[late_mask], y_pred[late_mask]),
            'mean_error': np.mean(y_pred[late_mask] - y_true[late_mask])
        }
    
    return results


def calibration_curve(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                     n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration curve for prediction intervals.
    
    Bins predictions by interval width and computes empirical coverage.
    
    Args:
        y_true: True values
        lower: Lower bounds
        upper: Upper bounds
        n_bins: Number of bins
        
    Returns:
        (bin_edges, empirical_coverage) arrays
    """
    widths = upper - lower
    bins = np.linspace(widths.min(), widths.max(), n_bins + 1)
    
    empirical_coverage = []
    
    for i in range(n_bins):
        mask = (widths >= bins[i]) & (widths < bins[i + 1])
        if np.sum(mask) > 0:
            cov = coverage(y_true[mask], lower[mask], upper[mask])
            empirical_coverage.append(cov)
        else:
            empirical_coverage.append(np.nan)
    
    return bins, np.array(empirical_coverage)


class EvaluationReport:
    """
    Comprehensive evaluation report generator.
    
    Aggregates metrics, generates summaries, saves to disk.
    """
    
    def __init__(self):
        self.metrics = {}
        self.per_unit_metrics = None
        self.error_analysis = None
        
    def add_metrics(self, name: str, metrics: Dict[str, float]):
        """Add a set of metrics with a label."""
        self.metrics[name] = metrics
    
    def add_per_unit_metrics(self, df: pd.DataFrame):
        """Store per-unit metrics DataFrame."""
        self.per_unit_metrics = df
    
    def add_error_analysis(self, analysis: Dict[str, Dict[str, float]]):
        """Store early vs late error analysis."""
        self.error_analysis = analysis
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = ["=" * 60, "EVALUATION REPORT", "=" * 60, ""]
        
        for name, metrics in self.metrics.items():
            lines.append(f"\n{name}:")
            lines.append("-" * 40)
            for key, value in metrics.items():
                if isinstance(value, float):
                    lines.append(f"  {key:25s}: {value:10.4f}")
                else:
                    lines.append(f"  {key:25s}: {value}")
        
        if self.error_analysis:
            lines.append("\nError Analysis (Early vs Late Life):")
            lines.append("-" * 40)
            for stage, stage_metrics in self.error_analysis.items():
                lines.append(f"\n  {stage}:")
                for key, value in stage_metrics.items():
                    lines.append(f"    {key:20s}: {value:10.4f}")
        
        if self.per_unit_metrics is not None:
            lines.append("\nPer-Unit Statistics:")
            lines.append("-" * 40)
            lines.append(f"  Total units: {len(self.per_unit_metrics)}")
            lines.append(f"  Avg RMSE: {self.per_unit_metrics['rmse'].mean():.4f}")
            lines.append(f"  Avg MAE: {self.per_unit_metrics['mae'].mean():.4f}")
            
            worst_unit = self.per_unit_metrics.loc[self.per_unit_metrics['rmse'].idxmax()]
            lines.append(f"\n  Worst unit (by RMSE):")
            lines.append(f"    Unit ID: {worst_unit['unit_id']}")
            lines.append(f"    RMSE: {worst_unit['rmse']:.4f}")
            lines.append(f"    MAE: {worst_unit['mae']:.4f}")
        
        lines.append("\n" + "=" * 60)
        return "\n".join(lines)
    
    def save(self, output_dir: Path):
        """
        Save report to disk.
        
        Creates:
        - metrics.json: All metrics in JSON format
        - per_unit_metrics.csv: Per-unit DataFrame
        - report.txt: Human-readable summary
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metrics as JSON
        metrics_file = output_dir / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save per-unit metrics
        if self.per_unit_metrics is not None:
            per_unit_file = output_dir / 'per_unit_metrics.csv'
            self.per_unit_metrics.to_csv(per_unit_file, index=False)
        
        # Save error analysis
        if self.error_analysis is not None:
            error_file = output_dir / 'error_analysis.json'
            with open(error_file, 'w') as f:
                json.dump(self.error_analysis, f, indent=2)
        
        # Save summary
        summary_file = output_dir / 'report.txt'
        with open(summary_file, 'w') as f:
            f.write(self.summary())
        
        print(f"Evaluation report saved to {output_dir}")


def compare_models(reports: Dict[str, EvaluationReport], 
                  primary_metric: str = 'rmse') -> pd.DataFrame:
    """
    Compare multiple models side-by-side.
    
    Args:
        reports: Dict mapping model names to EvaluationReport objects
        primary_metric: Metric to highlight for ranking
        
    Returns:
        DataFrame with model comparison
    """
    comparison = []
    
    for model_name, report in reports.items():
        # Flatten all metrics
        row = {'model': model_name}
        for metric_set_name, metrics in report.metrics.items():
            for key, value in metrics.items():
                col_name = f"{metric_set_name}_{key}" if metric_set_name != 'overall' else key
                row[col_name] = value
        comparison.append(row)
    
    df = pd.DataFrame(comparison)
    
    # Sort by primary metric
    if primary_metric in df.columns:
        df = df.sort_values(primary_metric)
    
    return df
