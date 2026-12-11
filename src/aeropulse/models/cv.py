"""Cross-validation framework for AERO-PULSE."""

import numpy as np
import polars as pl
import structlog
from sklearn.model_selection import GroupKFold
from typing import Dict, List, Tuple

logger = structlog.get_logger()


def create_cv_splits(
    df: pl.DataFrame,
    n_folds: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create GroupKFold splits at unit level balanced by lifetime."""
    logger.info(f"Creating {n_folds}-fold CV splits")
    
    unit_lifetimes = (
        df.group_by("unit")
        .agg(pl.col("cycle").max().alias("lifetime"))
        .sort("unit")
    )
    
    units = unit_lifetimes["unit"].to_numpy()
    lifetimes = unit_lifetimes["lifetime"].to_numpy()
    
    n_quantiles = min(n_folds, len(units) // n_folds)
    quantiles = np.quantile(lifetimes, np.linspace(0, 1, n_quantiles + 1))
    strata = np.digitize(lifetimes, quantiles[1:-1])
    
    gkf = GroupKFold(n_splits=n_folds)
    
    unit_to_indices = {}
    for i, row in enumerate(df.iter_rows(named=True)):
        unit_id = row["unit"]
        if unit_id not in unit_to_indices:
            unit_to_indices[unit_id] = []
        unit_to_indices[unit_id].append(i)
    
    splits = []
    for fold_idx, (train_units_idx, val_units_idx) in enumerate(gkf.split(units, strata, groups=units)):
        train_units = units[train_units_idx]
        val_units = units[val_units_idx]
        
        train_indices = []
        val_indices = []
        
        for unit_id in train_units:
            train_indices.extend(unit_to_indices[unit_id])
        
        for unit_id in val_units:
            val_indices.extend(unit_to_indices[unit_id])
        
        train_indices = np.array(train_indices)
        val_indices = np.array(val_indices)
        
        logger.info(
            f"Fold {fold_idx + 1}: {len(train_units)} train units ({len(train_indices)} rows)"
        )
        
        assert len(set(train_units) & set(val_units)) == 0
        splits.append((train_indices, val_indices))
    
    return splits
