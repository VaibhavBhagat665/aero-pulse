"""Model training orchestration."""

import numpy as np
import polars as pl
import structlog
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aeropulse.anomaly.baseline import HealthyBaselineDetector
from aeropulse.features.engineer import engineer_all_features, get_feature_columns
from aeropulse.features.preprocess import preprocess_pipeline
from aeropulse.features.regime import RegimeDetector, detect_constant_sensors
from aeropulse.features.smoothing import apply_smoothing_polars
from aeropulse.io.loaders import load_train_data, add_rul_target, get_sensor_columns
from aeropulse.models.conformal import ConformalPredictor
from aeropulse.models.cv import create_cv_splits
from aeropulse.models.lgbm import PHMLightGBM
from aeropulse.schemas import Subset

logger = structlog.get_logger()


def train_pipeline(
    subset: Subset,
    data_dir: Path,
    config: Dict,
    fast: bool = False,
) -> Dict:
    """Complete training pipeline for one subset.

    Args:
        subset: Dataset subset
        data_dir: Data directory
        config: Configuration dict
        fast: Use fast profile

    Returns:
        Dict with trained models and artifacts
    """
    logger.info(f"Starting training pipeline for {subset.value}")

    # Load data
    df = load_train_data(data_dir, subset, use_polars=True)
    df = add_rul_target(df, rul_cap=config.get("rul_cap", 125), use_polars=True)

    # Regime detection
    n_regimes = config["regime"]["n_regimes"].get(subset.value, 1)
    regime_detector = RegimeDetector(n_regimes=n_regimes)
    regime_labels = regime_detector.fit_predict(df)
    df = df.with_columns(pl.Series("regime", regime_labels))

    # Detect constant sensors
    sensor_cols = get_sensor_columns()
    constant_sensors = detect_constant_sensors(df, sensor_cols)

    # Get regime statistics
    active_sensors = [s for s in sensor_cols if s not in constant_sensors]
    regime_stats = regime_detector.get_regime_stats(df, active_sensors)

    # Preprocessing
    df, active_sensors = preprocess_pipeline(
        df,
        sensor_cols,
        constant_sensors,
        regime_stats=regime_stats,
    )

    # Smoothing
    z_cols = [f"{s}_z" for s in active_sensors]
    df = apply_smoothing_polars(df, z_cols, ewma_alpha=0.25, savgol_window=11, savgol_poly=2)

    # Feature engineering
    df, n_features = engineer_all_features(df, active_sensors, regime_stats)
    logger.info(f"Engineered {n_features} features")

    # Anomaly detection
    feature_cols = get_feature_columns(df)
    anomaly_detector = HealthyBaselineDetector(healthy_cycles=config["anomaly"]["healthy_cycles"])
    anomaly_detector.fit(df, feature_cols)

    # Add anomaly scores
    anomaly_scores = anomaly_detector.predict(df, feature_cols)
    df = df.with_columns(pl.Series("anomaly_score", anomaly_scores))

    # Cross-validation
    splits = create_cv_splits(df, n_folds=config["cv"]["n_folds"])

    # Train models
    oof_predictions = np.zeros(len(df))
    fold_models = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        logger.info(f"Training fold {fold_idx + 1}/{len(splits)}")

        # Extract fold data
        train_df = df[train_idx]
        val_df = df[val_idx]

        X_train = train_df.select(feature_cols).to_numpy()
        y_train = train_df["RUL"].to_numpy()
        X_val = val_df.select(feature_cols).to_numpy()
        y_val = val_df["RUL"].to_numpy()

        # Train LightGBM
        model = PHMLightGBM(params=config.get("lightgbm", {}))
        model.fit(X_train, y_train, X_val, y_val, feature_names=feature_cols)

        # OOF predictions
        oof_predictions[val_idx] = model.predict(X_val)

        fold_models.append(model)

    # Add OOF predictions
    df = df.with_columns(pl.Series("oof_pred", oof_predictions))

    # Conformal prediction
    residuals = df["RUL"].to_numpy() - oof_predictions
    X_all = df.select(feature_cols).to_numpy()
    regimes_all = df["regime"].to_numpy()

    conformal = ConformalPredictor(alpha=0.10, adaptive=True, mondrian=True)
    conformal.fit(residuals, X=X_all, regimes=regimes_all)

    # Evaluate
    lower, upper, L_guard = conformal.predict(oof_predictions, X=X_all, regimes=regimes_all)
    coverage_metrics = conformal.evaluate_coverage(df["RUL"].to_numpy(), lower, upper)

    logger.info(f"Training complete for {subset.value}")

    return {
        "models": fold_models,
        "regime_detector": regime_detector,
        "regime_stats": regime_stats,
        "constant_sensors": constant_sensors,
        "anomaly_detector": anomaly_detector,
        "conformal": conformal,
        "feature_cols": feature_cols,
        "oof_predictions": oof_predictions,
        "coverage_metrics": coverage_metrics,
        "n_features": n_features,
    }
