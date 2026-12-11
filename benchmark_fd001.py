# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "lightgbm==4.6.0",
#     "numpy==1.26.4",
#     "pandas==2.2.3",
#     "polars==1.32.3",
#     "pydantic==2.11.7",
#     "scikit-learn==1.7.2",
#     "scipy==1.15.3",
#     "structlog==25.4.0",
#     "tqdm==4.67.1",
# ]
# ///
"""Compare age-only, Ridge and LightGBM models on the official FD001 test set."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aeropulse.io.loaders import TRAIN_TEST_COLUMNS, add_rul_target, load_all_data
from aeropulse.schemas import Subset

SEED = 42
RUL_CAP = 125
CALIBRATION_ENGINES = 25
NOMINAL_COVERAGE = 0.90


def ordered_telemetry(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    values = frame[TRAIN_TEST_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{split} telemetry contains missing or non-finite values.")
    keys = frame[["unit", "cycle"]]
    if (keys < 1).any().any() or (keys % 1 != 0).any().any() or keys.duplicated().any():
        raise ValueError(f"{split} must contain unique positive integer engine and cycle pairs.")
    return frame.sort_values(["unit", "cycle"]).reset_index(drop=True)


def causal_features(frame: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    grouped = frame.groupby("unit", sort=False)[sensors]
    trailing_mean = grouped.rolling(15, min_periods=1).mean().droplevel(0).sort_index()
    trailing_delta = (frame[sensors] - grouped.shift(5)).fillna(0)
    return pd.concat([
        frame[["cycle", *sensors]],
        trailing_mean.add_suffix("_mean15"),
        trailing_delta.add_suffix("_delta5"),
    ], axis=1)


def calibration_endpoints(frame: pd.DataFrame, rng: np.random.Generator) -> pd.Index:
    indices = []
    for _, engine in frame.groupby("unit", sort=True):
        # Choose one truncated endpoint per calibration engine, independent of model errors.
        offset = int(rng.uniform(0.40, 0.98) * len(engine))
        indices.append(engine.index[offset])
    return pd.Index(indices)


def evaluate(test_truth, predictions, calibration_truth, calibration_predictions) -> dict:
    residuals = np.abs(calibration_truth - calibration_predictions)
    rank = min(len(residuals), int(np.ceil((len(residuals) + 1) * NOMINAL_COVERAGE)))
    radius = float(np.partition(residuals, rank - 1)[rank - 1])
    lower = np.maximum(0, predictions - radius)
    upper = predictions + radius
    error = predictions - test_truth
    penalties = np.expm1(np.where(error < 0, -error / 13.0, error / 10.0))
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "nasa_score": float(np.sum(penalties)),
        "late_rate": float(np.mean(error > 0)),
        "coverage": float(np.mean((lower <= test_truth) & (test_truth <= upper))),
        "mean_interval_width": float(np.mean(upper - lower)),
    }


def make_phm_objective(label_offset: float):
    """Build a near-failure-weighted PHM objective for centered training targets."""
    def objective(centered_target, centered_prediction):
        error = centered_prediction - centered_target
        scale = np.where(error < 0, 13.0, 10.0)
        distance = np.abs(error) / scale
        # Continue quadratically beyond the exponential tail to bound curvature.
        exponential = np.exp(np.minimum(distance, 8.0))
        weight = 1.0 + np.exp(-np.maximum(centered_target + label_offset, 0.0) / 25.0)
        gradient = weight * np.sign(error) * exponential / scale
        gradient *= 1.0 + np.maximum(distance - 8.0, 0.0)
        hessian = weight * exponential / scale**2
        return gradient, hessian

    return objective


def benchmark(data_dir: Path) -> dict:
    train, test, truth = load_all_data(data_dir, Subset.FD001, use_polars=False)
    train = ordered_telemetry(train, "Training")
    test = ordered_telemetry(test, "Test")
    truth = np.atleast_1d(truth)
    fit_ids = np.sort(train["unit"].unique())
    test_ids = np.sort(test["unit"].unique())
    expected_ids = np.arange(1, 101)
    if not np.array_equal(fit_ids, expected_ids) or not np.array_equal(test_ids, expected_ids):
        raise ValueError("The official FD001 train and test splits each contain engine IDs 1 to 100.")
    if truth.shape != (len(test_ids),) or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("FD001 test truth must contain one finite, nonnegative RUL per test engine.")

    rng = np.random.default_rng(SEED)
    calibration_ids = rng.choice(fit_ids, size=CALIBRATION_ENGINES, replace=False)
    fit_mask = ~train["unit"].isin(calibration_ids)
    fit = train.loc[fit_mask]
    calibration = train.loc[~fit_mask]
    cal_rows = calibration_endpoints(calibration, rng)
    test_rows = test.groupby("unit", sort=True).tail(1).index

    sensors = [name for name in TRAIN_TEST_COLUMNS[5:] if fit[name].nunique() > 1]
    train_features = causal_features(train, sensors)
    test_features = causal_features(test, sensors).loc[test_rows]
    train_target = add_rul_target(train, rul_cap=RUL_CAP, use_polars=False)["RUL"]
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    cal_truth = (last_cycle - train["cycle"]).loc[cal_rows].to_numpy()
    median_lifetime = float(fit.groupby("unit")["cycle"].max().median())
    scores = {
        "Age baseline": evaluate(
            truth, np.clip(median_lifetime - test_features["cycle"].to_numpy(), 0, RUL_CAP),
            cal_truth, np.clip(median_lifetime - train.loc[cal_rows, "cycle"].to_numpy(), 0, RUL_CAP),
        ),
    }

    tree_options = dict(
        n_estimators=300, learning_rate=0.035, num_leaves=31, min_child_samples=30,
        random_state=SEED, n_jobs=1, verbosity=-1,
    )
    # LightGBM's custom objective begins at zero, so start at the fitting-set mean
    # by centering the target and adding the offset back during prediction.
    target_offset = float(train_target.loc[fit_mask].mean())
    models = (
        ("Ridge", make_pipeline(StandardScaler(), Ridge(alpha=10.0)), 0.0),
        ("LightGBM", LGBMRegressor(**tree_options), 0.0),
        ("LightGBM (PHM)", LGBMRegressor(
            objective=make_phm_objective(target_offset), **tree_options,
        ), target_offset),
    )
    for name, model, offset in models:
        model.fit(train_features.loc[fit_mask], train_target.loc[fit_mask] - offset)
        predictions = np.clip(model.predict(test_features) + offset, 0, RUL_CAP)
        cal_predictions = np.clip(model.predict(train_features.loc[cal_rows]) + offset, 0, RUL_CAP)
        scores[name] = evaluate(truth, predictions, cal_truth, cal_predictions)

    return {
        "dataset": "NASA C-MAPSS FD001",
        "fit_engines": int(fit["unit"].nunique()),
        "calibration_engines": CALIBRATION_ENGINES,
        "test_engines": int(len(test_ids)),
        "seed": SEED,
        "training_rul_cap": RUL_CAP,
        "nominal_coverage": NOMINAL_COVERAGE,
        "targets": {"rmse": 13, "nasa_score": 300},
        "input_sha256": {
            name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
            for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
        },
        "models": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "fd001.json")
    args = parser.parse_args()
    try:
        report = benchmark(args.data_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"FD001 benchmark failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved FD001 results to {args.output}")
    for name, result in report["models"].items():
        print(
            f"{name:15s} RMSE {result['rmse']:6.2f}  MAE {result['mae']:6.2f}  "
            f"NASA score {result['nasa_score']:8.2f}  Late {result['late_rate']:.1%}  "
            f"Coverage {result['coverage']:.1%}"
        )


if __name__ == "__main__":
    main()
