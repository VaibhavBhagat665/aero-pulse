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
"""Compare remaining life models on the official C-MAPSS test splits."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aeropulse.fault_evidence import explain_sensor_contributions
from aeropulse.io.loaders import TRAIN_TEST_COLUMNS, add_rul_target, load_all_data
from aeropulse.schemas import Subset

SEED = 42
RUL_CAP = 125
NOMINAL_COVERAGE = 0.90
BENCHMARKS = {
    Subset.FD001: (100, 100, 1, 13, 300),
    Subset.FD002: (260, 259, 6, 18, 1800),
    Subset.FD003: (100, 100, 1, 13, 400),
    Subset.FD004: (249, 248, 6, 21, 3500),
}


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


def regime_features(fit, train, test, sensors, n_regimes):
    conditions = ["op1", "op2", "op3"]
    scaler = StandardScaler().fit(fit[conditions])
    cluster = KMeans(n_clusters=n_regimes, n_init=10, random_state=SEED)
    fit_regimes = cluster.fit_predict(scaler.transform(fit[conditions]))
    means = fit[sensors].groupby(fit_regimes).mean()
    scale_floor = fit[sensors].std(ddof=0).to_numpy() * 0.01
    scales = np.maximum(
        fit[sensors].groupby(fit_regimes).std(ddof=0).to_numpy(), scale_floor,
    )

    def transform(frame):
        regimes = cluster.predict(scaler.transform(frame[conditions]))
        normalized = frame.copy()
        normalized[sensors] = (
            frame[sensors].to_numpy() - means.loc[regimes].to_numpy()
        ) / scales[regimes]
        return causal_features(normalized, sensors)

    return transform(train), transform(test)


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


def explain_fd004(model, features, endpoints):
    raw = model.predict(features, raw_score=True)
    contributions = np.asarray(model.predict(features, pred_contrib=True))
    if contributions.shape != (len(features), len(features.columns) + 1):
        raise ValueError("Unexpected LightGBM contribution shape.")
    if not np.allclose(contributions.sum(axis=1), raw, rtol=0, atol=1e-6):
        raise ValueError("FD004 contributions do not reconstruct the model forecasts.")

    engines = []
    for endpoint, forecast, values in zip(endpoints.itertuples(index=False), raw, contributions, strict=True):
        evidence = explain_sensor_contributions(features.columns, values[:-1])
        top_shift = sum(sensor["signed_cycles"] for sensor in evidence["top_sensors"])
        engines.append({
            "unit_id": int(endpoint.unit),
            "cycle": int(endpoint.cycle),
            "forecast_cycles": float(np.clip(forecast, 0, RUL_CAP)),
            "raw_forecast_cycles": float(forecast),
            "baseline_cycles": float(values[-1]),
            "other_feature_cycles": float(forecast - values[-1] - top_shift),
            **evidence,
        })
    return {"model": "LightGBM", "method": "TreeSHAP", "engines": engines}


def benchmark(data_dir: Path, subset: Subset = Subset.FD001) -> dict:
    train_count, test_count, n_regimes, rmse_target, nasa_target = BENCHMARKS[subset]
    calibration_count = train_count // 4
    train, test, truth = load_all_data(data_dir, subset, use_polars=False)
    train = ordered_telemetry(train, "Training")
    test = ordered_telemetry(test, "Test")
    truth = np.atleast_1d(truth)
    fit_ids = np.sort(train["unit"].unique())
    test_ids = np.sort(test["unit"].unique())
    if not np.array_equal(fit_ids, np.arange(1, train_count + 1)) or not np.array_equal(
        test_ids, np.arange(1, test_count + 1)
    ):
        raise ValueError(f"{subset.value} requires {train_count} train and {test_count} test engines.")
    if truth.shape != (len(test_ids),) or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError(f"{subset.value} requires one finite, nonnegative RUL per test engine.")

    rng = np.random.default_rng(SEED)
    calibration_ids = rng.choice(fit_ids, size=calibration_count, replace=False)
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
    def score_model(name, model, offset, train_inputs, test_inputs):
        model.fit(train_inputs.loc[fit_mask], train_target.loc[fit_mask] - offset)
        predictions = np.clip(model.predict(test_inputs) + offset, 0, RUL_CAP)
        cal_predictions = np.clip(model.predict(train_inputs.loc[cal_rows]) + offset, 0, RUL_CAP)
        scores[name] = evaluate(truth, predictions, cal_truth, cal_predictions)

    fault_evidence = None
    for name, model, offset in models:
        score_model(name, model, offset, train_features, test_features)
        if subset == Subset.FD004 and name == "LightGBM":
            fault_evidence = explain_fd004(model, test_features, test.loc[test_rows, ["unit", "cycle"]])

    if n_regimes > 1:
        regime_train, regime_test = regime_features(fit, train, test, sensors, n_regimes)
        score_model(
            "LightGBM (PHM, regime-aware)",
            LGBMRegressor(objective=make_phm_objective(target_offset), **tree_options),
            target_offset, regime_train, regime_test.loc[test_rows],
        )

    return {
        "dataset": f"NASA C-MAPSS {subset.value}",
        "fit_engines": int(fit["unit"].nunique()),
        "calibration_engines": calibration_count,
        "operating_regimes": n_regimes,
        "test_engines": int(len(test_ids)),
        "seed": SEED,
        "training_rul_cap": RUL_CAP,
        "nominal_coverage": NOMINAL_COVERAGE,
        "targets": {"rmse": rmse_target, "nasa_score": nasa_target},
        "input_sha256": {
            name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
            for name in (f"{prefix}_{subset.value}.txt" for prefix in ("train", "test", "RUL"))
        },
        "models": scores,
        **({"fault_evidence": fault_evidence} if fault_evidence is not None else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=[subset.value for subset in BENCHMARKS], default="FD001")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = benchmark(args.data_dir, Subset(args.subset))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.subset} benchmark failed: {error}\n")
    output = args.output or ROOT / "reports" / f"{args.subset.lower()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.subset} results to {output}")
    for name, result in report["models"].items():
        print(
            f"{name:15s} RMSE {result['rmse']:6.2f}  MAE {result['mae']:6.2f}  "
            f"NASA score {result['nasa_score']:8.2f}  Late {result['late_rate']:.1%}  "
            f"Coverage {result['coverage']:.1%}"
        )


if __name__ == "__main__":
    main()
