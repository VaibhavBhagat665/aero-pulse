# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "lightgbm==4.6.0", "numpy==1.26.4", "pandas==2.2.3", "polars==1.32.3",
#   "pydantic==2.11.7", "scikit-learn==1.7.2", "scipy==1.15.3",
#   "structlog==25.4.0", "torch==2.8.0", "tqdm==4.67.1",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Compare an FD001 LightGBM baseline with a temporal model and Ridge stack."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark_fd001 import (
    BENCHMARKS, NOMINAL_COVERAGE, ROOT, RUL_CAP, SEED, Subset,
    TRAIN_TEST_COLUMNS, add_rul_target, calibration_endpoints, causal_features,
    evaluate, load_all_data, ordered_telemetry,
)

WINDOW = 30
FIT_ENGINES = 60
BLEND_ENGINES = 15
EPOCHS = 12


class TemporalRUL(nn.Module):
    """Causal temporal convolutions followed by a bidirectional LSTM on the observed window."""

    def __init__(self, sensor_count: int):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.ConstantPad1d((2, 0), 0),
            nn.Conv1d(sensor_count, 24, kernel_size=3),
            nn.GELU(),
            nn.ConstantPad1d((4, 0), 0),
            nn.Conv1d(24, 24, kernel_size=3, dilation=2),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(24, 24, batch_first=True, bidirectional=True)
        self.regressor = nn.Linear(48, 1)

    def forward(self, inputs):
        encoded = self.convolutions(inputs.transpose(1, 2)).transpose(1, 2)
        _, (states, _) = self.lstm(encoded)
        return self.regressor(torch.cat((states[-2], states[-1]), dim=1)).squeeze(-1)


def sensor_windows(frame, sensors, scaler):
    """Build one window per cycle, padding early cycles with the first observed row."""
    features = scaler.transform(frame[sensors]).astype(np.float32)
    windows = np.empty((len(frame), WINDOW, len(sensors)), dtype=np.float32)
    offsets = np.arange(1 - WINDOW, 1)
    for positions in frame.groupby("unit", sort=False).indices.values():
        indices = np.maximum(np.arange(len(positions))[:, None] + offsets, 0)
        windows[positions] = features[positions[indices]]
    return windows


def train_temporal(inputs, target):
    model = TemporalRUL(inputs.shape[-1])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(inputs), torch.from_numpy(target.astype(np.float32) / RUL_CAP)),
        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    model.train()
    for epoch in range(EPOCHS):
        loss_sum = 0.0
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        print(f"Epoch {epoch + 1:02}/{EPOCHS}: training loss {loss_sum / len(inputs):.5f}", flush=True)
    return model.eval()


def evaluate_hybrid(data_dir: Path) -> dict:
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, test, test_truth = load_all_data(data_dir, Subset.FD001, use_polars=False)
    train = ordered_telemetry(train, "Training")
    test = ordered_telemetry(test, "Test")
    engines = np.arange(1, 101)
    for frame in (train, test):
        if not np.array_equal(np.sort(frame["unit"].unique()), engines):
            raise ValueError("FD001 requires the 100 official engine IDs in each split.")
    if test_truth.shape != engines.shape or not np.isfinite(test_truth).all() or (test_truth < 0).any():
        raise ValueError("FD001 requires 100 finite, nonnegative test targets.")

    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(engines)
    fit_ids = shuffled[:FIT_ENGINES]
    blend_ids = shuffled[FIT_ENGINES:FIT_ENGINES + BLEND_ENGINES]
    calibration_ids = shuffled[FIT_ENGINES + BLEND_ENGINES:]
    fit_mask = train["unit"].isin(fit_ids)
    blend_rows = calibration_endpoints(train.loc[train["unit"].isin(blend_ids)], rng)
    calibration_rows = calibration_endpoints(train.loc[train["unit"].isin(calibration_ids)], rng)
    test_rows = test.groupby("unit", sort=True).tail(1).index
    age_remaining = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    target = add_rul_target(train, rul_cap=RUL_CAP, use_polars=False)["RUL"]
    sensors = [name for name in TRAIN_TEST_COLUMNS[5:] if train.loc[fit_mask, name].nunique() > 1]

    train_features = causal_features(train, sensors)
    test_features = causal_features(test, sensors)
    tree = LGBMRegressor(
        n_estimators=300, learning_rate=0.035, num_leaves=31, min_child_samples=30,
        random_state=SEED, n_jobs=1, verbosity=-1,
    )
    tree.fit(train_features.loc[fit_mask], target.loc[fit_mask])

    scaler = StandardScaler().fit(train.loc[fit_mask, sensors])
    train_windows = sensor_windows(train, sensors, scaler)
    test_windows = sensor_windows(test, sensors, scaler)
    temporal = train_temporal(train_windows[fit_mask.to_numpy()], target.loc[fit_mask].to_numpy())

    def base_predictions(features, windows, rows):
        with torch.inference_mode():
            sequence_rul = temporal(torch.from_numpy(windows[rows])).numpy() * RUL_CAP
        return np.clip(np.column_stack((tree.predict(features.loc[rows]), sequence_rul)), 0, RUL_CAP)

    blend_inputs = base_predictions(train_features, train_windows, blend_rows)
    blender = Ridge(alpha=10.0).fit(blend_inputs, age_remaining.loc[blend_rows])
    calibration_inputs = base_predictions(train_features, train_windows, calibration_rows)
    test_inputs = base_predictions(test_features, test_windows, test_rows)
    calibration_truth = age_remaining.loc[calibration_rows].to_numpy()

    results = {
        name: evaluate(test_truth, test_inputs[:, index], calibration_truth, calibration_inputs[:, index])
        for index, name in enumerate(("LightGBM", "TCN-BiLSTM"))
    }
    results["Hybrid (Ridge stack)"] = evaluate(
        test_truth, np.clip(blender.predict(test_inputs), 0, RUL_CAP),
        calibration_truth, np.clip(blender.predict(calibration_inputs), 0, RUL_CAP),
    )
    _, _, _, rmse_target, nasa_target = BENCHMARKS[Subset.FD001]
    return {
        "dataset": "NASA C-MAPSS FD001",
        "fit_engines": len(fit_ids),
        "blend_engines": len(blend_ids),
        "calibration_engines": len(calibration_ids),
        "test_engines": len(engines),
        "seed": SEED,
        "sequence_window": WINDOW,
        "nominal_coverage": NOMINAL_COVERAGE,
        "targets": {"rmse": rmse_target, "nasa_score": nasa_target},
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "fd001-hybrid.json")
    args = parser.parse_args()
    report = evaluate_hybrid(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
