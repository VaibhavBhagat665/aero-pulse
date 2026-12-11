# AERO-PULSE

**Regime-Aware Hybrid RUL Prognostics Engine with Deterministic FSM Triage and Closed-Loop MLOps**

> *Case Study 01 — ACTG Self-Healing Machines, Team WorthyBin, TELIPORT S4*

## Overview

AERO-PULSE is a production-ready remaining useful life (RUL) prediction system for turbofan engines built on the NASA C-MAPSS dataset (FD001-FD004). It combines:

- **Regime-aware feature engineering** with causal preprocessing (no future leakage)
- **Hybrid ML stack**: LightGBM + TCN-BiLSTM with PHM asymmetric loss
- **Conformal prediction** for uncertainty quantification (90% confidence bands)
- **Deterministic FSM triage agent** (5 states: S0-S4) with HITL escalation
- **ISO-13374/MIMOSA-aligned work orders** to CMMS
- **Closed-loop MLOps**: drift detection, automated retraining, champion/challenger validation, hot-swap
- **Real-time serving API** + telemetry replay + interactive dashboard

## Architecture

```mermaid
graph TB
    A[Raw Telemetry] --> B[Schema Gate]
    B --> C[Causal Preprocessing]
    C --> D[Regime Detection]
    D --> E[Feature Engineering]
    E --> F[Anomaly Baseline]
    F --> G[ML Models]
    G --> H[LightGBM PHM]
    G --> I[TCN-BiLSTM]
    H --> J[Stack Blender]
    I --> J
    J --> K[Conformal Prediction]
    K --> L[FSM Triage Agent]
    L --> M{Tier}
    M -->|S0| N[Log Only]
    M -->|S1| O[2x Polling]
    M -->|S2| P[Work Order]
    M -->|S3| Q[Critical WO]
    M -->|S4| R[HITL Queue]
    P --> S[CMMS]
    Q --> S
    R --> S
    
    T[Drift Monitor] --> U{Trigger}
    U -->|Yes| V[Retrain]
    V --> W[Shadow Validation]
    W --> X{Better?}
    X -->|Yes| Y[Hot Swap]
    X -->|No| Z[Reject]
```

## Quick Start

### Run the simulated triage replay on Windows

From the `aero-pulse` folder, with `uv` installed, generate the demo artifacts:

```powershell
uv run --no-project --python 3.11 --with numpy --with pandas --with scipy --with scikit-learn --with lightgbm --with polars --with pydantic --with structlog --with requests python .\PROOF_OF_CONCEPT.py
```

Then start the dashboard:

```powershell
uv run --no-project --python 3.11 --with "numpy<2" --with "pyarrow<26" --with streamlit --with pandas --with plotly streamlit run .\src\aeropulse\dashboard\app.py
```

Open [localhost:8501](http://localhost:8501). The **Overview** links to four
views: **Fleet replay**, **Maintenance**, **Model evaluation**, and
**Inspection evidence**. Open **Fleet replay** and choose an engine. Press
**Replay from start** or move the cycle slider manually. Playback updates the
sensor readings, saved forecast, and triage decision together. It pauses at
each new work order or review item. Use **Next work order or review** to jump
straight to the next event. Playback reads saved demo outputs and requires
no model training.

S2 and S3 can generate work orders. S4 adds an item to the human review queue.
To see that path, select **TF-010**, move the slider to cycle **121**, then
press **Play replay**. The simulated sensor outage triggers human review at
cycle **122**.

Expand **Sensor drift** below the replay to see which readings have shifted.
The panel compares up to 30 cycles with the same ages on the reference
engines. A sensor needs at least 20 matched readings to be scored. To flag a
sensor, PSI must reach 0.20 and exceed the observed variation among reference
engines. Three flagged sensors raise a drift alert.
This is a monitoring signal from simulated data.

Use **Download decision report** to save a JSON snapshot for the selected
engine and cycle. It includes the forecast, triage inputs and reason, sensor
drift results, and the work orders or reviews recorded through that cycle.
Pause playback before downloading a snapshot.

### Benchmark on NASA C-MAPSS

To run the benchmark without local training, use the **NASA C-MAPSS benchmark**
workflow in GitHub Actions. It downloads and verifies the archive on the
GitHub-hosted runners. The run summaries show the scores, and the
`fd001-benchmark` through `fd004-benchmark` artifacts contain the individual reports.
Copy the JSON files into your local `reports/` directory to view the scores
in Streamlit.

Download [CMAPSSData.zip](https://zenodo.org/records/15346912) from the NASA
Prognostics Center of Excellence archive. Extract `train_FD001.txt`,
`test_FD001.txt`, and `RUL_FD001.txt` into `data/raw/`. From the project folder:

```powershell
uv run --python 3.11 --script .\benchmark_fd001.py
```

For FD002, FD003, or FD004, extract the matching three files into the same
directory and pass `--subset FD002`, `--subset FD003`, or `--subset FD004`.
FD002 and FD004 also compare global PHM against a regime-aware version. The
regime-aware model fits six operating clusters and estimates sensor scaling
using only the fitting engines. It uses the same model settings and splits as
the global PHM baseline.

For FD001, the benchmark fits an age-only baseline, Ridge, and LightGBM on 75 training
engines. It reserves 25 other training engines to calibrate intervals, using one
simulated truncation point per calibration engine. The official test set is
scored once per engine at its final recorded cycle, against the supplied
uncapped remaining life. Sensor features use only present and past readings.
The benchmark reports RMSE, MAE, NASA score, and observed coverage. Coverage is
measured on the test set and can differ from the nominal 90%.

Results and input file hashes are saved to the corresponding JSON file under `reports/`. The
**Model evaluation → NASA C-MAPSS** view compares the measured scores with the poster
targets. The separate **FD001 hybrid** view compares LightGBM, a TCN-BiLSTM
sequence model, and a Ridge stack on the same engine split.

### Hosted FD001 hybrid benchmark

The **NASA FD001 hybrid benchmark** workflow trains both base models on 60
engines, fits the Ridge stack on endpoints from 15 other engines, and
calibrates each model's intervals using 25 separate engines. All models are
scored once per engine on the 100 official FD001 test engines.

The sequence model sees at most 30 readings up to the forecast cycle.
The dashboard reads the resulting `reports/fd001-hybrid.json` without any
training. Compare the three rows within this report; the four-subset benchmark
uses a different fitting split. FD002–FD004 still need hybrid evaluation.

| Model | RMSE (cycles) ↓ | NASA score ↓ | Late forecasts | Observed coverage |
|---|---:|---:|---:|---:|
| LightGBM | 19.37 | 827.15 | 54% | 97% |
| TCN-BiLSTM | 15.39 | 424.12 | 54% | 97% |
| Hybrid (Ridge stack) | 16.41 | 370.79 | 52% | 97% |

In the [hosted run](https://github.com/VaibhavBhagat665/aero-pulse/actions/runs/48852499729),
the Ridge stack had the lowest NASA score and the standalone TCN-BiLSTM had
the lowest RMSE. Both missed the poster targets of 13 cycles RMSE and a NASA
score of 300.

This view also includes an **offline promotion check** against standard LightGBM.
A challenger must lower the NASA score by more than 3%, avoid increasing the
share of late forecasts, and match or improve observed interval coverage.
These checks use the same held-out engines for both models and require separate
validation before any deployment.

| Model | RMSE (cycles) | MAE (cycles) | NASA score | Late forecasts | Observed coverage | Mean interval width (cycles) |
|---|---:|---:|---:|---:|---:|---:|
| Age baseline | 37.78 | 28.32 | 25,970.41 | 47% | 92% | 108.22 |
| Ridge | 22.03 | 17.11 | 1,560.78 | 57% | 93% | 83.45 |
| LightGBM | 20.24 | 14.51 | 1,315.36 | 55% | 96% | 87.71 |
| LightGBM (PHM) | 19.69 | 14.40 | 884.84 | 53% | 97% | 83.90 |

The PHM variant uses an asymmetric training loss and gives more weight to
cycles near failure. In the
[hosted run](https://github.com/VaibhavBhagat665/aero-pulse/actions/runs/48834181793),
it reduced NASA score from 1,315.36 to 884.84. A forecast is late when it
overestimates remaining engine life. The best model still missed the poster
targets of RMSE ≤ 13 cycles and NASA score ≤ 300.

**FD002 results** ([hosted run](https://github.com/VaibhavBhagat665/aero-pulse/actions/runs/48836015717))

| Model | RMSE (cycles) | NASA score | Late forecasts | Observed coverage |
|---|---:|---:|---:|---:|
| Age baseline | 41.04 | 114,221.07 | 40.5% | 90.0% |
| Ridge | 31.27 | 14,924.83 | 48.3% | 86.1% |
| LightGBM | 27.91 | 9,349.90 | 42.1% | 86.5% |
| LightGBM (PHM) | 30.40 | 17,524.14 | 38.6% | 84.9% |
| LightGBM (PHM, regime-aware) | 29.55 | 15,905.23 | 36.7% | 85.3% |

Normalizing by operating regime improved the PHM variant on both error
metrics. Standard LightGBM still had the lowest RMSE and NASA score, and no
variant reached the poster targets of RMSE ≤ 18 cycles and NASA score ≤ 1,800.

### Prerequisites

- Python 3.11+
- Git
- 8GB RAM minimum
- Windows/Linux/macOS

### Installation

```bash
# Clone repository
git clone <repo-url>
cd aeropulse

# Install uv (Python package manager)
# Windows (PowerShell):
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux/macOS:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup environment and install dependencies
make setup

# Or manually:
uv sync
uv pip install -e ".[dev]"
```

### Download Data

```bash
make data
# Or: aeropulse data download
# Or: aeropulse data validate
```

### Train Models

```bash
# Fast profile (~10 min)
make smoke

# Full training (~2-4 hours)
make train

# Evaluate all subsets
make evaluate
```

### Demo (One Command)

```bash
make demo
```

This launches:
- MLflow UI at http://localhost:5000
- API at http://localhost:8000
- Dashboard at http://localhost:8501
- Telemetry replay engine

Press Ctrl+C or run `make stop` to shutdown.

## Results

The table shows the lowest NASA score measured for each subset, with the RMSE
and coverage of that same model. Each row uses the official test engines.

| Subset | Test engines | Model | RMSE (cycles) | NASA score | Observed coverage |
|---|---:|---|---:|---:|---:|
| FD001 | 100 | LightGBM (PHM) | 19.69 | 884.84 | 97.0% |
| FD002 | 259 | LightGBM | 27.91 | 9,349.90 | 86.5% |
| FD003 | 100 | LightGBM (PHM) | 19.60 | 747.14 | 100.0% |
| FD004 | 248 | LightGBM | 29.08 | 5,737.07 | 85.5% |

The FD003 PHM intervals averaged 146.55 cycles wide, so 100% observed coverage
came with considerable uncertainty. On FD004, adding regime normalization to
PHM lowered NASA score from 9,602.17 to 6,789.36. Standard LightGBM retained
the lowest NASA score on that subset. No subset met both poster error targets.

See [the hosted matrix run](https://github.com/VaibhavBhagat665/aero-pulse/actions/runs/48837949886)
and the JSON reports in [reports/](reports/) for per-model results.

### FD004 sensor evidence

Open **Inspection evidence** and choose an FD004 test engine under
**Sensor evidence for inspection**. The saved report explains standard
LightGBM's final recorded forecast for all 248 test engines in the
[hosted FD004 run](https://github.com/VaibhavBhagat665/aero-pulse/actions/runs/48845588057).
It groups the
model's TreeSHAP contributions by sensor and ranks the top three by
total magnitude. Two signals from one mapped component support an inspection
clue. Signals from both mapped groups show mixed evidence. These clues
describe the model's forecast and have no per-engine fault diagnosis validation.

## Project Structure

```
aeropulse/
├── src/aeropulse/           # Main package
│   ├── cli.py               # CLI interface
│   ├── io/                  # Data ingestion
│   ├── features/            # Feature engineering
│   ├── anomaly/             # Anomaly detection
│   ├── models/              # ML models
│   ├── triage/              # FSM agent & work orders
│   ├── mlops/               # MLOps pipeline
│   ├── serving/             # API & runtime
│   └── dashboard/           # Streamlit UI
├── tests/                   # Test suite
├── configs/                 # YAML configurations
├── scripts/                 # Utility scripts
├── reports/                 # Results & figures
└── docs/                    # Documentation
```

## Key Features

### 1. Causal Feature Engineering
- Zero future leakage (proven by test suite)
- Trailing-window Savitzky-Golay smoothing
- Regime-aware normalization (K=6 for multi-regime datasets)
- 140+ engineered features with rolling statistics

### 2. Hybrid ML Stack
- **LightGBM**: Custom PHM asymmetric loss, <2ms inference
- **TCN-BiLSTM**: Deep temporal model with attention
- **Stacking**: Optimized blender on out-of-fold predictions

### 3. Uncertainty Quantification
- Regime-stratified split conformal prediction
- Locally-adaptive intervals
- Asymmetric lower/upper quantiles
- Target 90% coverage

### 4. Deterministic FSM Triage
- 5-state machine (S0: Healthy → S4: Exception)
- Persistence logic with hysteresis (no chatter)
- SHAP-based fault isolation (HPC vs Fan)
- ISO-13374/MIMOSA-aligned work orders

### 5. Closed-Loop MLOps
- Drift detection (PSI, KS test on age-matched data)
- Automated retraining triggers
- Shadow validation with promotion criteria
- Hot-swap without downtime
- Champion/challenger registry with MLflow

## Commands

```bash
make setup          # Install dependencies
make data           # Download & validate C-MAPSS data
make test           # Run test suite
make smoke          # Quick smoke test (~5 min)
make train          # Full training pipeline
make evaluate       # Generate evaluation reports
make backtest       # Cost model analysis
make serve          # Start API server
make demo           # Launch full demo
make stop           # Stop all services
make audit          # Static leakage scan
make all            # Complete build
```

## Testing

```bash
# Unit tests
pytest tests/

# With coverage
pytest --cov=aeropulse --cov-report=html

# Specific test categories
pytest tests/test_causality.py    # Causality verification
pytest tests/test_fsm.py          # FSM property tests
pytest tests/test_parity.py       # Batch/stream parity
```

## Documentation

- `docs/ARCHITECTURE.md` - System architecture and design
- `docs/DEMO.md` - 3-minute demo walkthrough
- `docs/FSM_SPEC.md` - FSM state machine specification
- `docs/CLAIM_AUDIT.md` - Poster claim verification
- `reports/RESULTS.md` - Detailed evaluation results
- `reports/poster_numbers.md` - Measured vs target comparison

## License

MIT License. See `THIRD_PARTY_LICENSES.md` for dependencies.

## Citation

```bibtex
@misc{aeropulse2024,
  title={AERO-PULSE: Regime-Aware Hybrid RUL Prognostics with Closed-Loop MLOps},
  author={Team WorthyBin},
  year={2024},
  note={TELIPORT S4 - Case Study 01}
}
```

## Acknowledgments

- NASA PCoE for the C-MAPSS dataset
- Open-source ML community

---

**Status**: 🚧 Under active development

Built with ❤️ for predictive maintenance
