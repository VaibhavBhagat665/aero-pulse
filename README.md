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
uv run --no-project --python 3.11 --with streamlit --with pandas --with plotly streamlit run .\src\aeropulse\dashboard\app.py
```

Open [localhost:8501](http://localhost:8501), choose an engine, and move the
cycle slider. The replay shows sensor readings, saved forecasts, and the reason
for each triage decision. S2 and S3 can generate work orders. S4 adds an item to
the human review queue. This demo uses simulated data and saved local artifacts.
TF-010 includes an intentionally simulated sensor outage at cycles 120–122 so
you can see the human review path separately from preventive and critical work.

### Benchmark on NASA C-MAPSS

To run the benchmark without local training, use the **NASA C-MAPSS benchmark**
workflow in GitHub Actions. It downloads and verifies the archive on the
GitHub-hosted runners. The run summaries show the scores, and the
`fd001-benchmark` and `fd002-benchmark` artifacts contain the individual reports.
Copy the JSON files into your local `reports/` directory to view the scores
in Streamlit.

Download [CMAPSSData.zip](https://zenodo.org/records/15346912) from the NASA
Prognostics Center of Excellence archive. Extract `train_FD001.txt`,
`test_FD001.txt`, and `RUL_FD001.txt` into `data/raw/`. From the project folder:

```powershell
uv run --python 3.11 --script .\benchmark_fd001.py
```

For FD002, extract the matching `*_FD002.txt` files into the same directory
and add `--subset FD002` to the command. The FD002 comparison uses 195 fitting
engines, 65 calibration engines, and 259 official test engines. Its regime-aware
model fits six operating clusters and estimates sensor scaling using only
the fitting engines. It uses the same model settings and splits as the global
PHM baseline.

For FD001, the benchmark fits an age-only baseline, Ridge, and LightGBM on 75 training
engines. It reserves 25 other training engines to calibrate intervals, using one
simulated truncation point per calibration engine. The official test set is
scored once per engine at its final recorded cycle, against the supplied
uncapped remaining life. Sensor features use only present and past readings.
The benchmark reports RMSE, MAE, NASA score, and observed coverage. Coverage is
measured on the test set and can differ from the nominal 90%.

Results and input file hashes are saved to `reports/fd001.json`. The
dashboard's **NASA benchmark** tab compares the measured scores with the poster
targets. The hybrid ensemble and FD003–FD004 require separate evaluation.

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

Performance on NASA C-MAPSS test sets:

| Subset | RMSE | MAE | S_NASA | Coverage | Late Rate | Features |
|--------|------|-----|--------|----------|-----------|----------|
| FD001  | TBD  | TBD | TBD    | TBD      | TBD       | 140+     |
| FD002  | TBD  | TBD | TBD    | TBD      | TBD       | 140+     |
| FD003  | TBD  | TBD | TBD    | TBD      | TBD       | 140+     |
| FD004  | TBD  | TBD | TBD    | TBD      | TBD       | 140+     |

*Note: Results will be populated from `reports/results.json` after training*

See `reports/RESULTS.md` for detailed analysis.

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
