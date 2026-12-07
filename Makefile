.PHONY: setup data test smoke train evaluate backtest serve demo stop audit all clean

setup:
	@echo "Setting up AERO-PULSE environment..."
	uv sync
	uv pip install -e ".[dev]"
	@echo "Setup complete!"

data:
	@echo "Downloading and validating C-MAPSS data..."
	aeropulse data download
	aeropulse data validate

test:
	@echo "Running test suite..."
	pytest tests/ -v

smoke:
	@echo "Running smoke test (fast profile)..."
	aeropulse train --subset FD001 --fast
	aeropulse evaluate --subset FD001
	@echo "Smoke test complete!"

train:
	@echo "Training models on all subsets..."
	aeropulse train --subset FD001
	aeropulse train --subset FD002
	aeropulse train --subset FD003
	aeropulse train --subset FD004

evaluate:
	@echo "Evaluating all models..."
	aeropulse evaluate
	aeropulse report

backtest:
	@echo "Running cost model backtest..."
	aeropulse backtest

serve:
	@echo "Starting API server..."
	uvicorn aeropulse.serving.api:app --host 0.0.0.0 --port 8000

demo:
	@echo "Launching AERO-PULSE demo..."
	@echo "Starting MLflow UI on port 5000..."
	Start-Process -NoNewWindow -FilePath "mlflow" -ArgumentList "ui","--backend-store-uri","sqlite:///mlflow.db","--port","5000" -RedirectStandardOutput logs/mlflow.log -RedirectStandardError logs/mlflow_err.log
	timeout /t 3 /nobreak
	@echo "Starting API server on port 8000..."
	Start-Process -NoNewWindow -FilePath "uvicorn" -ArgumentList "aeropulse.serving.api:app","--host","0.0.0.0","--port","8000" -RedirectStandardOutput logs/api.log -RedirectStandardError logs/api_err.log
	timeout /t 3 /nobreak
	@echo "Starting dashboard on port 8501..."
	Start-Process -NoNewWindow -FilePath "streamlit" -ArgumentList "run","src/aeropulse/dashboard/app.py","--server.port","8501" -RedirectStandardOutput logs/dashboard.log -RedirectStandardError logs/dashboard_err.log
	timeout /t 3 /nobreak
	@echo "Starting replay engine..."
	Start-Process -NoNewWindow -FilePath "aeropulse" -ArgumentList "replay","--speed","20" -RedirectStandardOutput logs/replay.log -RedirectStandardError logs/replay_err.log
	@echo ""
	@echo "Demo launched! Access:"
	@echo "  - MLflow UI: http://localhost:5000"
	@echo "  - API: http://localhost:8000/docs"
	@echo "  - Dashboard: http://localhost:8501"
	@echo ""
	@echo "Run 'make stop' to shutdown all services"

stop:
	@echo "Stopping all AERO-PULSE services..."
	-taskkill /F /IM mlflow.exe 2>nul
	-taskkill /F /IM uvicorn.exe 2>nul
	-taskkill /F /IM streamlit.exe 2>nul
	-Get-Process | Where-Object {$_.ProcessName -like "*aeropulse*"} | Stop-Process -Force
	@echo "All services stopped"

audit:
	@echo "Running leakage audit..."
	python scripts/audit_leakage.py

all: setup data train evaluate backtest
	@echo "Complete build finished!"

clean:
	@echo "Cleaning generated files..."
	rm -rf data/ models/ mlruns/ logs/ outbox/ reports/*.json reports/figures/
	rm -rf .pytest_cache/ .coverage htmlcov/ .mypy_cache/ .ruff_cache/
	rm -f mlflow.db* aeropulse_cmms.db* *.log
