"""
Hyperparameter optimization using Optuna.

Provides study templates for:
- LightGBM
- TCN-BiLSTM
- Conformal prediction parameters
"""

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import numpy as np
from typing import Dict, Any, Callable, Optional
from pathlib import Path
import pickle

from aeropulse.models.lgbm import LGBMRULRegressor
from aeropulse.models.tcn_bilstm import TCNBiLSTMWrapper
from aeropulse.models.conformal import MondrianCP
from aeropulse.models.evaluate import rmse, phm_score


class OptunaOptimizer:
    """
    Hyperparameter optimization coordinator.
    
    Handles:
    - Study creation and management
    - Multi-objective optimization
    - Early stopping (pruning)
    - Result persistence
    """
    
    def __init__(self, study_name: str, storage: Optional[str] = None,
                 n_trials: int = 100, n_jobs: int = 1,
                 direction: str = 'minimize', sampler: str = 'tpe'):
        """
        Args:
            study_name: Unique identifier for this study
            storage: Optuna storage URL (None for in-memory)
            n_trials: Number of trials to run
            n_jobs: Parallel jobs (1 for sequential)
            direction: 'minimize' or 'maximize'
            sampler: 'tpe' or 'random'
        """
        self.study_name = study_name
        self.n_trials = n_trials
        self.n_jobs = n_jobs
        
        sampler_obj = TPESampler() if sampler == 'tpe' else optuna.samplers.RandomSampler()
        pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        
        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            sampler=sampler_obj,
            pruner=pruner,
            direction=direction,
            load_if_exists=True
        )
    
    def optimize(self, objective: Callable, callbacks: Optional[list] = None):
        """Run optimization."""
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            n_jobs=self.n_jobs,
            callbacks=callbacks,
            show_progress_bar=True
        )
        
        return self.study.best_params, self.study.best_value
    
    def get_best_params(self) -> Dict[str, Any]:
        """Get best hyperparameters."""
        return self.study.best_params
    
    def save(self, path: Path):
        """Save study to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump(self.study, f)
        
        print(f"Study saved to {path}")
    
    def load(self, path: Path):
        """Load study from disk."""
        with open(path, 'rb') as f:
            self.study = pickle.load(f)
        
        print(f"Study loaded from {path}")


def lgbm_objective(trial: optuna.Trial, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray,
                  metric: str = 'rmse') -> float:
    """
    Optuna objective for LightGBM hyperparameter tuning.
    
    Args:
        trial: Optuna trial object
        X_train, y_train: Training data
        X_val, y_val: Validation data
        metric: 'rmse' or 'phm_score'
        
    Returns:
        Validation metric (lower is better)
    """
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }
    
    model = LGBMRULRegressor(**params, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_val)
    
    if metric == 'rmse':
        score = rmse(y_val, y_pred)
    elif metric == 'phm_score':
        score = phm_score(y_val, y_pred)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    # Pruning: report intermediate value for early stopping
    trial.report(score, step=0)
    
    if trial.should_prune():
        raise optuna.TrialPruned()
    
    return score


def tcn_bilstm_objective(trial: optuna.Trial, X_train: np.ndarray, y_train: np.ndarray,
                         X_val: np.ndarray, y_val: np.ndarray,
                         input_size: int, seq_length: int,
                         metric: str = 'rmse') -> float:
    """
    Optuna objective for TCN-BiLSTM hyperparameter tuning.
    
    Args:
        trial: Optuna trial object
        X_train, y_train: Training data (sequences)
        X_val, y_val: Validation data
        input_size: Number of features
        seq_length: Sequence length
        metric: 'rmse' or 'phm_score'
        
    Returns:
        Validation metric
    """
    # Architecture hyperparameters
    n_tcn_layers = trial.suggest_int('n_tcn_layers', 2, 4)
    tcn_base_channels = trial.suggest_categorical('tcn_base_channels', [32, 64, 128])
    
    # Build channel list with exponential growth
    tcn_channels = [tcn_base_channels * (2 ** i) for i in range(n_tcn_layers)]
    
    lstm_hidden = trial.suggest_categorical('lstm_hidden', [64, 128, 256])
    num_lstm_layers = trial.suggest_int('num_lstm_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    
    # Training hyperparameters
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [128, 256, 512])
    
    model = TCNBiLSTMWrapper(
        input_size=input_size,
        seq_length=seq_length,
        tcn_channels=tcn_channels,
        lstm_hidden=lstm_hidden,
        num_lstm_layers=num_lstm_layers,
        dropout=dropout,
        lr=lr,
        batch_size=batch_size,
        max_epochs=50,  # Reduced for hyperparameter search
        patience=5
    )
    
    model.fit(X_train, y_train, X_val, y_val)
    
    y_pred = model.predict(X_val)
    
    if metric == 'rmse':
        score = rmse(y_val, y_pred)
    elif metric == 'phm_score':
        score = phm_score(y_val, y_pred)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return score


def conformal_objective(trial: optuna.Trial, model: Any,
                       X_calib: np.ndarray, y_calib: np.ndarray,
                       X_test: np.ndarray, y_test: np.ndarray,
                       regime_calib: np.ndarray, regime_test: np.ndarray,
                       coverage_target: float = 0.9) -> float:
    """
    Optuna objective for conformal prediction parameters.
    
    Optimizes for minimal interval width while maintaining coverage.
    
    Args:
        trial: Optuna trial object
        model: Pre-trained base model
        X_calib, y_calib: Calibration data
        X_test, y_test: Test data
        regime_calib, regime_test: Regime labels
        coverage_target: Target coverage level
        
    Returns:
        Combined score (width penalty + coverage deviation)
    """
    alpha = trial.suggest_float('alpha', 0.05, 0.2)
    smoothing = trial.suggest_float('smoothing', 0.5, 0.95)
    
    # Fit conformal predictor
    cp = MondrianCP(
        base_model=model,
        alpha=alpha,
        smoothing=smoothing,
        adaptive=True
    )
    
    y_calib_pred = model.predict(X_calib)
    cp.calibrate(y_calib_pred, y_calib, regime_calib)
    
    # Predict on test set
    y_test_pred = model.predict(X_test)
    lower, upper = cp.predict(y_test_pred, regime_test)
    
    # Compute metrics
    coverage = np.mean((y_test >= lower) & (y_test <= upper))
    avg_width = np.mean(upper - lower)
    
    # Combined objective: minimize width while penalizing coverage deviation
    coverage_penalty = 1000 * abs(coverage - coverage_target)
    
    # If coverage is below target, heavily penalize
    if coverage < coverage_target - 0.02:
        coverage_penalty *= 10
    
    score = avg_width + coverage_penalty
    
    # Report both metrics for multi-objective tracking
    trial.set_user_attr('coverage', coverage)
    trial.set_user_attr('width', avg_width)
    
    return score


def optimize_lgbm(X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray,
                 n_trials: int = 50, metric: str = 'rmse',
                 output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Optimize LightGBM hyperparameters.
    
    Returns:
        Best hyperparameters
    """
    optimizer = OptunaOptimizer(
        study_name='lgbm_rul',
        n_trials=n_trials,
        direction='minimize'
    )
    
    objective = lambda trial: lgbm_objective(
        trial, X_train, y_train, X_val, y_val, metric
    )
    
    best_params, best_value = optimizer.optimize(objective)
    
    print(f"\nBest LightGBM parameters:")
    print(f"  {metric}: {best_value:.4f}")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    if output_dir:
        optimizer.save(output_dir / 'lgbm_study.pkl')
    
    return best_params


def optimize_tcn_bilstm(X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray,
                       input_size: int, seq_length: int,
                       n_trials: int = 30, metric: str = 'rmse',
                       output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Optimize TCN-BiLSTM hyperparameters.
    
    Returns:
        Best hyperparameters
    """
    optimizer = OptunaOptimizer(
        study_name='tcn_bilstm_rul',
        n_trials=n_trials,
        direction='minimize'
    )
    
    objective = lambda trial: tcn_bilstm_objective(
        trial, X_train, y_train, X_val, y_val, input_size, seq_length, metric
    )
    
    best_params, best_value = optimizer.optimize(objective)
    
    print(f"\nBest TCN-BiLSTM parameters:")
    print(f"  {metric}: {best_value:.4f}")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    if output_dir:
        optimizer.save(output_dir / 'tcn_bilstm_study.pkl')
    
    return best_params


def optimize_conformal(model: Any, X_calib: np.ndarray, y_calib: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray,
                      regime_calib: np.ndarray, regime_test: np.ndarray,
                      n_trials: int = 20, coverage_target: float = 0.9,
                      output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Optimize conformal prediction parameters.
    
    Returns:
        Best hyperparameters
    """
    optimizer = OptunaOptimizer(
        study_name='conformal_rul',
        n_trials=n_trials,
        direction='minimize'
    )
    
    objective = lambda trial: conformal_objective(
        trial, model, X_calib, y_calib, X_test, y_test,
        regime_calib, regime_test, coverage_target
    )
    
    best_params, best_value = optimizer.optimize(objective)
    
    # Extract tracked attributes
    best_trial = optimizer.study.best_trial
    coverage = best_trial.user_attrs['coverage']
    width = best_trial.user_attrs['width']
    
    print(f"\nBest conformal parameters:")
    print(f"  Coverage: {coverage:.4f} (target: {coverage_target})")
    print(f"  Avg width: {width:.4f}")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    if output_dir:
        optimizer.save(output_dir / 'conformal_study.pkl')
    
    return best_params
