"""LightGBM wrapper with PHM loss support."""

import lightgbm as lgb
import numpy as np
import structlog
from typing import Any, Dict, Optional, Tuple

from aeropulse.models.phm_loss import (
    phm_objective,
    phm_eval_function,
    compute_sample_weights,
)

logger = structlog.get_logger()


class PHMLightGBM:
    """LightGBM regressor with PHM asymmetric loss."""

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        n_estimators: int = 2000,
        early_stopping_rounds: int = 100,
        sample_weight_gamma: float = 2,
        grad_hess_scale: float = 50,
        verbose: int = -1,
    ):
        """Initialize PHM LightGBM.

        Args:
            params: LightGBM parameters (will override defaults)
            n_estimators: Maximum number of boosting rounds
            early_stopping_rounds: Early stopping patience
            sample_weight_gamma: Sample weight gamma parameter
            grad_hess_scale: Gradient/hessian scaling factor
            verbose: Verbosity level
        """
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.sample_weight_gamma = sample_weight_gamma
        self.grad_hess_scale = grad_hess_scale
        self.verbose = verbose

        # Default parameters (optimized for performance)
        self.params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "feature_fraction": 0.5,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "min_child_samples": 50,
            "max_bin": 255,
            "lambda_l2": 0.1,
            "min_sum_hessian_in_leaf": 0.001,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 0,  # Use all available CPU cores
            "verbose": verbose,
        }

        # Override with user params
        if params:
            self.params.update(params)

        self.booster: Optional[lgb.Booster] = None
        self.base_score: float = 0.0
        self.feature_names: Optional[list] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[list] = None,
    ) -> "PHMLightGBM":
        """Fit LightGBM with PHM loss.

        Args:
            X_train: Training features
            y_train: Training target (RUL)
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            feature_names: Feature names (optional)

        Returns:
            self
        """
        logger.info(f"Training PHM LightGBM: {X_train.shape[0]} samples, {X_train.shape[1]} features")

        # Store base score (mean of y) for custom objective
        self.base_score = y_train.mean()
        self.feature_names = feature_names

        # Compute sample weights
        sample_weights = compute_sample_weights(y_train, gamma=self.sample_weight_gamma)

        # Create datasets
        train_data = lgb.Dataset(
            X_train,
            label=y_train,
            weight=sample_weights,
            feature_name=feature_names,
            init_score=np.full(len(y_train), self.base_score),
        )

        valid_sets = [train_data]
        valid_names = ["train"]

        if X_val is not None and y_val is not None:
            val_weights = compute_sample_weights(y_val, gamma=self.sample_weight_gamma)
            val_data = lgb.Dataset(
                X_val,
                label=y_val,
                weight=val_weights,
                reference=train_data,
                init_score=np.full(len(y_val), self.base_score),
            )
            valid_sets.append(val_data)
            valid_names.append("valid")

        # Define objective with frozen parameters
        def objective(y_pred, dtrain):
            return phm_objective(
                y_pred,
                dtrain,
                sample_weight_gamma=self.sample_weight_gamma,
                grad_hess_scale=self.grad_hess_scale,
            )

        # Train
        callbacks = [
            lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0 if self.verbose < 0 else 50),
        ]

        self.booster = lgb.train(
            self.params,
            train_data,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            fobj=objective,
            feval=phm_eval_function,
            callbacks=callbacks,
        )

        logger.info(f"Training complete. Best iteration: {self.booster.best_iteration}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict RUL.

        Args:
            X: Features

        Returns:
            Predicted RUL values
        """
        if self.booster is None:
            raise ValueError("Model not fitted. Call fit() first.")

        raw_pred = self.booster.predict(X, num_iteration=self.booster.best_iteration)
        # Add back base score (custom objective doesn't include it)
        return raw_pred + self.base_score

    def save(self, path: str) -> None:
        """Save model to file.

        Args:
            path: Output path
        """
        if self.booster is None:
            raise ValueError("Model not fitted")

        self.booster.save_model(path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str) -> "PHMLightGBM":
        """Load model from file.

        Args:
            path: Model path

        Returns:
            self
        """
        self.booster = lgb.Booster(model_file=path)
        logger.info(f"Model loaded from {path}")
        return self
