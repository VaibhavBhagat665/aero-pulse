"""Model stacking and blending."""

import numpy as np
import structlog
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from typing import List, Tuple

from aeropulse.models.phm_loss import phm_score

logger = structlog.get_logger()


class ModelStacker:
    """Stack multiple models with optimized blending."""

    def __init__(self, method: str = "ridge"):
        """Initialize stacker.

        Args:
            method: "ridge" or "phm_optimized"
        """
        self.method = method
        self.weights: np.ndarray = None
        self.intercept: float = 0.0

    def fit(
        self,
        predictions: List[np.ndarray],
        y_true: np.ndarray,
    ) -> "ModelStacker":
        """Fit blending weights on OOF predictions.

        Args:
            predictions: List of model predictions (each shape: (n_samples,))
            y_true: True labels

        Returns:
            self
        """
        X = np.column_stack(predictions)
        
        if self.method == "ridge":
            self._fit_ridge(X, y_true)
        elif self.method == "phm_optimized":
            self._fit_phm_optimized(X, y_true)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        logger.info(f"Stacker fitted ({self.method}): weights={self.weights}, intercept={self.intercept:.4f}")
        return self

    def _fit_ridge(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit Ridge regression with positive weights.

        Args:
            X: Stacked predictions (n_samples, n_models)
            y: True labels
        """
        ridge = Ridge(alpha=1.0, positive=True)
        ridge.fit(X, y)
        
        self.weights = ridge.coef_
        self.intercept = ridge.intercept_
        
        # Normalize weights to sum to 1
        self.weights = self.weights / self.weights.sum()
        self.intercept = 0.0

    def _fit_phm_optimized(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit weights by minimizing PHM loss.

        Args:
            X: Stacked predictions (n_samples, n_models)
            y: True labels
        """
        n_models = X.shape[1]
        
        def objective(params):
            weights = params[:n_models]
            intercept = params[n_models]
            
            y_pred = X @ weights + intercept
            score = phm_score(y, y_pred)
            return score
        
        # Initial guess: equal weights
        x0 = np.ones(n_models + 1)
        x0[:n_models] = 1.0 / n_models
        x0[n_models] = 0.0
        
        # Bounds: weights >= 0, sum to 1
        bounds = [(0, 1)] * n_models + [(-10, 10)]
        
        # Constraint: weights sum to 1
        constraints = {
            "type": "eq",
            "fun": lambda x: x[:n_models].sum() - 1,
        }
        
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        
        self.weights = result.x[:n_models]
        self.intercept = result.x[n_models]

    def predict(self, predictions: List[np.ndarray]) -> np.ndarray:
        """Predict using blended ensemble.

        Args:
            predictions: List of model predictions

        Returns:
            Blended predictions
        """
        if self.weights is None:
            raise ValueError("Stacker not fitted. Call fit() first.")
        
        X = np.column_stack(predictions)
        return X @ self.weights + self.intercept

    def get_weights(self) -> Tuple[np.ndarray, float]:
        """Get learned weights and intercept.

        Returns:
            (weights, intercept)
        """
        return self.weights, self.intercept


def compare_stackers(
    predictions: List[np.ndarray],
    y_true: np.ndarray,
    methods: List[str] = ["ridge", "phm_optimized"],
) -> dict:
    """Compare different stacking methods.

    Args:
        predictions: List of model predictions
        y_true: True labels
        methods: List of methods to compare

    Returns:
        Dict with method -> (stacker, score)
    """
    results = {}
    
    for method in methods:
        stacker = ModelStacker(method=method)
        stacker.fit(predictions, y_true)
        
        y_pred = stacker.predict(predictions)
        score = phm_score(y_true, y_pred)
        
        results[method] = (stacker, score)
        logger.info(f"{method}: PHM score={score:.2f}, weights={stacker.weights}")
    
    # Return best
    best_method = min(results.keys(), key=lambda m: results[m][1])
    logger.info(f"Best method: {best_method}")
    
    return results
