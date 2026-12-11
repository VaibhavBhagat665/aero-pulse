"""PHM asymmetric loss function for LightGBM."""

import numpy as np
import structlog
from typing import Tuple

logger = structlog.get_logger()


def phm_loss_function(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    early_alpha: float = 13,
    late_alpha: float = 10,
    clip_range: float = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """PHM asymmetric loss with gradients and hessians (optimized).

    Loss:
        d = y_pred - y_true
        L = exp(-d/13) - 1  if d < 0 (early prediction)
        L = exp(d/10) - 1   if d >= 0 (late prediction)

    Gradients:
        g = -exp(-d/13)/13  if d < 0
        g = exp(d/10)/10    if d >= 0

    Hessians:
        h = exp(-d/13)/169  if d < 0
        h = exp(d/10)/100   if d >= 0

    Args:
        y_pred: Predicted values
        y_true: True values (from dataset)
        early_alpha: Alpha for early predictions (denominator)
        late_alpha: Alpha for late predictions (denominator)
        clip_range: Clip d to [-clip_range, clip_range]

    Returns:
        Tuple of (gradients, hessians)
    
    Optimizations:
        - Vectorized operations (no loops)
        - Numerical stability with clipping
        - In-place operations where possible
    """
    # Compute residual (vectorized)
    d = y_pred - y_true

    # Clip to avoid numerical instability (exp overflow/underflow)
    d = np.clip(d, -clip_range, clip_range)

    # Precompute masks (vectorized boolean indexing)
    early_mask = d < 0
    
    # Compute exponentials once (cache for reuse)
    exp_early = np.exp(-d[early_mask] / early_alpha)
    exp_late = np.exp(d[~early_mask] / late_alpha)

    # Initialize arrays (pre-allocated)
    grad = np.empty_like(d)
    hess = np.empty_like(d)

    # Early predictions (d < 0) - vectorized
    grad[early_mask] = -exp_early / early_alpha
    hess[early_mask] = exp_early / (early_alpha ** 2)

    # Late predictions (d >= 0) - vectorized
    grad[~early_mask] = exp_late / late_alpha
    hess[~early_mask] = exp_late / (late_alpha ** 2)

    return grad, hess


def phm_objective(
    y_pred: np.ndarray,
    dtrain,
    sample_weight_gamma: float = 2,
    grad_hess_scale: float = 50,
    early_alpha: float = 13,
    late_alpha: float = 10,
    clip_range: float = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """LightGBM-compatible PHM objective function.

    CRITICAL: LightGBM does NOT automatically apply dataset weights
    with custom objectives. We must multiply gradients and hessians
    by the sample weights ourselves.

    Args:
        y_pred: Predicted values
        dtrain: LightGBM Dataset
        sample_weight_gamma: Gamma for sample weights
        grad_hess_scale: Scale factor for gradients/hessians
        early_alpha: Alpha for early predictions
        late_alpha: Alpha for late predictions
        clip_range: Clipping range

    Returns:
        Tuple of (gradients, hessians) with weights applied
    """
    y_true = dtrain.get_label()

    # Compute base gradients and hessians
    grad, hess = phm_loss_function(
        y_pred,
        y_true,
        early_alpha=early_alpha,
        late_alpha=late_alpha,
        clip_range=clip_range,
    )

    # Compute sample weights: w = 1 + gamma * exp(-RUL/25)
    weights = 1 + sample_weight_gamma * np.exp(-y_true / 25)

    # Apply weights (CRITICAL: LightGBM doesn't do this automatically)
    grad = grad * weights
    hess = hess * weights

    # Scale to help with tiny hessian issue
    grad = grad * grad_hess_scale
    hess = hess * grad_hess_scale

    return grad, hess


def phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute PHM score (sum of PHM losses) for evaluation.

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values

    Returns:
        PHM score (lower is better)
    """
    d = y_pred - y_true
    d = np.clip(d, -60, 60)

    # Compute PHM loss per sample
    losses = np.where(
        d < 0,
        np.exp(-d / 13) - 1,  # Early
        np.exp(d / 10) - 1,  # Late
    )

    return np.sum(losses)


def phm_eval_function(y_pred: np.ndarray, dtrain) -> Tuple[str, float, bool]:
    """LightGBM-compatible PHM evaluation function.

    Args:
        y_pred: Predicted values
        dtrain: LightGBM Dataset

    Returns:
        Tuple of (metric_name, metric_value, is_higher_better)
    """
    y_true = dtrain.get_label()
    score = phm_score(y_true, y_pred)
    return ("phm_score", score, False)  # Lower is better


def compute_sample_weights(rul: np.ndarray, gamma: float = 2) -> np.ndarray:
    """Compute sample weights based on RUL.

    w = 1 + gamma * exp(-RUL/25)

    Args:
        rul: RUL values
        gamma: Weight parameter

    Returns:
        Sample weights array
    """
    weights = 1 + gamma * np.exp(-rul / 25)
    return weights


# Test function for validation
def test_phm_loss():
    """Test PHM loss function with finite differences."""
    np.random.seed(42)

    y_true = np.array([50.0, 100.0, 20.0])
    y_pred = np.array([45.0, 110.0, 25.0])  # early, late, late

    grad, hess = phm_loss_function(y_pred, y_true)

    # Finite difference check
    epsilon = 1e-5
    for i in range(len(y_pred)):
        y_pred_plus = y_pred.copy()
        y_pred_plus[i] += epsilon

        # Compute loss manually
        d = y_pred[i] - y_true[i]
        loss = np.exp(-d / 13) - 1 if d < 0 else np.exp(d / 10) - 1

        d_plus = y_pred_plus[i] - y_true[i]
        loss_plus = np.exp(-d_plus / 13) - 1 if d_plus < 0 else np.exp(d_plus / 10) - 1

        fd_grad = (loss_plus - loss) / epsilon

        print(f"Sample {i}: analytical grad={grad[i]:.6f}, FD grad={fd_grad:.6f}, diff={abs(grad[i] - fd_grad):.6e}")
        assert abs(grad[i] - fd_grad) < 1e-3, f"Gradient mismatch for sample {i}"

    print("PHM loss gradient test passed!")


if __name__ == "__main__":
    test_phm_loss()
