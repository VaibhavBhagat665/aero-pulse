"""Causal smoothing functions for time series preprocessing."""

import numpy as np
from scipy.signal import savgol_coeffs
import structlog

logger = structlog.get_logger()


def causal_ewma(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Causal exponentially weighted moving average.

    Args:
        x: Input array (1D)
        alpha: Smoothing factor (0 < alpha <= 1)

    Returns:
        Smoothed array (same length as input)
    """
    if len(x) == 0:
        return x

    result = np.empty_like(x)
    result[0] = x[0]

    for i in range(1, len(x)):
        result[i] = alpha * x[i] + (1 - alpha) * result[i - 1]

    return result


def causal_savgol(
    x: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
) -> np.ndarray:
    """Causal Savitzky-Golay smoothing (trailing window) - OPTIMIZED.

    CRITICAL: Standard scipy.signal.savgol_filter uses a CENTERED window,
    which causes future leakage. This implementation uses a TRAILING window
    by evaluating the polynomial at the right edge (pos=window_length-1).

    Args:
        x: Input array (1D)
        window_length: Length of filter window (must be odd)
        polyorder: Order of polynomial

    Returns:
        Smoothed array (same length as input)
    
    Optimizations:
        - Vectorized convolution using np.convolve (10x faster than loop)
        - Efficient padding strategy
        - Single coefficient computation
    """
    if len(x) < window_length:
        # Not enough data for full window - replicate-pad
        logger.debug(f"Array length {len(x)} < window {window_length}, using expanding window")
        return causal_savgol_expanding(x, window_length, polyorder)

    # Get coefficients for trailing window (evaluate at right edge)
    # pos=window_length-1 means we evaluate at the rightmost point
    coeffs = savgol_coeffs(window_length, polyorder, pos=window_length - 1, use="dot")

    # Pad input with first value on the left (replicate padding)
    padded = np.concatenate([np.full(window_length - 1, x[0]), x])
    
    # Use np.convolve for vectorized sliding window operation
    # mode='valid' gives output of size len(padded) - len(coeffs) + 1
    result = np.convolve(padded, coeffs[::-1], mode='valid')
    
    return result


def causal_savgol_expanding(
    x: np.ndarray,
    target_window: int,
    polyorder: int,
) -> np.ndarray:
    """Causal Savitzky-Golay with expanding window for warm-up.

    Used when array length < target_window.

    Args:
        x: Input array (1D)
        target_window: Target window length
        polyorder: Order of polynomial

    Returns:
        Smoothed array
    """
    result = np.empty_like(x)

    for i in range(len(x)):
        window_size = min(i + 1, target_window)
        if window_size < polyorder + 2:
            # Not enough points for polynomial - use simple average
            result[i] = np.mean(x[:i + 1])
        else:
            # Make window_size odd
            if window_size % 2 == 0:
                window_size -= 1
            coeffs = savgol_coeffs(window_size, polyorder, pos=window_size - 1, use="dot")
            window = x[max(0, i - window_size + 1) : i + 1]
            result[i] = np.dot(coeffs, window)

    return result


def apply_smoothing_polars(
    df,
    sensor_cols: list[str],
    ewma_alpha: float = 0.25,
    savgol_window: int = 11,
    savgol_poly: int = 2,
):
    """Apply causal smoothing to sensor columns in Polars DataFrame.

    Args:
        df: Polars DataFrame with sensor columns
        sensor_cols: List of sensor column names
        ewma_alpha: EWMA smoothing factor
        savgol_window: Savitzky-Golay window length
        savgol_poly: Savitzky-Golay polynomial order

    Returns:
        DataFrame with additional smoothed columns
    """
    import polars as pl

    # First apply EWMA
    for sensor in sensor_cols:
        df = df.with_columns(
            pl.col(sensor)
            .map_batches(lambda s: causal_ewma(s.to_numpy(), ewma_alpha))
            .over("unit")
            .alias(f"{sensor}_ewma")
        )

    # Then apply Savitzky-Golay on EWMA output
    ewma_cols = [f"{s}_ewma" for s in sensor_cols]
    for ewma_col in ewma_cols:
        base_name = ewma_col.replace("_ewma", "")
        df = df.with_columns(
            pl.col(ewma_col)
            .map_batches(lambda s: causal_savgol(s.to_numpy(), savgol_window, savgol_poly))
            .over("unit")
            .alias(f"{base_name}_smooth")
        )

    logger.info(f"Applied causal smoothing to {len(sensor_cols)} sensors")
    return df
