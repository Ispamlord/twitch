import numpy as np


def smooth_scores(scores: list[float], window: int = 1) -> list[float]:
    """Centred edge-padded moving average, with unchanged sequence length."""
    if window < 1:
        raise ValueError("window must be positive")
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Scores must be finite and within [0, 1]")
    if not scores:
        return []
    padded = np.pad(values, ((window - 1) // 2, window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid").tolist()
