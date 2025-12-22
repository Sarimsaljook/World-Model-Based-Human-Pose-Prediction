from __future__ import annotations
import numpy as np


def exp_smooth(x: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    """
    Exponential smoothing over time.
    x: (T, J, C)
    """
    if x.shape[0] == 0:
        return x
    y = np.copy(x)
    for t in range(1, x.shape[0]):
        y[t] = alpha * y[t - 1] + (1.0 - alpha) * x[t]
    return y


def fill_short_gaps(pose: np.ndarray, visibility: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """
    Linearly interpolate short gaps where visibility is low.
    pose: (T, J, 3)
    visibility: (T, J)
    """
    out = pose.copy()
    T, J, _ = pose.shape
    vis = visibility

    for j in range(J):
        bad = vis[:, j] < 0.2
        t = 0
        while t < T:
            if not bad[t]:
                t += 1
                continue
            start = t
            while t < T and bad[t]:
                t += 1
            end = t  # first good after gap or T

            gap_len = end - start
            if gap_len <= max_gap and start > 0 and end < T:
                p0 = out[start - 1, j]
                p1 = out[end, j]
                for k in range(gap_len):
                    frac = (k + 1) / (gap_len + 1)
                    out[start + k, j] = (1 - frac) * p0 + frac * p1
    return out
