"""Small vector helpers shared by the feature and hand-shape code."""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-9

#: Used where a distance cannot be measured (landmark not visible). Chosen to be
#: far outside any real threshold so rules read as "not near" rather than needing
#: NaN checks everywhere.
FAR = 9.0


def norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < EPS:
        return np.zeros_like(v, dtype=float)
    return v / n


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two vectors (0-180)."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < EPS or nb < EPS:
        return math.nan
    c = float(np.dot(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def joint_angle(a: np.ndarray, joint: np.ndarray, b: np.ndarray) -> float:
    """Interior angle at `joint` in the chain a-joint-b, in degrees."""
    return angle_between(a - joint, b - joint)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def ramp(x: float, lo: float, hi: float) -> float:
    """Linear 0->1 ramp: 0 at/below `lo`, 1 at/above `hi`.

    `lo > hi` gives a falling ramp, which is how "closer than X is better"
    conditions are written in the detectors.
    """
    if math.isnan(x):
        return 0.0
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return clamp((x - lo) / (hi - lo))


def band(x: float, lo: float, hi: float, soft: float = 0.15) -> float:
    """1 inside [lo, hi], falling to 0 over `soft` beyond each edge."""
    if math.isnan(x):
        return 0.0
    if x < lo:
        return ramp(x, lo - soft, lo)
    if x > hi:
        return ramp(x, hi + soft, hi)
    return 1.0


def median(values: list[float] | np.ndarray, default: float = 0.0) -> float:
    arr = np.asarray([v for v in np.asarray(values, dtype=float) if not math.isnan(v)])
    if arr.size == 0:
        return default
    return float(np.median(arr))


def percentile(values: list[float] | np.ndarray, q: float, default: float = 0.0) -> float:
    arr = np.asarray([v for v in np.asarray(values, dtype=float) if not math.isnan(v)])
    if arr.size == 0:
        return default
    return float(np.percentile(arr, q))


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that keeps the array length and handles edges."""
    if window <= 1 or x.size == 0:
        return np.asarray(x, dtype=float)
    window = min(window, x.size)
    kernel = np.ones(window, dtype=float)
    padded = np.pad(np.asarray(x, dtype=float), (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid") / window


def moving_median(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving median: kills single-frame landmark spikes."""
    x = np.asarray(x, dtype=float)
    if window <= 1 or x.size == 0:
        return x
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(x, (half, half), mode="edge")
    out = np.empty_like(x)
    for i in range(x.size):
        out[i] = np.median(padded[i : i + window])
    return out
