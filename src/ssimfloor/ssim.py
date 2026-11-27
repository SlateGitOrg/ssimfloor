"""Structural similarity (Wang et al., 2004) on BT.601 luma.

An 11x11 Gaussian window (sigma 1.5) is applied separably with "valid" borders, so the
map is ``(H - 10) x (W - 10)``. Constants follow the paper: K1 = 0.01, K2 = 0.03, L = 255.
"""

from __future__ import annotations

import numpy as np

WINDOW = 11
SIGMA = 1.5
K1 = 0.01
K2 = 0.03
L = 255.0
C1 = (K1 * L) ** 2
C2 = (K2 * L) ** 2


def luma(image: np.ndarray) -> np.ndarray:
    """BT.601 luma of an RGB array (H, W, 3); a 2-D array is returned as float64 unchanged."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr @ np.array([0.299, 0.587, 0.114])
    raise ValueError(f"expected (H, W) or (H, W, 3) array, got shape {arr.shape}")


def gaussian_kernel(size: int = WINDOW, sigma: float = SIGMA) -> np.ndarray:
    """Normalised 1-D Gaussian taps."""
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


_KERNEL = gaussian_kernel()


def _filter(a: np.ndarray) -> np.ndarray:
    """Separable valid-mode Gaussian filter."""
    n = len(_KERNEL)
    h, w = a.shape
    rows = np.zeros((h, w - n + 1))
    for i, tap in enumerate(_KERNEL):
        rows += tap * a[:, i : i + w - n + 1]
    out = np.zeros((h - n + 1, w - n + 1))
    for i, tap in enumerate(_KERNEL):
        out += tap * rows[i : i + h - n + 1, :]
    return out


def ssim_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-window SSIM between two same-shaped images (luma or RGB)."""
    a = luma(x)
    b = luma(y)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if min(a.shape) < WINDOW:
        raise ValueError(f"image must be at least {WINDOW}x{WINDOW} pixels")
    mu_a = _filter(a)
    mu_b = _filter(b)
    var_a = _filter(a * a) - mu_a * mu_a
    var_b = _filter(b * b) - mu_b * mu_b
    cov = _filter(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1) * (2 * cov + C2)
    den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2)
    return num / den


def mean_ssim(x: np.ndarray, y: np.ndarray) -> float:
    """Mean SSIM over the valid window positions."""
    return float(ssim_map(x, y).mean())
