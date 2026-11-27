from __future__ import annotations

import numpy as np
import pytest

from ssimfloor import ssim
from ssimfloor.ssim import C1, mean_ssim, ssim_map


def _textured(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:64, 0:64]
    return 128 + 60 * np.sin(xs / 5.0) * np.cos(ys / 7.0) + rng.normal(0, 4, size=(64, 64))


def test_identical_images_score_one() -> None:
    img = _textured()
    assert abs(mean_ssim(img, img) - 1.0) < 1e-12


def test_identical_rgb_images_score_one() -> None:
    rgb = np.stack([_textured(1), _textured(2), _textured(3)], axis=-1)
    assert abs(mean_ssim(rgb, rgb) - 1.0) < 1e-12


@pytest.mark.parametrize(("a", "b"), [(0, 255), (100, 140), (30, 31), (200, 50)])
def test_flat_images_match_closed_form(a: int, b: int) -> None:
    x = np.full((32, 32), float(a))
    y = np.full((32, 32), float(b))
    expected = (2 * a * b + C1) / (a * a + b * b + C1)
    assert abs(mean_ssim(x, y) - expected) < 1e-9


def test_ssim_is_symmetric() -> None:
    x, y = _textured(1), _textured(2)
    assert abs(mean_ssim(x, y) - mean_ssim(y, x)) < 1e-12


def test_ssim_strictly_decreases_with_noise() -> None:
    base = _textured()
    rng = np.random.default_rng(5)
    unit = rng.normal(0, 1, size=base.shape)
    scores = [mean_ssim(base, np.clip(base + s * unit, 0, 255)) for s in (2, 5, 10, 20, 40)]
    assert all(a > b for a, b in zip(scores, scores[1:], strict=False))
    assert scores[0] < 1.0


def test_map_shape_is_valid_region() -> None:
    m = ssim_map(np.zeros((40, 50)), np.zeros((40, 50)))
    assert m.shape == (30, 40)


def test_map_localises_damage() -> None:
    base = _textured()
    damaged = base.copy()
    damaged[:, 40:] = 255 - damaged[:, 40:]
    m = ssim_map(base, damaged)
    assert m[:, :20].min() > 0.99
    assert m[:, 40:].max() < 0.5


def test_luma_uses_bt601_weights() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    assert np.allclose(ssim.luma(rgb)[0], [0.299 * 255, 0.587 * 255, 0.114 * 255])


def test_gaussian_kernel_is_normalised_and_symmetric() -> None:
    k = ssim.gaussian_kernel()
    assert len(k) == 11
    assert abs(k.sum() - 1.0) < 1e-12
    assert np.allclose(k, k[::-1])
    assert k.argmax() == 5


def test_rejects_small_or_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="at least"):
        mean_ssim(np.zeros((8, 8)), np.zeros((8, 8)))
    with pytest.raises(ValueError, match="shape mismatch"):
        mean_ssim(np.zeros((20, 20)), np.zeros((20, 21)))
