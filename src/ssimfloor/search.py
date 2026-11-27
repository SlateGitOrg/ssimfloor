"""Per-image quality search: the smallest encoding whose SSIM stays at or above a floor.

Quality is an integer. SSIM is usually, but not always, non-decreasing in quality, so the
search is a bisection followed by a monotonicity guard. The guard looks at the failing side of
the answer; if any lower quality passes, the curve is not monotone and a linear scan of the
bracket ``[q_min, answer]`` replaces the bisection result.

"Passing" means two things: mean SSIM at or above the floor, and white staying white. SSIM
barely notices a uniform one-level shift, but a 254 box on a white product page is visible, so
when an image has a white backdrop (see :func:`white_core`) every pixel deep inside it must
decode to exactly (255, 255, 255). Every built-in encoder is held to this. Lossy WebP lands one
level off at some qualities and not at others, so its white check is not monotone in quality and
leans on the guard like the SSIM curve does. An encoder may opt out with
``preserves_white = False``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from .encode import Encoder
from .ssim import luma, mean_ssim

DEFAULT_Q_MIN = 30
DEFAULT_Q_MAX = 95

Status = Literal["ok", "FLOOR_UNREACHABLE"]


@dataclass(frozen=True)
class Point:
    """One evaluated quality setting."""

    quality: int
    bytes: int
    ssim: float
    white_ok: bool = True


@dataclass(frozen=True)
class SearchResult:
    """Outcome of searching one encoder on one image."""

    format: str
    status: Status
    quality: int | None
    bytes: int | None
    ssim: float | None
    evals: int
    data: bytes | None = None
    guard_triggered: bool = False


WHITE_RADIUS = 16  # a pixel is deep in the backdrop if its 33x33 neighbourhood is all white
WHITE_MIN_FRACTION = 0.10  # smaller white areas are highlights, not a backdrop


def white_core(rgb: np.ndarray) -> np.ndarray | None:
    """Mask of pixels deep inside pure-white areas, or None if the image has no white backdrop.

    Pixels outside the image count as white, so a backdrop that touches the border is
    checked right up to the corner.
    """
    mask = (rgb == 255).all(axis=-1)
    for axis in (0, 1):
        padded = np.pad(
            mask,
            [(WHITE_RADIUS, WHITE_RADIUS) if a == axis else (0, 0) for a in (0, 1)],
            constant_values=True,
        )
        size = mask.shape[axis]
        eroded = np.ones_like(mask)
        for shift in range(2 * WHITE_RADIUS + 1):
            eroded &= np.take(padded, np.arange(shift, shift + size), axis=axis)
        mask = eroded
    return mask if mask.mean() >= WHITE_MIN_FRACTION else None


class _Evaluator:
    """Encode-decode-score with a per-quality cache; ``evals`` counts unique encodes."""

    def __init__(self, image: Image.Image, encoder: Encoder, floor: float) -> None:
        self.image = image
        self.encoder = encoder
        self.floor = floor
        rgb = np.asarray(image.convert("RGB"))
        self.reference = luma(rgb)
        self.core = white_core(rgb) if getattr(encoder, "preserves_white", False) else None
        self.cache: dict[int, tuple[Point, bytes]] = {}

    @property
    def evals(self) -> int:
        return len(self.cache)

    def point(self, quality: int) -> Point:
        if quality not in self.cache:
            data = self.encoder.encode(self.image, quality)
            pixels = np.asarray(self.encoder.decode(data))
            score = mean_ssim(self.reference, luma(pixels))
            white_ok = self.core is None or bool((pixels[self.core] == 255).all())
            self.cache[quality] = (Point(quality, len(data), score, white_ok), data)
        return self.cache[quality][0]

    def meets(self, point: Point) -> bool:
        return point.ssim >= self.floor and point.white_ok

    def passes(self, quality: int) -> bool:
        return self.meets(self.point(quality))

    def data(self, quality: int) -> bytes:
        self.point(quality)
        return self.cache[quality][1]


def _bisect(ev: _Evaluator, lo: int, hi: int) -> int:
    """Smallest passing quality in [lo, hi], assuming hi passes and the curve is monotone."""
    while lo < hi:
        mid = (lo + hi) // 2
        if ev.passes(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


LOCAL_PROBES = 2


def _walk_down(ev: _Evaluator, q_min: int, answer: int) -> tuple[int, bool]:
    """Local guard: the ``LOCAL_PROBES`` qualities just below the answer must fail.

    Real JPEG curves wiggle by a point or two, so if one of them passes, the lowest passing
    probe becomes the new answer and the check repeats from there.
    """
    moved = False
    while True:
        below = [q for q in range(answer - LOCAL_PROBES, answer) if q >= q_min]
        passing = [q for q in below if ev.passes(q)]
        if not passing:
            return answer, moved
        answer = min(passing)
        moved = True


def _far_violation(ev: _Evaluator, q_min: int, answer: int) -> bool:
    """Far guard: ``q_min`` and the middle of the bracket should fail too.

    Both probes always run (cached qualities cost nothing), so the guard is not starved on
    images whose bisection already used many encodes.
    """
    for q in ((q_min + answer) // 2, q_min):
        if q >= answer:
            continue
        if ev.passes(q):
            return True
    return False


def _linear_scan(ev: _Evaluator, q_min: int, upper: int) -> int:
    """Smallest file among passing qualities in [q_min, upper]; ties go to the lower quality."""
    best: Point | None = None
    for q in range(q_min, upper + 1):
        p = ev.point(q)
        if ev.meets(p) and (best is None or p.bytes < best.bytes):
            best = p
    assert best is not None  # `upper` itself passes
    return best.quality


def search(
    image: Image.Image,
    encoder: Encoder,
    floor: float,
    q_min: int = DEFAULT_Q_MIN,
    q_max: int = DEFAULT_Q_MAX,
    guard: bool = True,
) -> SearchResult:
    """Find the smallest encoding of ``image`` with SSIM >= ``floor``.

    Returns ``status == "FLOOR_UNREACHABLE"`` when even ``q_max`` misses the floor.
    ``guard=False`` gives plain bisection, which the tests use as the unguarded baseline.
    """
    if not 1 <= q_min <= q_max <= 100:
        raise ValueError("need 1 <= q_min <= q_max <= 100")
    ev = _Evaluator(image, encoder, floor)
    if ev.passes(q_min):  # nothing cheaper exists, and no guard probe could go lower
        p = ev.point(q_min)
        return SearchResult(
            encoder.name, "ok", p.quality, p.bytes, p.ssim, ev.evals, ev.data(q_min), False
        )
    answer = _bisect(ev, min(q_min + 1, q_max), q_max)
    if not ev.passes(answer):
        return SearchResult(encoder.name, "FLOOR_UNREACHABLE", None, None, None, ev.evals)
    triggered = False
    if guard:
        answer, triggered = _walk_down(ev, q_min, answer)
        if _far_violation(ev, q_min, answer):
            triggered = True
            answer = _linear_scan(ev, q_min, answer)
    p = ev.point(answer)
    return SearchResult(
        encoder.name, "ok", p.quality, p.bytes, p.ssim, ev.evals, ev.data(answer), triggered
    )


def search_formats(
    image: Image.Image,
    encoders: list[Encoder],
    floor: float,
    q_min: int = DEFAULT_Q_MIN,
    q_max: int = DEFAULT_Q_MAX,
) -> tuple[SearchResult, list[SearchResult]]:
    """Search every candidate encoder and keep the smallest passing file.

    Ties on size go to the encoder listed first. If no candidate reaches the floor the winner
    is the first candidate's ``FLOOR_UNREACHABLE`` result with the evaluation counts summed.
    """
    results = [search(image, enc, floor, q_min, q_max) for enc in encoders]
    total_evals = sum(r.evals for r in results)
    passing = [r for r in results if r.status == "ok"]
    if not passing:
        first = results[0]
        winner = SearchResult(first.format, first.status, None, None, None, total_evals)
        return winner, results
    best = min(enumerate(results), key=lambda ir: (ir[1].bytes is None, ir[1].bytes, ir[0]))[1]
    winner = SearchResult(
        best.format,
        best.status,
        best.quality,
        best.bytes,
        best.ssim,
        total_evals,
        best.data,
        best.guard_triggered,
    )
    return winner, results


def sweep(
    image: Image.Image,
    encoder: Encoder,
    q_lo: int,
    q_hi: int,
    step: int = 1,
) -> list[Point]:
    """Exhaustively encode every ``step``-th quality in [q_lo, q_hi] (the oracle)."""
    ev = _Evaluator(image, encoder, floor=0.0)
    return [ev.point(q) for q in range(q_lo, q_hi + 1, step)]


def oracle_smallest(points: list[Point], floor: float) -> Point | None:
    """Smallest qualifying point of a sweep; ties go to the lower quality."""
    ok = [p for p in points if p.ssim >= floor and p.white_ok]
    return min(ok, key=lambda p: (p.bytes, p.quality)) if ok else None
