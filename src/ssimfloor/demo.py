"""Self-contained demo on the synthetic set."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .batch import Entry, RunSummary, Settings, run_batch
from .encode import get_encoder
from .prep import prepare
from .search import Point, search, sweep
from .synth import CLASSES, class_of, generate, write_set

BASELINE_QUALITY = 85
DEMO_FLOOR = 0.985


@dataclass
class ClassRow:
    label: str
    images: int
    bytes_q85: int
    bytes_after: int
    mean_quality: float
    min_ssim: float


@dataclass
class DemoResult:
    rows: list[ClassRow]
    summary: RunSummary
    curve_image: str
    curve: list[Point]
    curve_answer: int | None


def baseline_bytes(path: Path, quality: int = BASELINE_QUALITY) -> int:
    """Size of the prepared image encoded as 4:2:0 JPEG at a fixed quality."""
    with Image.open(path) as im:
        clean = prepare(im)
    return len(get_encoder("jpeg").encode(clean, quality))


def class_rows(src: Path, entries: dict[str, Entry]) -> list[ClassRow]:
    rows = []
    for label in (*CLASSES, "exif", "rgba"):
        rels = sorted(r for r in entries if class_of(r) == label)
        if not rels:
            continue
        ok = [entries[r] for r in rels if entries[r].quality is not None]
        ssims = [e.ssim for e in ok if e.ssim is not None]
        rows.append(
            ClassRow(
                label=label,
                images=len(rels),
                bytes_q85=sum(baseline_bytes(src / r) for r in rels),
                bytes_after=sum(entries[r].output_bytes for r in rels),
                mean_quality=sum(e.quality for e in ok if e.quality is not None) / len(ok),
                min_ssim=min(ssims),
            )
        )
    return rows


def run_demo(workdir: Path | None = None, floor: float = DEMO_FLOOR) -> DemoResult:
    """Write the synthetic set, run the batch and build the per-class table and a probe curve."""

    def go(root: Path) -> DemoResult:
        src = root / "src"
        write_set(src)
        settings = Settings(floor=floor, formats=("jpeg", "webp"))
        summary = run_batch(src, root / "out", settings)
        rows = class_rows(src, summary.entries)
        fabric = next(s for s in generate() if s.label == "fabric")
        encoder = get_encoder("jpeg")
        curve = sweep(fabric.image, encoder, 30, 95, step=5)
        answer = search(fabric.image, encoder, floor)
        return DemoResult(rows, summary, fabric.filename, curve, answer.quality)

    if workdir is not None:
        return go(workdir)
    with tempfile.TemporaryDirectory(prefix="ssimfloor-demo-") as tmp:
        return go(Path(tmp))
