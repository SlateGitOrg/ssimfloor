"""Command line: run, probe, report, demo."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from PIL import Image
from rich.console import Console
from rich.table import Table

from .batch import Settings, load_manifest, run_batch
from .budget import build_budget
from .demo import BASELINE_QUALITY, DEMO_FLOOR, run_demo
from .encode import get_encoder, parse_formats
from .prep import prepare
from .search import DEFAULT_Q_MAX, DEFAULT_Q_MIN, search, sweep

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Per-image JPEG/WebP quality search under an SSIM floor.",
)


def _console() -> Console:
    return Console(highlight=False)


def _kb(n: int) -> str:
    return f"{n / 1024:,.1f}"


def _formats(spec: str) -> tuple[str, ...]:
    try:
        return parse_formats(spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def run(
    src: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Source folder")],
    dst: Annotated[Path, typer.Argument(help="Output folder (mirrors the source tree)")],
    floor: Annotated[float, typer.Option(min=0.0, max=1.0, help="Minimum mean SSIM")] = 0.985,
    formats: Annotated[str, typer.Option(help="Comma list: jpeg, jpeg444, webp")] = "jpeg,webp",
    q_min: Annotated[int, typer.Option(min=1, max=100)] = DEFAULT_Q_MIN,
    q_max: Annotated[int, typer.Option(min=1, max=100)] = DEFAULT_Q_MAX,
    max_edge: Annotated[int | None, typer.Option(min=1, help="Shrink long edge to this")] = None,
    workers: Annotated[int, typer.Option(min=1, help="Worker processes")] = 1,
) -> None:
    """Recompress every image under SRC into DST."""
    if q_min > q_max:
        raise typer.BadParameter("q-min must not exceed q-max")
    settings = Settings(floor, _formats(formats), q_min, q_max, max_edge)
    try:
        summary = run_batch(src, dst, settings, workers=workers)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    con = _console()
    total_before = sum(e.source_bytes for e in summary.entries.values())
    total_after = sum(e.output_bytes for e in summary.entries.values())
    con.print(
        f"processed {summary.processed}, skipped {summary.skipped}, "
        f"floor unreachable {summary.unreachable}, failed {len(summary.failures)}"
    )
    con.print(f"bytes {total_before:,} -> {total_after:,}")
    for rel, msg in sorted(summary.failures.items()):
        con.print(f"FAILED {rel}: {msg}")
    if summary.failures:
        raise typer.Exit(1)


@app.command()
def probe(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    floor: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.985,
    fmt: Annotated[str, typer.Option("--format", help="jpeg, jpeg444 or webp")] = "jpeg",
    step: Annotated[int, typer.Option(min=1, help="Quality step of the printed curve")] = 5,
    q_min: Annotated[int, typer.Option(min=1, max=100)] = DEFAULT_Q_MIN,
    q_max: Annotated[int, typer.Option(min=1, max=100)] = DEFAULT_Q_MAX,
) -> None:
    """Print the quality / bytes / SSIM curve of one image and where the floor is crossed."""
    try:
        encoder = get_encoder(fmt)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    with Image.open(image) as im:
        clean = prepare(im)
    result = search(clean, encoder, floor, q_min, q_max)
    points = sweep(clean, encoder, q_min, q_max, step)
    con = _console()
    table = Table(title=f"{image.name} ({fmt}, floor {floor})")
    table.add_column("quality", justify="right")
    table.add_column("bytes", justify="right")
    table.add_column("ssim", justify="right")
    table.add_column("floor")
    for p in points:
        table.add_row(
            str(p.quality), f"{p.bytes:,}", f"{p.ssim:.4f}", "ok" if p.ssim >= floor else ""
        )
    con.print(table)
    if result.status == "ok":
        con.print(
            f"floor crossed at quality {result.quality}: {result.bytes:,} bytes, "
            f"ssim {result.ssim:.4f}, {result.evals} encodes"
        )
    else:
        con.print(f"FLOOR_UNREACHABLE: even quality {q_max} misses {floor}")


@app.command()
def report(
    dst: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Output folder")],
    cap: Annotated[int | None, typer.Option(min=1, help="Per-image byte cap")] = None,
    bucket: Annotated[int, typer.Option(min=1, help="Histogram bucket width")] = 5,
) -> None:
    """Page-weight report from the manifest of a finished run."""
    entries = load_manifest(dst)
    if not entries:
        raise typer.BadParameter("no manifest found; run `ssimfloor run` first")
    budget = build_budget(entries, cap, bucket)
    con = _console()
    table = Table(title="Bytes per folder")
    for col in ("folder", "images", "before KB", "after KB", "saved"):
        table.add_column(col, justify="left" if col == "folder" else "right")
    for f in budget.folders:
        table.add_row(
            f.folder, str(f.images), _kb(f.bytes_before), _kb(f.bytes_after), f"{f.saved_pct:.1f}%"
        )
    table.add_row("total", str(len(entries)), _kb(budget.total_before), _kb(budget.total_after), "")
    con.print(table)
    con.print("Chosen quality histogram")
    for label, count in budget.histogram.items():
        con.print(f"  {label}  {'#' * count} {count}")
    if budget.unreachable:
        con.print(f"floor unreachable (kept as lossless PNG): {', '.join(budget.unreachable)}")
    if cap is not None:
        con.print(f"images over {cap:,} bytes: {len(budget.over_cap)}")
        for rel, size in budget.over_cap:
            con.print(f"  {rel}  {size:,}")


@app.command()
def demo() -> None:
    """Run the batch on the built-in synthetic product photos and print a per-class table."""
    result = run_demo()
    con = _console()
    table = Table(title=f"Synthetic set, floor {DEMO_FLOOR}, jpeg+webp")
    for col in ("class", "images", f"q{BASELINE_QUALITY} KB", "after KB", "mean q", "min ssim"):
        table.add_column(col, justify="left" if col == "class" else "right")
    for r in result.rows:
        table.add_row(
            r.label,
            str(r.images),
            _kb(r.bytes_q85),
            _kb(r.bytes_after),
            f"{r.mean_quality:.1f}",
            f"{r.min_ssim:.4f}",
        )
    n = sum(r.images for r in result.rows)
    q85 = sum(r.bytes_q85 for r in result.rows)
    after = sum(r.bytes_after for r in result.rows)
    table.add_row("total", str(n), _kb(q85), _kb(after), "", "")
    con.print(table)
    con.print(f"total bytes {after:,} vs {q85:,} at fixed quality {BASELINE_QUALITY}")
    curve = Table(title=f"{result.curve_image}: jpeg curve")
    for col in ("quality", "bytes", "ssim", f"floor {DEMO_FLOOR}"):
        curve.add_column(col, justify="right")
    for p in result.curve:
        curve.add_row(
            str(p.quality), f"{p.bytes:,}", f"{p.ssim:.4f}", "ok" if p.ssim >= DEMO_FLOOR else ""
        )
    con.print(curve)
    con.print(f"bisection stops at quality {result.curve_answer}")


if __name__ == "__main__":
    app()
