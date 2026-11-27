"""Folder batch: walk, skip unchanged files via a manifest, optional process pool."""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .encode import ENCODERS, get_encoder
from .prep import prepare
from .search import DEFAULT_Q_MAX, DEFAULT_Q_MIN, search_formats

MANIFEST_NAME = ".ssimfloor-manifest.json"
MANIFEST_VERSION = 1
FALLBACK_FORMAT = "lossless-png"
FALLBACK_SUFFIX = ".png"
SOURCE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class Settings:
    """Everything that changes the bytes of an output. ``workers`` is deliberately not here."""

    floor: float = 0.985
    formats: tuple[str, ...] = ("jpeg", "webp")
    q_min: int = DEFAULT_Q_MIN
    q_max: int = DEFAULT_Q_MAX
    max_edge: int | None = None

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass
class Entry:
    """One manifest row, keyed by the source path relative to the source root."""

    sha256: str
    settings: str
    output: str
    format: str
    status: str
    quality: int | None
    ssim: float | None
    evals: int
    source_bytes: int
    output_bytes: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunSummary:
    processed: int = 0
    skipped: int = 0
    unreachable: int = 0
    failures: dict[str, str] = field(default_factory=dict)
    entries: dict[str, Entry] = field(default_factory=dict)


@dataclass(frozen=True)
class _Outcome:
    """What a worker sends back; the parent does all the writing."""

    rel: str
    format: str
    status: str
    quality: int | None
    ssim: float | None
    evals: int
    data: bytes | None
    error: str | None = None


def find_sources(src: Path, skip: Path | None = None) -> list[Path]:
    """Sorted image paths under ``src``, ignoring anything inside ``skip``."""
    found = []
    for root, dirs, files in os.walk(src):
        root_path = Path(root)
        dirs[:] = sorted(d for d in dirs if skip is None or (root_path / d).resolve() != skip)
        for name in sorted(files):
            if Path(name).suffix.lower() in SOURCE_SUFFIXES:
                found.append(root_path / name)
    return sorted(found, key=lambda p: p.relative_to(src).as_posix())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(dst: Path) -> dict[str, Entry]:
    path = dst / MANIFEST_NAME
    try:
        raw = json.loads(path.read_text())
        if raw.get("version") != MANIFEST_VERSION:
            return {}
        return {rel: Entry(**row) for rel, row in raw["entries"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def save_manifest(dst: Path, entries: dict[str, Entry]) -> None:
    payload = {
        "version": MANIFEST_VERSION,
        "entries": {rel: entries[rel].to_json() for rel in sorted(entries)},
    }
    dst.mkdir(parents=True, exist_ok=True)
    (dst / MANIFEST_NAME).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def _process(task: tuple[str, str, Settings]) -> _Outcome:
    """Prepare and search one file. Top-level so a process pool can pickle it."""
    rel, path, settings = task
    try:
        with Image.open(path) as im:
            clean = prepare(im, settings.max_edge)
        encoders = [get_encoder(name) for name in settings.formats]
        winner, _ = search_formats(clean, encoders, settings.floor, settings.q_min, settings.q_max)
        if winner.status != "ok":
            # Floor unreachable: keep the prepared pixels exactly, as lossless PNG. Copying the
            # source bytes would carry GPS, orientation and every other tag into the output tree.
            buf = io.BytesIO()
            clean.save(buf, format="PNG", optimize=True)
            return _Outcome(
                rel, FALLBACK_FORMAT, winner.status, None, None, winner.evals, buf.getvalue()
            )
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
        return _Outcome(rel, "", "ERROR", None, None, 0, None, f"{type(exc).__name__}: {exc}")
    return _Outcome(
        rel, winner.format, winner.status, winner.quality, winner.ssim, winner.evals, winner.data
    )


def _output_rel(rel: str, outcome: _Outcome) -> str:
    if outcome.status != "ok":
        return str(Path(rel).with_suffix(FALLBACK_SUFFIX).as_posix())
    return str(Path(rel).with_suffix(ENCODERS[outcome.format].extension).as_posix())


def run_batch(
    src: Path,
    dst: Path,
    settings: Settings,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> RunSummary:
    """Process every changed source file under ``src`` into the mirrored tree ``dst``."""
    src = src.resolve()
    dst = dst.resolve()
    if dst == src or dst in src.parents:
        raise ValueError("destination must not be the source folder or one of its parents")
    for name in settings.formats:
        get_encoder(name)
    digest = settings.digest()
    old = load_manifest(dst)
    summary = RunSummary()
    todo: list[tuple[str, str, Settings]] = []
    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}

    skip = dst if dst != src and src in dst.parents else None
    for path in find_sources(src, skip):
        rel = path.relative_to(src).as_posix()
        hashes[rel] = file_sha256(path)
        sizes[rel] = path.stat().st_size
        prev = old.get(rel)
        if (
            prev is not None
            and prev.sha256 == hashes[rel]
            and prev.settings == digest
            and (dst / prev.output).is_file()
        ):
            summary.entries[rel] = prev
            summary.skipped += 1
        else:
            todo.append((rel, str(path), settings))

    if workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            outcomes = list(pool.map(_process, todo, chunksize=1))
    else:
        outcomes = [_process(t) for t in todo]

    # A file that fails keeps its previous manifest row while that output is still on disk, so
    # `report` keeps describing the file that is really there.
    for outcome in outcomes:
        prev = old.get(outcome.rel)
        if outcome.status == "ERROR" and prev is not None and (dst / prev.output).is_file():
            summary.entries[outcome.rel] = prev
    claimed = {e.output: rel for rel, e in summary.entries.items()}
    for outcome in sorted(outcomes, key=lambda o: o.rel):
        rel = outcome.rel
        if outcome.status == "ERROR":
            summary.failures[rel] = outcome.error or "unknown error"
            continue
        out_rel = _output_rel(rel, outcome)
        if claimed.get(out_rel, rel) != rel:
            summary.failures[rel] = f"output {out_rel} already produced by {claimed[out_rel]}"
            continue
        claimed[out_rel] = rel
        out_path = dst / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = outcome.data
        if data is None:
            summary.failures[rel] = "worker returned no data"
            continue
        out_path.write_bytes(data)
        prev = old.get(rel)
        if prev is not None and prev.output != out_rel:
            stale = dst / prev.output
            if stale.is_file() and stale.resolve().is_relative_to(dst):
                stale.unlink()
        summary.entries[rel] = Entry(
            sha256=hashes[rel],
            settings=digest,
            output=out_rel,
            format=outcome.format,
            status=outcome.status,
            quality=outcome.quality,
            ssim=None if outcome.ssim is None else round(outcome.ssim, 6),
            evals=outcome.evals,
            source_bytes=sizes[rel],
            output_bytes=len(data),
        )
        summary.processed += 1
        if outcome.status != "ok":
            summary.unreachable += 1
        if progress:
            progress(rel)
    save_manifest(dst, summary.entries)
    return summary
