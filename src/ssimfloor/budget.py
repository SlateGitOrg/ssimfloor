"""Page-weight budget: bytes per folder, oversized images and a quality histogram."""

from __future__ import annotations

from dataclasses import dataclass, field

from .batch import Entry


@dataclass
class FolderBudget:
    folder: str
    images: int = 0
    bytes_before: int = 0
    bytes_after: int = 0

    @property
    def saved_pct(self) -> float:
        if self.bytes_before == 0:
            return 0.0
        return 100.0 * (self.bytes_before - self.bytes_after) / self.bytes_before


@dataclass
class Budget:
    folders: list[FolderBudget]
    over_cap: list[tuple[str, int]] = field(default_factory=list)
    histogram: dict[str, int] = field(default_factory=dict)
    unreachable: list[str] = field(default_factory=list)

    @property
    def total_before(self) -> int:
        return sum(f.bytes_before for f in self.folders)

    @property
    def total_after(self) -> int:
        return sum(f.bytes_after for f in self.folders)


def folder_of(rel: str) -> str:
    """Top-level folder of a relative path; files at the root belong to ``.``."""
    parts = rel.split("/")
    return parts[0] if len(parts) > 1 else "."


def bucket_label(quality: int, width: int) -> str:
    lo = (quality // width) * width
    return f"{lo:03d}-{lo + width - 1:03d}"


def build_budget(entries: dict[str, Entry], cap: int | None = None, bucket: int = 5) -> Budget:
    """Summarise manifest entries. ``cap`` is the per-image byte limit for the output."""
    if bucket < 1:
        raise ValueError("bucket must be positive")
    folders: dict[str, FolderBudget] = {}
    over: list[tuple[str, int]] = []
    hist: dict[str, int] = {}
    unreachable: list[str] = []
    for rel in sorted(entries):
        e = entries[rel]
        fb = folders.setdefault(folder_of(rel), FolderBudget(folder_of(rel)))
        fb.images += 1
        fb.bytes_before += e.source_bytes
        fb.bytes_after += e.output_bytes
        if cap is not None and e.output_bytes > cap:
            over.append((rel, e.output_bytes))
        if e.status == "ok" and e.quality is not None:
            label = bucket_label(e.quality, bucket)
            hist[label] = hist.get(label, 0) + 1
        else:
            unreachable.append(rel)
    over.sort(key=lambda item: (-item[1], item[0]))
    return Budget(
        folders=[folders[k] for k in sorted(folders)],
        over_cap=over,
        histogram=dict(sorted(hist.items())),
        unreachable=unreachable,
    )
