from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ssimfloor import batch
from ssimfloor.batch import (
    MANIFEST_NAME,
    Settings,
    find_sources,
    load_manifest,
    run_batch,
)
from ssimfloor.prep import prepare
from ssimfloor.synth import generate, write_set

FLOOR = 0.985
FLAT = next(s.image for s in generate() if s.name == "flat_00")
SETTINGS = Settings(floor=FLOOR, formats=("jpeg", "webp"))
JPEG_ONLY = Settings(floor=FLOOR, formats=("jpeg",))


@pytest.fixture(scope="module")
def src(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("src")
    write_set(root)
    return root


@pytest.fixture(scope="module")
def first_run(src: Path, tmp_path_factory: pytest.TempPathFactory):
    dst = tmp_path_factory.mktemp("dst")
    return dst, run_batch(src, dst, SETTINGS)


def test_every_image_is_processed_and_meets_floor(first_run) -> None:
    _, summary = first_run
    assert summary.processed == 18 and summary.skipped == 0
    assert not summary.failures and summary.unreachable == 0
    assert all(e.ssim is not None and e.ssim >= FLOOR for e in summary.entries.values())


def test_output_tree_mirrors_source_with_new_extensions(first_run) -> None:
    dst, summary = first_run
    for rel, entry in summary.entries.items():
        assert (dst / entry.output).is_file()
        assert Path(entry.output).stem == Path(rel).stem
        assert Path(entry.output).suffix in (".jpg", ".webp")


def test_orientation_applied_and_exif_removed(first_run) -> None:
    dst, summary = first_run
    out = dst / summary.entries["exif_00.jpg"].output
    with Image.open(out) as im:
        assert im.size == (192, 256)  # source is 256x192 with orientation 6
        assert len(im.getexif()) == 0
        assert "exif" not in im.info
    assert b"ExampleCam" not in out.read_bytes()


def test_transparent_corner_becomes_white_jpeg(src: Path, tmp_path: Path) -> None:
    summary = run_batch(src, tmp_path, JPEG_ONLY)
    out = tmp_path / summary.entries["rgba_00.png"].output
    assert out.suffix == ".jpg"
    with Image.open(out) as im:
        assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)


def test_default_formats_keep_transparent_corner_white(src: Path, tmp_path: Path) -> None:
    """jpeg+webp (the default): WebP q30 is smaller on rgba_00 but would ship a 254 corner."""
    summary = run_batch(src, tmp_path, SETTINGS)
    out = tmp_path / summary.entries["rgba_00.png"].output
    with Image.open(out) as im:
        assert im.convert("RGB").getpixel((0, 0)) == (255, 255, 255)


def test_second_run_skips_everything(src: Path, tmp_path: Path) -> None:
    run_batch(src, tmp_path, JPEG_ONLY)
    again = run_batch(src, tmp_path, JPEG_ONLY)
    assert again.processed == 0 and again.skipped == 18


def test_changing_one_source_reprocesses_exactly_one(src: Path, tmp_path: Path) -> None:
    work = tmp_path / "src"
    write_set(work)
    dst = tmp_path / "dst"
    run_batch(work, dst, SETTINGS)
    target = work / "flat_01.png"
    with Image.open(target) as im:
        edited = im.copy()
    edited.putpixel((5, 5), (1, 2, 3))
    edited.save(target)
    again = run_batch(work, dst, SETTINGS)
    assert again.processed == 1 and again.skipped == 17


def test_changed_settings_reprocess_everything(src: Path, tmp_path: Path) -> None:
    only = Settings(floor=FLOOR, formats=("jpeg",))
    run_batch(src, tmp_path, only)
    again = run_batch(src, tmp_path, Settings(floor=0.98, formats=("jpeg",)))
    assert again.processed == 18


def test_missing_output_is_regenerated(src: Path, tmp_path: Path) -> None:
    first = run_batch(src, tmp_path, SETTINGS)
    (tmp_path / first.entries["text_00.png"].output).unlink()
    again = run_batch(src, tmp_path, SETTINGS)
    assert again.processed == 1


def test_runs_are_byte_identical(src: Path, tmp_path: Path) -> None:
    run_batch(src, tmp_path / "a", JPEG_ONLY)
    run_batch(src, tmp_path / "b", JPEG_ONLY)
    files_a = sorted(
        p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file()
    )
    files_b = sorted(
        p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*") if p.is_file()
    )
    assert files_a == files_b and len(files_a) == 19
    for rel in files_a:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


def test_pool_and_serial_manifests_match(src: Path, tmp_path: Path) -> None:
    run_batch(src, tmp_path / "serial", JPEG_ONLY, workers=1)
    run_batch(src, tmp_path / "pool", JPEG_ONLY, workers=2)
    assert (tmp_path / "serial" / MANIFEST_NAME).read_text() == (
        tmp_path / "pool" / MANIFEST_NAME
    ).read_text()


def test_floor_unreachable_keeps_pixels_and_drops_metadata(tmp_path: Path) -> None:
    src = tmp_path / "src"
    write_set(src)
    for p in src.iterdir():
        if p.name != "exif_00.jpg":
            p.unlink()
    settings = Settings(floor=0.9999, formats=("jpeg",), q_min=30, q_max=40)
    dst = tmp_path / "dst"
    summary = run_batch(src, dst, settings)
    entry = summary.entries["exif_00.jpg"]
    assert entry.status == "FLOOR_UNREACHABLE" and entry.format == "lossless-png"
    assert summary.unreachable == 1 and not summary.failures
    out = dst / entry.output
    assert out.name == "exif_00.png"
    with Image.open(src / "exif_00.jpg") as source, Image.open(out) as kept:
        assert kept.size == (192, 256)  # orientation 6 applied
        assert len(kept.getexif()) == 0 and "exif" not in kept.info
        assert kept.convert("RGB").tobytes() == prepare(source).tobytes()
    assert b"ExampleCam" not in out.read_bytes()
    assert not (dst / "exif_00.jpg").exists()
    again = run_batch(src, dst, settings)
    assert again.processed == 0 and again.skipped == 1


def test_bad_file_is_reported_not_fatal(tmp_path: Path) -> None:
    src = tmp_path / "src"
    write_set(src)
    (src / "broken.png").write_bytes(b"not an image")
    summary = run_batch(src, tmp_path / "dst", JPEG_ONLY)
    assert list(summary.failures) == ["broken.png"]
    assert summary.processed == 18


def test_failing_file_keeps_its_previous_entry_and_output(tmp_path: Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    Image.fromarray(np.full((40, 40, 3), 200, np.uint8)).save(src / "a.png")
    run_batch(src, dst, JPEG_ONLY)
    before = load_manifest(dst)["a.png"]
    (src / "a.png").write_bytes(b"not an image")
    summary = run_batch(src, dst, JPEG_ONLY)
    assert list(summary.failures) == ["a.png"]
    assert (dst / before.output).is_file()
    assert load_manifest(dst)["a.png"] == before


def test_missing_worker_data_is_a_failure_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    Image.fromarray(np.full((40, 40, 3), 200, np.uint8)).save(src / "a.png")
    real = batch._process
    monkeypatch.setattr(batch, "_process", lambda t: replace(real(t), data=None))
    summary = run_batch(src, tmp_path / "dst", JPEG_ONLY)
    assert summary.failures == {"a.png": "worker returned no data"}
    assert summary.processed == 0


def test_deleted_source_leaves_its_output_but_not_its_entry(tmp_path: Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    Image.fromarray(np.full((40, 40, 3), 200, np.uint8)).save(src / "a.png")
    run_batch(src, dst, JPEG_ONLY)
    out = dst / load_manifest(dst)["a.png"].output
    (src / "a.png").unlink()
    run_batch(src, dst, JPEG_ONLY)
    assert out.is_file() and load_manifest(dst) == {}


def test_nested_folders_are_mirrored(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "shoes" / "red").mkdir(parents=True)
    img = FLAT
    img.save(src / "shoes" / "red" / "a.png")
    img.save(src / "top.png")
    dst = tmp_path / "dst"
    summary = run_batch(src, dst, Settings(formats=("jpeg",)))
    assert sorted(summary.entries) == ["shoes/red/a.png", "top.png"]
    assert (dst / "shoes" / "red" / "a.jpg").is_file()


def test_destination_inside_source_is_not_rewalked(tmp_path: Path) -> None:
    src = tmp_path / "src"
    write_set(src)
    dst = src / "out"
    run_batch(src, dst, Settings(formats=("jpeg",)))
    again = run_batch(src, dst, Settings(formats=("jpeg",)))
    assert again.processed == 0 and again.skipped == 18
    walked = find_sources(src, dst.resolve())
    assert len(walked) == 18 and all(p.parent == src for p in walked)


def test_destination_may_not_contain_source(tmp_path: Path) -> None:
    src = tmp_path / "a" / "src"
    src.mkdir(parents=True)
    with pytest.raises(ValueError, match="destination"):
        run_batch(src, tmp_path / "a", SETTINGS)
    with pytest.raises(ValueError, match="destination"):
        run_batch(src, src, SETTINGS)


def test_stem_collision_is_reported(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    img = FLAT
    img.save(src / "x.png")
    img.save(src / "x.bmp")
    summary = run_batch(src, tmp_path / "dst", Settings(formats=("jpeg",)))
    assert summary.processed == 1 and len(summary.failures) == 1


def test_unreachable_fallbacks_with_same_stem_do_not_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(noise).save(src / "a.jpg")
    Image.fromarray(noise[::-1].copy()).save(src / "a.png")
    settings = Settings(floor=0.9999, formats=("jpeg",))
    for _ in range(2):  # the second run must not change the picture either
        summary = run_batch(src, tmp_path / "dst", settings)
        assert set(summary.failures) == {"a.png"}
        assert summary.entries["a.jpg"].status == "FLOOR_UNREACHABLE"
        assert "a.jpg" in summary.failures["a.png"]
        assert sorted(p.name for p in (tmp_path / "dst").glob("*.png")) == ["a.png"]


def test_max_edge_resizes_output(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    FLAT.save(src / "a.png")
    summary = run_batch(src, tmp_path / "dst", Settings(formats=("jpeg",), max_edge=128))
    with Image.open(tmp_path / "dst" / summary.entries["a.png"].output) as im:
        assert im.size == (128, 128)


def test_manifest_roundtrip_and_corruption(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    FLAT.save(src / "a.png")
    summary = run_batch(src, tmp_path / "dst", Settings(formats=("jpeg",)))
    assert load_manifest(tmp_path / "dst") == summary.entries
    (tmp_path / "dst" / MANIFEST_NAME).write_text("{ nope")
    assert load_manifest(tmp_path / "dst") == {}


def test_settings_digest_ignores_nothing_relevant() -> None:
    a = Settings(floor=0.985)
    assert a.digest() == Settings(floor=0.985).digest()
    assert a.digest() != Settings(floor=0.98).digest()
    assert a.digest() != Settings(floor=0.985, max_edge=100).digest()


def test_unknown_format_rejected(src: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown format"):
        run_batch(src, tmp_path, Settings(formats=("gif",)))
