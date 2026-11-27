from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ssimfloor import cli
from ssimfloor.batch import Entry
from ssimfloor.budget import bucket_label, build_budget, folder_of
from ssimfloor.cli import app
from ssimfloor.demo import BASELINE_QUALITY, DEMO_FLOOR, DemoResult
from ssimfloor.synth import write_set

runner = CliRunner()


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text)


def entry(src: int, out: int, quality: int | None = 80, status: str = "ok") -> Entry:
    return Entry("h", "s", "o", "jpeg", status, quality, 0.99, 7, src, out)


def test_folder_of() -> None:
    assert folder_of("a.png") == "."
    assert folder_of("shoes/red/a.png") == "shoes"


def test_bucket_label() -> None:
    assert bucket_label(83, 5) == "080-084"
    assert bucket_label(30, 10) == "030-039"


def test_budget_totals_cap_and_histogram() -> None:
    entries = {
        "shoes/a.png": entry(1000, 400, 82),
        "shoes/b.png": entry(2000, 900, 84),
        "bags/c.png": entry(3000, 2500, 91),
        "root.png": entry(500, 500, None, "FLOOR_UNREACHABLE"),
    }
    b = build_budget(entries, cap=800, bucket=5)
    assert [f.folder for f in b.folders] == [".", "bags", "shoes"]
    shoes = next(f for f in b.folders if f.folder == "shoes")
    assert (shoes.images, shoes.bytes_before, shoes.bytes_after) == (2, 3000, 1300)
    assert shoes.saved_pct == pytest.approx(100 * 1700 / 3000)
    assert b.total_before == 6500 and b.total_after == 4300
    assert b.over_cap == [("bags/c.png", 2500), ("shoes/b.png", 900)]
    assert b.histogram == {"080-084": 2, "090-094": 1}
    assert b.unreachable == ["root.png"]


def test_budget_rejects_bad_bucket() -> None:
    with pytest.raises(ValueError):
        build_budget({}, bucket=0)


def test_cli_run_then_report(tmp_path: Path) -> None:
    src = tmp_path / "src"
    write_set(src)
    dst = tmp_path / "dst"
    first = runner.invoke(app, ["run", str(src), str(dst), "--floor", "0.985", "--formats", "jpeg"])
    assert first.exit_code == 0, first.output
    assert "processed 18, skipped 0, floor unreachable 0, failed 0" in clean(first.output)
    second = runner.invoke(app, ["run", str(src), str(dst), "--formats", "jpeg"])
    assert "processed 0, skipped 18" in clean(second.output)
    rep = runner.invoke(app, ["report", str(dst), "--cap", "1000"])
    out = clean(rep.output)
    assert rep.exit_code == 0 and "Bytes per folder" in out and re.search(r"total\W+18", out)
    assert "images over 1,000 bytes:" in out


def test_cli_run_reports_failures_with_exit_code(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "bad.png").write_bytes(b"nope")
    result = runner.invoke(app, ["run", str(src), str(tmp_path / "dst")])
    assert result.exit_code == 1 and "FAILED bad.png" in clean(result.output)


def test_cli_rejects_bad_format_and_quality_range(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    bad = runner.invoke(app, ["run", str(src), str(tmp_path / "d"), "--formats", "gif"])
    assert bad.exit_code == 2
    rng = runner.invoke(
        app, ["run", str(src), str(tmp_path / "d"), "--q-min", "90", "--q-max", "50"]
    )
    assert rng.exit_code == 2


def test_cli_report_without_manifest(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 2


def test_cli_probe_prints_curve_and_crossing(tmp_path: Path) -> None:
    write_set(tmp_path)
    result = runner.invoke(app, ["probe", str(tmp_path / "fabric_00.png"), "--step", "10"])
    out = clean(result.output)
    assert result.exit_code == 0, out
    assert "floor crossed at quality" in out and all(h in out for h in ("quality", "bytes", "ssim"))


def test_cli_probe_unreachable(tmp_path: Path) -> None:
    write_set(tmp_path)
    result = runner.invoke(
        app, ["probe", str(tmp_path / "fabric_00.png"), "--q-max", "40", "--step", "10"]
    )
    assert "FLOOR_UNREACHABLE" in clean(result.output)


def test_demo_result_meets_acceptance(demo_result: DemoResult) -> None:
    result = demo_result
    rows = {r.label: r for r in result.rows}
    assert rows["fabric"].mean_quality - rows["flat"].mean_quality >= 10
    assert sum(r.bytes_after for r in result.rows) < sum(r.bytes_q85 for r in result.rows)
    assert all(r.min_ssim >= DEMO_FLOOR for r in result.rows)
    assert result.curve_answer is not None
    assert BASELINE_QUALITY == 85


def test_cli_demo_prints_table(demo_result: DemoResult, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_demo", lambda: demo_result)
    result = runner.invoke(app, ["demo"])
    out = clean(result.output)
    assert result.exit_code == 0
    assert "fabric" in out and "total bytes" in out and "bisection stops at quality" in out


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "run" in clean(result.output) and "probe" in clean(result.output)
