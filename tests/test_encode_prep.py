from __future__ import annotations

import io

import pytest
from PIL import Image

from ssimfloor.encode import ENCODERS, get_encoder, parse_formats
from ssimfloor.prep import prepare
from ssimfloor.synth import SynthImage, write_set


def test_jpeg_quality_orders_file_size(class_images: list[SynthImage]) -> None:
    img = next(i.image for i in class_images if i.label == "fabric")
    enc = get_encoder("jpeg")
    assert len(enc.encode(img, 40)) < len(enc.encode(img, 70)) < len(enc.encode(img, 95))


def test_jpeg_is_progressive_and_subsampling_changes_size(class_images: list[SynthImage]) -> None:
    img = class_images[0].image
    data420 = ENCODERS["jpeg"].encode(img, 80)
    data444 = ENCODERS["jpeg444"].encode(img, 80)
    assert len(data444) > len(data420)
    with Image.open(io.BytesIO(data420)) as im:
        assert im.info.get("progressive") == 1
        assert im.format == "JPEG"


def test_webp_round_trip_keeps_size_and_is_riff(class_images: list[SynthImage]) -> None:
    img = class_images[0].image
    data = ENCODERS["webp"].encode(img, 75)
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    assert ENCODERS["webp"].decode(data).size == img.size


def test_parse_formats_dedupes_and_validates() -> None:
    assert parse_formats("jpeg, webp,jpeg") == ("jpeg", "webp")
    with pytest.raises(ValueError, match="unknown format"):
        parse_formats("jpeg,avif")
    with pytest.raises(ValueError, match="no formats"):
        parse_formats(" , ")


def test_orientation_six_is_applied_and_all_metadata_dropped(synth_set: list[SynthImage]) -> None:
    item = next(s for s in synth_set if s.label == "exif")
    stored = item.image.size
    assert stored == (256, 192)
    buf = io.BytesIO()
    item.image.save(buf, format="JPEG", exif=item.exif)
    with Image.open(io.BytesIO(buf.getvalue())) as src:
        assert src.getexif().get(0x0112) == 6
        assert 0x8825 in src.getexif()
        clean = prepare(src)
    assert clean.size == (stored[1], stored[0])
    out = ENCODERS["jpeg"].encode(clean, 85)
    with Image.open(io.BytesIO(out)) as result:
        assert result.size == (192, 256)
        assert "exif" not in result.info
        assert len(result.getexif()) == 0
    assert b"Exif" not in out[:4096]


def test_transparent_corner_becomes_white_in_jpeg(synth_set: list[SynthImage]) -> None:
    item = next(s for s in synth_set if s.label == "rgba")
    assert item.image.getpixel((0, 0))[3] == 0
    clean = prepare(item.image)
    assert clean.mode == "RGB" and clean.getpixel((0, 0)) == (255, 255, 255)
    decoded = ENCODERS["jpeg"].decode(ENCODERS["jpeg"].encode(clean, 90))
    assert decoded.getpixel((0, 0)) == (255, 255, 255)


def test_partial_alpha_blends_on_white() -> None:
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 128))
    px = prepare(img).getpixel((1, 1))
    assert all(abs(c - 127) <= 1 for c in px)


def test_resize_caps_long_edge_and_never_upscales() -> None:
    wide = Image.new("RGB", (400, 100), (10, 20, 30))
    assert prepare(wide, 200).size == (200, 50)
    assert prepare(wide, 1000).size == (400, 100)
    with pytest.raises(ValueError, match="positive"):
        prepare(wide, 0)


def test_write_set_is_deterministic(tmp_path) -> None:
    a = write_set(tmp_path / "a")
    b = write_set(tmp_path / "b")
    assert [p.name for p in a] == [p.name for p in b]
    assert all(x.read_bytes() == y.read_bytes() for x, y in zip(a, b, strict=True))
    assert len(a) == 18
