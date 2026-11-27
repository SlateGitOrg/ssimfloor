"""Encoders: Pillow JPEG and lossy WebP behind one small interface."""

from __future__ import annotations

import io
from typing import Protocol

from PIL import Image


class Encoder(Protocol):
    """Anything that turns an RGB image plus an integer quality into bytes and back."""

    name: str
    extension: str
    #: True if flat pure white must decode exactly; the search then rejects qualities that miss it.
    preserves_white: bool

    def encode(self, image: Image.Image, quality: int) -> bytes: ...

    def decode(self, data: bytes) -> Image.Image: ...


class JpegEncoder:
    """Baseline-quality JPEG with optimised Huffman tables and progressive scan order."""

    extension = ".jpg"
    preserves_white = True

    def __init__(self, subsampling: str = "4:2:0") -> None:
        if subsampling not in ("4:2:0", "4:4:4"):
            raise ValueError("subsampling must be '4:2:0' or '4:4:4'")
        self.subsampling = subsampling
        self.name = "jpeg" if subsampling == "4:2:0" else "jpeg444"

    def encode(self, image: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        image.convert("RGB").save(
            buf,
            format="JPEG",
            quality=quality,
            optimize=True,
            progressive=True,
            subsampling=self.subsampling,
        )
        return buf.getvalue()

    def decode(self, data: bytes) -> Image.Image:
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")


class WebpEncoder:
    """Lossy WebP at the slowest encoder method."""

    name = "webp"
    extension = ".webp"
    #: Lossy WebP's YUV round trip leaves white a level off at some qualities (not in a monotone
    #: way), so the search has to reject those qualities rather than trust the codec.
    preserves_white = True

    def encode(self, image: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="WEBP", quality=quality, method=6, lossless=False)
        return buf.getvalue()

    def decode(self, data: bytes) -> Image.Image:
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")


ENCODERS: dict[str, Encoder] = {
    "jpeg": JpegEncoder("4:2:0"),
    "jpeg444": JpegEncoder("4:4:4"),
    "webp": WebpEncoder(),
}


def get_encoder(name: str) -> Encoder:
    try:
        return ENCODERS[name]
    except KeyError:
        known = ", ".join(sorted(ENCODERS))
        raise ValueError(f"unknown format {name!r} (choose from {known})") from None


def parse_formats(spec: str) -> tuple[str, ...]:
    """Parse a comma-separated format list, keeping order and dropping duplicates."""
    names: list[str] = []
    for part in spec.split(","):
        name = part.strip().lower()
        if not name:
            continue
        get_encoder(name)
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("no formats given")
    return tuple(names)
