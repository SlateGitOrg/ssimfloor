"""Test doubles."""

from __future__ import annotations

import struct

import numpy as np
from PIL import Image


class NonMonotoneEncoder:
    """Fake encoder whose decoded quality is not monotone in the quality setting.

    The "file" is a 4-byte quality tag plus padding that grows with quality, so bytes are
    strictly increasing. Decoding returns the reference image with a fixed +/-amp noise
    pattern; amp is small everywhere except a dip window, where it is large. ``pocket`` is a
    window of good qualities far below ``good_from``.
    """

    name = "fake"
    extension = ".fake"

    def __init__(
        self,
        reference: Image.Image,
        good_from: int,
        dip: range,
        good: int,
        bad: int,
        pocket: range = range(0),
    ):
        self.reference = np.asarray(reference.convert("RGB")).astype(np.int16)
        rng = np.random.default_rng(11)
        self.pattern = rng.choice([-1, 1], size=self.reference.shape[:2])[..., None]
        self.good_from = good_from
        self.dip = dip
        self.good = good
        self.bad = bad
        self.pocket = pocket

    def amplitude(self, quality: int) -> int:
        if quality in self.pocket:
            return self.good
        if quality in self.dip or quality < self.good_from:
            return self.bad
        return self.good

    def encode(self, image: Image.Image, quality: int) -> bytes:
        return struct.pack(">I", quality) + b"\0" * (quality * 40)

    def decode(self, data: bytes) -> Image.Image:
        (quality,) = struct.unpack(">I", data[:4])
        noisy = self.reference + self.pattern * self.amplitude(quality)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "RGB")


class OffWhiteEncoder:
    """JPEG whose decoder turns pure white into 254 below ``white_from``: SSIM hardly moves."""

    name = "offwhite"
    extension = ".jpg"
    preserves_white = True

    def __init__(self, white_from: int) -> None:
        from ssimfloor.encode import JpegEncoder

        self.inner = JpegEncoder("4:4:4")
        self.white_from = white_from

    def encode(self, image: Image.Image, quality: int) -> bytes:
        return bytes([quality]) + self.inner.encode(image, quality)

    def decode(self, data: bytes) -> Image.Image:
        pixels = np.asarray(self.inner.decode(data[1:])).copy()
        if data[0] < self.white_from:
            pixels[(pixels == 255).all(axis=-1)] = 254
        return Image.fromarray(pixels, "RGB")
