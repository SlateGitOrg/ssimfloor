"""Deterministic product-like test images.

Four labelled classes with four images each (256x256), plus two special files:

* ``flat``     white studio background, soft-shadowed smooth object, no texture
* ``fabric``   high-frequency woven texture with thread-level noise
* ``text``     packaging with small printed labels (Pillow's built-in font)
* ``gradient`` slow colour ramps that band when over-compressed
* ``exif``     a 256x192 photo stored sideways with EXIF orientation 6 and GPS tags
* ``rgba``     a PNG with a fully transparent border
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 256
SEED = 3
CLASSES = ("flat", "fabric", "text", "gradient")
PER_CLASS = 4


@dataclass(frozen=True)
class SynthImage:
    name: str  # file stem, e.g. "fabric_02"
    label: str  # class label: flat, fabric, text, gradient, exif or rgba
    image: Image.Image
    exif: bytes | None = None

    @property
    def filename(self) -> str:
        if self.label == "exif":
            return f"{self.name}.jpg"
        return f"{self.name}.png"


def _grid() -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    return ys, xs


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")


def _flat(rng: np.random.Generator) -> Image.Image:
    ys, xs = _grid()
    cx = SIZE / 2 + rng.uniform(-20, 20)
    cy = SIZE / 2 + rng.uniform(-10, 10)
    rx = rng.uniform(55, 80)
    ry = rng.uniform(40, 65)
    color = rng.uniform(40, 200, size=3)
    # soft shadow under the object
    shadow_d = ((xs - cx - 10) / (rx * 1.15)) ** 2 + ((ys - cy - ry * 0.9) / (ry * 0.35)) ** 2
    shadow = 1.0 - 0.35 * np.exp(-shadow_d * 2.2)
    img = np.stack([255 * shadow] * 3, axis=-1)
    d = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    mask = np.clip((1.0 - d) * rx * 0.5, 0.0, 1.0)  # anti-aliased edge
    shade = 0.75 + 0.25 * np.clip(1.0 - (ys - (cy - ry)) / (2 * ry), 0, 1)
    obj = color[None, None, :] * shade[..., None]
    return _to_image(img * (1 - mask[..., None]) + obj * mask[..., None])


def _fabric(rng: np.random.Generator) -> Image.Image:
    ys, xs = _grid()
    warp = rng.uniform(2.6, 3.4)
    weft = rng.uniform(2.6, 3.4)
    base = rng.uniform(70, 170, size=3)
    weave = np.sin(2 * np.pi * xs / warp) * np.sin(2 * np.pi * ys / weft)
    twill = np.sin(2 * np.pi * (xs + ys) / (warp * 4.1))
    thread = rng.normal(0, 7, size=(SIZE, SIZE))
    tex = 22 * weave + 10 * twill + thread
    tint = rng.normal(0, 3, size=(SIZE, SIZE, 3))
    return _to_image(base[None, None, :] + tex[..., None] + tint)


def _text(rng: np.random.Generator) -> Image.Image:
    bg = tuple(int(v) for v in rng.integers(225, 252, size=3))
    img = Image.new("RGB", (SIZE, SIZE), bg)
    draw = ImageDraw.Draw(img)
    band = tuple(int(v) for v in rng.integers(20, 160, size=3))
    draw.rectangle([0, 18, SIZE, 62], fill=band)
    font_big = ImageFont.load_default(size=22)
    font_small = ImageFont.load_default(size=10)
    words = ["ORGANIC", "COTTON", "TOWEL", "NET WT", "BATCH", "LOT", "CARE", "SIZE"]
    order = rng.permutation(len(words))
    draw.text(
        (12, 26), words[order[0]] + " " + words[order[1]], fill=(255, 255, 255), font=font_big
    )
    y = 80
    for i in range(7):
        line = " ".join(words[j] for j in rng.permutation(len(words))[:4])
        code = "".join(str(int(v)) for v in rng.integers(0, 10, size=8))
        draw.text((12, y), f"{line} {code}", fill=(30, 30, 30), font=font_small)
        y += 14 + (i % 2) * 3
    draw.rectangle([12, 200, 120, 240], outline=(30, 30, 30), width=1)
    for k in range(18):
        w = int(rng.integers(1, 4))
        draw.rectangle([16 + k * 5, 204, 16 + k * 5 + w, 236], fill=(20, 20, 20))
    return img


def _gradient(rng: np.random.Generator) -> Image.Image:
    ys, xs = _grid()
    angle = rng.uniform(0, np.pi)
    t = (xs * np.cos(angle) + ys * np.sin(angle)) / SIZE
    t = (t - t.min()) / (t.max() - t.min())
    c0 = rng.uniform(30, 120, size=3)
    c1 = rng.uniform(140, 235, size=3)
    ramp = c0[None, None, :] + (c1 - c0)[None, None, :] * t[..., None]
    r = np.hypot(xs - SIZE * rng.uniform(0.3, 0.7), ys - SIZE * rng.uniform(0.3, 0.7)) / SIZE
    glow = 18 * np.exp(-((r / 0.35) ** 2))
    return _to_image(ramp + glow[..., None])


def _exif_photo(rng: np.random.Generator) -> tuple[Image.Image, bytes]:
    ys, xs = np.mgrid[0:192, 0:SIZE].astype(np.float64)
    base = 120 + 60 * np.sin(xs / 31.0) * np.cos(ys / 23.0)
    noise = rng.normal(0, 3, size=(192, SIZE))
    # an asymmetric mark so a wrong rotation is visible
    base[10:50, 10:90] += 70
    arr = np.stack([base + noise, base * 0.9 + noise, base * 0.8 + noise], axis=-1)
    img = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x010F] = "ExampleCam"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (37.0, 46.0, 29.7)
    gps[3] = "W"
    gps[4] = (122.0, 25.0, 9.8)
    return img, exif.tobytes()


def _rgba(rng: np.random.Generator) -> Image.Image:
    ys, xs = _grid()
    d = ((xs - SIZE / 2) ** 2 + (ys - SIZE / 2) ** 2) ** 0.5
    colour = rng.integers(60, 200, size=3)
    arr = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    arr[..., :3] = colour
    arr[..., 3] = np.where(d < 90, 255, 0)
    return Image.fromarray(arr, "RGBA")


def generate(seed: int = SEED) -> list[SynthImage]:
    """The full synthetic set, ordered by name. Same seed, same pixels."""
    rng = np.random.default_rng(seed)
    makers = {"flat": _flat, "fabric": _fabric, "text": _text, "gradient": _gradient}
    out: list[SynthImage] = []
    for label in CLASSES:
        for i in range(PER_CLASS):
            out.append(SynthImage(f"{label}_{i:02d}", label, makers[label](rng)))
    photo, exif = _exif_photo(rng)
    out.append(SynthImage("exif_00", "exif", photo, exif))
    out.append(SynthImage("rgba_00", "rgba", _rgba(rng)))
    return sorted(out, key=lambda s: s.name)


def write_set(directory: Path, seed: int = SEED) -> list[Path]:
    """Write the set into ``directory`` (PNG files, one JPEG carrying EXIF); returns the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for item in generate(seed):
        path = directory / item.filename
        buf = io.BytesIO()
        if item.exif is not None:
            item.image.save(buf, format="JPEG", quality=95, exif=item.exif)
        else:
            item.image.save(buf, format="PNG")
        path.write_bytes(buf.getvalue())
        paths.append(path)
    return paths


def class_of(name: str) -> str:
    """Class label from a file name such as ``fabric_02.png``."""
    return Path(name).stem.split("_")[0]
