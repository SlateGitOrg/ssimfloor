"""Image preparation: orientation, metadata, alpha and size."""

from __future__ import annotations

from PIL import Image, ImageOps


def prepare(image: Image.Image, max_edge: int | None = None) -> Image.Image:
    """Return a clean RGB copy ready for encoding.

    * the EXIF orientation is applied to the pixels;
    * every piece of metadata (EXIF, GPS, ICC, text chunks) is dropped, because the result is
      rebuilt from raw pixel bytes;
    * transparency is flattened onto white;
    * if ``max_edge`` is set and the long edge is larger, the image is shrunk with Lanczos
      (never enlarged).
    """
    upright = ImageOps.exif_transpose(image)
    if upright.mode in ("RGBA", "LA", "PA") or "transparency" in upright.info:
        rgba = upright.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        rgb = canvas.convert("RGB")
    else:
        rgb = upright.convert("RGB")
    clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    if max_edge is not None:
        if max_edge < 1:
            raise ValueError("max_edge must be positive")
        long_edge = max(clean.size)
        if long_edge > max_edge:
            scale = max_edge / long_edge
            size = (max(1, round(clean.width * scale)), max(1, round(clean.height * scale)))
            clean = clean.resize(size, Image.Resampling.LANCZOS)
    return clean
