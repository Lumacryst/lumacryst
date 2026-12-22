"""Saving a rendered picture in the format its file name asks for.

Pillow chooses the format from the suffix, but not every format takes what a
renderer produces: PDF and JPEG have no transparency, and handing either an RGBA
array raises. The picture is laid over white for those, which is what a page is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Suffixes written as a picture (pixels), and whether the format keeps transparency.
RASTER_FORMATS = {
    ".png": True, ".tif": True, ".tiff": True, ".webp": True,
    ".jpg": False, ".jpeg": False, ".pdf": False, ".bmp": False,
}  # fmt: skip


class ImageError(ValueError):
    """The picture cannot be saved under that name."""


def suffix_for_filter(path: str | Path, chosen_filter: str, filters: str = "") -> Path:
    """``path`` with the suffix of the file-dialog filter the user picked.

    A save dialog hands back the name as typed. Choosing "PDF (*.pdf)" and leaving
    the suggested ``structure.png`` in the box used to write a PNG, because the
    name said so; the filter is the more deliberate of the two choices, so it wins
    whenever the name's suffix is not one the filter lists.

    Some file dialogs (the desktop portal on Linux) hand back the filter's name
    without its patterns; ``filters``, the ";;"-separated list the dialog was given,
    finds the patterns of such a name.
    """
    path = Path(path)
    chosen_filter = (chosen_filter or "").strip()
    if "(" not in chosen_filter and chosen_filter and filters:
        for entry in filters.split(";;"):
            if entry.split("(")[0].strip().lower() == chosen_filter.lower():
                chosen_filter = entry
                break
    inside = chosen_filter[chosen_filter.rfind("(") + 1 : chosen_filter.rfind(")")]
    wanted = [p.strip().lstrip("*").lower() for p in inside.split() if p.strip().startswith("*.")]
    if not wanted or path.suffix.lower() in wanted:
        return path
    return path.with_suffix(wanted[0])


def flatten(image: np.ndarray, background=(255, 255, 255)) -> np.ndarray:
    """RGB from RGBA, laid over ``background``; RGB is returned as it is."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 4:
        return image
    alpha = image[..., 3:4].astype(np.float32) / 255.0
    over = image[..., :3].astype(np.float32) * alpha
    over += np.asarray(background, np.float32) * (1.0 - alpha)
    return np.clip(over + 0.5, 0, 255).astype(np.uint8)


def save_picture(image: np.ndarray, path: str | Path, dpi: float | None = None) -> Path:
    """Write an RGB(A) uint8 array to ``path`` in the format of its suffix."""
    from PIL import Image

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in RASTER_FORMATS:
        known = ", ".join(sorted(RASTER_FORMATS))
        raise ImageError(f"cannot save a picture as {suffix or 'a file with no suffix'} ({known})")
    if not RASTER_FORMATS[suffix]:
        image = flatten(image)
    options = {"dpi": (dpi, dpi)} if dpi else {}
    if suffix == ".pdf":
        options["resolution"] = float(dpi or 300.0)
    if suffix in (".jpg", ".jpeg"):
        options["quality"] = 95
    Image.fromarray(np.ascontiguousarray(image)).save(path, **options)
    return path
