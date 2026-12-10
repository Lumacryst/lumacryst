"""Regions drawn on the screen: box and lasso selection, and image crops.

Selecting by region (a rectangle dragged across the view, or a free-hand lasso)
needs to know where every drawn atom lands on the screen. That is a projection
through the window's camera, which is done here, headless, from a
:class:`~lumacryst.visual.scene.ViewCamera`, so it can be tested without a GPU and
gives the same answer as the picture on screen.

Every drawn copy of an atom counts: a periodic image inside the region selects the
atom it is an image of. Atoms that are hidden, cut away by a slice, or outside the
drawing range are not drawn, so they are never selected. Depth does not matter: an
atom behind another one is selected too, as in OVITO and VESTA, because a region
selects what is *in* it rather than what is in front.

Crops are boxes in fractions of the image, (left, top, right, bottom) with the
origin top-left, so one crop drawn on a small preview applies unchanged to the
picture saved at 4×.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lumacryst.visual.scene import RenderScene, ViewCamera

#: A crop that keeps everything.
FULL = (0.0, 0.0, 1.0, 1.0)
#: Smallest crop side, as a fraction of the image; anything smaller is a stray click.
MIN_CROP = 0.02


# --------------------------------------------------------------------- projection
def project(
    points: np.ndarray, camera: ViewCamera, size: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Screen positions (x right, y down, in pixels of ``size``) and depths.

    The depth is the distance in front of the camera along its axis. In perspective,
    points behind the camera (depth of zero or less) land nowhere useful. In an
    orthographic view the depth says nothing about what is seen: the camera is in
    the middle of the scene and points on both sides of it are drawn.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    width, height = float(size[0]), float(size[1])
    eye = np.asarray(camera.eye, float)
    forward = _unit(camera.forward)
    right = np.cross(forward, np.asarray(camera.up, float))
    if np.linalg.norm(right) < 1e-12:
        right = np.cross(forward, (1.0, 0.0, 0.0))
    right = _unit(right)
    up = np.cross(right, forward)
    offset = points - eye
    x, y, depth = offset @ right, offset @ up, offset @ forward
    aspect = width / max(height, 1e-9)
    if camera.orthographic:
        half_h = float(camera.ortho_height) / 2.0
        ndc_x = x / (half_h * aspect)
        ndc_y = y / half_h
    else:
        tan_half = np.tan(np.radians(float(camera.fov_y)) / 2.0)
        safe = np.where(depth > 1e-9, depth, 1e-9)
        ndc_x = x / (safe * tan_half * aspect)
        ndc_y = y / (safe * tan_half)
    screen = np.stack([(ndc_x + 1.0) * 0.5 * width, (1.0 - ndc_y) * 0.5 * height], axis=1)
    return screen, depth


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# --------------------------------------------------------------------- shapes
def box_polygon(start: Sequence[float], end: Sequence[float]) -> np.ndarray:
    """The rectangle between two corners, as a closed polygon (4 points)."""
    (x0, y0), (x1, y1) = start, end
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def inside(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which points lie inside a polygon (even-odd rule; works for a lasso that
    crosses itself, where the loops that overlap twice count as outside)."""
    poly = np.asarray(polygon, float).reshape(-1, 2)
    pts = np.asarray(points, float).reshape(-1, 2)
    result = np.zeros(len(pts), bool)
    if len(poly) < 3 or not len(pts):
        return result
    px, py = pts[:, 0], pts[:, 1]
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1, strict=True):
        crosses = (b > py) != (d > py)
        if not crosses.any():
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = a + (py - b) * (c - a) / (d - b)
        result ^= crosses & (px < x_at)
    return result


def polygon_area(polygon: np.ndarray) -> float:
    """Unsigned area (shoelace); a region of a few square pixels is a click."""
    poly = np.asarray(polygon, float).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def simplify(path: Sequence[Sequence[float]], spacing: float = 3.0) -> np.ndarray:
    """Drop lasso points closer than ``spacing`` pixels to the last kept one, so a
    slow hand does not make a polygon of thousands of points."""
    pts = np.asarray(path, float).reshape(-1, 2)
    if len(pts) < 3:
        return pts
    kept = [pts[0]]
    for p in pts[1:]:
        if np.hypot(*(p - kept[-1])) >= spacing:
            kept.append(p)
    return np.asarray(kept)


# --------------------------------------------------------------------- selection
def atoms_in_region(
    scene: RenderScene,
    camera: ViewCamera,
    size: tuple[float, float],
    polygon: np.ndarray,
    *,
    whole_sphere: bool = False,
) -> list[int]:
    """Indices of the atoms with a drawn copy inside ``polygon`` (screen pixels).

    By default an atom counts when its centre is inside. ``whole_sphere`` asks for
    the whole drawn disc to be inside instead (the disc's radius is estimated from
    the projection), for picking out a tight group without its neighbours.
    """
    found: set[int] = set()
    poly = np.asarray(polygon, float).reshape(-1, 2)
    if len(poly) < 3:
        return []
    for batch in scene.spheres:
        if batch.role != "atom" or not len(batch.centers):
            continue
        screen, depth = project(batch.centers, camera, size)
        ok = inside(poly, screen)
        if not camera.orthographic:
            # Only a perspective camera has a "behind". An orthographic one looks along
            # parallel lines and sits *at the centre* of what it shows, so half the
            # structure has a negative depth and is drawn all the same: asking for
            # depth > 0 there selected the front half only.
            ok &= depth > 0
        if whole_sphere and ok.any():
            ok &= _disc_inside(poly, screen, depth, batch.radii, camera, size)
        found.update(int(i) for i in batch.ids[ok])
    return sorted(found)


def _disc_inside(poly, screen, depth, radii, camera, size) -> np.ndarray:
    """Whether each projected disc lies wholly inside: eight points on its rim."""
    height = float(size[1])
    if camera.orthographic:
        r_px = np.asarray(radii, float) * height / float(camera.ortho_height)
    else:
        tan_half = np.tan(np.radians(float(camera.fov_y)) / 2.0)
        r_px = np.asarray(radii, float) * height / (2.0 * tan_half * np.maximum(depth, 1e-9))
    ok = np.ones(len(screen), bool)
    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        rim = screen + np.stack([np.cos(angle) * r_px, np.sin(angle) * r_px], axis=1)
        ok &= inside(poly, rim)
    return ok


# --------------------------------------------------------------------- crops
def normalise_crop(box: Sequence[float] | None) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) in [0, 1], ordered, and at least :data:`MIN_CROP`
    on a side; None or anything degenerate means the whole picture."""
    if box is None:
        return FULL
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    if x1 - x0 < MIN_CROP or y1 - y0 < MIN_CROP:
        return FULL
    return (x0, y0, x1, y1)


def is_full(box: Sequence[float] | None) -> bool:
    return normalise_crop(box) == FULL


def crop_pixels(box: Sequence[float] | None, width: int, height: int) -> tuple[int, int, int, int]:
    """The crop in whole pixels of a ``width`` × ``height`` picture (never empty)."""
    x0, y0, x1, y1 = normalise_crop(box)
    left, top = int(np.floor(x0 * width)), int(np.floor(y0 * height))
    right, bottom = int(np.ceil(x1 * width)), int(np.ceil(y1 * height))
    right = min(max(right, left + 1), width)
    bottom = min(max(bottom, top + 1), height)
    return left, top, right, bottom


def crop_image(image: np.ndarray, box: Sequence[float] | None) -> np.ndarray:
    """Cut an (H, W, …) picture to a crop box given in fractions."""
    height, width = image.shape[:2]
    left, top, right, bottom = crop_pixels(box, width, height)
    return np.ascontiguousarray(image[top:bottom, left:right])


def content_box(
    image: np.ndarray, background=None, margin: float = 0.03, tolerance: float = 6.0
) -> tuple[float, float, float, float]:
    """The crop that just holds what is drawn, with a margin.

    ``background`` is the canvas colour (0–1 or 0–255 RGB); without it the colour of
    the corners is taken. A transparent picture is cropped by its alpha instead.
    The margin is a fraction of the larger side of what was found.
    """
    img = np.asarray(image)
    height, width = img.shape[:2]
    scale = 255.0 if img.dtype != np.uint8 and img.max() <= 1.0 else 1.0
    rgb = img[..., :3].astype(float) * scale
    if img.shape[-1] == 4 and float(img[..., 3].min()) * scale < 250:
        mask = img[..., 3].astype(float) * scale > tolerance
    else:
        if background is None:
            corners = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
            bg = np.median(corners, axis=0)
        else:
            bg = np.asarray(background, float)[:3]
            bg = bg * 255.0 if bg.max() <= 1.0 else bg
        mask = np.abs(rgb - bg).max(axis=-1) > tolerance
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows) or not len(cols):
        return FULL
    pad = margin * max(rows[-1] - rows[0], cols[-1] - cols[0])
    box = (
        (cols[0] - pad) / width,
        (rows[0] - pad) / height,
        (cols[-1] + 1 + pad) / width,
        (rows[-1] + 1 + pad) / height,
    )
    return normalise_crop(box)
