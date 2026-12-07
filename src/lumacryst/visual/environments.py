"""Environment lighting (G12): what surrounds the structure and lights it.

An environment is a picture of everything around the scene, one pixel per direction
(an equirectangular map: columns are the compass direction, rows run from straight
up to straight down). Each pixel is the light arriving from there, so a bright
window gives a soft highlight and a sun gives a sharp one, and glossy and metallic
surfaces have something to reflect.

The four built in are computed here, so the app needs no image files and no
download. A photographed one (.hdr or .exr, from any HDRI library) is read by the
path tracer.

All maps are scaled so that their mean radiance over the sphere is 1: a white matte
surface then comes out about as bright as under the lighting presets, whatever the
map, and ``strength`` is the one exposure control.

The middle column faces the way the camera looks; the left edge is behind it.
"""

from __future__ import annotations

import numpy as np

ENVIRONMENTS = ("sky", "sunset", "softbox", "overcast")
LABELS = {
    "sky": "Clear sky: blue, with a sun",
    "sunset": "Sunset: warm, low sun",
    "softbox": "Softboxes: a dark studio with three lamps",
    "overcast": "Overcast: bright from above, no sun",
}


class EnvironmentError_(ValueError):
    pass


def directions(height: int) -> tuple[np.ndarray, np.ndarray]:
    """(azimuth, elevation) in radians of every pixel of a map ``height`` rows tall.
    Azimuth 0 is where the camera looks, positive to its right; elevation is +π/2
    straight up."""
    width = 2 * height
    az = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    el = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    return np.meshgrid(az, el)


def solid_angles(height: int) -> np.ndarray:
    """Solid angle of each pixel (sr); they add up to 4π."""
    _az, el = directions(height)
    return np.cos(el) * (np.pi / height) * (2 * np.pi / (2 * height))


def mean_radiance(image: np.ndarray) -> float:
    """Mean over the sphere of the luminance of an equirectangular map."""
    image = np.asarray(image, dtype=np.float64)
    weights = solid_angles(image.shape[0])
    if image.shape[1] != 2 * image.shape[0]:  # any aspect: weight by row only
        el = np.pi / 2 - (np.arange(image.shape[0]) + 0.5) / image.shape[0] * np.pi
        weights = np.repeat(np.cos(el)[:, None], image.shape[1], axis=1)
    luminance = image[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    return float((luminance * weights).sum() / weights.sum())


def normalised(image: np.ndarray) -> np.ndarray:
    mean = mean_radiance(image)
    if not np.isfinite(mean) or mean <= 0:
        raise EnvironmentError_("the environment is black or not a picture of light")
    return (np.asarray(image, dtype=np.float32)[..., :3] / mean).astype(np.float32)


def _lobe(az, el, at_az, at_el, width):
    """A round patch of light around one direction: 1 at its centre, Gaussian edge."""
    cos = np.sin(el) * np.sin(at_el) + np.cos(el) * np.cos(at_el) * np.cos(az - at_az)
    angle = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.exp(-0.5 * (angle / width) ** 2)


def environment(name: str, height: int = 128) -> np.ndarray:
    """A built-in environment as an (H, 2H, 3) float32 map of linear radiance, mean 1."""
    if name not in ENVIRONMENTS:
        raise EnvironmentError_(f"unknown environment {name!r}; choose from {ENVIRONMENTS}")
    if height < 8:
        raise EnvironmentError_("an environment map needs at least 8 rows")
    az, el = directions(height)
    up = np.clip(np.sin(el), 0.0, 1.0)  # 0 at the horizon, 1 overhead
    down = np.clip(-np.sin(el), 0.0, 1.0)
    rgb = np.zeros((*az.shape, 3))
    behind_left = np.radians(-140.0)  # over the viewer's left shoulder

    def add(colour, amount):
        rgb[...] += np.asarray(colour)[None, None, :] * np.asarray(amount)[..., None]

    if name == "sky":
        add((0.35, 0.55, 1.0), 0.6 + 0.4 * (1 - up) ** 3)  # paler towards the horizon
        add((1.0, 1.0, 1.0), 1.2 * (1 - up) ** 8)
        rgb[el < 0] = 0.0
        add((0.30, 0.27, 0.24), 0.5 * (el < 0))  # the ground, lit by the sky
        add((1.0, 0.96, 0.9), 400.0 * _lobe(az, el, behind_left, np.radians(50.0), 0.03))
    elif name == "sunset":
        add((0.25, 0.3, 0.55), 0.25 + 0.5 * up)
        add((1.0, 0.45, 0.15), 1.6 * np.exp(-((el / 0.25) ** 2)) * (el >= 0))
        rgb[el < 0] = 0.0
        add((0.12, 0.09, 0.08), 0.5 * (el < 0))
        add((1.0, 0.55, 0.25), 250.0 * _lobe(az, el, np.radians(-110.0), np.radians(8.0), 0.035))
    elif name == "softbox":
        add((1.0, 1.0, 1.0), 0.03)  # the dark room
        add((1.0, 0.98, 0.95), 14.0 * _lobe(az, el, behind_left, np.radians(40.0), 0.28))
        add((0.9, 0.95, 1.0), 3.5 * _lobe(az, el, np.radians(120.0), np.radians(15.0), 0.4))
        add((1.0, 1.0, 1.0), 6.0 * _lobe(az, el, np.radians(20.0), np.radians(25.0), 0.12))
    else:  # overcast: the standard overcast sky, three times brighter overhead
        add((0.92, 0.95, 1.0), (1 + 2 * up) / 3 * (el >= 0))
        add((0.35, 0.34, 0.33), 0.35 * (0.4 + 0.6 * (1 - down)) * (el < 0))
    return normalised(rgb)


def is_builtin(name: str) -> bool:
    return name in ENVIRONMENTS
