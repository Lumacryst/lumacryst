"""Moving and turning a selection with the mouse (B28): the arithmetic.

The window turns mouse travel in pixels into a shift or a rotation with these
functions, shows the result as a preview, and applies it as one
``TransformAtoms`` step when the user accepts. Nothing here knows about Qt.
"""

from __future__ import annotations

import numpy as np

DEGREES_PER_PIXEL = 0.5
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def screen_axes(forward, up) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors pointing right and up on the screen, for a camera looking
    along ``forward`` with ``up`` roughly upwards."""
    f = np.asarray(forward, float)
    f = f / np.linalg.norm(f)
    right = np.cross(f, np.asarray(up, float))
    right /= np.linalg.norm(right)
    return right, np.cross(right, f)


def drag_shift(dx: float, dy: float, forward, up, per_pixel: float, axis: str | None = None):
    """The shift (Å) for a mouse movement of (dx, dy) pixels, y growing downwards.

    Free, the selection follows the pointer in the plane of the screen. Locked to
    an axis, it moves along that axis only, by the part of the pointer's movement
    that lies along the axis as it appears on screen.
    """
    right, screen_up = screen_axes(forward, up)
    free = (right * dx - screen_up * dy) * per_pixel
    if axis is None:
        return free
    direction = np.asarray(AXES[axis], float)
    return direction * float(free @ direction)


def rotation_about(axis, degrees: float) -> np.ndarray:
    """Rotation matrix about ``axis`` by ``degrees`` (Rodrigues)."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    t = np.radians(degrees)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * (cross @ cross)


def drag_rotation(dx: float, forward, axis: str | None = None) -> tuple[np.ndarray, float]:
    """The rotation for a sideways mouse movement of ``dx`` pixels: about the line
    of sight when free, about a Cartesian axis when locked. Returns the matrix and
    the angle in degrees."""
    degrees = dx * DEGREES_PER_PIXEL
    about = np.asarray(AXES[axis], float) if axis else -np.asarray(forward, float)
    return rotation_about(about, degrees), degrees


def moved(positions, mode: str, centre, shift=None, rotation=None) -> np.ndarray:
    """Positions after the move: x' = R (x − centre) + centre + shift."""
    p = np.asarray(positions, float)
    if mode == "rotate":
        return (p - centre) @ np.asarray(rotation, float).T + centre
    return p + np.asarray(shift, float)
