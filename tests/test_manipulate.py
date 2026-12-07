"""Moving and turning a selection with the mouse (B28)."""

import numpy as np
import pytest

from lumacryst.visual.manipulate import (
    drag_rotation,
    drag_shift,
    moved,
    rotation_about,
    screen_axes,
)


def test_the_arithmetic():
    # Looking down -z with y up: right is +x, screen-up is +y.
    right, up = screen_axes((0, 0, -1), (0, 1, 0))
    assert np.allclose(right, (1, 0, 0)) and np.allclose(up, (0, 1, 0))
    # 10 px right and 5 px down at 0.1 A per pixel.
    assert np.allclose(drag_shift(10, 5, (0, 0, -1), (0, 1, 0), 0.1), (1.0, -0.5, 0.0))
    assert np.allclose(drag_shift(10, 5, (0, 0, -1), (0, 1, 0), 0.1, "y"), (0, -0.5, 0))
    assert np.allclose(drag_shift(10, 5, (0, 0, -1), (0, 1, 0), 0.1, "z"), 0)  # into the screen
    r = rotation_about((0, 0, 1), 90)
    assert np.allclose(r @ (1, 0, 0), (0, 1, 0)) and np.allclose(r @ r.T, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)
    matrix, degrees = drag_rotation(60, (0, 0, -1))  # free: about the line of sight
    assert degrees == 30 and np.allclose(matrix, rotation_about((0, 0, 1), 30))
    matrix, _ = drag_rotation(180, (0, 0, -1), "x")
    assert np.allclose(matrix, rotation_about((1, 0, 0), 90))
    p = np.array([[1.0, 0, 0], [3.0, 0, 0]])
    assert np.allclose(moved(p, "move", p.mean(0), shift=(0, 2, 0)), p + np.array([0, 2, 0]))
    turned = moved(p, "rotate", p.mean(0), rotation=rotation_about((0, 0, 1), 90))
    assert np.allclose(turned, [[2, -1, 0], [2, 1, 0]])  # about the middle, lengths kept
