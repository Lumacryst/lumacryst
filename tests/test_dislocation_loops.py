"""Prismatic dislocation loops (R53)."""

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.dislocation_loop import build_loop, closest_pair, solid_angle


def test_solid_angle_of_a_disc():
    turns = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = np.c_[np.cos(turns), np.sin(turns), np.zeros_like(turns)] * 3.0
    centre = np.zeros(3)
    points = np.array([[0, 0, 1e-6], [0, 0, -1e-6], [0, 0, 4.0], [9, 0, 0], [0, 0, 1e4]])
    omega = solid_angle(points, centre, ring)
    on_axis = 2 * np.pi * (1 - 4 / np.hypot(4, 3))  # a disc of radius 3 seen from 4 away
    assert abs(omega[0]) == pytest.approx(2 * np.pi, abs=1e-3)
    assert omega[0] == pytest.approx(-omega[1], abs=1e-3)  # the jump of 4π across it
    assert abs(omega[2]) == pytest.approx(on_axis, rel=1e-3)
    assert omega[3] == pytest.approx(0, abs=1e-9) and abs(omega[4]) < 1e-6


@pytest.mark.parametrize(
    ("lattice", "a", "plane", "kind", "planes", "fault"),
    [("fcc", 3.61, (1, 1, 1), "vacancy", 1, "intrinsic"),
     ("fcc", 3.61, (1, 1, 1), "interstitial", 1, "extrinsic"),
     ("bcc", 2.87, (1, 1, 1), "vacancy", 3, ""),
     ("bcc", 2.87, (1, 0, 0), "interstitial", 2, "")],
)  # fmt: skip
def test_loops_take_out_or_put_in_the_planes(lattice, a, plane, kind, planes, fault):
    crystal = bulk("Cu" if lattice == "fcc" else "Fe", lattice, a=a, cubic=True).repeat((8, 8, 8))
    out, report = build_loop(crystal, plane, 6.0, kind)
    assert report.planes == planes and report.fault == fault
    change = len(out) - len(crystal)
    assert change == (report.added if kind == "interstitial" else -report.removed)
    assert abs(change) > 5
    assert closest_pair(out, a) > 0.6 * a / np.sqrt(2)
    step = out.positions[:20] - crystal.positions[:20]
    frac = np.linalg.solve(crystal.cell.array.T, step.T).T
    far = np.linalg.norm((frac - np.round(frac)) @ crystal.cell.array, axis=1)
    assert far.max() < 0.3  # atoms at the cell's corner barely move


def test_loops_refuse_what_they_cannot_build():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((6, 6, 6))
    with pytest.raises(BuildError, match="111"):
        build_loop(cu, (1, 0, 0), 5.0)
    with pytest.raises(BuildError, match="too large"):
        build_loop(cu, (1, 1, 1), 12.0)
    with pytest.raises(BuildError, match="fcc or bcc"):
        build_loop(bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((4, 4, 4)), (1, 1, 1))


def test_loop_step_and_python():
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import InsertLoop, Step

    crystal = bulk("Fe", "bcc", a=2.87, cubic=True).repeat((8, 8, 8))
    data = DataCollection(structure=Structure.from_ase(crystal))
    step = InsertLoop((1, 1, 1), 6.0, "vacancy", (0.5, 0.5, 0.5))
    out = step.apply(data)
    assert len(out.structure) < len(crystal)
    assert "½<1 1 1>" in out.metadata["dislocation"]
    assert Step.from_dict(step.to_dict()) == step
    space = {"atoms": crystal.copy()}
    exec("\n".join(step.python()), space)
    assert np.allclose(space["atoms"].positions, out.structure.to_ase().positions)
