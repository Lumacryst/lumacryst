"""Spin spirals: the builder, the pipeline step, the display and VASP inputs (L05)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.spin_spiral import (
    SpiralError,
    approximant,
    arrow_length,
    build_spiral,
    moment_vectors,
    spin_basis,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import SpinSpiral, Step, StepError
from lumacryst.support import gallery


def cesii() -> Structure:
    return gallery.by_key("cesii").build().structure


def test_the_approximant_is_the_nearest_fraction_and_sets_the_cell():
    fit = approximant((0.27806, 0.0, 0.1936), max_repeat=8)
    assert fit.used == (Fraction(2, 7), Fraction(0), Fraction(1, 5))
    assert fit.repeats == (7, 1, 5)
    assert fit.error == pytest.approx(abs(2 / 7 - 0.27806))
    # more room, a closer fraction
    assert approximant((0.27806, 0, 0.1936), max_repeat=12).used[0] == Fraction(3, 11)
    # negative and beyond one: reduced into [0, 1)
    assert approximant((-0.25, 1.5, 0), 8).used == (Fraction(3, 4), Fraction(1, 2), 0)


def test_what_is_not_a_spiral_is_refused():
    with pytest.raises(SpiralError, match="ferromagnet"):
        approximant((0, 0, 0))
    with pytest.raises(SpiralError, match="ferromagnet"):
        approximant((0.01, 0, 0), max_repeat=4)  # rounds to zero
    with pytest.raises(SpiralError, match="along the axis"):
        spin_basis(cesii().cell, (0, 0, 0.25), "cycloid", (0, 0, 1))
    with pytest.raises(SpiralError, match="no atom carries a moment"):
        build_spiral(cesii(), (0.25, 0, 0), elements=("Fe",))
    with pytest.raises(SpiralError, match="kind"):
        spin_basis(cesii().cell, (0.25, 0, 0), "screw")


def test_a_cycloid_turns_in_the_plane_of_k_and_the_axis():
    r = build_spiral(cesii(), (0.27806, 0, 0.1936), "cycloid", (0, 0, 1), major=1.024,
                     minor=0.71)  # fmt: skip
    assert np.allclose(r.e1, [0, 0, 1])  # the axis, c
    assert np.allclose(r.e2, [np.sqrt(3) / 2, 0.5, 0])  # along a*, the part of k across c
    m = r.structure.get_property("initial_magmoms")
    assert m.shape == (210, 3)
    assert len(r.magnetic) == 70 and set(r.structure.symbols[i] for i in r.magnetic) == {"Ce"}
    others = np.setdiff1d(np.arange(210), r.magnetic)
    assert np.allclose(m[others], 0)
    sizes = np.linalg.norm(m[list(r.magnetic)], axis=1)
    assert sizes.max() == pytest.approx(1.024, abs=0.01)
    assert sizes.min() == pytest.approx(0.71, abs=0.01)


def test_a_helix_turns_about_k():
    s = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True))
    r = build_spiral(s, (0, 0, 0.25), "helix", (1, 0, 0))
    k = np.array([0, 0, 1.0])
    m = r.structure.get_property("initial_magmoms")
    assert np.allclose(m @ k, 0)
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    assert r.approximant.repeats == (1, 1, 4)


def test_the_step_is_saved_and_reopened_unchanged():
    step = SpinSpiral((0.27806, 0.0, 0.1936), "cycloid", (0, 0, 1), 1.024, 0.71, 15.0,
                      ("Ce",), 8)  # fmt: skip
    again = Step.from_dict(step.to_dict())
    assert again == step
    out = again.apply(DataCollection(structure=cesii()))
    assert len(out.structure) == 210
    with pytest.raises(StepError):
        SpinSpiral((0.0, 0.0, 0.0)).apply(DataCollection(structure=cesii()))


def test_non_collinear_moments_are_drawn_as_vectors_and_collinear_ones_as_before():
    from lumacryst.visual.moments import display_moments

    data = SpinSpiral((0.25, 0, 0), major=2.0).apply(DataCollection(structure=cesii()))
    vectors, collinear = display_moments(data)
    assert not collinear and vectors.shape == (24, 3)
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    vectors, collinear = moment_vectors(Structure.from_ase(atoms))
    assert collinear and np.allclose(vectors[:, 2], [2.0, -2.0]) and np.allclose(vectors[:, :2], 0)
    assert moment_vectors(Structure.from_ase(bulk("Cu", "fcc", a=3.6))) is None


def test_vasp_inputs_of_a_spiral_are_non_collinear():
    from lumacryst.io.vasp_inputs import VaspSettings, prepare

    data = SpinSpiral((0.27806, 0, 0.1936), major=1.024, minor=0.71).apply(
        DataCollection(structure=cesii())
    )
    files = prepare(data, VaspSettings(task="static"))[0]
    lines = {line.split("=")[0].strip(): line for line in files.incar.splitlines() if "=" in line}
    assert ".TRUE." in lines["LNONCOLLINEAR"]
    assert "ISPIN" not in lines
    assert "0 0 1" in lines["SAXIS"]
    assert "# LSORBIT" in lines  # offered for the 4f moments, not forced
    values = np.array(lines["MAGMOM"].split("=", 1)[1].split("!")[0].split(), float)
    written = values.reshape(-1, 3)
    assert np.allclose(written, files.structure.get_property("initial_magmoms"), atol=1e-3)
    assert any("vasp_ncl" in note for note in files.notes)


def test_collinear_vasp_inputs_are_unchanged():
    from lumacryst.io.vasp_inputs import VaspSettings, prepare

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    files = prepare(DataCollection(structure=Structure.from_ase(atoms)),
                    VaspSettings(task="static"))[0]  # fmt: skip
    assert "LNONCOLLINEAR" not in files.incar
    assert "ISPIN = 2" in files.incar


def test_arrows_reach_most_of_the_way_to_the_next_magnetic_atom():
    r = build_spiral(cesii(), (0.25, 0, 0))
    assert arrow_length(r.structure, r.magnetic) == pytest.approx(0.9 * 4.083, abs=0.01)


def test_the_cesii_example_is_the_refined_cycloid():
    example = gallery.by_key("cesii_cycloid")
    assert isinstance(example.step, SpinSpiral)
    assert example.step.k == (0.27806, 0.0, 0.1936)
    assert (example.step.major, example.step.minor) == (1.024, 0.71)
    data = example.step.apply(example.build())
    assert len(data.structure) == 210


def test_pymatgen_takes_a_spiral_and_gives_it_back():
    """pymatgen's symmetry tools hash the moments: arrays failed (the Elastic window
    refits on every edit), its own Magmom type works, and the way back keeps x y z."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    example = gallery.by_key("cesii_cycloid")
    s = example.step.apply(example.build()).structure
    pmg = s.to_pymatgen()
    assert SpacegroupAnalyzer(pmg).get_space_group_number() == 164
    back = Structure.from_pymatgen(pmg)
    assert np.allclose(back.get_property("initial_magmoms"), s.get_property("initial_magmoms"))
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])  # collinear moments are left as they were
    again = Structure.from_pymatgen(Structure.from_ase(atoms).to_pymatgen())
    assert np.allclose(again.get_property("initial_magmoms"), [2.0, -2.0])
