"""Molten-salt interface analysis (M13, M14, B38)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.io import read

from lumacryst.analysis.salt import (
    SaltError,
    coordination_series,
    dissolved,
    formal_charges,
    species_profile,
)
from lumacryst.builders.fill import fill_mixture
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.codes import write_input
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import SetProperty


@pytest.fixture(scope="module")
def cell():
    slab = fcc111("Ni", (4, 4, 4), vacuum=12.0)
    slab.pbc = True
    top = slab.get_scaled_positions()[:, 2].max()
    parts = [("LiF", 16), ("BeF2", 8), ("CrF2", 2)]
    out, _ = fill_mixture(slab, parts, lo=(0, 0, top + 0.07), hi=(1, 1, 0.97),
                          min_distance=1.6, seed=1)  # fmt: skip
    return slab, out


def test_formal_charges_are_neutral_for_a_stoichiometric_salt(cell):
    slab, out = cell
    salt = range(len(slab), len(out))
    report = formal_charges(out, salt)
    assert report.neutral and report.total == 0
    assert report.per_element == {"Be": (8, 2.0), "Cr": (2, 2.0), "F": (36, -1.0), "Li": (16, 1.0)}
    assert not report.charges[: len(slab)].any()  # the alloy is left at zero
    # Chromium as Cr(III) with only two fluorines each is not neutral, and says so.
    off = formal_charges(out, salt, {"Cr": 3.0})
    assert off.total == 2.0 and "not neutral" in off.summary()
    assert formal_charges(Atoms("XeF2", positions=np.eye(3)), None).unknown == ["Xe"]
    with pytest.raises(SaltError):
        formal_charges(out, [10_000])


def test_profile_counts_every_atom_and_finds_the_surface(cell):
    slab, out = cell
    profile = species_profile([out, out], bin_width=0.5)
    slice_volume = out.get_volume() / len(profile.centres)
    for element, n in (("Ni", 64), ("Li", 16), ("Be", 8), ("F", 36), ("Cr", 2)):
        assert profile.density[element].sum() * slice_volume == pytest.approx(n)
    top = slab.positions[:, 2].max()
    assert abs(profile.interface("Ni") - top) < 0.5 and profile.frames == 2
    # the salt is above the alloy, not inside it
    below = profile.centres < top - 1.0
    assert profile.density["F"][below].sum() == 0
    with pytest.raises(SaltError):
        species_profile([])


def test_dissolved_follows_an_atom_across_the_cell_boundary(cell):
    slab, out = cell
    alloy = range(len(slab))
    frames = [out.copy() for _ in range(4)]
    leaver = int(np.argmax(slab.positions[:, 2]))
    for k, frame in enumerate(frames):
        frame.positions[leaver, 2] += 4.0 * k  # leaves, and by the last frame wraps past the top
        frame.wrap()
    assert frames[3].positions[leaver, 2] < slab.positions[:, 2].max()  # wrapped below the top
    result = dissolved(frames, alloy, margin=2.5)
    assert list(result.counts) == [0, 1, 1, 1] and result.atoms == [leaver]
    assert result.first_frame == {leaver: 1} and result.by_element == {"Ni": 1}
    assert "1 alloy atom is" in result.summary()
    assert "No alloy atom" in dissolved([out], alloy).summary()
    with pytest.raises(SaltError):
        dissolved(frames, [])


def test_coordination_counts_fluorine_round_a_cation():
    # Be at the centre of four F at 1.55 A, then one of them pulled away.
    d = 1.55 / np.sqrt(3)
    corners = d * np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)])
    first = Atoms("BeF4", positions=np.vstack([[0, 0, 0], corners]) + 6.0, cell=[12] * 3, pbc=True)
    second = first.copy()
    second.positions[1] += (3.0, 3.0, 3.0)
    series = coordination_series([first, second], "Be", "F", cutoff=2.0)
    assert list(series.mean) == [4.0, 3.0] and series.histogram == {3: 0.5, 4: 0.5}
    assert "3.50 F" in series.summary()
    with pytest.raises(SaltError):
        coordination_series([first], "Cr", "F")


def test_charges_reach_a_lammps_data_file(cell, tmp_path):
    slab, out = cell
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(out)))
    report = formal_charges(out, range(len(slab), len(out)))
    doc.apply(SetProperty("initial_charges", tuple(report.charges), (), "e"))
    path = tmp_path / "salt.data"
    written = write_input(doc.data, path, "lammps")
    assert any("atom_style charge" in line for line in written.prepared)
    back = read(path, format="lammps-data", atom_style="charge")
    assert len(back) == len(out) and back.get_initial_charges().sum() == pytest.approx(0.0)
    assert sorted(set(np.round(back.get_initial_charges(), 6))) == [-1.0, 0.0, 1.0, 2.0]
    # A structure with no charges is written as it always was.
    plain = Document.from_data(DataCollection(structure=Structure.from_ase(slab)))
    assert not any("charge" in line for line in write_input(plain.data, path, "lammps").prepared)
