"""Fill a region with atoms or molecules (B37)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.geometry import get_distances

from lumacryst.builders.fill import (
    FillError,
    count_for_density,
    fill_region,
    region_volume,
    species_atoms,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import FillRegion, Step, StepError


def test_density_gives_the_textbook_count():
    cell = np.eye(3) * 30.0
    # liquid water: 1 g/cm3 is 0.03343 molecules per cubic angstrom
    assert count_for_density("H2O", cell, (0, 0, 0), (1, 1, 1), 1.0) == round(0.033428 * 27000)
    assert count_for_density("H2O", cell, (0, 0, 0.5), (1, 1, 1), 1.0) == round(0.033428 * 13500)
    assert region_volume(cell, (0, 0, 0.25), (1, 1, 0.75)) == pytest.approx(13500.0)
    assert len(species_atoms("Ar")) == 1 and len(species_atoms("H2O")) == 3
    with pytest.raises(FillError):
        species_atoms("Notamolecule9")


def test_water_above_a_slab_keeps_its_distance_and_its_shape():
    slab = fcc111("Pt", (4, 4, 3), vacuum=10.0)
    slab.pbc = True
    top = slab.get_scaled_positions()[:, 2].max()
    out, report = fill_region(slab, "H2O", 12, lo=(0, 0, top + 0.1), hi=(1, 1, 0.97), seed=4)
    n = len(slab)
    assert report.placed == 12 and len(out) == n + 36 and not report.warnings
    assert np.allclose(out.positions[:n], slab.positions) and len(slab) == 48  # input untouched
    assert out.get_chemical_symbols()[n : n + 3] == ["O", "H", "H"]
    # every molecule is still a water molecule...
    water = out.positions[n:].reshape(12, 3, 3)
    oh = np.linalg.norm(water[:, 1:] - water[:, :1], axis=2)
    assert np.allclose(oh, oh[0, 0], atol=1e-9) and 0.9 < oh[0, 0] < 1.05
    # ...in the region asked for, and no atom of one is within 2 A of anything else
    assert out.get_scaled_positions(wrap=False)[n:, 2].min() > top
    _, d = get_distances(out.positions[n:], out.positions, cell=out.cell, pbc=out.pbc)
    for k in range(12):
        block = d[3 * k : 3 * k + 3].copy()
        block[:, n + 3 * k : n + 3 * k + 3] = np.inf  # its own atoms
        assert block.min() >= 2.0 - 1e-9
    # the same seed is the same structure; another seed is not
    again, _ = fill_region(slab, "H2O", 12, lo=(0, 0, top + 0.1), hi=(1, 1, 0.97), seed=4)
    other, _ = fill_region(slab, "H2O", 12, lo=(0, 0, top + 0.1), hi=(1, 1, 0.97), seed=5)
    assert np.array_equal(again.positions, out.positions)
    assert not np.allclose(other.positions, out.positions)


def test_a_full_region_reports_what_did_not_fit():
    box = Atoms(cell=[8, 8, 8], pbc=True)
    out, report = fill_region(box, "Ar", 400, min_distance=3.0, seed=1)
    assert 0 < report.placed < 400 and len(out) == report.placed
    assert report.warnings and "did not fit" in report.summary()
    _, d = get_distances(out.positions, cell=out.cell, pbc=True)
    assert d[np.triu_indices(len(out), 1)].min() >= 3.0 - 1e-9  # across the boundary too
    for bad in ({"lo": (0, 0, 0.6), "hi": (1, 1, 0.5)}, {"hi": (1, 1, 1.4)}, {"count": 0}):
        kw = {"count": 5, **bad}
        with pytest.raises(FillError):
            fill_region(box, "Ar", kw.pop("count"), **kw)
    with pytest.raises(FillError):
        fill_region(Atoms("He"), "Ar", 3)  # no cell


def test_fill_step_round_trips_and_undoes():
    slab = fcc111("Cu", (3, 3, 2), vacuum=9.0)
    slab.pbc = True
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(slab)))
    step = FillRegion("CO2", 6, (0, 0, 0.6), (1, 1, 0.95), 2.0, 11)
    assert Step.from_dict(step.to_dict()) == step
    doc.apply(step)
    assert len(doc.data.structure) == 18 + 18 and doc.undo_label == "Fill with 6 CO2"
    first = doc.data.structure.positions.copy()
    doc.undo()
    doc.apply(step)
    assert np.array_equal(doc.data.structure.positions, first)  # a replay is the same
    with pytest.raises(StepError):
        doc.apply(FillRegion("Ar", 5, (0, 0, 0.02), (1, 1, 0.03), 6.0, 0))  # nothing fits


def test_molten_salt_mixture_has_the_right_composition():
    """FLiBe is 2 LiF : 1 BeF2, so Li : Be : F is 2 : 1 : 4, at the density asked."""
    from collections import Counter

    from lumacryst.builders.fill import (
        SALT_IMPURITIES,
        SALT_MIXTURES,
        fill_mixture,
        mixture_counts,
        parse_components,
    )

    cell = np.eye(3) * 20.0
    parts, density = SALT_MIXTURES["FLiBe (2 LiF : 1 BeF2)"]
    counts = mixture_counts(parts, cell, (0, 0, 0), (1, 1, 1), density)
    assert counts["LiF"] == 2 * counts["BeF2"]
    mass = counts["LiF"] * 25.939 + counts["BeF2"] * 47.009  # g/mol of the formula units
    assert mass / (8000 * 0.602214076) == pytest.approx(density, rel=0.02)
    extra = parse_components("CrF2: 2, HF:1, Te")
    assert extra == [("CrF2", 2), ("HF", 1), ("Te", 1)]
    box = Atoms(cell=cell, pbc=True)
    out, reports = fill_mixture(box, [*counts.items(), *extra], min_distance=1.6, seed=3)
    assert [r.placed for r in reports] == [r.asked for r in reports]
    n = Counter(out.get_chemical_symbols())
    assert n["Li"] == counts["LiF"] and n["Be"] == counts["BeF2"]
    assert n["F"] == counts["LiF"] + 2 * counts["BeF2"] + 2 * 2 + 1
    assert n["Cr"] == 2 and n["H"] == 1 and n["Te"] == 1
    _, d = get_distances(out.positions, cell=out.cell, pbc=True)
    assert d[np.triu_indices(len(out), 1)].min() > 0.9  # only bonded pairs are close
    again, _ = fill_mixture(box, [*counts.items(), *extra], min_distance=1.6, seed=3)
    assert np.array_equal(again.positions, out.positions)
    # every impurity on offer and every salt can be built, and tritium has its mass
    for name in SALT_IMPURITIES:
        assert len(species_atoms(name)) >= 1
    for parts, _rho in SALT_MIXTURES.values():
        assert all(len(species_atoms(name)) >= 2 for name in parts)
    assert species_atoms("TF").get_masses()[0] == pytest.approx(3.016, abs=1e-3)
    for bad in ("CrF2: x", "Unobtainium: 2", "HF: 0"):
        with pytest.raises(FillError):
            parse_components(bad)
    # the step carries the mixture and replays to the same atoms
    step = FillRegion("FLiBe", 3, (0, 0, 0), (1, 1, 1), 1.6, 5, (("LiF", 2), ("BeF2", 1)))
    assert Step.from_dict(step.to_dict()) == step
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(box)))
    doc.apply(step)
    assert sorted(doc.data.structure.symbols) == sorted(["Li", "F"] * 2 + ["Be", "F", "F"])
    assert doc.undo_label == "Fill with FLiBe"
