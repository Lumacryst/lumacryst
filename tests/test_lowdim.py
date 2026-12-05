"""Tubes, ribbons, wires and hydrogen caps (B08, B22, B20, B25)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, graphene

from lumacryst.builders.lowdim import (
    BuildError,
    nanoribbon,
    nanotube,
    nanowire,
    passivate,
    ribbon_from_sheet,
    tube_diameter,
)

#: The graphene lattice constant ASE builds a tube from.
A_GRAPHENE = 2.46


def _textbook_diameter(n: int, m: int, bond: float = 1.42) -> float:
    """d = a√(n² + nm + m²)/π, the diameter an (n, m) tube is defined to have."""
    return bond * np.sqrt(3) * np.sqrt(n * n + n * m + m * m) / np.pi


def test_a_tube_has_the_diameter_its_indices_say():
    armchair = nanotube(6, 6, length=2)
    assert tube_diameter(armchair) == pytest.approx(_textbook_diameter(6, 6), abs=0.02)
    assert tuple(armchair.pbc) == (False, False, True)
    assert len(armchair) == 48

    zigzag = nanotube(10, 0)
    assert tube_diameter(zigzag) == pytest.approx(_textbook_diameter(10, 0), abs=0.02)

    chiral = nanotube(6, 3)
    assert tube_diameter(chiral) == pytest.approx(_textbook_diameter(6, 3), abs=0.02)

    # a longer tube is the same tube, repeated
    assert len(nanotube(6, 6, length=3)) == 3 * len(nanotube(6, 6, length=1))
    # another element is the same geometry at its own bond length
    silicon = nanotube(6, 6, symbol="Si")
    assert set(silicon.get_chemical_symbols()) == {"Si"}
    assert tube_diameter(silicon) > tube_diameter(nanotube(6, 6))

    with pytest.raises(BuildError):
        nanotube(0, 0)
    with pytest.raises(BuildError):
        nanotube(6, 6, length=0)


def test_ribbons_are_cut_along_their_edges():
    zigzag = nanoribbon(3, 4, edge="zigzag")
    armchair = nanoribbon(3, 4, edge="armchair")
    assert len(zigzag) and len(armchair) and len(zigzag) != len(armchair)
    assert tuple(zigzag.pbc) == (False, False, True), "a ribbon is periodic one way"

    # ASE can cap the edges itself, and does it to the same count as we would
    saturated = nanoribbon(3, 4, saturated=True)
    hydrogens = sum(1 for atom in saturated if atom.symbol == "H")
    assert hydrogens == len(passivate(zigzag)) - len(zigzag)

    with pytest.raises(BuildError):
        nanoribbon(3, 4, edge="sideways")
    with pytest.raises(BuildError):
        nanoribbon(0, 4)


def test_a_ribbon_can_be_cut_from_any_sheet():
    sheet = graphene(vacuum=5.0)
    strip = ribbon_from_sheet(sheet, width=5, length=2)
    assert len(strip) == 5 * 2 * len(sheet)
    assert sum(strip.pbc) == 1, "it keeps the direction it was cut along"

    flat = sheet.copy()
    flat.pbc = (True, True, True)
    with pytest.raises(BuildError, match="periodic two ways"):
        ribbon_from_sheet(flat)


def test_a_wire_is_cut_out_of_a_crystal():
    silicon = bulk("Si", "diamond", a=5.43, cubic=True)

    round_wire, report = nanowire(silicon, (0, 0, 1), diameter=12.0, length=2)
    assert report.atoms == len(round_wire)
    assert tuple(round_wire.pbc) == (False, False, True)
    assert report.diameter <= 12.0 + 1e-6
    assert report.length == pytest.approx(2 * 5.43, abs=1.0)
    assert "[001]" in report.text()

    # the cross-sections differ, and a square holds the most of the three
    counts = {}
    for section in ("round", "hexagonal", "square"):
        _atoms, each = nanowire(silicon, (0, 0, 1), diameter=12.0, section=section)
        counts[section] = each.atoms
    assert counts["square"] > counts["round"] > counts["hexagonal"]

    # every atom of a round wire really is inside the circle
    middle = round_wire.positions[:, :2].mean(axis=0)
    assert np.linalg.norm(round_wire.positions[:, :2] - middle, axis=1).max() <= 6.0 + 1e-6

    # another direction gives another wire, still along z
    other, report = nanowire(silicon, (1, 1, 0), diameter=10.0)
    assert len(other) and report.direction == (1, 1, 0)

    with pytest.raises(BuildError, match="nothing is left"):
        nanowire(silicon, (0, 0, 1), diameter=0.5)
    with pytest.raises(BuildError):
        nanowire(silicon, (0, 0, 0), diameter=10.0)
    with pytest.raises(BuildError):
        nanowire(silicon, (0, 0, 1), diameter=10.0, section="oval")


def test_hydrogen_goes_where_the_missing_neighbours_were():
    from lumacryst.builders.lowdim import _neighbours

    silicon = bulk("Si", "diamond", a=5.43, cubic=True)
    wire, _report = nanowire(silicon, (0, 0, 1), diameter=11.0, length=2)
    before = [len(n) for n in _neighbours(wire, 0.45)]
    assert min(before) < 4, "a cut wire has dangling bonds to cap"

    capped = passivate(wire)
    assert len(capped) > len(wire)
    neighbours = _neighbours(capped, 0.45)
    silicons = [k for k, atom in enumerate(capped) if atom.symbol == "Si"]
    assert all(len(neighbours[k]) == 4 for k in silicons), "every Si ends up four-coordinated"

    # the caps sit at the Si–H bond length
    lengths = [
        np.linalg.norm(capped.positions[k] - capped.positions[j])
        for k in range(len(wire), len(capped))
        for j in neighbours[k]
    ]
    assert lengths and max(lengths) == pytest.approx(1.48, abs=0.01)

    # a structure with nothing dangling is left alone
    perfect = bulk("Si", "diamond", a=5.43, cubic=True)
    assert len(passivate(perfect)) == len(perfect)
    assert len(passivate(perfect[:0])) == 0


def test_the_pipeline_builds_and_caps():
    from lumacryst.pipeline.document import BUILDERS, Document
    from lumacryst.pipeline.steps import Passivate

    assert "lowdim" in BUILDERS
    document = Document.build("lowdim", kind="tube", n=5, m=5, length=1)
    assert len(document.data.structure) == 20

    wire = Document.build("lowdim", kind="wire", bulk_name="Si",
                          bulk_crystalstructure="diamond", bulk_a=5.43, bulk_cubic=True,
                          direction=(0, 0, 1), diameter=10.0)  # fmt: skip
    before = len(wire.data.structure)
    wire.apply(Passivate())
    assert len(wire.data.structure) > before
    assert "hydrogen" in Passivate().describe().lower() or "H" in Passivate().describe()
    wire.undo()
    assert len(wire.data.structure) == before
