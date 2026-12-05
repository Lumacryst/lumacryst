"""Vectors on atoms (E07), the drawing range (E03) and displacements (M04)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as ase_read
from ase.io import write as ase_write

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.analysis.displacement import DisplacementError, displacements
from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual import vectors
from lumacryst.visual.build import Style, build_scene


def _through_a_file(atoms) -> Structure:
    """What the viewer really gets: an extended-XYZ frame read back in."""
    buffer = io.StringIO()
    ase_write(buffer, atoms, format="extxyz")
    return Structure.from_ase(ase_read(io.StringIO(buffer.getvalue()), format="extxyz", index=0))


def _relaxation_step(seed: int = 0):
    rng = np.random.default_rng(seed)
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    atoms.calc = SinglePointCalculator(atoms, energy=-12.5,
                                       forces=rng.normal(size=(len(atoms), 3)))  # fmt: skip
    return atoms


def test_a_calculation_keeps_its_forces_through_the_data_model():
    """The forces of a relaxation step live on a calculator, which this app's
    structure does not hold: they must arrive as per-atom properties instead."""
    atoms = _relaxation_step()
    structure = _through_a_file(atoms)
    assert "forces" in structure.property_names
    assert np.allclose(structure.get_property("forces"), atoms.get_forces())
    assert structure.to_ase().info["energy"] == pytest.approx(-12.5)


def test_fields_are_what_the_structure_carries():
    atoms = _relaxation_step(1)
    atoms.set_momenta(np.full((len(atoms), 3), 0.01))
    structure = _through_a_file(atoms)

    found = {f.key: f for f in vectors.fields(structure)}
    assert "forces" in found and "momenta" in found
    assert "velocities" in found, "velocities are worth offering when momenta are there"
    masses = structure.to_ase().get_masses()[:, None]
    assert np.allclose(found["velocities"].vectors, found["momenta"].vectors / masses)
    assert found["forces"].unit == "eV/Å" and not found["forces"].centred
    assert "largest" in found["forces"].describe()

    # a collinear moment is one number per atom, and points along +z
    magnetic = bulk("Fe", cubic=True) * (2, 2, 2)
    magnetic.set_initial_magnetic_moments([2.2 if k % 2 else -2.2 for k in range(len(magnetic))])
    moments = vectors.by_key(_through_a_file(magnetic), "initial_magmoms")
    assert moments is not None and moments.centred and moments.coloring == "updown"
    assert np.allclose(moments.vectors[:, :2], 0) and abs(moments.vectors[0, 2]) == 2.2


def test_arrows_sit_where_the_field_says():
    structure = _through_a_file(_relaxation_step(2))
    radii = np.full(len(structure), 1.28)
    positions = np.asarray(structure.positions, float)
    forces = vectors.by_key(structure, "forces")

    shafts, heads = vectors.arrows(positions.copy(), np.arange(len(structure)), forces, radii)
    assert shafts is not None and len(heads) == 1  # one colour, one mesh
    assert np.allclose(shafts.p0, positions), "a force starts at its atom"
    longest = float(np.linalg.norm(shafts.p1 - shafts.p0, axis=1).max())
    assert longest == pytest.approx(vectors.REACH - 0.3 * vectors.REACH, abs=0.3)

    # the scale is in Å per unit of the field, and a threshold drops the small ones
    scaled, _ = vectors.arrows(positions.copy(), np.arange(len(structure)), forces, radii,
                               scale=2.0)  # fmt: skip
    lengths = np.linalg.norm(scaled.p1 - scaled.p0, axis=1)
    biggest = 2.0 * float(forces.sizes.max())
    assert lengths.max() + np.clip(0.3 * biggest, 0.12, 0.5) == pytest.approx(biggest, rel=1e-6)
    few, _ = vectors.arrows(positions.copy(), np.arange(len(structure)), forces, radii,
                            threshold=float(forces.sizes.max()) * 0.999)  # fmt: skip
    assert len(few) == 1

    # a moment is drawn through its atom, not from it
    magnetic = bulk("Fe", cubic=True) * (2, 2, 2)
    magnetic.set_initial_magnetic_moments(np.full(len(magnetic), 2.0))
    spin = _through_a_file(magnetic)
    field = vectors.by_key(spin, "initial_magmoms")
    bars, _ = vectors.arrows(np.asarray(spin.positions, float), np.arange(len(spin)), field,
                             np.full(len(spin), 1.3), threshold=0.1)  # fmt: skip
    direction = (bars.p1 - bars.p0) / np.linalg.norm(bars.p1 - bars.p0, axis=1)[:, None]
    head = np.clip(0.3 * np.linalg.norm(bars.p1 - bars.p0, axis=1), 0.12, 0.5)
    middle = bars.p0 + direction * ((np.linalg.norm(bars.p1 - bars.p0, axis=1) + head) / 2)[:, None]
    assert np.allclose(middle, np.asarray(spin.positions, float), atol=1e-5)


def test_the_scene_draws_the_chosen_vectors():
    structure = _through_a_file(_relaxation_step(3))
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))

    plain = build_scene(data, Style(vector_source="none"))
    with_forces = build_scene(data, Style(vector_source="forces"))
    assert len(with_forces.cylinders) > len(plain.cylinders)
    assert any(m.role == "arrow" for m in with_forces.meshes)
    assert not any(m.role == "arrow" for m in plain.meshes)

    # a field the data does not have simply draws nothing
    missing = build_scene(data, Style(vector_source="velocities"))
    assert not any(m.role == "arrow" for m in missing.meshes)

    # vectors handed in from outside (the displacements of M04)
    given = np.zeros((len(structure), 3))
    given[:, 2] = 0.5
    extra = build_scene(data, Style(vector_source="displacements",
                                    vector_extra={"displacements": given}))  # fmt: skip
    assert any(m.role == "arrow" for m in extra.meshes)


def test_drawing_range_replaces_the_repeat_count():
    structure = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))

    def atoms_in(style: Style) -> int:
        return sum(len(b.centers) for b in build_scene(data, style).spheres)

    one_cell = atoms_in(Style())
    assert atoms_in(Style(range_lo=(0, 0, 0), range_hi=(1, 1, 1))) == one_cell
    assert atoms_in(Style(repeat=(2, 1, 1))) == atoms_in(
        Style(range_lo=(0, 0, 0), range_hi=(2, 1, 1))
    )
    assert atoms_in(Style(range_lo=(0, 0, 0), range_hi=(0.5, 1, 1))) < one_cell
    # a range wins over the repeat count, and may start before the origin
    assert atoms_in(Style(repeat=(3, 3, 3), range_lo=(0, 0, 0), range_hi=(1, 1, 1))) == one_cell
    centred = build_scene(data, Style(range_lo=(-0.5, -0.5, -0.5), range_hi=(0.5, 0.5, 0.5)))
    lo, hi = centred.bounds()
    assert np.all(lo < 0) and np.all(hi > 0)


def test_displacements_measure_the_shortest_move():
    rng = np.random.default_rng(4)
    reference = bulk("Cu", cubic=True) * (3, 3, 3)
    moved = reference.copy()
    shift = rng.normal(scale=0.05, size=moved.positions.shape)
    moved.positions += shift

    found = displacements(Structure.from_ase(moved), Structure.from_ase(reference))
    assert np.allclose(found.vectors, shift, atol=1e-10)
    assert found.rms == pytest.approx(float(np.sqrt((np.linalg.norm(shift, axis=1) ** 2).mean())))
    assert found.largest[1] == pytest.approx(float(np.linalg.norm(shift, axis=1).max()))
    assert "RMS" in found.text(Structure.from_ase(moved))

    # an atom written in the next cell along has not moved a cell's width
    image = moved.copy()
    image.positions[5] += np.array(reference.cell)[1]
    wrapped = displacements(Structure.from_ase(image), Structure.from_ase(reference))
    assert np.allclose(wrapped.vectors, found.vectors, atol=1e-9)
    assert wrapped.wrapped[5] and not wrapped.wrapped[0]

    # the same in a cell that is not rectangular
    hexagonal = bulk("Ti", "hcp", a=2.95, c=4.68) * (2, 2, 2)
    jiggled = hexagonal.copy()
    jiggled.positions += rng.normal(scale=0.03, size=jiggled.positions.shape)
    far = jiggled.copy()
    far.positions[3] -= np.array(hexagonal.cell)[0] + np.array(hexagonal.cell)[2]
    assert np.allclose(
        displacements(Structure.from_ase(far), Structure.from_ase(hexagonal)).vectors,
        displacements(Structure.from_ase(jiggled), Structure.from_ase(hexagonal)).vectors,
        atol=1e-9,
    )

    # without a cell there is nothing to wrap around
    molecule = fcc111("Pt", size=(1, 1, 3), vacuum=6.0)
    molecule.pbc = False
    nudged = molecule.copy()
    nudged.positions[0] += [0.3, 0, 0]
    assert displacements(Structure.from_ase(nudged), Structure.from_ase(molecule)).sizes[
        0
    ] == pytest.approx(0.3)


def test_displacements_refuse_a_different_structure():
    reference = bulk("Cu", cubic=True) * (2, 2, 2)
    with pytest.raises(DisplacementError, match="same atoms"):
        displacements(Structure.from_ase(reference), Structure.from_ase(reference[:4]))
    swapped = reference.copy()
    swapped.symbols[0] = "Au"
    with pytest.raises(DisplacementError, match="same order"):
        displacements(Structure.from_ase(swapped), Structure.from_ase(reference))
