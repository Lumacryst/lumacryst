from collections import Counter

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.adsorption import find_sites
from lumacryst.builders.crystals import (
    CRYSTAL_STRUCTURES,
    STANDARD_SURFACES,
    BuildError,
    build_bulk,
    build_standard_surface,
    cleave,
    layer_index,
    reference_lattice,
    slab_terminations,
)
from lumacryst.commands.context import classify, vacuum_gaps
from lumacryst.core.data import Structure
from lumacryst.io.readers import read_structure
from lumacryst.io.writers import WriteError, guess_write_format, write_structure
from lumacryst.pipeline.document import BuildSource, Document, PipelineState
from lumacryst.pipeline.steps import AddAdsorbate, CleaveSlab, FixAtoms, FixLayers, SetVacuum, Step

EXAMPLES = {  # crystal structure -> (name, a, c)
    "fcc": ("Cu", 3.61, None), "bcc": ("Fe", 2.87, None), "hcp": ("Ru", 2.71, 4.28),
    "sc": ("Po", 3.35, None), "diamond": ("Si", 5.43, None), "zincblende": ("GaAs", 5.65, None),
    "rocksalt": ("NaCl", 5.64, None), "cesiumchloride": ("CsCl", 4.12, None),
    "fluorite": ("CaF2", 5.46, None), "wurtzite": ("ZnO", 3.25, 5.2),
    "perovskite": ("SrTiO3", 3.905, None),
}  # fmt: skip


@pytest.mark.parametrize("cs", CRYSTAL_STRUCTURES)
def test_build_bulk_all_structures(cs):
    name, a, c = EXAMPLES[cs]
    atoms = build_bulk(name, cs, a=a, c=c)
    assert all(atoms.pbc) and len(atoms) >= 1
    assert classify(Structure.from_ase(atoms))[0] == "bulk"


def test_bulk_defaults_and_errors():
    assert reference_lattice("Pt") == ("fcc", 3.92, None)
    assert len(build_bulk("Pt")) == 1 and len(build_bulk("Pt", "fcc", cubic=True)) == 4
    perov = build_bulk("SrTiO3", "perovskite", a=3.905)
    assert perov.get_chemical_formula() == "O3SrTi"
    for bad in [("", None), ("Pt", "quasicrystal"), ("NaCl", "perovskite")]:
        with pytest.raises(BuildError):
            build_bulk(*bad)


@pytest.mark.parametrize("surface", STANDARD_SURFACES)
def test_standard_surfaces_are_slabs_with_sites(surface):
    symbol = {"hcp": "Ru", "bcc": "Fe", "dia": "Si"}.get(surface[:3], "Pt")
    size = (3, 2, 4) if surface == "fcc211" else (2, 2, 4)
    atoms = build_standard_surface(surface, symbol, size, vacuum=15.0)
    s = Structure.from_ase(atoms)
    assert classify(s)[0] == "slab"
    assert vacuum_gaps(s)[2] == pytest.approx(15.0, abs=0.01)
    if not surface.startswith("diamond"):
        assert len(find_sites(s)) > 0


def test_standard_surface_errors():
    with pytest.raises(BuildError):
        build_standard_surface("fcc999", "Pt")
    with pytest.raises(BuildError):
        build_standard_surface("fcc111", "Pt", (0, 2, 3))
    with pytest.raises(BuildError):
        build_standard_surface("fcc211", "Pt", (2, 2, 3))


@pytest.mark.parametrize(
    "miller, kinds",
    [((1, 1, 1), {"ontop", "bridge", "fcc", "hcp"}), ((1, 0, 0), {"ontop", "bridge", "4fold"})],
)
def test_cleave_metal(miller, kinds):
    slab = cleave(bulk("Pt", "fcc", a=3.92), miller, thickness=8.0, vacuum=15.0, repeat=(2, 2))
    s = Structure.from_ase(slab)
    assert classify(s)[0] == "slab"
    assert vacuum_gaps(s)[2] >= 15.0 - 1e-6
    assert set(Counter(x.kind for x in find_sites(s))) == kinds
    # Surface normal along c.
    a, b, c = s.cell
    n = np.cross(a, b)
    assert abs(np.dot(n, c)) / (np.linalg.norm(n) * np.linalg.norm(c)) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize(
    "name, cs, miller, a, c, polar",
    [
        ("NaCl", "rocksalt", (1, 1, 1), 5.64, None, True),  # textbook polar surface
        ("NaCl", "rocksalt", (1, 0, 0), 5.64, None, False),
        ("ZnO", "wurtzite", (0, 0, 1), 3.25, 5.2, True),
        ("Pt", "fcc", (1, 1, 1), 3.92, None, False),
    ],
)
def test_terminations_polarity(name, cs, miller, a, c, polar):
    terms = slab_terminations(build_bulk(name, cs, a=a, c=c), miller, 10.0, 15.0)
    assert all(t.polar == polar for t, _ in terms)


def test_cleave_errors():
    cu = bulk("Cu")
    with pytest.raises(BuildError):
        cleave(cu, (0, 0, 0))
    with pytest.raises(BuildError):
        cleave(cu, (1, 1, 1), termination=7)


def test_layer_index():
    slab = build_standard_surface("fcc111", "Pt", (2, 2, 5), vacuum=10.0)
    layers = layer_index(slab)
    assert layers.max() == 4 and np.bincount(layers).tolist() == [4] * 5


# --- pipeline: build sources and steps ------------------------------------------------
def test_build_source_document_and_roundtrip():
    d = Document.build("bulk", name="Pt", crystalstructure="fcc", a=3.92)
    d.apply(CleaveSlab((1, 1, 1), 8.0, 15.0, 0, (2, 2)))
    d.apply(FixLayers(2))
    d.apply(SetVacuum(20.0))
    state = PipelineState.from_json(d.state.to_json())
    assert state == d.state and isinstance(state.source, BuildSource)
    again = Document(state.source)
    for step in state.steps:
        again.apply(step)
    np.testing.assert_allclose(again.data.structure.positions, d.data.structure.positions)
    assert again.data.structure.fixed.sum() == d.data.structure.fixed.sum() > 0
    assert d.undo_label == "Set vacuum to 20 Å"


def test_surface_builder_source():
    d = Document.build("surface", surface="fcc211", symbol="Pt", size=(3, 1, 4), vacuum=12.0)
    assert classify(d.data.structure)[0] == "slab"
    assert d.state.source.describe() == "Pt fcc211"


def test_fix_steps():
    d = Document.build("surface", surface="fcc100", symbol="Pt", size=(2, 2, 4), vacuum=12.0)
    d.apply(FixLayers(2))
    assert d.data.structure.fixed.sum() == 8
    d.apply(FixAtoms((15,), fixed=True))
    assert d.data.structure.fixed.sum() == 9
    d.apply(FixAtoms((0, 15), fixed=False))
    assert d.data.structure.fixed.sum() == 7
    d.apply(FixLayers(0))
    assert d.data.structure.fixed.sum() == 0
    with pytest.raises(Exception):  # noqa: B017 - StepError
        d.apply(FixLayers(9))


def test_fixed_atoms_survive_adsorbate_and_steps():
    d = Document.build("surface", surface="fcc111", symbol="Pt", size=(2, 2, 3), vacuum=15.0)
    d.apply(FixLayers(1))
    site = find_sites(d.data.structure)[0]
    d.apply(AddAdsorbate("O", site.position, site.normal, 1.8))
    assert d.data.structure.fixed.sum() == 4 and not d.data.structure.fixed[-1]


@pytest.mark.parametrize(
    "step",
    [
        CleaveSlab((1, 1, 0), 9.0, 12.0, 0, (2, 1), True),
        SetVacuum(18.0),
        FixLayers(3),
        FixAtoms((1, 2), False),
    ],
)
def test_new_steps_roundtrip(step):
    assert Step.from_dict(step.to_dict()) == step


# --- writers ------------------------------------------------------------------------
def test_poscar_with_selective_dynamics(tmp_path):
    d = Document.build("surface", surface="fcc111", symbol="Pt", size=(2, 2, 3), vacuum=15.0)
    d.apply(FixLayers(2))
    site = next(x for x in find_sites(d.data.structure) if x.kind == "fcc")
    d.apply(AddAdsorbate("CO", site.position, site.normal, 1.3))
    d.apply(AddAdsorbate("H", (0.0, 0.0, 14.0), (0, 0, 1), 1.6))
    path = write_structure(d.data, tmp_path / "POSCAR")
    text = path.read_text().splitlines()
    assert text[5].split() == ["Pt", "C", "O", "H"] and text[6].split() == ["12", "1", "1", "1"]
    assert text[7] == "Selective dynamics"
    coords = np.array([[float(x) for x in line.split()[:3]] for line in text[9:24]])
    assert coords.min() >= 0 and coords.max() < 1
    back = read_structure(path).structure
    assert back.fixed.sum() == 8 and back.formula == d.data.structure.formula


@pytest.mark.parametrize("name", ["s.cif", "s.xyz", "s.pdb", "s.xsf", "s.lmp", "s.traj", "CONTCAR"])
def test_other_formats_roundtrip(tmp_path, name):
    d = Document.build("bulk", name="NaCl", crystalstructure="rocksalt", a=5.64, cubic=True)
    path = write_structure(d.data, tmp_path / name)
    back = read_structure(path).structure
    assert sorted(back.symbols) == sorted(d.data.structure.symbols)


def test_writer_errors(tmp_path):
    d = Document.build("bulk", name="Cu")
    with pytest.raises(WriteError):
        write_structure(d.data, tmp_path / "x.unknown")
    assert guess_write_format(tmp_path / "POSCAR_final") == "vasp"
