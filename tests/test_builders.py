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
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.readers import read_structure
from lumacryst.io.writers import WriteError, guess_write_format, write_structure
from lumacryst.pipeline.document import BuildSource, Document, PipelineState
from lumacryst.pipeline.steps import (
    AddAdsorbate,
    CleaveSlab,
    FixAtoms,
    FixLayers,
    SetVacuum,
    Step,
    StepError,
)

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


# ------------------------------------------------- twisted bilayers (B23)
def test_commensurate_angles_of_a_hexagonal_layer():
    from lumacryst.builders.moire import (
        commensurate_angles,
        graphene_layer,
        in_plane,
        nearest_commensurate,
        rotation,
    )

    layer = graphene_layer()
    options = commensurate_angles(layer.cell.array, max_index=6, max_cells=200, max_angle=59.0)
    by_angle = {round(c.angle, 4): c for c in options}
    assert 21.7868 in by_angle and by_angle[21.7868].n_cells == 7
    assert 13.1736 in by_angle and by_angle[13.1736].n_cells == 19
    assert by_angle[21.7868].atoms(len(layer)) == 28
    assert "21.78" in by_angle[21.7868].text

    # both layers land on the same cell
    plane = in_plane(layer.cell.array)
    option = by_angle[13.1736]
    bottom = np.asarray(option.first, float) @ plane
    top = np.asarray(option.second, float) @ (rotation(option.angle) @ plane.T).T
    assert np.allclose(bottom, top, atol=1e-9)

    # the nearest angle, and the smallest cell within a tolerance
    assert nearest_commensurate(layer.cell.array, 21.8).angle == pytest.approx(21.7868, abs=1e-3)
    small = nearest_commensurate(layer.cell.array, 20.0, tolerance=2.0)
    assert small.n_cells == 7 and small.angle == pytest.approx(21.7868, abs=1e-3)


def test_build_twisted_bilayer():
    from lumacryst.builders.crystals import BuildError
    from lumacryst.builders.moire import LAYERS, build_moire, graphene_layer, standard_layer

    layer = graphene_layer()
    atoms, report = build_moire(layer, 21.7868, spacing=3.4, vacuum=16.0)
    assert len(atoms) == 28 and atoms.get_chemical_formula() == "C28"
    assert report.angle == pytest.approx(21.7868, abs=1e-3)
    assert report.n_cells == 7 and report.strain < 1e-9
    assert report.a == pytest.approx(2.46 / (2 * np.sin(np.radians(report.angle / 2))), abs=0.01)
    assert "no strain" in report.text
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, 9e9)
    assert distances.min() == pytest.approx(1.4203, abs=1e-3)  # bonds are untouched
    assert atoms.pbc.all()

    # the two layers sit the right distance apart, inside the vacuum
    heights = np.unique(np.round(atoms.positions[:, 2], 6))
    assert len(heights) == 2 and heights[1] - heights[0] == pytest.approx(3.4)
    assert atoms.cell.array[2, 2] == pytest.approx(3.4 + 16.0)

    assert set(LAYERS) >= {"graphene", "hBN", "MoS2"}
    bn, _r = build_moire(standard_layer("hBN"), 21.7868, max_cells=100)
    assert bn.get_chemical_formula() == "B14N14"
    with pytest.raises(BuildError, match="unknown layer"):
        standard_layer("unobtainium")
    # a small angle needs a huge cell: with a cap, the nearest angle that fits is used
    # and the report says how far it had to move
    coarse, note = build_moire(layer, 1.0, max_cells=50)
    assert note.angle > 1.0 and note.n_cells <= 50 and len(coarse) == 2 * 2 * note.n_cells
    assert "from the angle asked for" in note.text


def test_moire_is_a_saveable_builder():
    from lumacryst.pipeline.document import Document, source_from_dict

    doc = Document.build("moire", layer="graphene", angle=13.1736, spacing=3.35)
    assert len(doc.data.structure) == 76
    assert "13.17" in doc.state.source.describe()
    again = source_from_dict(doc.state.source.to_dict())
    assert again == doc.state.source and len(again.load().structure) == 76


def test_slab_position_bottom_keeps_the_cell_and_the_slab():
    """All the vacuum on top: same cell, same slab, lowest layer at exactly 0."""
    from lumacryst.builders.crystals import build_standard_surface, place_slab

    pt = bulk("Pt", "fcc", a=3.92)
    centred = cleave(pt, (1, 1, 1), thickness=8.0, vacuum=15.0)
    low = cleave(pt, (1, 1, 1), thickness=8.0, vacuum=15.0, position="bottom")
    assert np.allclose(low.cell.array, centred.cell.array)
    z, zc = low.positions[:, 2], centred.positions[:, 2]
    assert z.min() == 0.0 and zc.min() > 5.0
    assert np.ptp(z) == pytest.approx(np.ptp(zc))
    assert low.cell[2, 2] - z.max() == pytest.approx(centred.cell[2, 2] - np.ptp(zc))  # all above
    assert np.allclose(low.positions - centred.positions, [0, 0, -zc.min()], atol=1e-9)
    assert np.allclose(low.get_scaled_positions(wrap=True)[:, 2].min(), 0.0)  # nothing wrapped
    # ...and back again; a standard surface takes the same option.
    again = place_slab(low, "centre")
    assert np.allclose(again.positions, centred.positions, atol=1e-9)
    surf = build_standard_surface("fcc111", "Pt", (2, 2, 3), 12.0, position="bottom")
    assert surf.positions[:, 2].min() == 0.0
    assert surf.cell[2, 2] - surf.positions[:, 2].max() == pytest.approx(12.0)
    same = build_standard_surface("fcc111", "Pt", (2, 2, 3), 12.0)
    assert np.array_equal(same.positions, build_standard_surface(
        "fcc111", "Pt", (2, 2, 3), 12.0, position="centre").positions)  # fmt: skip
    with pytest.raises(BuildError):
        cleave(pt, (1, 1, 1), position="top")
    # A tilted c axis: heights are along the normal, the shift along c.
    tilted = centred.copy()
    cell = tilted.cell.array.copy()
    cell[2] += 0.3 * cell[0]
    tilted.set_cell(cell, scale_atoms=False)
    moved = place_slab(tilted, "bottom")
    assert moved.positions[:, 2].min() == pytest.approx(0.0, abs=1e-12)
    shift = moved.positions - tilted.positions
    assert np.allclose(np.cross(shift[0], cell[2]), 0.0, atol=1e-9)


def test_cleave_step_position_and_old_projects():
    d = Document.from_data(DataCollection(structure=Structure.from_ase(bulk("Cu", cubic=True))))
    step = CleaveSlab((1, 0, 0), 7.0, 14.0, 0, (1, 1), True, "bottom")
    assert Step.from_dict(step.to_dict()) == step
    old = {k: v for k, v in CleaveSlab((1, 0, 0), 7.0, 14.0).to_dict().items() if k != "position"}
    assert Step.from_dict(old).position == "centre"  # saved before the option existed
    d.apply(step)
    assert d.data.structure.positions[:, 2].min() == 0.0
    with pytest.raises(StepError):
        d.apply(CleaveSlab((1, 0, 0), 7.0, 14.0, position="sideways"))


def test_exact_vacuum_is_the_vacuum_asked_for():
    """The generator rounds the gap up to whole stacking periods; exact_vacuum does not."""
    pt = bulk("Pt", "fcc", a=3.92)
    loose = cleave(pt, (1, 1, 1), thickness=8.0, vacuum=15.0)
    for position in ("centre", "bottom"):
        exact = cleave(pt, (1, 1, 1), 8.0, 15.0, position=position, exact_vacuum=True)
        z = exact.positions[:, 2]
        assert exact.cell[2, 2] - np.ptp(z) == pytest.approx(15.0, abs=1e-9)
        assert np.ptp(z) == pytest.approx(np.ptp(loose.positions[:, 2]))  # same slab
        assert np.allclose(exact.cell.array[:2], loose.cell.array[:2])  # same surface cell
        low = z.min()
        assert low == (0.0 if position == "bottom" else pytest.approx(7.5))
    assert loose.cell[2, 2] - np.ptp(loose.positions[:, 2]) > 20.0  # what it was before
    # No vacuum asked for: the periodic cell is left alone.
    none = cleave(pt, (1, 1, 1), 8.0, 0.0, exact_vacuum=True)
    assert np.allclose(none.cell.array, cleave(pt, (1, 1, 1), 8.0, 0.0).cell.array)
