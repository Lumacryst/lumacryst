"""Wulff habits, faceted nanocrystals and polycrystals (D14, B21, B26).

The geometry is checked against closed forms in ``validation/shapes.py``; these are
the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.builders.polycrystal import (
    MAX_GRAINS,
    PolycrystalError,
    _random_rotation,
    polycrystal,
)
from lumacryst.builders.wulff import COMMON_FACETS, WulffError, habit, nanocrystal
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import (
    STEP_TYPES,
    BuildPolycrystal,
    CarveNanocrystal,
    Step,
    StepError,
)

A_CU = 3.615
BULK_DENSITY = 4 / A_CU**3


@pytest.fixture(scope="module")
def copper():
    return Structure.from_ase(bulk("Cu", "fcc", a=A_CU, cubic=True))


def _closed(vertices, faces) -> bool:
    """Is the mesh a closed surface? Vertices are welded first."""
    keyed: dict[tuple, int] = {}
    mapping = np.empty(len(vertices), int)
    for index, point in enumerate(vertices):
        key = tuple(np.round(point * 1e6).astype(np.int64))
        mapping[index] = keyed.setdefault(key, len(keyed))
    triangles = mapping[faces]
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in triangles:
        for first, second in ((a, b), (b, c), (c, a)):
            key = (min(int(first), int(second)), max(int(first), int(second)))
            edges[key] = edges.get(key, 0) + 1
    euler = len(keyed) - len(edges) + len(triangles)
    return set(edges.values()) == {2} and euler == 2


# -------------------------------------------------------------------- habits
def test_the_habit_is_a_closed_polyhedron(copper):
    shape = habit(copper, [(1, 1, 1), (1, 0, 0), (1, 1, 0)], [1.0, 1.2, 1.15])
    assert _closed(shape.vertices, shape.faces)
    assert len(shape.face_miller) == len(shape.faces)
    assert abs(sum(shape.area_fraction.values()) - 1.0) < 1e-6
    assert "facet families" in shape.describe()


def test_a_single_facet_gives_the_regular_shape(copper):
    cube = habit(copper, [(1, 0, 0)], [1.0])
    assert abs(cube.shape_factor - 6.0) < 1e-3  # a cube's A/V^(2/3)
    assert _closed(cube.vertices, cube.faces)
    octahedron = habit(copper, [(1, 1, 1)], [1.0])
    assert octahedron.shape_factor < cube.shape_factor


def test_a_cheaper_facet_takes_more_area(copper):
    expensive = habit(copper, [(1, 1, 1), (1, 0, 0)], [1.3, 1.15])
    cheap = habit(copper, [(1, 1, 1), (1, 0, 0)], [0.9, 1.15])
    assert cheap.area_fraction[(1, 1, 1)] > expensive.area_fraction[(1, 1, 1)]


def test_a_facet_priced_out_is_left_off_and_mentioned(copper):
    shape = habit(copper, [(1, 0, 0), (1, 1, 1)], [1.0, 5.0])
    assert (1, 1, 1) not in shape.area_fraction
    assert any("cut away" in why for why in shape.warnings)


def test_the_habit_always_says_it_is_the_equilibrium_one(copper):
    shape = habit(copper, [(1, 0, 0)], [1.0])
    assert any("equilibrium" in why for why in shape.warnings)


def test_silly_habits_are_refused(copper):
    with pytest.raises(WulffError, match="at least one facet"):
        habit(copper, [], [])
    with pytest.raises(WulffError, match="one surface energy per facet"):
        habit(copper, [(1, 0, 0)], [1.0, 2.0])
    with pytest.raises(WulffError, match="must be positive"):
        habit(copper, [(1, 0, 0)], [0.0])


# --------------------------------------------------------------- nanocrystals
def test_a_cube_is_as_wide_as_it_is_tall(copper):
    atoms, report = nanocrystal(copper, [(1, 0, 0)], [1.0], size=24.0)
    extents = np.ptp(atoms.get_positions(), axis=0)
    assert float(extents.max() - extents.min()) < 1.0
    assert report.atoms == len(atoms)
    assert not atoms.pbc.any()


def test_the_carved_density_approaches_the_bulk(copper):
    fractions = []
    for size in (30.0, 70.0):
        atoms, _report = nanocrystal(copper, [(1, 0, 0)], [1.0], size=size)
        fractions.append(len(atoms) / size**3 / BULK_DENSITY)
    assert all(f <= 1.0 for f in fractions)
    assert fractions[1] > fractions[0]


def test_carving_is_fast_enough_to_use(copper):
    """A 70 Å crystal once took two minutes through a quadratic symbol lookup."""
    import time

    start = time.time()
    atoms, _report = nanocrystal(copper, [(1, 0, 0)], [1.0], size=70.0)
    assert len(atoms) > 20000
    assert time.time() - start < 10.0


def test_a_compound_can_be_carved():
    salt = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    atoms, report = nanocrystal(salt, [(1, 0, 0)], [1.0], size=22.0)
    assert set(report.composition) == {"Na", "Cl"}
    assert len(atoms) == report.atoms


def test_a_hexagonal_crystal_can_be_carved():
    magnesium = Structure.from_ase(bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21))
    atoms, _report = nanocrystal(magnesium, [(0, 0, 1), (1, 0, 0)], [1.0, 1.3], size=24.0)
    assert len(atoms) > 50


def test_the_plane_normal_comes_from_the_reciprocal_lattice():
    """[hkl] is not the plane normal in a non-cubic cell, and using it would be wrong."""
    from lumacryst.builders.wulff import _plane_normals

    magnesium = Structure.from_ase(bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21))
    cell = np.asarray(magnesium.cell, float)
    normal = _plane_normals(cell, [(0, 0, 1)])[0]
    axis = cell[2] / np.linalg.norm(cell[2])
    assert abs(abs(float(np.dot(normal, axis))) - 1.0) < 1e-9


def test_a_non_stoichiometric_carve_says_so():
    """A rutile-like compound cut on one facet exposes one species more than the other."""
    from ase import Atoms

    cell = 4.6
    sites = [[0, 0, 0], [0.5, 0.5, 0.5],
             [0.3, 0.3, 0], [0.7, 0.7, 0], [0.2, 0.8, 0.5], [0.8, 0.2, 0.5]]  # fmt: skip
    base = Atoms("Ti2O4", scaled_positions=sites, cell=[cell, cell, 2.96], pbc=True)
    atoms, report = nanocrystal(Structure.from_ase(base), [(1, 1, 1)], [1.0], size=18.0)
    assert len(atoms) > 20
    if not report.stoichiometric:
        assert any("stoichiometric" in why for why in report.warnings)
        trimmed, trimmed_report = nanocrystal(
            Structure.from_ase(base), [(1, 1, 1)], [1.0], size=18.0, stoichiometric=True
        )
        assert trimmed_report.stoichiometric
        assert len(trimmed) <= len(atoms)


def test_silly_carving_is_refused(copper):
    with pytest.raises(WulffError, match="must be positive"):
        nanocrystal(copper, [(1, 0, 0)], [1.0], size=0.0)
    with pytest.raises(WulffError, match="at least one facet"):
        nanocrystal(copper, [], [])
    with pytest.raises(WulffError, match="one surface energy per facet"):
        nanocrystal(copper, [(1, 0, 0)], [1.0, 2.0])
    with pytest.raises(WulffError, match="periodic crystal"):
        nanocrystal(Structure.from_ase(molecule("H2O")), [(1, 0, 0)], [1.0])
    with pytest.raises(WulffError, match="limit"):
        nanocrystal(copper, [(1, 0, 0)], [1.0], size=4000.0)


def test_the_common_facets_are_the_usual_ones():
    assert COMMON_FACETS[:3] == ((1, 1, 1), (1, 0, 0), (1, 1, 0))


# --------------------------------------------------------------- polycrystals
@pytest.mark.parametrize(("grains", "size"), [(1, 25.0), (4, 30.0)])
def test_the_grains_partition_the_box(copper, grains, size):
    atoms, report = polycrystal(copper, size=size, grains=grains, seed=2)
    labels = atoms.get_array("grain")
    counts = np.bincount(labels, minlength=grains)
    assert (counts > 0).all()
    assert int(counts.sum()) == len(atoms) == report.atoms
    fractional = atoms.get_scaled_positions(wrap=False)
    assert ((fractional >= -1e-9) & (fractional < 1 + 1e-9)).all()
    assert 0.70 < report.density / BULK_DENSITY <= 1.0


def test_one_aligned_grain_is_a_single_crystal(copper):
    atoms, report = polycrystal(copper, size=25.0, grains=1, seed=0, rotations=[np.eye(3)])
    assert report.merged == 0
    assert report.density / BULK_DENSITY > 0.95
    assert abs(len(atoms) / (25.0**3 * BULK_DENSITY) - 1.0) < 0.1


def test_a_rotated_single_grain_has_a_seam(copper):
    """A randomly rotated lattice does not meet itself across the periodic faces."""
    _atoms, report = polycrystal(copper, size=25.0, grains=1, seed=0)
    assert report.merged > 0


def test_the_same_seed_gives_the_same_polycrystal(copper):
    first, _ = polycrystal(copper, size=25.0, grains=3, seed=7)
    second, _ = polycrystal(copper, size=25.0, grains=3, seed=7)
    assert len(first) == len(second)
    assert np.allclose(first.get_positions(), second.get_positions())


def test_different_seeds_give_different_polycrystals(copper):
    first, _ = polycrystal(copper, size=25.0, grains=3, seed=1)
    second, _ = polycrystal(copper, size=25.0, grains=3, seed=2)
    assert len(first) != len(second) or not np.allclose(
        first.get_positions(), second.get_positions()
    )


def test_the_report_says_what_the_boundaries_cost(copper):
    _atoms, report = polycrystal(copper, size=30.0, grains=4, seed=3)
    text = report.summary()
    assert "grains" in text and "bulk density" in text and "closest pair" in text
    assert any("relaxation" in why for why in report.warnings)


def test_a_box_can_be_rectangular(copper):
    atoms, report = polycrystal(copper, box=(20.0, 30.0, 40.0), grains=3, seed=1)
    assert report.box == (20.0, 30.0, 40.0)
    assert len(atoms) > 100


def test_silly_polycrystals_are_refused(copper):
    with pytest.raises(PolycrystalError, match="at least one grain"):
        polycrystal(copper, grains=0)
    with pytest.raises(PolycrystalError, match="positive sides"):
        polycrystal(copper, size=-5.0)
    with pytest.raises(PolycrystalError, match=f"{MAX_GRAINS}"):
        polycrystal(copper, grains=MAX_GRAINS + 1)
    with pytest.raises(PolycrystalError, match="one rotation per grain"):
        polycrystal(copper, grains=3, rotations=[np.eye(3)])
    with pytest.raises(PolycrystalError, match="periodic crystal"):
        polycrystal(Structure.from_ase(molecule("H2O")))


def test_the_rotations_are_proper_and_spread():
    generator = np.random.default_rng(0)
    matrices = [_random_rotation(generator) for _ in range(300)]
    for matrix in matrices:
        assert np.abs(matrix @ matrix.T - np.eye(3)).max() < 1e-12
        assert abs(float(np.linalg.det(matrix)) - 1.0) < 1e-12
    components = np.array([m[2, 2] for m in matrices])
    counts, _edges = np.histogram(components, bins=6, range=(-1, 1))
    assert counts.min() > 0  # spread over the sphere, not clustered


# --------------------------------------------------------------------- steps
def test_both_steps_are_registered():
    assert STEP_TYPES["carve_nanocrystal"] is CarveNanocrystal
    assert STEP_TYPES["build_polycrystal"] is BuildPolycrystal


def test_the_carve_step_runs_and_serialises(copper):
    step = CarveNanocrystal(facets=((1, 1, 1), (1, 0, 0)), energies=(1.0, 1.15), size=20.0)
    out = step.apply(DataCollection(structure=copper))
    assert "atoms" in out.metadata["nanocrystal"]
    assert Step.from_dict(step.to_dict()) == step
    assert "Nanocrystal" in step.describe()
    assert any("nanocrystal" in line for line in step.python())


def test_the_polycrystal_step_runs_and_serialises(copper):
    step = BuildPolycrystal(size=25.0, grains=3, seed=5)
    out = step.apply(DataCollection(structure=copper))
    assert "grains" in out.metadata["polycrystal"]
    assert Step.from_dict(step.to_dict()) == step
    assert "3 grains" in step.describe()


def test_both_steps_need_a_crystal():
    data = DataCollection(structure=Structure.from_ase(molecule("H2O")))
    with pytest.raises(StepError, match="periodic crystal"):
        CarveNanocrystal().apply(data)
    with pytest.raises(StepError, match="periodic crystal"):
        BuildPolycrystal().apply(data)


# -------------------------------------------------------------------- window
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_window_shows_the_habit_and_its_areas(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    win = window.wulff_dialog()
    assert win is not None and win.habit is not None
    assert win.table.rowCount() == len(COMMON_FACETS)
    areas = [win.table.item(row, 2).text() for row in range(win.table.rowCount())]
    assert any("%" in text for text in areas)
    assert "facet families" in win.note.toPlainText()


def test_changing_an_energy_changes_the_shape(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    win = window.wulff_dialog()
    before = dict(win.habit.area_fraction)
    win.table.cellWidget(0, 1).setValue(0.6)  # make (111) much cheaper
    assert win.habit.area_fraction[(1, 1, 1)] > before[(1, 1, 1)]


def test_the_window_carves_and_grows(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    win = window.wulff_dialog()
    win.size.setValue(18.0)
    assert win.carve()
    assert win.busy and not any(b.isEnabled() for b in win.buttons)  # no second press
    assert not win.grow()
    assert win.wait()
    assert window.last_step_error is None
    assert "nanocrystal" in window.data.metadata
    assert not win.isVisible() and all(b.isEnabled() for b in win.buttons)  # closed when done
    window.walk_history(-1)  # undo, back to the crystal
    win.box.setValue(24.0)
    win.grains.setValue(3)
    counts = []
    assert win.grow()
    win._job.progressed.connect(lambda done, total: counts.append((done, total)))
    assert win.wait()
    assert "polycrystal" in window.data.metadata


def test_the_window_grows_two_phases(window):
    """R55: austenite and ferrite at Kurdjumov-Sachs, from the Wulff window."""
    window.build_new("bulk", name="Fe", crystalstructure="fcc", a=3.59, cubic=True)
    win = window.wulff_dialog()
    assert not win.phase_name.isEnabled()
    win.two_phases.setChecked(True)
    assert win.phase_name.isEnabled() and win.relationship.isEnabled()
    win.relationship.setCurrentIndex(win.relationship.findData("KS"))
    win.box.setValue(30.0)
    win.grains.setValue(4)
    params = win.polycrystal_params()
    assert params["phases"] == (("Fe", "bcc", 2.866, 0.4),) and params["relationship"] == "KS"
    assert win.grow() and win.wait()
    assert window.last_step_error is None
    text = window.data.metadata["polycrystal"]
    assert "Phases:" in text and "Kurdjumov–Sachs" in text
    phases = window.data.structure.to_ase().get_array("phase")
    assert set(phases.tolist()) == {0, 1}


def test_phase_polycrystal_builder():
    from lumacryst.builders.polycrystal import phase_polycrystal

    fcc = bulk("Cu", "fcc", a=3.61, cubic=True)
    atoms, report = phase_polycrystal(fcc, phases=[(("Fe", "bcc", 2.87), 0.3)], size=30.0,
                                      grains=6, seed=2)  # fmt: skip
    assert report.grains[0] + report.grains[1] == 6 and min(report.grains) >= 1
    assert sum(report.got) == pytest.approx(1.0)
    assert set(atoms.get_chemical_symbols()) == {"Cu", "Fe"}
    phase = atoms.get_array("phase")
    symbols = np.array(atoms.get_chemical_symbols())
    assert set(symbols[phase == 0]) == {"Cu"} and set(symbols[phase == 1]) == {"Fe"}
    with pytest.raises(PolycrystalError, match="add up to one"):
        phase_polycrystal(fcc, phases=[(("Fe", "bcc", 2.87), 1.2)])
    with pytest.raises(PolycrystalError, match="fcc phase and a bcc phase"):
        phase_polycrystal(fcc, phases=[(("Ni", "fcc", 3.52), 0.5)], relationship="KS")
    with pytest.raises(PolycrystalError, match="one grain per phase"):
        phase_polycrystal(fcc, phases=[(("Fe", "bcc", 2.87), 0.5)], grains=1)


def test_a_build_that_fails_says_why_and_keeps_the_window(window, monkeypatch):
    from lumacryst.builders.polycrystal import PolycrystalError
    from lumacryst.gui import wulff_window

    def refuse(*_a, **_k):
        raise PolycrystalError("too many atoms for this box")

    monkeypatch.setattr(wulff_window, "polycrystal", refuse)
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    win = window.wulff_dialog()
    assert win.grow() and win.wait()
    assert "too many atoms" in win.note.toPlainText()
    assert win.isVisible() and all(b.isEnabled() for b in win.buttons)
    assert win.note.toPlainText() and "polycrystal" not in window.data.metadata


def test_no_facets_means_no_shape(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    win = window.wulff_dialog()
    for row in range(win.table.rowCount()):
        win.table.cellWidget(row, 1).setValue(0.0)
    assert win.habit is None
    assert "above zero" in win.note.toPlainText()
    assert not win.carve()


def test_a_habit_needs_a_crystal(window):
    from ase.build import molecule as make

    from lumacryst.pipeline.document import Document

    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(make("H2O")))), "water"
    )
    assert window.wulff_dialog() is None


def test_the_commands_are_bound(window):
    for cid in ("surface.wulff", "build.nanocrystal", "build.polycrystal"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned


def test_a_polycrystal_has_no_seam_at_the_box_faces():
    """A grain that crosses a face is one crystal on both sides of it. (Each grain
    was once filled from one lattice and its far side claimed by the seed's image,
    which left a wall of misfit atoms on every face of the box.)"""
    from ase.build import bulk

    from lumacryst.analysis import ptm
    from lumacryst.builders.polycrystal import polycrystal

    atoms, _ = polycrystal(bulk("Fe", "bcc", a=2.866, cubic=True), size=40.0, grains=3, seed=2)
    crystalline = ptm.classify(atoms, kinds=("bcc",)).codes > 0
    pos = atoms.get_positions(wrap=True)
    near_face = ((pos < 3.0) | (pos > 37.0)).any(axis=1)
    inside = crystalline[~near_face].mean()
    assert crystalline[near_face].mean() > inside - 0.1  # it was 14 % against 70 %
    assert inside > 0.4


# ----------------------------------------------------------------- bicrystals
def test_a_bicrystal_is_two_grains_with_flat_boundaries_at_the_angle_asked():
    """Asked for by the owner: the polycrystal builder with two grains gives two
    random grains with slanted boundaries, which is not a bicrystal."""
    from ase.neighborlist import neighbor_list

    from lumacryst.builders.polycrystal import bicrystal, rotation_about

    a = 3.61
    crystal = Structure.from_ase(bulk("Cu", cubic=True, a=a))
    atoms, report = bicrystal(crystal, box=(60.0, 30.0, 20.0), angle=20.0)
    assert report.kind == "tilt" and report.axis == "z" and report.normal == "x"
    sides = atoms.cell.lengths()
    assert sides[2] == pytest.approx(6 * a)  # fitted to whole cells along the axis
    assert sides[0] == 60.0 and sides[1] == 30.0
    grain = atoms.get_array("grain")
    x = atoms.positions[:, 0]
    assert np.all(x[grain == 0] < 30.0 + 1e-6) and np.all(x[grain == 1] > 30.0 - 1e-6)
    assert abs(report.per_grain[0] - report.per_grain[1]) < 0.05 * len(atoms)
    assert 0.95 < report.density_fraction < 1.01
    assert len(report.warnings) == 1 and "along y" in report.warnings[0]

    def bonds(target):
        index = int(np.argmin(np.linalg.norm(atoms.positions - target, axis=1)))
        first, vectors = neighbor_list("iD", atoms, 1.15 * a / 2**0.5)
        return vectors[first == index]

    one, two = bonds(np.array([15.0, 15.0, 10.0])), bonds(np.array([45.0, 15.0, 10.0]))
    turned = one @ rotation_about("z", -20.0).T
    assert len(one) == 12 and len(two) == 12
    assert max(np.min(np.linalg.norm(two - v, axis=1)) for v in turned) < 1e-6

    # the rotation axis as the boundary normal is a twist boundary
    _, twist = bicrystal(crystal, box=(40.0, 25.0, 25.0), normal="y", axis="y", angle=15.0)
    assert twist.kind == "twist" and "along x and z" in twist.warnings[0]
    # no angle and a box of whole cells: the crystal itself, nothing lost or doubled
    whole, same = bicrystal(crystal, box=(8 * a, 4 * a, 3 * a), angle=0.0)
    assert len(whole) == 4 * 8 * 4 * 3 and not same.warnings
    # a crystal with no lattice vector along the axis is built, and says what to do
    tilted = bulk("Cu", cubic=True, a=a)
    tilted.rotate(17.0, "x", rotate_cell=True)
    _, loose = bicrystal(Structure.from_ase(tilted), box=(40.0, 20.0, 20.0), angle=10.0)
    assert loose.period == 0 and any("[u v w]" in w for w in loose.warnings)
    with pytest.raises(PolycrystalError):
        bicrystal(crystal, axis="a")
    with pytest.raises(PolycrystalError):
        bicrystal(crystal, box=(40.0, 0.0, 20.0))


def test_a_bicrystal_takes_a_lattice_direction_a_shift_and_a_grid_of_shifts(tmp_path):
    from ase.io import read

    from lumacryst.builders.polycrystal import bicrystal, orientation, write_shift_grid

    a = 3.61
    crystal = Structure.from_ase(bulk("Cu", cubic=True, a=a))
    turn, reference = orientation(crystal.cell, (1, 1, 0), "z", "x")
    assert reference == (0, 0, 1)  # the shortest perpendicular, chosen and reported
    assert np.allclose(turn @ turn.T, np.eye(3)) and np.linalg.det(turn) == pytest.approx(1.0)
    assert np.allclose(turn @ np.array([1, 1, 0]) / 2**0.5, [0, 0, 1])
    assert np.allclose(turn @ np.array([0, 0, 1.0]), [1, 0, 0])
    _, report = bicrystal(crystal, box=(50.0, 24.0, 16.0), angle=30.0, direction=(1, 1, 0))
    assert report.direction == (1, 1, 0) and report.reference == (0, 0, 1) and report.across == "x"
    assert report.box[2] == pytest.approx(3 * a * 2**0.5)  # whole repeats of [1 1 0]
    assert "[1 1 0] along z" in report.summary()
    # a twist boundary: the reference goes along the next box axis
    _, twist = bicrystal(crystal, box=(40.0, 20.0, 20.0), normal="z", axis="z", angle=10.0,
                         direction=(1, 1, 1), reference=(1, -1, 0))  # fmt: skip
    assert twist.kind == "twist" and twist.across == "x"
    with pytest.raises(PolycrystalError, match="perpendicular"):
        bicrystal(crystal, direction=(1, 1, 0), reference=(1, 1, 1))
    with pytest.raises(PolycrystalError, match="needs the first"):
        bicrystal(crystal, reference=(1, 0, 0))
    with pytest.raises(PolycrystalError, match="whole numbers"):
        bicrystal(crystal, direction=(0, 0, 0))

    _, moved = bicrystal(crystal, box=(50.0, 24.0, 16.0), angle=30.0, shift=(0.0, 0.5, 0.25))
    assert moved.shift == (0.0, 0.5, 0.25) and "shifted by (0.000, 0.500, 0.250)" in moved.summary()

    paths = write_shift_grid(crystal, tmp_path / "scan", counts=(2, 3), spans=(1.2, 0.9),
                             fmt="extxyz", box=(40.0, 20.0, 12.0), angle=20.0)  # fmt: skip
    assert [p.name for p in paths][:2] == ["shift_0_0.extxyz", "shift_0_1.extxyz"]
    assert len(paths) == 6 and all(len(read(p)) > 500 for p in paths)
    lines = (tmp_path / "scan" / "shifts.csv").read_text().splitlines()
    assert lines[0] == "file,shift_y_A,shift_z_A,atoms"
    assert lines[1].startswith("shift_0_0.extxyz,0.000000,0.000000,")
    assert lines[6].startswith("shift_1_2.extxyz,0.600000,0.600000,")
    with pytest.raises(PolycrystalError):
        write_shift_grid(crystal, tmp_path / "scan", counts=(30, 30), angle=20.0)


def test_grain_boundary_energy_is_the_excess_per_area():
    from lumacryst.analysis import surface_energetics as se

    labels, units, energies = se.parse_boundaries("shift 0  100  -349.0\nshift 1  100  -349.5\n")
    assert labels == ["shift 0", "shift 1"]
    found = se.boundary_energy(units, energies, 50.0, -3.5, labels=labels)
    assert found.gamma == pytest.approx([0.01, 0.005])  # (E - N e) / 2A, eV/Å²
    assert found.lowest == 1
    text = found.summary()
    assert "0.0801 J/m²" in text and "Lowest: shift 1" in text and "two" not in text.lower()
    one = se.boundary_energy([100], [-349.0], 50.0, -3.5, boundaries=1)
    assert one.gamma[0] == pytest.approx(0.02) and "free surfaces" in one.summary()
    wrong = se.boundary_energy([100], [-351.0], 50.0, -3.5)
    assert wrong.gamma[0] < 0 and "does not belong" in wrong.summary()
    for bad in (dict(area=0.0), dict(boundaries=3)):
        with pytest.raises(se.EnergeticsError):
            se.boundary_energy([100], [-349.0], **{"area": 50.0, "bulk_energy": -3.5, **bad})


def test_a_phase_can_be_selected_and_coloured_by_expression():
    from lumacryst.analysis import selection as sel
    from lumacryst.pipeline.steps import BuildPolycrystal

    data = DataCollection(structure=Structure.from_ase(bulk("Fe", "fcc", a=3.59, cubic=True)))
    out = BuildPolycrystal(30.0, 4, 1, 0.0, (("Fe", "bcc", 2.866, 0.4),)).apply(data)
    phase = np.asarray(out.structure.get_property("phase"))
    assert sel.evaluate("phase == 1", out.structure).sum() == (phase == 1).sum() > 0
    assert sel.evaluate("grain == 0", out.structure).any()
    rules = sel.colour_rules([("phase == 1", "#ff0000", "ferrite")], out.structure)
    assert rules[0][1].sum() == (phase == 1).sum()
    with pytest.raises(sel.SelectionError, match="grain, phase"):
        sel.evaluate("banana > 1", out.structure)
