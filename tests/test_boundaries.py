"""Grain boundaries from coincidence-site lattices (B18).

The physics is checked against the closed-form theory in
``validation/grain_boundaries.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.boundaries import (
    BoundaryError,
    _insert_vacuum,
    angles_for,
    grain_boundary,
    lattice_type,
    planes_for,
    sigma_values,
)
from lumacryst.core.data import Structure
from lumacryst.pipeline.steps import STEP_TYPES, GrainBoundary, Step, StepError

A_CU = 3.615


@pytest.fixture(scope="module")
def copper():
    return Structure.from_ase(bulk("Cu", "fcc", a=A_CU, cubic=True))


# ------------------------------------------------------------------ enumeration
def test_sigma_values_are_the_textbook_ones(copper) -> None:
    found = {e.sigma: e.angles for e in sigma_values(copper, (0, 0, 1), cutoff=13)}
    assert set(found) == {5, 13}
    assert any(abs(a - 36.8699) < 1e-3 for a in found[5])
    assert any(abs(a - 22.6199) < 1e-3 for a in found[13])


def test_the_angle_offered_is_exact_not_rounded(copper) -> None:
    """The whole feature turns on this: a rounded angle is not a coincidence angle."""
    angle = angles_for(copper, (0, 0, 1), 5)[0]
    assert abs(angle - 36.86989764584402) < 1e-12
    assert angle != round(angle, 4)


def test_a_sigma_that_does_not_occur_is_refused(copper) -> None:
    with pytest.raises(BoundaryError, match="does not occur"):
        angles_for(copper, (0, 0, 1), 7)  # Σ7 belongs to [111], not [001]


def test_a_null_axis_is_refused(copper) -> None:
    with pytest.raises(BoundaryError, match="cannot be"):
        sigma_values(copper, (0, 0, 0))


def test_planes_are_classified_by_kind(copper) -> None:
    angle = angles_for(copper, (0, 0, 1), 5)[0]
    kinds = {p.plane: p.kind for p in planes_for((0, 0, 1), angle)}
    assert kinds[(0, 0, 1)] == "Twist"
    assert kinds[(1, 2, 0)] == "Symmetric tilt"


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, -1, 0), (1, 1, 1)])
def test_every_listed_symmetric_tilt_builds_its_own_sigma(copper, axis) -> None:
    """The list shows what is built: each symmetric tilt plane offered for a Σ gives a
    cell of that Σ (pymatgen lists planes for the opposite sense of rotation)."""
    for entry in sigma_values(copper, axis, cutoff=11):
        for angle in entry.angles:
            planes = [p.plane for p in planes_for(axis, angle) if p.kind == "Symmetric tilt"]
            for plane in planes[:2]:
                if axis == (1, 1, 1) and entry.sigma == 3:
                    continue  # pymatgen's conventional-cell Σ3 tilt is a doubled cell
                _atoms, report = grain_boundary(copper, axis, angle=angle, plane=plane,
                                                expand_times=1)  # fmt: skip
                assert report.sigma == entry.sigma, (axis, entry.sigma, angle, plane)


@pytest.mark.parametrize(
    ("axis", "sigma", "angle", "plane", "atoms", "corrected"),
    [
        ((0, 0, 1), 5, 53.1301, (2, 1, 0), 36, False),
        ((1, -1, 0), 9, 38.9424, (2, 2, 1), 68, False),
        ((1, -1, 0), 11, 50.4788, (1, 1, 3), 88, True),
    ],
)
def test_the_austenite_boundaries_of_the_literature(axis, sigma, angle, plane, atoms,
                                                    corrected) -> None:  # fmt: skip
    """Σ5(210)[001], Σ9(221)[1-10] and Σ11(113)[1-10] in fcc Fe, as a user keys them in
    from a paper: the Σ and the smallest cell, whichever of the Σ's angles is typed."""
    fe = Structure.from_ase(bulk("Fe", "fcc", a=3.45, cubic=True))
    built, report = grain_boundary(fe, axis, sigma=sigma, angle=angle, plane=plane,
                                   expand_times=1)  # fmt: skip
    assert report.sigma == sigma and report.kind == "Symmetric tilt"
    assert len(built) == atoms
    assert any("instead of" in w for w in report.warnings) == corrected
    assert not any("larger than" in w for w in report.warnings)


def test_a_plane_that_is_not_the_simple_boundary_says_so(copper) -> None:
    _atoms, report = grain_boundary(copper, (0, 0, 1), angle=36.8699, sigma=5, plane=(3, 4, 0),
                                    expand_times=1)  # fmt: skip
    assert report.sigma != 5 and any("larger than" in w for w in report.warnings)


def test_a_plane_names_its_family() -> None:
    from lumacryst.builders.boundaries import Plane

    assert Plane((1, 1, -3), "Symmetric tilt").describe().startswith("(1 1 -3), a {1 1 3} plane")
    assert Plane((2, 1, 0), "Symmetric tilt").describe() == "(2 1 0) — symmetric tilt"


def test_a_molecule_has_no_lattice_to_rotate() -> None:
    from ase.build import molecule

    with pytest.raises(BoundaryError):
        sigma_values(Structure.from_ase(molecule("H2O")), (0, 0, 1))


def test_hexagonal_metals_are_enumerated_too() -> None:
    mg = Structure.from_ase(bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21))
    assert lattice_type(mg) == "hexagonal"
    found = {e.sigma for e in sigma_values(mg, (0, 0, 1), cutoff=13)}
    assert 7 in found


# -------------------------------------------------------------------- building
def test_the_twin_is_coherent(copper) -> None:
    atoms, report = grain_boundary(copper, (1, 1, 1), sigma=3, plane=(1, 1, 1), expand_times=3)
    distances = atoms.get_all_distances(mic=True) + np.eye(len(atoms)) * 99
    assert abs(distances.min() - A_CU / np.sqrt(2)) < 1e-4
    assert report.sigma == 3
    assert abs(report.angle - 60.0) < 1e-9


def test_both_grains_are_labelled(copper) -> None:
    atoms, _ = grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0), expand_times=2)
    grain = atoms.get_array("grain")
    assert set(grain.tolist()) == {0, 1}
    assert 0 < int((grain == 1).sum()) < len(atoms)


def test_vacuum_lengthens_the_cell_and_leaves_the_grains_alone(copper) -> None:
    plain, _ = grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0), expand_times=2)
    opened, report = grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0),
                                    expand_times=2, vacuum=10.0)  # fmt: skip
    before = float(np.linalg.norm(np.asarray(plain.cell)[2]))
    after = float(np.linalg.norm(np.asarray(opened.cell)[2]))
    assert abs(after - before - 20.0) < 1e-9
    assert len(opened) == len(plain)
    assert report.vacuum == 10.0
    closest = (opened.get_all_distances(mic=True) + np.eye(len(opened)) * 99).min()
    was = (plain.get_all_distances(mic=True) + np.eye(len(plain)) * 99).min()
    assert abs(closest - was) < 1e-9


def test_vacuum_goes_along_c_whichever_way_it_points() -> None:
    """pymatgen adds its gap along the a-b normal and shrinks a cell whose c runs the
    other way; ours follows c itself, so the sign cannot bite."""
    from ase import Atoms

    for sign in (+1, -1):
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 5]],
                      cell=[[3, 0, 0], [0, 3, 0], [0, 0, sign * 10]], pbc=True)  # fmt: skip
        _insert_vacuum(atoms, 4.0)
        assert abs(float(np.linalg.norm(np.asarray(atoms.cell)[2])) - 18.0) < 1e-9


def test_a_rounded_angle_is_snapped_to_the_exact_one(copper) -> None:
    _atoms, report = grain_boundary(copper, (0, 0, 1), sigma=5, angle=36.87,
                                    plane=(1, 2, 0), expand_times=2)  # fmt: skip
    assert abs(report.angle - 36.86989764584402) < 1e-9


def test_silly_parameters_are_refused(copper) -> None:
    with pytest.raises(BoundaryError, match="plane"):
        grain_boundary(copper, (0, 0, 1), sigma=5, plane=None)
    with pytest.raises(BoundaryError, match="expand"):
        grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0), expand_times=99)
    with pytest.raises(BoundaryError, match="vacuum"):
        grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0), vacuum=-1.0)
    with pytest.raises(BoundaryError, match="Σ or a rotation angle"):
        grain_boundary(copper, (0, 0, 1), plane=(1, 2, 0))


def test_the_report_reads_like_a_methods_section(copper) -> None:
    _atoms, report = grain_boundary(copper, (0, 0, 1), sigma=5, plane=(1, 2, 0),
                                    expand_times=2, vacuum=8.0)  # fmt: skip
    text = report.summary()
    assert "Σ5" in text and "[001]" in text and "36.87" in text and "8 Å vacuum" in text


# ----------------------------------------------------------------- as a step
def test_the_step_is_registered() -> None:
    assert STEP_TYPES["grain_boundary"] is GrainBoundary


def test_the_step_builds_and_serialises(copper) -> None:
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=copper, bonds=detect_bonds(copper))
    step = GrainBoundary((0, 0, 1), 5, (1, 2, 0), 2, 8.0)
    out = step.apply(data)
    assert len(out.structure) > len(copper)
    assert "Σ5" in out.metadata["grain_boundary"]
    assert Step.from_dict(step.to_dict()) == step
    assert "Σ5" in step.describe()
    assert any("grain_boundary" in line for line in step.python())


def test_the_step_needs_a_crystal() -> None:
    from ase.build import molecule

    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=Structure.from_ase(molecule("CH4")))
    with pytest.raises(StepError, match="periodic crystal"):
        GrainBoundary().apply(data)


def test_an_impossible_sigma_becomes_a_step_error(copper) -> None:
    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=copper)
    with pytest.raises(StepError, match="does not occur"):
        GrainBoundary(axis=(0, 0, 1), sigma=7, plane=(1, 2, 0)).apply(data)


# ----------------------------------------------------------------- the dialog
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_dialog_offers_sigmas_and_planes(window) -> None:
    from lumacryst.gui.boundary_dialog import BoundaryDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    dlg = BoundaryDialog(window.data.structure, window)
    assert dlg.sigmas.count() > 0
    assert dlg.planes.count() > 0
    params = dlg.params()
    assert params["sigma"] in {e.sigma for e in sigma_values(window.data.structure, (0, 0, 1), 13)}
    window.apply_step(GrainBoundary(**params))
    assert window.last_step_error is None
    assert window.document.state.steps[-1].type_name == "grain_boundary"
    dlg.deleteLater()


def test_the_dialog_says_so_when_an_axis_has_no_sigma(window) -> None:
    from lumacryst.gui.boundary_dialog import BoundaryDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=A_CU, cubic=True)
    dlg = BoundaryDialog(window.data.structure, window)
    dlg.u.setValue(0)
    dlg.v.setValue(0)
    dlg.w.setValue(0)
    dlg.refill()  # the dialog waits for the axis to settle; do not wait here
    assert "cannot be" in dlg.preview.text()
    assert not dlg.buttons.buttons()[0].isEnabled()
    dlg.deleteLater()


def test_the_command_is_no_longer_a_placeholder() -> None:
    from lumacryst.commands.catalog import standard_commands

    found = [c for c in standard_commands() if c.id == "build.grain_boundary"]
    assert found and not found[0].planned


def test_the_dialog_finds_sigma9_and_sigma11_and_keeps_what_it_built(window, monkeypatch) -> None:
    """[1 -1 0] lists Σ3, Σ9 and Σ11; a Σ opens on its symmetric tilt; a choice is
    built once, after it settles, and going back to it builds nothing."""
    from lumacryst.gui import boundary_dialog
    from lumacryst.gui.boundary_dialog import BoundaryDialog

    window.build_new("bulk", name="Fe", crystalstructure="fcc", a=3.45, cubic=True)
    dlg = BoundaryDialog(window.data.structure, window)
    dlg.u.setValue(1)
    dlg.v.setValue(-1)
    dlg.w.setValue(0)
    dlg.expand.setValue(1)
    dlg.refill()
    labels = [dlg.sigmas.item(i).text() for i in range(dlg.sigmas.count())]
    assert any(t.startswith("Σ9 ") for t in labels) and any(t.startswith("Σ11 ") for t in labels)

    calls = []
    real = boundary_dialog.grain_boundary
    monkeypatch.setattr(boundary_dialog, "grain_boundary",
                        lambda *a, **k: calls.append(k) or real(*a, **k))  # fmt: skip
    row = next(i for i, t in enumerate(labels) if t.startswith("Σ11") and "129.52" in t)
    dlg.sigmas.setCurrentRow(row)
    assert dlg.planes.currentItem().text().startswith("(1 1 3)")
    assert "Building" in dlg.preview.text() and not calls  # waits for the choice to settle
    dlg._build()
    assert len(calls) == 1 and "Σ11" in dlg.preview.text() and "88 atoms" in dlg.preview.text()
    dlg.sigmas.setCurrentRow(0)
    dlg.sigmas.setCurrentRow(row)  # back again: kept, not built a second time
    assert len(calls) == 1 and "88 atoms" in dlg.preview.text()
    dlg.deleteLater()
