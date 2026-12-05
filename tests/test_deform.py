"""Cell tidying, rolling, twisting and initial velocities (B34, B29, B36).

The geometry and the statistics are checked against closed forms and against ASE in
``validation/deformation.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, graphene, molecule

from lumacryst.builders.cells import (
    CellError,
    lattice_transformation,
    rebox,
    reduce_cell,
    tilt_factor,
    unskew,
)
from lumacryst.builders.deform import DeformError, maxwell_boltzmann, roll, twist
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import (
    STEP_TYPES,
    Roll,
    SetVelocities,
    Step,
    StepError,
    TidyCell,
    Twist,
)


def sheared() -> Atoms:
    return Atoms(
        "Cu4",
        cell=[[4.0, 0, 0], [12.0, 4.0, 0], [0, 0, 10.0]],
        pbc=True,
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


# --------------------------------------------------------------------- cells
def test_unskewing_keeps_the_lattice_and_loses_the_tilt():
    start = sheared()
    out, report = unskew(start)
    assert tilt_factor(out.cell) <= 0.5
    assert abs(report.volume_after - report.volume_before) < 1e-9
    matrix = lattice_transformation(start.cell, out.cell)
    assert np.allclose(matrix, np.round(matrix), atol=1e-8)
    assert abs(abs(float(np.linalg.det(matrix))) - 1.0) < 1e-8


def test_unskewing_can_also_orient_for_md_codes():
    out, report = unskew(sheared(), orient=True)
    cell = np.asarray(out.cell)
    assert abs(cell[0, 1]) < 1e-9 and abs(cell[0, 2]) < 1e-9 and abs(cell[1, 2]) < 1e-9
    assert "orient" in report.operation


@pytest.mark.parametrize("method", ["minkowski", "niggli"])
def test_reduction_keeps_the_volume(method):
    out, report = reduce_cell(sheared(), method)
    assert abs(report.volume_after - report.volume_before) < 1e-9
    assert len(out) == 4


def test_an_unknown_reduction_is_refused():
    with pytest.raises(CellError, match="unknown reduction"):
        reduce_cell(sheared(), "magic")


def test_a_cell_without_three_vectors_cannot_be_reduced():
    flat = graphene(a=2.46)
    with pytest.raises(CellError, match="three lattice vectors"):
        reduce_cell(flat)


def test_reboxing_a_molecule_gives_it_a_cell():
    out, report = rebox(molecule("H2O"), padding=6.0)
    assert all(out.pbc)
    assert min(report.lengths_after) > 6.0
    inside = out.get_scaled_positions(wrap=False)
    assert ((inside >= 0) & (inside <= 1)).all()


def test_reboxing_can_be_cubic():
    out, _ = rebox(molecule("C6H6"), padding=5.0, cubic=True)
    lengths = [float(np.linalg.norm(row)) for row in np.asarray(out.cell)]
    assert max(lengths) - min(lengths) < 1e-9


def test_reboxing_a_periodic_structure_wraps_it():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.positions[0] += np.asarray(atoms.cell)[0] * 3  # far outside
    out, report = rebox(atoms)
    assert "Wrap" in report.operation
    assert (out.get_scaled_positions(wrap=False) < 1.0 + 1e-9).all()


def test_an_empty_structure_cannot_be_boxed():
    with pytest.raises(CellError, match="no atoms"):
        rebox(Atoms())


# ------------------------------------------------------------------- rolling
def test_rolling_graphene_gives_a_tube_of_the_right_radius():
    n, a = 6, 2.46
    tube, report = roll(graphene(a=a).repeat((n, 1, 1)), along=0, normal=2, turn=360.0)
    assert abs(report.radius - n * a / (2 * np.pi)) < 1e-9
    positions = tube.get_positions()[:, [0, 2]]
    radii = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
    assert radii.std() < 1e-9
    assert report.operation == "Roll"


def test_bending_reports_the_surface_strain():
    slab = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((8, 1, 2))
    _out, report = roll(slab, along=0, normal=2, turn=60.0)
    heights = slab.get_positions()[:, 2]
    half = 0.5 * float(heights.max() - heights.min())
    assert abs(report.outer_strain - half / report.radius) < 1e-9
    assert abs(report.inner_strain + report.outer_strain) < 1e-9
    assert report.operation == "Bend"


def test_bending_by_radius_matches_bending_by_angle():
    slab = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((8, 1, 2))
    first, one = roll(slab, along=0, normal=2, turn=90.0)
    second, two = roll(slab, along=0, normal=2, radius=one.radius)
    assert abs(one.radius - two.radius) < 1e-6
    assert np.allclose(first.get_positions(), second.get_positions(), atol=1e-6)


def test_a_tight_roll_says_it_crushed_the_structure():
    slab = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 1, 4))
    _out, report = roll(slab, along=0, normal=2, radius=1.5)
    assert report.warnings and "relaxing" in report.warnings[0]


def test_silly_roll_parameters_are_refused():
    sheet = graphene(a=2.46).repeat((4, 1, 1))
    with pytest.raises(DeformError, match="different"):
        roll(sheet, along=0, normal=0)
    with pytest.raises(DeformError, match="radius"):
        roll(sheet, radius=-1.0)
    with pytest.raises(DeformError, match="unknown axis"):
        roll(sheet, along="q")
    with pytest.raises(DeformError, match="no atoms"):
        roll(Atoms(cell=[4, 4, 4], pbc=True))


# ------------------------------------------------------------------ twisting
def test_twisting_keeps_a_slice_rigid():
    rod = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((1, 1, 4))
    out, report = twist(rod, axis=2, turn=90.0)
    heights = rod.get_positions()[:, 2]
    end = np.isclose(heights, heights.min())
    assert np.allclose(rod[end].get_all_distances(), out[end].get_all_distances(), atol=1e-9)
    assert np.allclose(out.get_positions()[:, 2], heights, atol=1e-12)
    span = float(np.linalg.norm(np.asarray(rod.cell)[2]))
    assert abs(report.twist_rate - 90.0 / span) < 1e-9


def test_a_partial_twist_breaks_periodicity_along_the_axis():
    rod = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((1, 1, 4))
    out, _ = twist(rod, axis=2, turn=90.0)
    assert not out.pbc[2]
    whole, _ = twist(rod, axis=2, turn=360.0)
    assert whole.pbc[2]


def test_silly_twist_parameters_are_refused():
    with pytest.raises(DeformError, match="no atoms"):
        twist(Atoms(cell=[4, 4, 4], pbc=True))
    with pytest.raises(DeformError, match="at most"):
        twist(bulk("Cu", "fcc", a=3.6), turn=99999.0)


# ---------------------------------------------------------------- velocities
def test_velocities_come_out_at_the_temperature_asked_for():
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 4, 4))
    warm, report = maxwell_boltzmann(atoms, 300.0, exact=True, seed=1)
    assert abs(warm.get_temperature() - 300.0) < 1e-6
    assert abs(report.temperature_got - 300.0) < 1e-6
    assert float(np.linalg.norm(warm.get_momenta().sum(axis=0))) < 1e-9


def test_the_same_seed_gives_the_same_velocities():
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))
    first, _ = maxwell_boltzmann(atoms, 300.0, seed=42)
    second, _ = maxwell_boltzmann(atoms, 300.0, seed=42)
    assert np.allclose(first.get_momenta(), second.get_momenta())


def test_an_inexact_draw_is_near_but_not_exactly_the_temperature():
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    warm, report = maxwell_boltzmann(atoms, 300.0, exact=False, seed=9)
    assert 150.0 < warm.get_temperature() < 600.0
    assert not report.exact


def test_silly_velocity_parameters_are_refused():
    with pytest.raises(DeformError, match="negative"):
        maxwell_boltzmann(bulk("Cu", "fcc", a=3.6), -5.0)
    with pytest.raises(DeformError, match="no atoms"):
        maxwell_boltzmann(Atoms(), 300.0)


# ------------------------------------------------------------------- steps
def test_all_four_steps_are_registered():
    for name, kind in (("tidy_cell", TidyCell), ("roll", Roll), ("twist", Twist),
                       ("set_velocities", SetVelocities)):  # fmt: skip
        assert STEP_TYPES[name] is kind


def test_the_cell_step_runs_each_operation():
    structure = Structure.from_ase(sheared())
    for operation in ("reduce", "unskew", "rebox"):
        step = TidyCell(operation=operation)
        out = step.apply(DataCollection(structure=structure))
        assert "cell" in out.metadata
        assert Step.from_dict(step.to_dict()) == step
        assert step.describe()
        assert step.python()


def test_an_unknown_cell_operation_is_a_step_error():
    with pytest.raises(StepError, match="unknown cell operation"):
        TidyCell(operation="polish").apply(DataCollection(structure=Structure.from_ase(sheared())))


def test_the_roll_step_builds_a_tube():
    sheet = Structure.from_ase(graphene(a=2.46).repeat((6, 1, 1)))
    out = Roll(along=0, normal=2, turn=360.0).apply(DataCollection(structure=sheet))
    assert "Roll" in out.metadata["deformation"]
    assert len(out.structure) == 12


def test_the_twist_step_runs():
    rod = Structure.from_ase(bulk("Cu", "fcc", a=3.615, cubic=True).repeat((1, 1, 4)))
    out = Twist(axis=2, turn=180.0).apply(DataCollection(structure=rod))
    assert "Twist" in out.metadata["deformation"]


def test_the_velocity_step_keeps_its_seed_so_a_replay_matches():
    atoms = Structure.from_ase(bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2)))
    step = SetVelocities(temperature=250.0, seed=5)
    first = step.apply(DataCollection(structure=atoms))
    second = step.apply(DataCollection(structure=atoms))
    assert np.allclose(first.structure.to_ase().get_momenta(),
                       second.structure.to_ase().get_momenta())  # fmt: skip
    assert "250" in first.metadata["velocities"]


# ------------------------------------------------------------------ dialogs
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_cell_dialog_offers_every_operation(window):
    from lumacryst.gui.deform_dialogs import OPERATIONS, CellDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.615, cubic=True)
    dlg = CellDialog(window.data.structure, window)
    assert dlg.operation.count() == len(OPERATIONS)
    for index in range(dlg.operation.count()):
        dlg.operation.setCurrentIndex(index)
        assert dlg.buttons.buttons()[0].isEnabled()
        window.apply_step(TidyCell(**dlg.params()))
        assert window.last_step_error is None
    assert "tilt" in dlg.before.text()
    dlg.deleteLater()


def test_the_cell_dialog_warns_about_a_tilt_lammps_refuses(window):
    from lumacryst.gui.deform_dialogs import CellDialog

    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(sheared()))), "sheared"
    )
    dlg = CellDialog(window.data.structure, window)
    assert "LAMMPS" in dlg.before.text()
    dlg.deleteLater()


def test_the_roll_dialog_rolls_the_open_sheet(window):
    from lumacryst.gui.deform_dialogs import DeformDialog

    sheet = Structure.from_ase(graphene(a=2.46).repeat((6, 1, 1)))
    window.activate(Document.from_data(DataCollection(structure=sheet)), "graphene")
    dlg = DeformDialog(window.data.structure, window, mode="roll")
    assert dlg.params()["turn"] == 360.0
    window.apply_step(Roll(**dlg.params()))
    assert window.last_step_error is None
    dlg.deleteLater()


def test_the_twist_dialog_twists(window):
    from lumacryst.gui.deform_dialogs import DeformDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.615, cubic=True)
    dlg = DeformDialog(window.data.structure, window, mode="twist")
    params = dlg.params()
    assert set(params) == {"axis", "turn"}
    window.apply_step(Twist(**params))
    assert window.last_step_error is None
    dlg.deleteLater()


def test_the_velocity_dialog_reports_the_temperature(window):
    from lumacryst.gui.deform_dialogs import VelocityDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.615, cubic=True)
    dlg = VelocityDialog(window.data.structure, window)
    assert "K" in dlg.preview.text()
    window.apply_step(SetVelocities(**dlg.params()))
    assert window.last_step_error is None
    dlg.deleteLater()


def test_the_commands_are_bound(window):
    for cid in ("build.tidy_cell", "build.roll", "build.twist", "dyn.velocities"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned
