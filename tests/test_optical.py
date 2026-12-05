"""Optical constants, band centres and the third k-path convention (L01, D15, C07).

The formulas are checked against analytic oscillator models in
``validation/optical.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis.kpath import CONVENTIONS, standard_kpath
from lumacryst.analysis.optical import (
    COMPONENTS,
    DEFAULT_WINDOW,
    QUANTITIES,
    OpticalError,
    band_centre,
    band_centres,
    from_dielectric,
    from_electronic,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.core.electronic import DOS, ElectronicStructure
from lumacryst.pipeline.document import Document

VASP = Path(__file__).resolve().parent / "data" / "vasp"
GRID = np.linspace(0.01, 20.0, 2000)


def lorentz(energies, resonance=4.0, strength=12.0, damping=0.6):
    return 1.0 + strength / (resonance**2 - energies**2 - 1j * damping * energies)


def gaussian_dos(centre=-2.0, width=1.0, weight=10.0, span=(-40.0, 40.0), key="Fe d"):
    energies = np.linspace(span[0], span[1], 2001)
    density = (
        weight * np.exp(-0.5 * ((energies - centre) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    )
    return DOS(energies=energies, total=density[None, :], projected={key: density[None, :]})


# -------------------------------------------------------------------- optical
def test_the_refractive_index_squares_back_to_the_dielectric_function():
    epsilon = lorentz(GRID)
    optical = from_dielectric(GRID, epsilon.real, epsilon.imag)
    assert np.abs((optical.n + 1j * optical.k) ** 2 - epsilon).max() < 1e-10


def test_a_transparent_medium_reflects_four_percent():
    energies = np.linspace(1.0, 3.0, 50)
    optical = from_dielectric(energies, np.full_like(energies, 2.25), np.zeros_like(energies))
    assert abs(optical.n.mean() - 1.5) < 1e-12
    assert abs(optical.reflectivity.mean() - 0.04) < 1e-12
    assert optical.absorption.max() < 1e-9


def test_every_quantity_can_be_asked_for():
    epsilon = lorentz(GRID)
    optical = from_dielectric(GRID, epsilon.real, epsilon.imag)
    for name in QUANTITIES:
        values = optical.quantity(name)
        assert values.shape == GRID.shape
        assert np.all(np.isfinite(values))
    assert optical.at(2.0, "n") > 1.0


def test_a_voigt_tensor_can_be_averaged_or_taken_componentwise():
    real = np.tile(np.array([2.0, 3.0, 4.0, 0.0, 0.0, 0.0]), (GRID.size, 1))
    imaginary = np.zeros_like(real)
    average = from_dielectric(GRID, real, imaginary, "average")
    assert abs(average.e1.mean() - 3.0) < 1e-12
    for name, value in (("xx", 2.0), ("yy", 3.0), ("zz", 4.0)):
        single = from_dielectric(GRID, real, imaginary, name)
        assert abs(single.e1.mean() - value) < 1e-12
    assert set(COMPONENTS) >= {"average", "xx", "zz"}


def test_a_negative_imaginary_part_is_called_out():
    optical = from_dielectric(GRID, np.ones_like(GRID), -np.ones_like(GRID))
    assert any("negative" in why for why in optical.warnings)


def test_a_narrow_range_is_called_out():
    short = np.linspace(0.1, 5.0, 50)
    optical = from_dielectric(short, np.ones_like(short), np.ones_like(short))
    assert any("stops at" in why for why in optical.warnings)


def test_silly_dielectric_input_is_refused():
    with pytest.raises(OpticalError, match="at least two energies"):
        from_dielectric([1.0], [1.0], [1.0])
    with pytest.raises(OpticalError, match="different lengths"):
        from_dielectric([1.0, 2.0], [1.0], [1.0])
    with pytest.raises(OpticalError, match="unknown quantity"):
        from_dielectric(GRID, np.ones_like(GRID), np.ones_like(GRID)).quantity("sparkle")
    with pytest.raises(OpticalError, match="unknown component"):
        from_dielectric(GRID, np.ones((GRID.size, 6)), np.ones((GRID.size, 6)), "pq")


def test_a_run_without_optics_says_what_to_do():
    electronic = ElectronicStructure(efermi=0.0)
    with pytest.raises(OpticalError, match="LOPTICS"):
        from_electronic(electronic)


def test_a_run_with_optics_is_read():
    epsilon = lorentz(GRID)
    electronic = ElectronicStructure(
        efermi=0.0,
        details={"dielectric": (GRID, epsilon.real, epsilon.imag)},
    )
    optical = from_electronic(electronic)
    assert optical.energies.shape == GRID.shape
    assert "static dielectric constant" in optical.describe()


# ---------------------------------------------------------------- band centre
@pytest.mark.parametrize(("centre", "width"), [(-2.0, 1.0), (0.5, 2.0), (-6.0, 0.8)])
def test_a_gaussian_band_has_its_own_centre_and_width(centre, width):
    found = band_centre(gaussian_dos(centre, width), "Fe", 0.0, orbital="d")
    assert abs(found.centre - centre) < 1e-3
    assert abs(found.width - width) < 1e-3
    assert found.trustworthy
    assert "centre" in found.describe()


def test_a_full_band_and_an_empty_one():
    assert band_centre(gaussian_dos(-5.0, 0.5), "Fe", 0.0, orbital="d").filling > 0.999
    assert band_centre(gaussian_dos(5.0, 0.5), "Fe", 0.0, orbital="d").filling < 0.001


def test_the_default_window_is_stated_and_used():
    found = band_centre(gaussian_dos(-2.0, 1.0), "Fe", 0.0, orbital="d")
    assert found.window == DEFAULT_WINDOW


def test_a_band_straddling_the_window_edge_is_flagged():
    """Half in, half out: a number comes back, with a warning that it is partial."""
    found = band_centre(gaussian_dos(-14.0, 3.0), "Fe", 0.0, orbital="d")
    assert 0.1 < found.captured < 0.9
    assert not found.trustworthy
    assert found.warnings and "window" in found.warnings[0]


def test_a_band_entirely_outside_the_window_is_refused():
    """No number at all is better than the centre of a numerical tail."""
    with pytest.raises(OpticalError, match="effectively no weight"):
        band_centre(gaussian_dos(-35.0, 0.8), "Fe", 0.0, orbital="d")


def test_a_missing_projection_lists_what_there_is():
    with pytest.raises(OpticalError, match="It has"):
        band_centre(gaussian_dos(key="Fe d"), "Ni", 0.0, orbital="d")


def test_silly_band_centre_input_is_refused():
    dos = gaussian_dos()
    with pytest.raises(OpticalError, match="no density of states"):
        band_centre(None, "Fe", 0.0)
    with pytest.raises(OpticalError, match="must run upwards"):
        band_centre(dos, "Fe", 0.0, window=(5.0, -5.0), orbital="d")
    with pytest.raises(OpticalError, match="no weight"):
        band_centre(dos, "Fe", 0.0, window=(20.0, 30.0), orbital="d")


def test_band_centres_finds_every_element_with_that_orbital():
    energies = np.linspace(-20, 20, 801)
    shape = np.exp(-0.5 * ((energies + 2.0) / 1.0) ** 2)[None, :]
    dos = DOS(
        energies=energies,
        total=shape,
        projected={"Fe d": shape, "Ni d": shape * 2, "O p": shape},
    )
    found = band_centres(dos, 0.0, "d")
    assert [entry.key for entry in found] == ["Fe d", "Ni d"]
    assert band_centres(dos, 0.0, "p")[0].key == "O p"
    assert band_centres(dos, 0.0, "f") == []


@pytest.mark.skipif(
    not (VASP / "lifepo4_spin" / "vasprun.xml.gz").exists(), reason="no VASP fixture"
)
def test_the_d_band_of_a_real_run():
    from lumacryst.io.electronic import read_vasprun

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _structure, electronic = read_vasprun(VASP / "lifepo4_spin" / "vasprun.xml.gz")
    found = band_centre(electronic.dos, "Fe", electronic.efermi, orbital="d")
    assert found.captured > 0.99
    assert -5.0 < found.centre < 0.0
    assert found.trustworthy


# -------------------------------------------------------------------- k-paths
def test_the_third_convention_is_offered():
    assert "latimer_munro" in CONVENTIONS


@pytest.mark.parametrize("convention", list(CONVENTIONS))
def test_every_convention_gives_a_path(convention):
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    path = standard_kpath(structure, convention)
    assert path.segments and all(len(segment) >= 2 for segment in path.segments)
    assert path.convention == convention


def test_latimer_munro_keeps_the_cell_it_was_given():
    """It needs no standard primitive cell, so it works in the one it is handed."""
    structure = Structure.from_ase(bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21))
    path = standard_kpath(structure, "latimer_munro")
    assert np.allclose(path.lattice, structure.cell, atol=1e-9)
    assert path.structure is None
    # the other two standardise the cell first, so they report the one they used
    other = standard_kpath(structure, "setyawan_curtarolo")
    assert other.structure is not None


def test_an_unknown_convention_is_refused():
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    with pytest.raises(ValueError, match="unknown k-path convention"):
        standard_kpath(structure, "my_own")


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


def _with_optics(window, structure=None):
    epsilon = lorentz(GRID)
    structure = structure or Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    energies = np.linspace(-20, 20, 801)
    shape = np.exp(-0.5 * ((energies + 2.0) / 1.2) ** 2)[None, :]
    electronic = ElectronicStructure(
        efermi=0.0,
        dos=DOS(energies=energies, total=shape, projected={"Fe d": shape}),
        details={"dielectric": (GRID, epsilon.real, epsilon.imag)},
    )
    data = DataCollection(structure=structure, electronic=electronic)
    window.activate(Document.from_data(data), "run")
    return window


def test_the_optical_window_plots_every_quantity(window, tmp_path):
    _with_optics(window)
    win = window.show_optical()
    assert win is not None and win.optical is not None
    for index in range(win.quantity.count()):
        win.quantity.setCurrentIndex(index)
        assert win.note.toPlainText()
    written = win.write_csv(tmp_path / "optical.csv")
    assert written and (tmp_path / "optical.csv").read_text().startswith("energy_eV")


def test_the_band_tab_shows_the_centre(window):
    _with_optics(window)
    win = window.show_optical(1)
    assert win.tabs.currentIndex() == 1
    assert win.centres and win.centres[0].key == "Fe d"
    assert "centre" in win.band_note.toPlainText()
    win.orbital.setCurrentIndex(win.orbital.findData("p"))
    assert "no p projections" in win.band_note.toPlainText()


def test_the_optical_window_says_when_there_is_no_dielectric_function(window):
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    energies = np.linspace(-20, 20, 401)
    shape = np.ones((1, 401))
    electronic = ElectronicStructure(
        efermi=0.0, dos=DOS(energies=energies, total=shape, projected={"Si p": shape})
    )
    window.activate(
        Document.from_data(DataCollection(structure=structure, electronic=electronic)), "run"
    )
    win = window.show_optical()
    assert win.optical is None
    assert "LOPTICS" in win.note.toPlainText()


def test_optical_needs_a_dft_run(window):
    window.build_new("bulk", name="Si", crystalstructure="diamond", a=5.43, cubic=True)
    assert window.show_optical() is None


def test_the_commands_are_bound(window):
    for cid in ("elec.optical", "surface.dband"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned


# ------------------------------------------------- deformation potentials (J11)
def test_a_deformation_potential_is_the_slope():
    from lumacryst.analysis.alignment import deformation_potential

    strains = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    found = deformation_potential(strains, -8.5 * strains + 1.2, "CBM")
    assert abs(found.slope + 8.5) < 1e-9
    assert abs(found.intercept - 1.2) < 1e-9
    assert found.quality > 0.9999
    assert found.points == 5
    assert "CBM" in found.text and "per %" in found.text
    assert not found.warnings


def test_curvature_is_reported():
    from lumacryst.analysis.alignment import deformation_potential

    strains = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    found = deformation_potential(strains, -8.5 * strains + 40.0 * strains**2)
    assert abs(found.curvature - 40.0) < 1e-6


def test_a_nonlinear_band_edge_is_called_out():
    from lumacryst.analysis.alignment import deformation_potential

    strains = np.array([-0.04, -0.02, 0.0, 0.02, 0.04])
    found = deformation_potential(strains, np.abs(strains) * 10.0)  # a kink at zero
    assert found.quality < 0.98
    assert any("not linear" in why for why in found.warnings)


def test_two_points_give_a_slope_with_a_caveat():
    from lumacryst.analysis.alignment import deformation_potential

    found = deformation_potential([0.0, 0.01], [1.0, 0.9])
    assert abs(found.slope + 10.0) < 1e-9
    assert any("Two points" in why for why in found.warnings)


def test_a_wide_strain_range_is_called_out():
    from lumacryst.analysis.alignment import deformation_potential

    strains = np.array([-0.1, 0.0, 0.1])
    found = deformation_potential(strains, -5.0 * strains)
    assert any("linear regime" in why for why in found.warnings)


def test_silly_deformation_input_is_refused():
    from lumacryst.analysis.alignment import AlignmentError, deformation_potential

    with pytest.raises(AlignmentError, match="one energy per strain"):
        deformation_potential([0.0, 0.01], [1.0])
    with pytest.raises(AlignmentError, match="at least two strains"):
        deformation_potential([0.0], [1.0])
    with pytest.raises(AlignmentError, match="all the same"):
        deformation_potential([0.01, 0.01], [1.0, 2.0])


def test_the_alignment_window_fits_a_deformation_potential(window):
    from PySide6.QtWidgets import QTableWidgetItem

    from lumacryst.core.data import VolumetricGrid

    grid = VolumetricGrid(
        channels={"potential": np.zeros((4, 4, 8))},
        cell=np.diag([4.0, 4.0, 8.0]),
        kind="potential",
    )
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    window.activate(Document.from_data(DataCollection(structure=structure, volumetric=grid)), "run")
    win = window.show_alignment()
    assert win is not None
    assert win.deformation is None  # nothing entered yet
    for row, (strain, energy) in enumerate([(-2.0, 1.17), (0.0, 1.0), (2.0, 0.83)]):
        win.strain_table.setItem(row, 0, QTableWidgetItem(str(strain)))
        win.strain_table.setItem(row, 1, QTableWidgetItem(str(energy)))
    found = win.recompute_deformation()
    assert found is not None
    assert abs(found.slope + 8.5) < 0.1
    assert "deformation potential" in win.deformation_note.text()
