"""Simulated diffraction and STM images (H06, H09, H08).

The physics is checked against Bragg's law and analytic densities in
``validation/diffraction.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule

from lumacryst.analysis.diffraction import (
    X_RAY_SOURCES,
    DiffractionError,
    electron,
    electron_wavelength,
    powder,
)
from lumacryst.analysis.stm import DEFAULT_DENSITY, STMError, image
from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.pipeline.document import Document


@pytest.fixture(scope="module")
def salt():
    return Structure.from_ase(bulk("NaCl", "rocksalt", a=5.6402, cubic=True))


# ------------------------------------------------------------------- powder
def test_the_pattern_has_the_halite_lines(salt):
    pattern = powder(salt, "xray", "CuKa", two_theta_range=(20, 90))
    strongest = pattern.strongest(2)
    assert strongest[0].hkl == (2, 0, 0)
    assert abs(strongest[0].two_theta - 31.73) < 0.02
    assert strongest[1].hkl == (2, 2, 0)
    assert pattern.wavelength == X_RAY_SOURCES["CuKa"]
    assert "X-ray" in pattern.describe()


def test_neutrons_rank_the_reflections_differently(salt):
    xray = powder(salt, "xray", "CuKa", two_theta_range=(20, 90)).strongest(1)[0]
    neutron = powder(salt, "neutron", two_theta_range=(20, 90)).strongest(1)[0]
    assert xray.hkl != neutron.hkl
    assert "neutron" in powder(salt, "neutron").describe()


def test_the_profile_is_a_curve_not_a_stick_plot(salt):
    pattern = powder(salt, "xray", "CuKa", two_theta_range=(25, 60))
    grid, curve = pattern.profile(width=0.1, points=4000)
    assert grid.shape == curve.shape == (4000,)
    assert curve.min() >= 0.0
    assert abs(float(grid[int(curve.argmax())]) - pattern.strongest(1)[0].two_theta) < 0.05


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian", "pseudo-voigt"])
def test_every_peak_shape_works(salt, shape):
    _grid, curve = powder(salt).profile(shape=shape)
    assert curve.max() > 0


def test_silly_pattern_parameters_are_refused(salt):
    with pytest.raises(DiffractionError, match="unknown radiation"):
        powder(salt, "gamma")
    with pytest.raises(DiffractionError, match="unknown radiation"):
        powder(salt, "xray", radiation="UnobtainiumKa")
    with pytest.raises(DiffractionError, match="2θ range"):
        powder(salt, two_theta_range=(90, 10))
    with pytest.raises(DiffractionError, match="unknown peak shape"):
        powder(salt).profile(shape="square")
    with pytest.raises(DiffractionError, match="width"):
        powder(salt).profile(width=0)


def test_a_molecule_has_no_lattice_planes():
    water = Structure.from_ase(molecule("H2O"))
    with pytest.raises(DiffractionError):
        powder(water)


def test_reflections_describe_themselves(salt):
    reflection = powder(salt, two_theta_range=(20, 40)).strongest(1)[0]
    assert reflection.label() == "(2 0 0)"
    assert "2θ" in reflection.describe() and "d =" in reflection.describe()


# ----------------------------------------------------------------- electrons
def test_electron_wavelengths_are_relativistic():
    assert abs(electron_wavelength(200) - 0.02508) < 5e-6
    assert abs(electron_wavelength(100) - 0.03701) < 5e-6
    with pytest.raises(DiffractionError, match="voltage"):
        electron_wavelength(0)


def test_the_electron_pattern_is_a_square_down_001(salt):
    pattern = electron(salt, voltage=200, beam=(0, 0, 1))
    assert pattern.spots
    assert all(spot.hkl[2] == 0 for spot in pattern.spots)
    brightest = [s for s in pattern.spots if s.intensity > 0.99]
    assert len(brightest) == 4
    radii = {round(float(np.hypot(s.x, s.y)), 4) for s in brightest}
    assert len(radii) == 1
    assert "200 kV" in pattern.describe()


def test_forbidden_spots_are_dropped(salt):
    """A forbidden reflection comes back at 1e-32 rather than zero."""
    pattern = electron(salt, voltage=200, beam=(0, 0, 1))
    assert all(spot.intensity > 1e-7 for spot in pattern.spots)
    parities = [{abs(v) % 2 for v in spot.hkl} for spot in pattern.spots]
    assert all(len(p) == 1 for p in parities)


def test_a_null_beam_is_refused(salt):
    with pytest.raises(DiffractionError, match="beam direction"):
        electron(salt, beam=(0, 0, 0))


# ----------------------------------------------------------------------- STM
def _separable_grid(decay=1.2, size=(16, 16, 80)):
    cell = np.diag([8.0, 8.0, 20.0])
    heights = np.linspace(0.0, cell[2, 2], size[2])
    first = np.arange(size[0]) / size[0]
    second = np.arange(size[1]) / size[1]
    front = 1.0 + 0.5 * np.cos(2 * np.pi * first)[:, None] * np.cos(2 * np.pi * second)[None, :]
    field = front[:, :, None] * np.exp(-heights / decay)[None, None, :]
    grid = VolumetricGrid(channels={"charge": field}, cell=cell, kind="charge", periodic=False)
    return grid, front, decay


def test_constant_current_follows_the_analytic_surface():
    grid, front, decay = _separable_grid()
    contour = 1e-3
    picture = image(grid, None, mode="current", density=contour)
    expected = decay * np.log(front / contour)
    assert np.abs(picture.values - expected).max() < 1e-2
    assert picture.units == "Å"
    assert "Constant current" in picture.describe()


def test_constant_height_is_the_field_on_a_plane():
    grid, front, decay = _separable_grid()
    picture = image(grid, None, mode="height", height=4.0)
    want = front * np.exp(-4.0 / decay)
    assert np.abs(picture.values - want).max() / want.max() < 0.01
    assert "Constant height" in picture.describe()


def test_heights_are_measured_from_the_topmost_atom():
    """Two slabs differing only in where they sit in the cell give the same image."""
    grid, _front, _decay = _separable_grid()
    low = fcc111("Cu", (1, 1, 2), a=3.615, vacuum=4.0)
    high = low.copy()
    high.positions[:, 2] += 1.0
    first = image(grid, Structure.from_ase(low), mode="current", density=1e-3)
    second = image(grid, Structure.from_ase(high), mode="current", density=1e-3)
    assert abs(float(first.values.mean() - second.values.mean()) - 1.0) < 1e-6


def test_a_structure_without_a_density_says_what_is_missing():
    with pytest.raises(STMError, match="PARCHG"):
        image(None, None)


def test_silly_stm_parameters_are_refused():
    grid, _front, _decay = _separable_grid()
    with pytest.raises(STMError, match="unknown mode"):
        image(grid, None, mode="tunnel")
    with pytest.raises(STMError, match="channel"):
        image(grid, None, channel="potential")
    with pytest.raises(STMError, match="contour"):
        image(grid, None, mode="current", density=0)
    with pytest.raises(STMError, match="outside the grid"):
        image(grid, None, mode="height", height=40.0)


def test_a_density_with_no_surface_is_refused_not_guessed():
    cell = np.diag([8.0, 8.0, 20.0])
    uniform = VolumetricGrid(channels={"charge": np.full((8, 8, 40), 0.01)}, cell=cell,
                             kind="charge", periodic=False)  # fmt: skip
    with pytest.raises(STMError, match="never falls through"):
        image(uniform, None, mode="current", density=0.005)


# ------------------------------------------------------------------- windows
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_diffraction_window_draws_a_pattern(window, tmp_path):
    window.build_new("bulk", name="NaCl", crystalstructure="rocksalt", a=5.6402, cubic=True)
    win = window.show_diffraction()
    assert win is not None
    assert win.pattern is not None and win.pattern.reflections
    assert "2θ" in win.report()
    written = win.write_csv(tmp_path / "pattern.csv")
    text = (tmp_path / "pattern.csv").read_text()
    assert written and text.startswith("two_theta_deg")
    assert len(text.strip().splitlines()) == len(win.pattern.reflections) + 1


def test_the_diffraction_window_switches_radiation(window):
    window.build_new("bulk", name="NaCl", crystalstructure="rocksalt", a=5.6402, cubic=True)
    win = window.show_diffraction()
    first = win.pattern.strongest(1)[0].two_theta
    win.kind.setCurrentIndex(1)  # neutron
    assert win.pattern.kind == "neutron"
    win.kind.setCurrentIndex(0)
    win.radiation.setCurrentIndex(win.radiation.findData("MoKa"))
    assert win.pattern.strongest(1)[0].two_theta < first


def test_the_electron_tab_computes(window):
    window.build_new("bulk", name="Al", crystalstructure="fcc", a=4.05, cubic=True)
    win = window.show_diffraction(1)
    assert win.tabs.currentIndex() == 1
    assert win.electron_pattern is not None and win.electron_pattern.spots
    assert "kV" in win.electron_note.text()


def test_diffraction_needs_a_crystal(window):
    window.activate(
        Document.from_data(DataCollection(structure=Structure.from_ase(molecule("H2O")))),
        "water",
    )
    assert window.show_diffraction() is None


def test_the_stm_window_says_what_is_missing(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.615, cubic=True)
    win = window.show_stm()
    assert win is not None and win.image is None
    assert "PARCHG" in win.note.text()


def test_the_stm_window_draws_an_image(window, tmp_path):
    grid, _front, _decay = _separable_grid()
    slab = Structure.from_ase(fcc111("Cu", (1, 1, 2), a=3.615, vacuum=4.0))
    window.activate(Document.from_data(DataCollection(structure=slab, volumetric=grid)), "parchg")
    win = window.show_stm()
    assert win.image is not None
    assert "Constant current" in win.note.text()
    win.mode.setCurrentIndex(1)
    assert win.image.mode == "height"
    win.write_csv(tmp_path / "stm.csv")
    assert (tmp_path / "stm.csv").read_text().count("\n") == win.image.values.shape[0]


def test_the_commands_are_bound(window):
    for cid in ("analyze.xrd", "analyze.saed", "analyze.stm"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned


def test_the_default_contour_is_sensible():
    assert 0 < DEFAULT_DENSITY < 1
