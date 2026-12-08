"""The abTEM plugin (H11): run with abTEM installed, apart from LumaCryst's own tests.

The checks are against things known without abTEM: the electron wavelength, where
Bragg's law puts the 220 spots of silicon, that a lossless simulation keeps the
beam's intensity, and that the heavy columns of a compound are the bright ones in an
annular dark-field image.
"""

import numpy as np
import pytest
from ase.build import bulk

abtem = pytest.importorskip("abtem")

from lumacryst_abtem.simulate import TemError, TemSettings, simulate, wavelength  # noqa: E402

SILICON = bulk("Si", "diamond", a=5.431, cubic=True)


def test_wavelength():
    assert wavelength(200) == pytest.approx(0.025079, abs=2e-6)
    assert wavelength(300) == pytest.approx(0.019687, abs=2e-6)


def test_hrtem_keeps_the_beam():
    result = simulate(SILICON, TemSettings(thickness=40, width=10, sampling=0.08, aperture=40))
    assert result.image.ndim == 2 and result.unit == "Å"
    assert result.cell == pytest.approx((10.862, 10.862), abs=1e-3)
    assert result.thickness == pytest.approx(8 * 5.431)  # whole cells, at least 40 Å
    assert result.image.mean() == pytest.approx(1.0, abs=0.03)  # nothing absorbed
    assert result.image.std() > 0.05 and "HRTEM image at 200 kV" in result.summary()
    # the image repeats with the crystal: 2 × 2 cells across
    half = result.image.shape[0] // 2
    assert np.allclose(result.image[:half, :half], result.image[half:, half:], atol=1e-3)


def test_diffraction_spots_are_where_braggs_law_puts_them():
    result = simulate(SILICON, TemSettings(mode="diffraction", thickness=60, width=20,
                                           sampling=0.08, max_angle=30))  # fmt: skip
    image = result.image
    n = image.shape[0]
    centre = n // 2
    step = result.extent[0] / n
    blanked = image.copy()
    blanked[centre - 1 : centre + 2, centre - 1 : centre + 2] = 0  # the direct beam
    i, j = np.unravel_index(int(np.argmax(blanked)), blanked.shape)
    radius = step * float(np.hypot(i - centre, j - centre))
    bragg = 1e3 * wavelength(200) / (5.431 / np.sqrt(8))  # 2θ of 220, mrad
    assert radius == pytest.approx(bragg, abs=1.5 * step)
    assert abs(abs(i - centre) - abs(j - centre)) <= 1  # along <110>
    assert result.unit == "mrad" and "Diffraction pattern" in result.summary()


def test_stem_shows_the_heavy_columns():
    gaas = bulk("GaAs", "zincblende", a=5.653, cubic=True)
    alas = gaas.copy()
    alas.symbols[[i for i, s in enumerate(alas.symbols) if s == "Ga"]] = "Al"
    result = simulate(alas, TemSettings(mode="stem", thickness=30, width=11, sampling=0.06,
                                          aperture=25, inner=70, outer=150))  # fmt: skip
    image = result.image
    nx, ny = image.shape

    def at(x, y):  # the scan covers one cell: brightest point next to a fractional position
        i, j = round(x * nx), round(y * ny)
        return float(max(image[(i + di) % nx, (j + dj) % ny]
                         for di in (-1, 0, 1) for dj in (-1, 0, 1)))  # fmt: skip

    # in [001] projection the As columns are at (1/4, 1/4) and the Al ones at (0, 0)
    assert result.extent == pytest.approx((5.653, 5.653))
    assert at(0.25, 0.25) > 2 * at(0.0, 0.0) > 0  # As (Z = 33) against Al (Z = 13)
    assert at(0.0, 0.0) > 3 * float(image[round(0.5 * nx), round(0.25 * ny)])  # dark between


def test_refusals():
    with pytest.raises(TemError, match="mode"):
        simulate(SILICON, TemSettings(mode="xray"))
    with pytest.raises(TemError, match="kV"):
        simulate(SILICON, TemSettings(energy=2))
    with pytest.raises(TemError, match="detector reaches"):
        simulate(SILICON, TemSettings(mode="stem", sampling=0.15, thickness=10, width=6))
    with pytest.raises(TemError, match="more than"):
        simulate(SILICON, TemSettings(thickness=2000, width=200))
    molecule = bulk("Si", "diamond", a=5.431, cubic=True)
    molecule.cell = None
    with pytest.raises(TemError, match="needs a cell"):
        simulate(molecule)
    hexagonal = bulk("Mg", "hcp", a=3.21, c=5.21)
    result = simulate(hexagonal, TemSettings(thickness=10, width=6, sampling=0.1))
    assert "orthogonal" in result.summary()


def test_the_plugin_registers_its_tool():
    import lumacryst_abtem

    from lumacryst.core import plugins

    info = lumacryst_abtem.LUMACRYST_PLUGIN
    assert info.api == "1.1" and "abTEM" in info.name
    found = {name for name, _module in plugins.find_entry_points()}
    assert "abtem" in found
