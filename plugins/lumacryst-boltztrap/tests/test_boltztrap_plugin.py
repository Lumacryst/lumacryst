"""The BoltzTraP2 plugin (L02): run with BoltzTraP2 installed, apart from LumaCryst's
own tests.

The checks are against things known without BoltzTraP2: the sign of the Seebeck
coefficient for holes and for electrons, the Wiedemann-Franz ratio of a metal, the
symmetry of a cubic crystal's tensors, and the band gap read from the same run by
LumaCryst.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("BoltzTraP2")

from lumacryst_boltztrap.transport import TransportError, compute

DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "vasp"
LORENZ = 2.44e-8  # W Ω / K², Sommerfeld's value


@pytest.fixture(scope="module")
def insulator():
    return compute(DATA / "lif", temperature=600, window=9.5, points=381)


def test_gap_and_sign_of_the_seebeck_coefficient(insulator):
    r = insulator
    assert r.gap is not None and r.gap[1] - r.gap[0] == pytest.approx(8.73, abs=0.05)
    s = r.trace(r.seebeck)
    holes = (r.mu > r.gap[0] - 0.3) & (r.mu < r.gap[0] + 0.3)
    electrons = (r.mu > r.gap[1] - 0.3) & (r.mu < r.gap[1] + 0.3)
    assert (s[holes] > 0).all()  # holes carry heat with the current: S > 0
    assert (s[electrons] < 0).all()  # electrons: S < 0
    assert (np.diff(r.carriers) > -1e-9).all()  # more electrons as the potential rises
    assert r.carriers[r.mu < r.gap[0] - 0.3].max() < 0 < r.carriers[r.mu > r.gap[1] + 0.3].min()
    assert r.doping().shape == r.mu.shape and "a gap of 8.7" in r.summary()
    assert "only 20 k-points" in r.summary()


def test_cubic_tensors_are_isotropic(insulator):
    r = insulator
    k = int(np.argmin(np.abs(r.mu - (r.gap[0] - 0.2))))
    sigma = r.sigma[k]
    assert np.allclose(np.diagonal(sigma), sigma[0, 0], rtol=1e-6)
    assert np.abs(sigma - np.diag(np.diagonal(sigma))).max() < 1e-6 * sigma[0, 0]
    assert (r.trace(r.sigma) >= 0).all() and (r.power_factor >= 0).all()


def test_a_metal_obeys_wiedemann_franz():
    r = compute(DATA / "al_metal" / "vasprun.xml.gz", temperature=300, window=0.5)
    assert r.gap is None and "a metal" in r.summary()
    k = int(np.argmin(np.abs(r.mu)))
    ratio = r.trace(r.kappa)[k] / (r.trace(r.sigma)[k] * 300.0)
    assert ratio == pytest.approx(LORENZ, rel=0.08)
    assert abs(1e6 * r.trace(r.seebeck)[k]) < 30  # a metal's thermopower is small


def test_refusals(tmp_path):
    with pytest.raises(TransportError, match="no vasprun"):
        compute(tmp_path)
    with pytest.raises(TransportError, match="uniform mesh"):
        compute(DATA / "si_bands")  # a band path, not a mesh
    with pytest.raises(TransportError, match="temperature"):
        compute(DATA / "lif", temperature=0)
    with pytest.raises(TransportError, match="multiplier"):
        compute(DATA / "lif", multiplier=0)


def test_the_plugin_registers_its_tool():
    import lumacryst_boltztrap

    from lumacryst.core import plugins

    info = lumacryst_boltztrap.LUMACRYST_PLUGIN
    assert info.api == "1.1" and "BoltzTraP2" in info.name
    assert "boltztrap" in {name for name, _module in plugins.find_entry_points()}
