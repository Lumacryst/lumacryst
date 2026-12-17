"""Superconducting Tc (R09) and the soft-mode tracker (R19)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list

from lumacryst.analysis import superconductivity as sc


# ======================================================================== R09
def test_allen_dynes_is_mcmillan_in_its_own_form():
    lam, mu, w = 0.9, 0.12, 300.0
    plain = sc.allen_dynes(lam, w, mu, corrected=False)
    assert plain == pytest.approx(sc.mcmillan(lam, w * 1.45 / 1.2, mu))
    expected = w / 1.2 * np.exp(-1.04 * (1 + lam) / (lam - mu * (1 + 0.62 * lam)))
    assert plain == pytest.approx(expected, rel=1e-12)


def test_strong_coupling_limit_is_allen_and_dynes():
    # Allen & Dynes (1975): Tc -> 0.15 (lam <omega^2>)^(1/2) for very large lam, mu* = 0.1
    for lam in (1e3, 1e5):
        assert sc.allen_dynes(lam, 300.0, 0.1, 300.0) / np.sqrt(lam * 300.0**2) == pytest.approx(
            0.15, abs=0.002
        )


def test_moments_of_an_einstein_peak_and_the_inverse():
    w = np.linspace(0.01, 60, 60000)
    width = 0.2
    peak = 0.5 * 25.0 * np.exp(-((w - 25.0) ** 2) / (2 * width**2)) / np.sqrt(2 * np.pi) / width
    m = sc.moments(w, peak, "meV")  # lam = 2 * (0.5 * 25) / 25 = 1
    assert m.lam == pytest.approx(1.0, rel=1e-3)
    assert m.omega_log == pytest.approx(25.0 * sc.K_PER_MEV, rel=1e-3)
    assert m.omega_2 == pytest.approx(25.0 * sc.K_PER_MEV, rel=1e-3)
    tc = sc.allen_dynes(0.73, 700.0, 0.13, 800.0)
    assert sc.coupling_for(tc, 700.0, 0.13, 800.0) == pytest.approx(0.73, abs=1e-9)


def test_estimate_notes_and_refusals():
    r = sc.estimate(2.5, 0.1, omega_log=500.0, omega_2=600.0, theta_d=400.0)
    assert r.allen_dynes > r.modified and r.mcmillan is not None
    assert any("above 1.5" in n for n in r.notes)
    weak = sc.estimate(0.1, 0.15, omega_log=300.0)
    assert weak.allen_dynes == 0.0 and any("outweighs" in n for n in weak.notes)
    with pytest.raises(sc.TcError):
        sc.estimate(0.5, 0.1)
    with pytest.raises(sc.TcError):
        sc.to_kelvin(1.0, "eV")


# ======================================================================== R19
class CageModel(Calculator):
    """CsCl-type A-B crystal; B held by its eight A neighbours with
    phi(r) = -alpha r^2 + beta r^4 and like atoms joined by springs k/2 (r - a)^2.
    Moving B by u against its cage costs (-8 alpha + 20 beta a^2) u^2 + 8 beta u^4."""

    implemented_properties = ("energy", "forces")

    def __init__(self, a=3.0, alpha=0.24, beta=0.01, k=5.0, cage="Ti"):
        super().__init__()
        self.p = (a, alpha, beta, k, cage)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a, alpha, beta, k, cage = self.p
        at = self.atoms
        inner = np.array(at.get_chemical_symbols()) == cage
        i, j, d, vec = neighbor_list("ijdD", at, 3.6)
        unlike = inner[i] != inner[j]
        like = (inner[i] == inner[j]) & (d < 1.2 * a)
        g = np.zeros((len(at), 3))
        du = d[unlike]
        e = 0.5 * np.sum(-alpha * du**2 + beta * du**4)
        dphi = -2 * alpha * du + 4 * beta * du**3
        np.add.at(g, i[unlike], -(dphi / du)[:, None] * vec[unlike])
        dl = d[like]
        e += 0.25 * k * np.sum((dl - a) ** 2)
        np.add.at(g, i[like], -((k * (dl - a)) / dl)[:, None] * vec[like])
        self.results = {"energy": float(e), "forces": -g}


@pytest.fixture(scope="module")
def cage_phonons():
    pytest.importorskip("phonopy")
    from lumacryst.analysis import phonons as ph
    from lumacryst.core.data import Structure

    unit = Atoms("BaTi", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3.0,
                 pbc=True)  # fmt: skip
    setup = ph.setup(Structure.from_ase(unit), (3, 3, 3), amplitude=0.01)
    forces = []
    for cell in setup.supercells:
        cell = cell.copy()
        cell.calc = CageModel()
        forces.append(cell.get_forces())
    with pytest.warns(Warning):
        result = ph.compute(setup, np.array(forces))
    return unit, result


def _closed_form(unit):
    m_a, m_b = unit.get_masses()
    c2, c4 = -8 * 0.24 + 20 * 0.01 * 9, 8 * 0.01
    r = 1 + m_b / m_a  # Q is the cage atom's move; u = Q (1 + m_B / m_A)
    return c2, c4, r


def test_soft_mode_found_at_gamma_with_its_partners(cage_phonons):
    from lumacryst.analysis import soft_modes as sm

    _unit, result = cage_phonons
    modes, _notes = sm.find(result)
    first = modes[0]
    assert first.q == (0.0, 0.0, 0.0) and first.frequency < -1.0
    assert len(first.degenerate) == 2 and first.supercell == (1, 1, 1)
    assert all(m.frequency >= first.frequency for m in modes)


def test_energy_curve_and_following_match_the_closed_form(cage_phonons):
    from lumacryst.analysis import soft_modes as sm

    unit, result = cage_phonons
    c2, c4, r = _closed_form(unit)
    shape = sm.pattern(result, sm.find(result)[0][0], direction=(1, 0, 0))
    assert shape.harmonic == pytest.approx(c2 * r**2, rel=1e-3)
    curve = sm.energy_curve(shape, lambda atoms: CageModel(), np.linspace(-0.6, 0.6, 13))
    assert curve.a == pytest.approx(c2 * r**2, rel=1e-6)
    assert curve.b == pytest.approx(c4 * r**4, rel=1e-6)
    assert curve.depth == pytest.approx(-(c2**2) / (4 * c4), rel=1e-6)
    followed = sm.follow(shape, lambda atoms: CageModel(), curve=curve)
    assert followed.energy_gain == pytest.approx(-(c2**2) / (4 * c4), rel=1e-4)
    assert followed.before.startswith("Pm-3m") and followed.after.startswith("P4mm")


def test_frozen_phonon_inputs_and_runs(cage_phonons, tmp_path):
    from lumacryst.analysis import soft_modes as sm

    unit, result = cage_phonons
    c2, c4, r = _closed_form(unit)
    shape = sm.pattern(result, sm.find(result)[0][0], direction=(0, 0, 1))
    written = sm.write_inputs(shape, tmp_path, np.linspace(-0.5, 0.5, 5))
    assert [p.name for p in written] == ["Q-0.500", "Q-0.250", "Q+0.000", "Q+0.250", "Q+0.500"]
    for folder, q in zip(written, np.linspace(-0.5, 0.5, 5), strict=True):
        e = -10 + c2 * (r * q) ** 2 + c4 * (r * q) ** 4
        (folder / "OSZICAR").write_text(f"   1 F= {e:.10E} E0= {e:.10E}\n")
    curve = sm.read_runs(tmp_path, shape.harmonic)
    assert curve.a == pytest.approx(c2 * r**2, rel=1e-5)
    assert "fit 100 %" in curve.summary()
