"""Properties against temperature by the quasi-harmonic approximation (R51a)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase.build import bulk

pytest.importorskip("phonopy")

from lumacryst.analysis import quasi_harmonic as qh
from lumacryst.analysis.phonons import PhononError
from lumacryst.core.cancel import Cancelled
from lumacryst.core.data import Structure

KB = 8.617333262e-5  # eV/K
H_THZ = 4.135667696e-3  # eV


def _einstein(volumes, temperatures, v0, nu0, gamma):
    """(T, F, S, Cv) per mole of atoms of a solid with one frequency nu0 (V/V0)^-gamma."""
    out = []
    for v in volumes:
        e = H_THZ * nu0 * (v / v0) ** -gamma
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x = np.where(temperatures > 0, e / (KB * np.maximum(temperatures, 1e-9)), np.inf)
            n = np.where(x < 700, 1 / np.expm1(np.minimum(x, 700)), 0.0)
            f = 3 * (e / 2 + KB * temperatures * np.log1p(-np.exp(-np.minimum(x, 700))))
            s = 3 * KB * (np.where(x < 700, x * n, 0) - np.log1p(-np.exp(-np.minimum(x, 700))))
            cv = np.where(x < 700, 3 * KB * np.minimum(x, 700) ** 2 * n * (n + 1), 0.0)
        out.append((temperatures, f * qh.KJ_MOL, s * qh.KJ_MOL * 1000, cv * qh.KJ_MOL * 1000))
    return out


def test_an_einstein_solid_against_direct_minimisation():
    """The volume at each temperature is where dF/dV = 0, solved here by itself."""
    from scipy.optimize import brentq

    v0, b0, nu0, gamma = 12.0, 140.0 / qh.EV_A3, 5.5, 2.0
    t = np.arange(0, 1021, 10.0)
    volumes = v0 * np.linspace(0.96, 1.08, 13)

    def energy(v):  # Vinet with B' = 5
        x = (v / v0) ** (1 / 3)
        eta = 1.5 * (5 - 1)
        return 2 * b0 * v0 / (5 - 1) ** 2 * (
            2 - (5 + 3 * x * (5 - 1) - 3 * 5) * np.exp(-eta * (x - 1)))  # fmt: skip

    def slope(v, temperature):
        d = 1e-5
        e = H_THZ * nu0 * (v / v0) ** -gamma
        u = 3 * e * (0.5 + (1 / np.expm1(e / (KB * temperature)) if temperature else 0))
        return (energy(v + d) - energy(v - d)) / (2 * d) - gamma * u / v

    result = qh.combine(volumes, energy(volumes), _einstein(volumes, t, v0, nu0, gamma), v0)
    assert result.static_volume == pytest.approx(v0, abs=2e-3)
    for temperature in (0, 100, 300, 600, 900):
        exact = brentq(slope, 11.8, 12.9, args=(temperature,))
        assert result.at("volume", temperature) == pytest.approx(exact, abs=2e-3)
    # thermodynamics: the Grüneisen parameter put in comes out, and Cp exceeds Cv
    assert result.at("gruneisen", 600) == pytest.approx(gamma, rel=0.02)
    assert result.at("heat_capacity", 900) > 3 * 8.314
    assert "300" in result.summary() and result.table().startswith("T_K,")


def test_copper_in_the_app_and_a_stop():
    seen = []
    result = qh.compute(bulk("Cu", a=3.61), "emt", supercell=(3, 3, 3), points=7, t_max=600,
                        progress=lambda d, n, text: seen.append((d, n)))  # fmt: skip
    assert 10e-6 < result.at("linear", 300) < 30e-6  # measured 16.5e-6
    assert 24 < result.at("heat_capacity", 300) < 26  # measured 24.4
    assert result.volume[0] > result.static_volume  # zero-point motion
    assert all(d <= n for d, n in seen) and "EMT" in result.notes[-1]

    def stop(done, total, text):
        if done > 3:
            raise Cancelled()

    with pytest.raises(Cancelled):
        qh.compute(bulk("Cu", a=3.61), "emt", supercell=(2, 2, 2), progress=stop)


def test_what_cannot_be_done_is_said():
    with pytest.raises(PhononError, match="at least"):
        qh.volume_factors(3)
    with pytest.raises(PhononError, match="below and above"):
        qh.volume_factors(7, 0.0, 0.1)
    assert qh._is_fixed_by_symmetry(bulk("NaCl", "rocksalt", a=5.64))
    assert not qh._is_fixed_by_symmetry(bulk("Ti"))  # c/a is free
    pyrite = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    pyrite.positions[1] += 0.3  # an atom off its place
    assert not qh._is_fixed_by_symmetry(pyrite)


def test_dft_runs_there_and_back(tmp_path):
    """The folders written, "run" with EMT and read back give what the app gives."""
    from ase.calculators.emt import EMT
    from ase.io import read

    copper = bulk("Cu", a=3.6)
    sampling = {"supercell": (2, 2, 2), "points": 7, "low": -0.05, "high": 0.06}
    written = qh.write(Structure.from_ase(copper), tmp_path, **sampling)
    assert len(written) == 14 and (tmp_path / qh.MANIFEST).is_file()
    meshes = {p.name.split("-")[1]: set() for p in written}
    for folder in written:
        incar = (folder / "INCAR").read_text()
        settings = dict(line.split("!")[0].split("=") for line in incar.splitlines() if "=" in line)
        settings = {k.strip(): v.strip() for k, v in settings.items()}
        assert float(settings["EDIFF"]) == 1e-8 and settings["NSW"] == "0"
        meshes[folder.name.split("-")[1]].add((folder / "KPOINTS").read_text())
        atoms = read(folder / "POSCAR")
        atoms = atoms[np.random.default_rng(1).permutation(len(atoms))]  # any order will do
        atoms.calc = EMT()
        atoms.get_forces()
        _vasprun(folder / "vasprun.xml", atoms)
    assert all(len(m) == 1 for m in meshes.values())  # one mesh at every volume
    result = qh.read(tmp_path, t_max=500)
    assert result.volumes.size == 7
    here = qh.compute(copper, "emt", t_max=500, **sampling)
    assert result.at("volume", 300) == pytest.approx(here.at("volume", 300), abs=2e-3)
    assert result.at("linear", 300) == pytest.approx(here.at("linear", 300), rel=0.05)
    (tmp_path / written[0].name / "vasprun.xml").unlink()
    fewer = qh.read(tmp_path, t_max=500)
    assert fewer.volumes.size == 6 and any("left out" in n for n in fewer.notes)
    with pytest.raises(PhononError, match="choose the folder"):
        qh.read(tmp_path / written[1].name)


def _vasprun(path, atoms):
    """The parts of a vasprun.xml that ASE reads: cell, positions, energy and forces."""

    def rows(name, values):
        inner = "".join(f"<v>{' '.join(f'{x:.12f}' for x in row)}</v>" for row in values)
        return f'<varray name="{name}">{inner}</varray>'

    n, energy = len(atoms), atoms.get_potential_energy()
    place = f"<crystal>{rows('basis', atoms.cell.array)}</crystal>" + rows(
        "positions", atoms.get_scaled_positions())  # fmt: skip
    ions = "<rc><c>Cu</c><c>1</c></rc>" * n
    total = "".join(f'<i name="{key}">{energy:.10f}</i>'
                    for key in ("e_fr_energy", "e_wo_entrp", "e_0_energy"))  # fmt: skip
    path.write_text(
        '<?xml version="1.0"?><modeling>'
        '<kpoints><varray name="kpointlist"><v>0 0 0</v></varray>'
        '<varray name="weights"><v>1</v></varray></kpoints>'
        f'<atominfo><array name="atoms"><set>{ions}</set></array></atominfo>'
        f'<structure name="initialpos">{place}</structure><calculation>'
        f"<scstep><energy>{total}</energy></scstep><structure>{place}</structure>"
        f"{rows('forces', atoms.get_forces())}<energy>{total}</energy></calculation>"
        f'<structure name="finalpos">{place}</structure></modeling>'
    )


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def test_the_window(window, tmp_path):
    from PySide6.QtWidgets import QApplication

    window.show_atoms(bulk("Cu", a=3.61), "Cu")
    thermal = window.show_thermal()
    thermal.points.setValue(7)
    for box in thermal.cells:
        box.setValue(2)
    thermal.calculator.setCurrentIndex(thermal.calculator.findData("emt"))
    thermal.compute()
    assert thermal.job is not None
    end = time.monotonic() + 120
    while thermal.job is not None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert thermal.result is not None, thermal.summary.toPlainText()
    assert "GPa" in thermal.summary.toPlainText() and len(thermal.figure.axes) == 4
    assert thermal.save_table(tmp_path / "t.csv").read_text().count("\n") > 50
    assert len(thermal.write_inputs(tmp_path / "runs")) == 14
    window.show_atoms(bulk("Cu", cubic=True) * (5, 5, 5), "large")
    thermal.set_data(window.data)
    thermal.compute()
    assert thermal.job is None and "unit cell" in thermal.summary.toPlainText()
