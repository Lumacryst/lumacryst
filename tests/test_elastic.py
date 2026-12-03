"""Elastic constants (K01, K02): fit, conventions, reading runs, inputs, CLI and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from lumacryst.analysis.elastic import (
    StrainStress,
    deformation_from_strain,
    deformations,
    fit,
    green_lagrange,
    strain_states,
    voigt,
)
from lumacryst.core.data import Structure
from lumacryst.io.elastic import (
    EV_A3_TO_GPA,
    ElasticReadError,
    collect,
    deformed_structures,
    pairs_from_runs,
    read_run,
)

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def cu():
    return Structure.from_ase(bulk("Cu", "fcc", a=3.59, cubic=True))


def emt_frames(structure, path=None):
    frames = []
    for _name, _e, s in deformed_structures(structure):
        a = s.to_ase()
        a.calc = EMT()
        a.calc = SinglePointCalculator(a, energy=a.get_potential_energy(), stress=a.get_stress())
        frames.append(a)
    if path is not None:
        write(path, frames)
    return frames


def test_green_lagrange_and_voigt():
    e = np.array([[0.01, 0.002, 0.0], [0.002, -0.005, 0.001], [0.0, 0.001, 0.003]])
    f = deformation_from_strain(e)
    cell = bulk("Al", "fcc", a=4.05).cell[:]
    got = green_lagrange(cell, cell @ f.T)
    assert np.allclose(got, e, atol=1e-13)
    v = voigt(e, strain=True)
    assert np.allclose(v, [0.01, -0.005, 0.003, 0.002, 0.0, 0.004])
    assert np.allclose(voigt(e), [0.01, -0.005, 0.003, 0.001, 0.0, 0.002])
    # a rotation is no strain
    t = 0.3
    rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    assert np.abs(green_lagrange(cell, cell @ rot.T)).max() < 1e-13


def test_deformations_cover_all_states():
    fs = deformations()
    assert len(fs) == 24
    pairs = [StrainStress(0.5 * (f.T @ f - np.eye(3)), np.zeros((3, 3))) for f in fs]
    assert strain_states(pairs) == set(range(6))


def test_fit_real_dft_copper():
    d = json.loads((DATA / "elastic" / "cu_mp_strain_stress.json").read_text())
    pairs = [StrainStress(np.array(e), np.array(s))
             for e, s in zip(d["strains"], d["stresses"], strict=True)]  # fmt: skip
    small = [p for p in pairs if np.abs(p.strain).max() <= 0.017]
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.63, cubic=True))
    r = fit(small, cu, eq_stress=np.array(d["eq_stress"]))
    ref = np.array(d["C2_raw"])
    assert r.matrix[0, 0] == pytest.approx(ref[0, 0], rel=0.01)
    assert r.matrix[0, 1] == pytest.approx(ref[0, 1], rel=0.01)
    assert r.matrix[3, 3] == pytest.approx(ref[3, 3], rel=0.01)
    assert r.stable and r.n_pairs == len(small)
    assert r.k_vrh == pytest.approx((ref[0, 0] + 2 * ref[0, 1]) / 3, rel=0.01)
    assert r.g_reuss <= r.g_vrh <= r.g_voigt
    assert 300 < r.debye < 450
    assert "Mechanically stable" in r.text


def test_fit_needs_all_states(cu):
    pairs = [StrainStress(np.diag([e, 0, 0]), np.diag([100 * e, 50 * e, 50 * e]))
             for e in (-0.01, -0.005, 0.005, 0.01)]  # fmt: skip
    with pytest.raises(ValueError):
        fit(pairs, cu)


def test_unstable_tensor_is_reported():
    c = np.zeros((6, 6))
    c[:3, :3] = 120.0
    np.fill_diagonal(c[:3, :3], 100.0)  # C11 < C12: unstable
    c[3, 3] = c[4, 4] = c[5, 5] = 40.0
    pairs = []
    for k in range(6):
        for e in (-0.01, 0.01):
            v = np.zeros(6)
            v[k] = e
            from pymatgen.analysis.elasticity import Strain, Stress

            pairs.append(StrainStress(np.asarray(Strain.from_voigt(v)),
                                      np.asarray(Stress.from_voigt(c @ v))))  # fmt: skip
    r = fit(pairs)
    assert not r.stable and r.eigenvalues.min() < 0
    assert "not" in r.text.lower()


def test_read_frames_and_fit(cu, tmp_path):
    emt_frames(cu, tmp_path / "s.extxyz")
    runs = read_run(tmp_path / "s.extxyz")
    assert len(runs) == 24 and runs[0].source == "s.extxyz[0]"
    pairs, eq = pairs_from_runs(runs, cu.cell)
    assert len(pairs) == 24 and eq is None
    r = fit(pairs, cu)
    assert r.matrix[0, 0] == pytest.approx(172.5, abs=1.5)
    assert r.matrix[3, 3] == pytest.approx(90.1, abs=1.0)
    assert r.extra["Zener anisotropy 2C44/(C11−C12)"] > 3


def test_vasp_stress_conversions_agree():
    a = read_run(DATA / "vasp" / "fe_monomer" / "vasprun.xml.gz")[0]
    b = read_run(DATA / "vasp" / "fe_monomer" / "OUTCAR.gz")[0]
    assert np.allclose(a.stress, b.stress, atol=1e-3)
    lif = read_run(DATA / "vasp" / "lif")[0]  # vasprun prints −16.46 kB: tension
    assert np.allclose(np.diag(lif.stress), 1.646, atol=1e-3)
    with pytest.raises(ElasticReadError):
        read_run(DATA / "elastic")


def test_ase_stress_is_tensile_positive():
    a = bulk("Cu", "fcc", a=3.5)  # compressed
    a.calc = EMT()
    assert (np.diag(a.get_stress(voigt=False)) * EV_A3_TO_GPA < 0).all()


def test_deformed_inputs(cu, tmp_path):
    from lumacryst.io.elastic import MANIFEST, run_folders, write_deformed_inputs
    from lumacryst.io.vasp_inputs import VaspSettings

    written = write_deformed_inputs(cu, tmp_path / "el", VaspSettings(task="static"))
    assert len(written) == 25
    names = sorted(p.name for p in (tmp_path / "el").iterdir() if p.is_dir())
    assert "reference" in names and "xx_-0.0100" in names and "xy_+0.0050" in names
    manifest = json.loads((tmp_path / "el" / MANIFEST).read_text(encoding="utf-8"))
    assert np.allclose(manifest["strains"]["yz_+0.0100"], [[0, 0, 0], [0, 0, 0.01], [0, 0.01, 0]])
    assert run_folders(tmp_path / "el") == []  # nothing has run yet
    with pytest.raises(ValueError, match="bulk"):
        deformed_structures(Structure.from_ase(_boxed(molecule("H2O"))))


def _boxed(atoms):
    atoms.center(vacuum=6.0)
    atoms.pbc = True
    return atoms


def test_collect_needs_reference(cu, tmp_path):
    emt_frames(cu, tmp_path / "s.extxyz")
    with pytest.raises(ElasticReadError, match="reference"):
        collect([tmp_path / "s.extxyz"])
    pairs, _eq, ref, runs = collect([tmp_path / "s.extxyz"], cu)
    assert len(pairs) == 24 and ref is cu and len(runs) == 24


def test_cli(cu, tmp_path, capsys):
    from lumacryst.cli.main import main

    emt_frames(cu, tmp_path / "s.extxyz")
    cu.to_ase().write(tmp_path / "Cu.cif")
    out = tmp_path / "c.json"
    assert main(["elastic", str(tmp_path / "s.extxyz"), "--reference", str(tmp_path / "Cu.cif"),
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "Mechanically stable" in text and "Bulk modulus" in text
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["stable"] and doc["C_GPa"][0][0] == pytest.approx(172.5, abs=1.5)
    assert main(["elastic", str(tmp_path / "s.extxyz")]) == 1
    assert main(["elastic-inputs", str(tmp_path / "Cu.cif"), "-o", str(tmp_path / "in"),
                 "--strain", "0.5", "--task", "static"]) == 0  # fmt: skip
    assert (tmp_path / "in" / "xx_+0.0050" / "POSCAR").exists()


def test_plots_and_export(cu, tmp_path):
    from lumacryst.visual import elastic as plots

    pairs, _ = pairs_from_runs(read_run(_frames_file(cu, tmp_path)), cu.cell)
    r = fit(pairs, cu)
    _t, e = plots.directional_young(r.matrix, "xy")
    # cubic Cu is stiffest along <111>, softest along <100>; in the xy plane: <110> > <100>
    assert e[45] > e[0] and e[0] == pytest.approx(e[90], rel=1e-6)
    fig = plots.figure(r)
    assert len(fig.axes) == 2
    fig.savefig(tmp_path / "e.png", dpi=50)
    assert json.loads(plots.export(r, tmp_path / "c.json").read_text(encoding="utf-8"))["stable"]
    assert "K_VRH" in plots.export(r, tmp_path / "c.csv").read_text(encoding="utf-8")


def _frames_file(cu, tmp_path):
    p = tmp_path / "f.extxyz"
    emt_frames(cu, p)
    return p
