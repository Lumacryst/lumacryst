"""Equation-of-state fits (K04)."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from lumacryst.analysis.eos import EosPoint, fit, normalise, scaled_reference, strained_volumes
from lumacryst.cli.main import main
from lumacryst.core.data import Structure
from lumacryst.io.eos import EosReadError, read_path, read_points, read_table, strained_structures
from lumacryst.visual import eos as plots

DATA = Path(__file__).parent / "data" / "vasp"


def frames(path, cubic=False, factors=None):
    factors = np.linspace(0.94, 1.06, 7) if factors is None else factors
    cu = bulk("Cu", "fcc", a=3.6, cubic=cubic)
    out = []
    for f in factors:
        a = cu.copy()
        a.set_cell(cu.cell[:] * f ** (1 / 3), scale_atoms=True)
        a.calc = EMT()
        e = a.get_potential_energy()
        a.calc = SinglePointCalculator(a, energy=e)
        out.append(a)
    write(path, out)
    return path


def test_fit_emt_copper(tmp_path):
    pts = read_points([frames(tmp_path / "cu.extxyz")])
    assert len(pts) == 7 and pts[0].formula == "Cu" and pts[0].source == "cu.extxyz[0]"
    r = fit(pts, reference=Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    assert r.b0 == pytest.approx(134.4, abs=0.5)
    assert r.lattice["abc"][0] == pytest.approx(3.59, abs=0.01)  # the open cell, scaled
    assert not r.warnings and "B0 = 134" in r.text and "a0" not in r.text
    assert r.energy([r.v0])[0] == pytest.approx(r.e0, abs=1e-9)
    vinet = fit(pts, "vinet")
    assert vinet.b0 == pytest.approx(r.b0, rel=0.01)
    with pytest.raises(ValueError, match="unknown form"):
        fit(pts, "magic")


def test_checks_and_normalisation(tmp_path):
    pts = read_points([frames(tmp_path / "cu.extxyz")])
    with pytest.raises(ValueError, match="at least 4"):
        fit(pts[:3])
    assert any("only 5 points" in w for w in fit(pts[1:6]).warnings)
    squeezed = read_points([frames(tmp_path / "s.extxyz", factors=np.linspace(0.8, 0.9, 6))])
    assert any("outside" in w for w in fit(squeezed).warnings)
    conv = read_points([frames(tmp_path / "c.extxyz", cubic=True)])
    v, e = normalise(pts[:2] + conv[:2], "atom")
    assert np.allclose(v[2:] / v[:2], 1.0) and np.allclose(e[2:], e[:2])
    with pytest.raises(ValueError, match="different numbers"):
        normalise(pts[:2] + conv[:2], "cell")
    nacl = EosPoint(40.0, -10.0, 2, "x", "NaCl")
    with pytest.raises(ValueError, match="different compounds"):
        fit([*pts[:4], nacl])
    tri = Structure.from_ase(bulk("Cu", "fcc", a=3.6))
    out = scaled_reference(tri, 12.0, "atom")
    assert out["scale"] ** 3 == pytest.approx(12.0 / tri.to_ase().get_volume())
    # only that cell, scaled: no lattice parameter is derived from it
    assert set(out) == {"scale", "abc"}
    assert out["abc"][0] == pytest.approx(48.0 ** (1 / 3) / 2**0.5)


def test_tables_and_runs(tmp_path):
    table = tmp_path / "ev.csv"
    table.write_text("# volume, energy\nV,E\n10.0,-1.0\n11,-1.2, 1\n12.0\t-1.1\n",
                     encoding="utf-8")  # fmt: skip
    pts = read_table(table)
    assert [p.volume for p in pts] == [10.0, 11.0, 12.0] and pts[1].energy == -1.2
    (tmp_path / "bad.csv").write_text("10,-1\nfoo,bar\n", encoding="utf-8")
    with pytest.raises(EosReadError, match="line 2"):
        read_table(tmp_path / "bad.csv")
    lif = read_path(DATA / "lif")  # a folder with a vasprun.xml
    assert lif[0].formula == "LiF" and lif[0].n_atoms == 2 and lif[0].energy < 0
    dy = read_path(DATA / "dy_slab" / "OUTCAR.gz")  # an OUTCAR, via ASE
    assert dy[0].n_atoms == 9 and dy[0].formula == "Dy"
    with pytest.raises(EosReadError, match="no vasprun"):
        read_path(tmp_path)


def test_strained_structures():
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))
    out = strained_structures(s, 5, 0.04)
    v0 = s.to_ase().get_volume()
    assert [round(f, 3) for f, _ in out] == [0.96, 0.98, 1.0, 1.02, 1.04]
    assert out[0][1].to_ase().get_volume() == pytest.approx(0.96 * v0)
    assert np.allclose(strained_volumes(3, 0.1), [0.9, 1.0, 1.1])
    from ase.build import fcc111

    with pytest.raises(ValueError, match="bulk"):
        strained_structures(Structure.from_ase(fcc111("Pt", (1, 1, 3), vacuum=6.0)))


def test_plots_and_cli(tmp_path, capsys):
    path = frames(tmp_path / "cu.extxyz")
    r = fit(read_points([path]))
    fig = plots.figure(r)
    assert len(fig.axes) == 2 and plots.figure(r, residuals=False).axes[0].get_xlabel()
    rows = plots.export_csv(r, tmp_path / "e.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("# Birch") and len(rows) == 9
    assert main(["eos", str(path), "--json", "--form", "vinet"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["form"] == "vinet" and doc["B0_GPa"] == pytest.approx(134.4, abs=1.5)
    assert main(["eos", str(path), "-o", str(tmp_path / "e.png")]) == 0
    assert (tmp_path / "e.png").stat().st_size > 10_000
    assert main(["eos", str(tmp_path / "missing.csv")]) == 1
    cif = tmp_path / "NaCl.cif"
    bulk("NaCl", "rocksalt", a=5.64).write(cif)
    assert main(["eos-inputs", str(cif), "-o", str(tmp_path / "ev"), "--points", "4"]) == 0
    assert sorted(p.name for p in (tmp_path / "ev").iterdir()) == [
        "V_0.940", "V_0.980", "V_1.020", "V_1.060"]  # fmt: skip
    assert (tmp_path / "ev" / "V_0.940" / "INCAR").is_file()
