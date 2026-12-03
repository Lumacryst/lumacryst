"""Planar/macroscopic averages and the work function (F05, D17)."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, fcc111

from lumacryst.analysis import potential as pot
from lumacryst.cli.main import main
from lumacryst.core.data import Structure, VolumetricGrid
from lumacryst.io.volumetric import fermi_level_near, read_volumetric
from lumacryst.visual import potential as plots

DY = Path(__file__).parent / "data" / "vasp" / "dy_slab"


def slab(vacuum=10.0):
    return Structure.from_ase(fcc111("Pt", (1, 1, 4), a=3.92, vacuum=vacuum))


def test_planar_average_and_spacing():
    cell = np.array([[4.0, 0, 0], [1.0, 5.0, 0], [0.5, 0.3, 12.0]])
    n = (6, 7, 24)
    fc = np.arange(n[2]) / n[2]
    grid = VolumetricGrid({"v": np.broadcast_to(np.sin(2 * np.pi * fc), n).copy()}, cell)
    avg = pot.planar_average(grid, axis=2)
    assert avg.period == pytest.approx(12.0) and np.allclose(avg.values, np.sin(2 * np.pi * fc))
    assert pot.face_spacing(cell, 0) == pytest.approx(abs(np.linalg.det(cell)) / np.linalg.norm(
        np.cross(cell[1], cell[2])))  # fmt: skip
    with pytest.raises(ValueError, match="periodic"):
        pot.planar_average(VolumetricGrid({"v": np.zeros((3, 3, 3))}, cell, periodic=False))


def test_macroscopic_average():
    z = np.arange(200) * 0.1
    a = pot.PlanarAverage(z, np.cos(2 * np.pi * z / 2.0) + 1.5, 2, 20.0, "v", "eV")
    assert np.allclose(pot.macroscopic_average(a, 2.0), 1.5, atol=1e-12)
    assert np.allclose(pot.macroscopic_average(a, 2.0, 4.0), 1.5, atol=1e-12)
    assert np.allclose(pot.macroscopic_average(a, 0.0), a.values)
    assert np.allclose(pot.macroscopic_average(a, 25.0), 1.5)  # wider than the cell


def test_layers_and_gap():
    s = slab()
    assert pot.layer_spacing(s, 2) == pytest.approx(3.92 / np.sqrt(3), abs=1e-3)
    start, end = pot.vacuum_gap(s, 2)
    assert end - start == pytest.approx(20.0, abs=1e-6)
    assert pot.vacuum_gap(Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)), 2) is None


def test_work_function_synthetic():
    s = slab()
    c = s.cell[2, 2]
    z = np.arange(400) * c / 400
    zs = s.positions[:, 2]
    inside = (z > zs.min() - 1) & (z < zs.max() + 1)
    v = np.where(inside, -10.0, 5.0)
    a = pot.PlanarAverage(z, v, 2, c, "potential", "eV")
    wf = pot.work_function(a, s, 1.25)
    assert wf.phi == pytest.approx(3.75) and not wf.dipole and wf.top.flat
    assert "Φ = 3.750 eV" in wf.text
    no_ef = pot.work_function(a, s, None)
    assert no_ef.phi is None and "no Fermi level" in no_ef.text
    with pytest.raises(ValueError, match="not a slab"):
        pot.work_function(a, Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)), 0.0)


def test_dy_slab_and_fermi(tmp_path):
    s, grid = read_volumetric(DY / "LOCPOT.gz")
    assert grid.kind == "potential" and grid.names == ["potential"]
    ef, name = fermi_level_near(DY / "LOCPOT.gz")
    assert ef == pytest.approx(0.0603) and name == "OUTCAR.gz"
    wf = pot.work_function(pot.planar_average(grid), s, ef)
    assert wf.phi == pytest.approx(3.1857, abs=0.005)
    (tmp_path / "LOCPOT.relax2").write_text("")
    (tmp_path / "vasprun.xml").write_text('<i name="efermi">    -1.2345 </i>')
    assert fermi_level_near(tmp_path / "LOCPOT.relax2") == (-1.2345, "vasprun.xml")
    (tmp_path / "OUTCAR.relax2").write_text(" E-fermi :   2.5000     XC(G=0): -8\n"
                                            " E-fermi :   2.7500     XC(G=0): -8\n")  # fmt: skip
    assert fermi_level_near(tmp_path / "LOCPOT.relax2") == (2.75, "OUTCAR.relax2")
    assert fermi_level_near(tmp_path / "nothing" / "LOCPOT") is None


def test_spin_polarised_locpot(tmp_path):
    from pymatgen.io.vasp.outputs import VolumetricData

    pmg = slab().to_pymatgen()
    up, down = np.full((4, 4, 8), 1.0), np.full((4, 4, 8), 2.0)
    VolumetricData(pmg, {"total": up, "diff": down}).write_file(str(tmp_path / "LOCPOT"))
    _s, grid = read_volumetric(tmp_path / "LOCPOT")
    assert grid.names == ["potential up", "potential down"]
    assert np.allclose(grid["potential down"], 2.0)


def test_plots(tmp_path):
    s, grid = read_volumetric(DY / "LOCPOT.gz")
    avg = pot.planar_average(grid)
    mac = pot.macroscopic_average(avg, pot.layer_spacing(s, 2))
    fig = plots.figure(avg, mac, pot.work_function(avg, s, 0.0603))
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any(t.startswith("Φ = 3.18") for t in texts)
    path = plots.export_csv(avg, mac, tmp_path / "p.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("z (Å),planar average (eV),macroscopic") and len(lines) == 673
    assert plots._wrap(40.0, 55.0, 51.0) == [(40.0, 51.0), (0.0, 4.0)]


def test_cli(tmp_path, capsys):
    assert main(["planar-average", str(DY / "LOCPOT.gz"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["axis"] == "c" and out["efermi_from"] == "OUTCAR.gz"
    assert out["work_function_eV"] == pytest.approx(3.1857, abs=0.005) and out["vacuum_flat"]
    assert main(["planar-average", str(DY / "LOCPOT.gz"), "--efermi", "1.0", "--window", "0",
                 "-o", str(tmp_path / "w.png")]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "Φ = 2.243 eV" in text and (tmp_path / "w.png").stat().st_size > 10_000
    assert main(["planar-average", str(DY / "LOCPOT.gz"), "-o", str(tmp_path / "w.csv")]) == 0
    assert main(["planar-average", str(DY / "LOCPOT.gz"), "--channel", "x"]) == 1
