"""Charge-density differences (F03)."""

import numpy as np
import pytest
from ase.build import fcc111

from lumacryst.analysis.difference import (
    GridMismatch,
    charge_displacement,
    check_compatible,
    difference,
)
from lumacryst.cli.main import main
from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.io.volumetric import read_volumetric, write_volumetric
from lumacryst.pipeline.steps import DensityDifference, Step, StepError

CELL = np.diag([4.0, 4.0, 10.0])


def grid(values, cell=CELL, kind="charge"):
    return VolumetricGrid({"density": np.asarray(values, float)}, cell, kind=kind,
                          units={"density": "e/Å³"})  # fmt: skip


def test_difference_and_report():
    shape = (4, 4, 10)
    ab, a, b = (grid(np.full(shape, v)) for v in (3.0, 1.0, 1.5))
    diff, report = difference(ab, [a, b])
    assert np.allclose(diff, 0.5) and report.weights == (1.0, -1.0, -1.0)
    volume = 160.0
    assert report.electrons == pytest.approx((3 * volume, volume, 1.5 * volume))
    assert report.total == pytest.approx(0.5 * volume) and "= 80.0000 e" in report.text
    diff, report = difference(ab, [a], weights=[2.0])
    assert np.allclose(diff, 5.0) and "+ 2×160.000" in report.text
    pot = grid(np.zeros(shape), kind="potential")
    _d, report = difference(pot, [pot])
    assert report.total is None and "not a charge" in report.text
    with pytest.raises(ValueError, match="one weight"):
        difference(ab, [a], weights=[1, 2])


def test_mismatches():
    a = grid(np.zeros((4, 4, 10)))
    with pytest.raises(GridMismatch, match="NGXF"):
        check_compatible(a, grid(np.zeros((4, 4, 12))))
    with pytest.raises(GridMismatch, match="cell differs"):
        check_compatible(a, grid(np.zeros((4, 4, 10)), cell=CELL * 1.01))
    other = VolumetricGrid({"v": np.zeros((4, 4, 10))}, CELL, periodic=False)
    with pytest.raises(GridMismatch, match="periodic"):
        check_compatible(a, other)


def test_charge_displacement():
    n = (2, 2, 100)
    d = np.zeros(n)
    d[..., 20] = -1.0  # one plane loses, a later one gains
    d[..., 60] = 1.0
    g = grid(d)
    cd = charge_displacement(g, "density", 2)
    per_plane = 16.0 * 0.1  # area × dz
    assert cd.dq[10] == 0 and cd.dq[40] == pytest.approx(-per_plane)
    assert cd.dq[80] == pytest.approx(0.0) and cd.z[0] == pytest.approx(0.05)


def files(tmp_path):
    slab = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.92, vacuum=5.0))
    shape = (6, 6, 40)
    rng = np.random.default_rng(1)
    parts = {k: rng.random(shape) for k in ("AB", "A", "B")}
    paths = {}
    for name, rho in parts.items():
        g = VolumetricGrid({"density": rho}, slab.cell, kind="charge")
        paths[name] = write_volumetric(tmp_path / f"CHGCAR_{name}", slab, g)
    return slab, parts, paths


def test_step_and_files(tmp_path):
    _slab, parts, paths = files(tmp_path)
    s, base = read_volumetric(paths["AB"])
    data = DataCollection(structure=s, volumetric=base, source=str(paths["AB"]))
    step = DensityDifference((str(paths["A"]), str(paths["B"])))
    out = step.apply(data)
    assert out.volumetric.names[:2] == ["difference", "density"]
    assert np.allclose(out.volumetric["difference"], parts["AB"] - parts["A"] - parts["B"],
                       atol=1e-5)  # fmt: skip
    assert "Electrons" in out.metadata["difference"] and step.describe().endswith("(2 files)")
    again = Step.from_dict(step.to_dict())
    assert again == step
    with pytest.raises(StepError, match="no files"):
        DensityDifference(()).apply(data)
    with pytest.raises(StepError, match="channel"):
        DensityDifference((str(paths["A"]),), channel="nope").apply(data)
    with pytest.raises(StepError, match="volumetric"):
        DensityDifference((str(paths["A"]),)).apply(DataCollection(structure=s))


def test_write_and_read_back(tmp_path):
    slab = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.92, vacuum=5.0))
    rho = np.random.default_rng(2).random((5, 5, 30))
    g = VolumetricGrid({"density": rho}, slab.cell, kind="charge")
    _s, back = read_volumetric(write_volumetric(tmp_path / "CHGCAR_x", slab, g))
    assert np.allclose(back["density"], rho, rtol=1e-5)
    _s, cube = read_volumetric(write_volumetric(tmp_path / "x.cube", slab, g))
    # a cube is written in e/Bohr³ and read back in e/Å³, so the values survive
    assert np.allclose(cube["value"], rho, rtol=1e-4) and cube.kind == "charge"
    assert cube.units["value"] == "e/Å³"
    loose = VolumetricGrid({"v": rho}, slab.cell * 1.1)
    with pytest.raises(ValueError, match="VASP format"):
        write_volumetric(tmp_path / "LOCPOT_x", slab, loose)


def test_cli(tmp_path, capsys):
    _slab, _parts, paths = files(tmp_path)
    out = tmp_path / "CHGCAR_diff"
    args = ["density-difference", str(paths["AB"]), str(paths["A"]), str(paths["B"]),
            "-o", str(out), "--displacement", str(tmp_path / "dq.csv")]  # fmt: skip
    assert main(args) == 0
    text = capsys.readouterr().out
    assert text.startswith("Electrons:") and out.is_file()
    rows = (tmp_path / "dq.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "z (Å),Δq (e)" and len(rows) == 41
    assert main(["density-difference", str(paths["AB"]), str(paths["A"]), "-w", "1", "2"]) == 1
    capsys.readouterr()
    bad = tmp_path / "CHGCAR_bad"
    slab = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.92, vacuum=5.0))
    write_volumetric(bad, slab, VolumetricGrid({"d": np.ones((6, 6, 30))}, slab.cell,
                                               kind="charge"))  # fmt: skip
    assert main(["density-difference", str(paths["AB"]), str(bad)]) == 1
    assert "NGXF" in capsys.readouterr().err
