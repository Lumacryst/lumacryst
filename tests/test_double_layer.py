"""Constant-potential set-up (R26) and the electric double layer (R27)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from lumacryst.analysis import double_layer as dl
from lumacryst.core.data import Structure, VolumetricGrid
from lumacryst.io import constant_potential as cp
from lumacryst.io.volumetric import write_volumetric

UC = cp.UC_PER_CM2


def _slab():
    slab = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    return slab


def fake_series(folder, capacitance=20.0, pzc=0.5, she=4.44, e_f=-1.0,
                steps=(-0.5, -0.25, 0.0, 0.25, 0.5)):  # fmt: skip
    """Synthetic VASPsol runs, thermodynamically consistent: sigma = C (U - pzc) and
    Omega(U) = Omega0 - (1/2) C_total (U - pzc)^2, with E = Omega - dN Phi."""
    slab = _slab()
    area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
    c_total = capacitance * 2 * area / UC  # e/V for both faces
    for dn in steps:
        sigma = -dn / (2 * area) * UC
        u = pzc + sigma / capacitance
        phi = u + she
        omega = -100.0 - 0.5 * c_total * (u - pzc) ** 2
        energy = omega - dn * phi
        nz = 120
        z = np.arange(nz) / nz * slab.cell[2, 2]
        inside = (z > slab.positions[:, 2].min() - 1) & (z < slab.positions[:, 2].max() + 1)
        v_sol = phi + e_f
        data = np.broadcast_to(np.where(inside, v_sol - 15.0, v_sol), (6, 6, nz)).copy()
        grid = VolumetricGrid({"potential": data}, slab.cell.array, kind="potential",
                              units={"potential": "eV"})  # fmt: skip
        sub = Path(folder) / cp.folder_name(dn)
        sub.mkdir(parents=True, exist_ok=True)
        write_volumetric(sub / "LOCPOT", Structure.from_ase(slab), grid)
        (sub / "OUTCAR").write_text(f" E-fermi :  {e_f:.6f}     XC(G=0):  -1.0\n"
                                    f"  free  energy   TOTEN  =  {energy:.10f} eV\n")  # fmt: skip
    return area


def test_debye_length_of_water():
    assert cp.debye_length(1.0) == pytest.approx(3.04, abs=0.01)
    assert cp.debye_length(0.01) == pytest.approx(30.4, abs=0.1)
    assert cp.debye_length(0.0) == float("inf")


def test_vaspsol_series(tmp_path):
    series = cp.write_vasp(Structure.from_ase(_slab()), [-0.5, 0.5], tmp_path)
    names = sorted(p.name for p in series.folders)
    assert names == ["dN_+0.000", "dN_+0.500", "dN_-0.500", "vacuum"]
    incar = (tmp_path / "dN_+0.500" / "INCAR").read_text()
    for tag in ("LSOL = .TRUE.", "EB_K = 78.4", "LAMBDA_D_K = 3.04", "LVHAR = .TRUE.",
                "TAU = 0.0"):  # fmt: skip
        assert tag in incar
    assert "NELECT" in incar and "LSOL" not in (tmp_path / "vacuum" / "INCAR").read_text()
    assert "VASPsol" in (tmp_path / "README.txt").read_text()


def test_environ_series(tmp_path):
    series = cp.write_environ(Structure.from_ase(_slab()), [0.5], tmp_path)
    assert len(series.folders) == 2
    pw = (tmp_path / "dN_+0.500" / "pw.in").read_text()
    assert "tot_charge       = -0.500000" in pw
    env = (tmp_path / "dN_+0.500" / "environ.in").read_text()
    for line in ("env_static_permittivity = 78.4", "cion(1) = 1", "pbc_correction = 'parabolic'",
                 "electrolyte_linearized = .true."):  # fmt: skip
        assert line in env


def test_reading_a_series_gives_the_capacitance(tmp_path):
    fake_series(tmp_path)
    c = cp.read_series(tmp_path)
    assert c.pzc == pytest.approx(0.5, abs=1e-6)
    assert c.capacitance() == pytest.approx(20.0, rel=1e-6)
    assert c.from_curvature() == pytest.approx(20.0, rel=1e-4)
    _u, cd = c.differential()
    assert np.allclose(cd, 20.0, rtol=1e-6)
    assert "potential of zero charge +0.500 V" in c.summary()
    shifted = cp.read_series(tmp_path, she=4.6)
    assert shifted.pzc == pytest.approx(0.5 - 0.16, abs=1e-6)


def _water(o, direction):
    a = np.radians(104.52 / 2)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    perp = np.cross(d, [0.0, 1.0, 0.0])
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(d, [1.0, 0.0, 0.0])
    perp /= np.linalg.norm(perp)
    h1 = o + 0.9572 * (np.cos(a) * d + np.sin(a) * perp)
    h2 = o + 0.9572 * (np.cos(a) * d - np.sin(a) * perp)
    return [("O", o), ("H", h1), ("H", h2)]


def interface(outward: float = 1.0, layers=(3.0,)):
    """Pt(111) with a 3x3 grid of waters on each face, dipoles along +-normal."""
    slab = fcc111("Pt", (3, 3, 4), vacuum=0.0, periodic=True)
    cell = slab.cell.array.copy()
    cell[2, 2] = 40.0
    slab.set_cell(cell)
    slab.center(axis=2)
    top, bottom = slab.positions[:, 2].max(), slab.positions[:, 2].min()
    parts = []
    for i in range(3):
        for j in range(3):
            xy = (i + 0.5) / 3 * cell[0] + (j + 0.5) / 3 * cell[1]
            for h in layers:
                parts += _water(xy + np.array([0, 0, top + h]), [0, 0, outward])
                parts += _water(xy + np.array([0, 0, bottom - h]), [0, 0, -outward])
    water = Atoms([p[0] for p in parts], positions=[p[1] for p in parts], cell=cell, pbc=True)
    return slab + water


def test_orientation_both_faces():
    up = dl.profiles([interface(+1.0)])
    assert up.first_layer.size == 18 and np.allclose(up.first_layer, 1.0)
    down = dl.profiles([interface(-1.0)])
    assert np.allclose(down.first_layer, -1.0)
    assert not up.notes or all("water" not in n for n in up.notes)


def test_potential_of_two_charged_sheets():
    # +Q and -Q sheets 4 Å apart in a 20 Å box: the drop across them is Q d / (eps0 A)
    cell = np.diag([10.0, 10.0, 20.0])
    pos = [[x, y, 8.0] for x in (2.5, 7.5) for y in (2.5, 7.5)]
    pos += [[x, y, 12.0] for x in (2.5, 7.5) for y in (2.5, 7.5)]
    atoms = Atoms("Na4Cl4Pt", positions=[*pos, [5, 5, 2.0]], cell=cell, pbc=True)
    q = 0.25
    p = dl.profiles([atoms], bin_width=0.1, charges={"Na": q, "Cl": -q}, electrode=("Pt",))
    expected = 4 * q * 4.0 / (dl.EPS0 * 100.0)
    z = p.z
    inside = p.potential[(z > 9) & (z < 11)].mean()
    left = p.potential[(z > 4) & (z < 7)].mean()
    right = p.potential[(z > 13) & (z < 16)].mean()
    assert left - right == pytest.approx(expected, rel=0.03)
    assert np.ptp(p.potential[(z > 13) & (z < 16)]) < 1e-6  # no field outside
    assert left > inside > right


def test_capacitance_table():
    u = np.array([-0.5, 0.0, 0.5, 1.0])
    table = dl.parse_capacitance("\n".join(f"{a} {15 * a + 2}" for a in u))
    assert table.integral() == pytest.approx(15.0)
    assert np.allclose(table.differential()[1], 15.0)
    with pytest.raises(dl.DoubleLayerError):
        dl.parse_capacitance("0 1")
