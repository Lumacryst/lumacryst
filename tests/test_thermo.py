"""Free-energy corrections (D16): frequencies from OUTCAR and lists, models, CLI, plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from lumacryst.analysis.thermo import (
    EV_TO_J_MOL,
    adsorbate,
    gas,
    mode_table,
    point_group,
    whole_molecule,
)
from lumacryst.io.thermo import ThermoReadError, parse_list, parse_outcar_text, read_frequencies

DATA = Path(__file__).parent / "data"
H2O = [3657.0, 1595.0, 3756.0]


def water() -> Atoms:
    r, t = 0.9572, np.radians(104.52)
    return Atoms("OH2", [[0, 0, 0], [r * np.sin(t / 2), 0, r * np.cos(t / 2)],
                         [-r * np.sin(t / 2), 0, r * np.cos(t / 2)]])  # fmt: skip


def outcar_block(freqs, imaginary=(), n_atoms=3) -> str:
    """Frequency lines in the layout VASP prints them (IBRION = 5), both blocks: written
    here for the tests, the numbers are not from a calculation."""

    def mode(k, nu, im):
        thz = nu * 0.0299792458
        tag = "f/i=" if im else "f  ="
        rows = "".join("      0.000000  0.000000  0.000000            0.100000  0.000000  "
                       "0.000000\n" for _ in range(n_atoms))  # fmt: skip
        return (f"  {k:2d} {tag} {thz:11.6f} THz {2 * np.pi * thz:12.6f} 2PiTHz "
                f"{nu:11.6f} cm-1 {nu * 0.123984198:12.6f} meV\n"
                "             X         Y         Z           dx          dy          dz\n"
                f"{rows}\n")  # fmt: skip

    modes = [(nu, False) for nu in freqs] + [(nu, True) for nu in imaginary]
    body = "".join(mode(k, nu, im) for k, (nu, im) in enumerate(modes, 1))
    return (" Eigenvectors and eigenvalues of the dynamical matrix\n"
            " ----------------------------------------------------\n\n\n" + body +
            "\n Eigenvectors after division by SQRT(mass)\n"
            " ----------------------------------------\n\n\n" + body)  # fmt: skip


def test_parse_outcar_block_once_each():
    text = outcar_block([3756.0, 3657.0, 1595.0, 52.3, 20.1], imaginary=[11.2, 140.5])
    real, imag = parse_outcar_text(text)
    assert list(real) == [3756.0, 3657.0, 1595.0, 52.3, 20.1]
    assert list(imag) == [140.5, 11.2]
    # ASE's reader returns meV values from both blocks: same modes, twice
    from ase.calculators.vasp import Vasp

    ase_real, ase_imag = Vasp.read_vib_freq(None, text.splitlines())
    assert len(ase_real) == 10 and len(ase_imag) == 4
    assert np.allclose(sorted(set(np.round(ase_real, 3))),
                       sorted(np.round(real * 0.123984198, 3)))  # fmt: skip


def test_read_files(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(outcar_block(H2O, imaginary=[25.0]))
    f = read_frequencies(tmp_path)  # a folder means its OUTCAR
    assert f.n_modes == 4 and list(f.imaginary) == [25.0] and f.atoms is None
    lst = tmp_path / "freqs.txt"
    lst.write_text("# H2O\n3657 cm-1\n1595, 3756\n-30\n12i\n", encoding="utf-8")
    g = read_frequencies(lst)
    assert list(g.real) == [3756.0, 3657.0, 1595.0] and list(g.imaginary) == [30.0, 12.0]
    with pytest.raises(ThermoReadError, match="not a frequency"):
        parse_list("3657, abc")
    with pytest.raises(ThermoReadError, match="no frequencies"):
        read_frequencies(DATA / "vasp" / "fe_monomer" / "OUTCAR.gz")
    with pytest.raises(ThermoReadError):
        read_frequencies(tmp_path / "missing")


def test_spin_from_moment():
    from lumacryst.io.thermo import Frequencies

    f = Frequencies(np.array([1580.0]), np.array([]), "x", moment=1.98)
    assert f.spin == 1.0
    assert Frequencies(np.array([1.0]), np.array([]), "x", moment=-1.02).spin == 0.5


def test_adsorbate_model():
    r = adsorbate([*H2O, 400.0, 30.0], 298.15, energy=-14.2, floor=50.0, imaginary=[15.0])
    assert r.zpe == pytest.approx(0.5 * (sum(H2O) + 450) * 1.23984198e-4, rel=1e-6)
    assert list(r.used)[-1] == 50.0 and list(r.original)[-1] == 30.0
    assert r.free_energy == pytest.approx(-14.2 + r.zpe + r.heat - 298.15 * r.entropy)
    assert "imaginary" in r.text and "raised to 50" in r.text
    soft = adsorbate([400.0, 20.0])
    assert any("below 50" in w for w in soft.warnings)
    ts = adsorbate([400.0], imaginary=[500.0])
    assert any("not a minimum" in w for w in ts.warnings)
    assert sum(row[3] for row in mode_table(r.used, 298.15)) == pytest.approx(r.entropy)
    with pytest.raises(ValueError):
        adsorbate([], imaginary=[10.0])


def test_gas_model():
    # VASP gives 3N modes for a free molecule: six near zero
    r = gas([*H2O, 25.0, 18.0, 9.0, 4.0], water(), 298.15, 1e5, imaginary=[3.0, 1.0])
    assert r.geometry == "nonlinear" and r.symmetry_number == 2 and r.spin == 0
    assert list(r.used) == sorted(H2O, reverse=True) and len(r.dropped) == 4
    assert r.entropy * EV_TO_J_MOL == pytest.approx(188.84, abs=0.5)
    parts = r.contributions
    assert sum(parts.values()) == pytest.approx(r.entropy, rel=1e-9)
    assert parts["translation"] * EV_TO_J_MOL == pytest.approx(144.8, abs=0.3)
    o2 = gas([1580.0], Atoms("O2", [[0, 0, 0], [0, 0, 1.2075]]), 298.15, 1e5, spin=1)
    assert o2.entropy * EV_TO_J_MOL == pytest.approx(205.15, abs=0.3)
    assert o2.geometry == "linear" and o2.symmetry_number == 2
    with pytest.raises(ValueError, match="3 vibrations"):
        gas([3657.0], water())
    odd = gas([*H2O, 300.0], water())
    assert any("translation or rotation" in w for w in odd.warnings)
    from ase.build import bulk

    with pytest.raises(ValueError, match="needs a molecule"):
        gas([300.0, 200.0, 100.0], bulk("Cu", "fcc", a=3.6))
    h = gas([], Atoms("H", [[0, 0, 0]]), spin=0.5)
    assert h.geometry == "monatomic" and h.zpe == 0.0


def test_point_group_and_whole_molecule():
    assert point_group(water()) == ("nonlinear", 2)
    assert point_group(Atoms("CO", [[0, 0, 0], [0, 0, 1.13]])) == ("linear", 1)
    a = water()
    a.cell = [6.0, 6.0, 6.0]
    a.pbc = True
    a.wrap()
    w = whole_molecule(a)
    assert np.allclose(w.get_all_distances(), water().get_all_distances())


def test_cli(tmp_path, capsys):
    from lumacryst.cli.main import main

    (tmp_path / "OUTCAR").write_text(outcar_block([*H2O, 20.0, 10.0, 5.0, 4.0, 2.0, 1.0]))
    water().write(tmp_path / "h2o.xyz")
    assert main(["thermo", str(tmp_path / "OUTCAR"), "--gas", "--structure",
                 str(tmp_path / "h2o.xyz"), "-p", "100000", "--json"]) == 0  # fmt: skip
    doc = json.loads(capsys.readouterr().out)
    assert doc["S_J_mol_K"] == pytest.approx(188.84, abs=0.5) and doc["symmetry_number"] == 2
    assert main(["thermo", "--freqs", "3657,1595,3756", "-T", "500", "-o",
                 str(tmp_path / "t.csv")]) == 0  # fmt: skip
    assert "Harmonic" in capsys.readouterr().out
    csv = (tmp_path / "t.csv").read_text(encoding="utf-8")
    assert "mode (cm-1)" in csv and "T (K)" in csv
    assert main(["thermo", str(tmp_path / "OUTCAR"), "--gas"]) == 1  # no structure
    assert main(["thermo"]) == 1


def test_plot(tmp_path):
    from lumacryst.visual import thermo as plots

    scan = [adsorbate([*H2O, 300.0], float(t)) for t in np.linspace(10, 1000, 20)]
    fig = plots.figure(scan, scan[5])
    fig.savefig(tmp_path / "t.png", dpi=50)
    assert (tmp_path / "t.png").stat().st_size > 2000
    ys = [line.get_ydata() for line in fig.axes[0].lines[:4]]
    assert np.allclose(ys[3], ys[0] + ys[1] + ys[2])  # correction = ZPE + heat - TS
