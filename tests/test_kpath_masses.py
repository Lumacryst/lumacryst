"""Effective masses (J04), Brillouin zones and k-paths (C08)."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis.effective_mass import (
    HBAR2_OVER_ME,
    effective_masses,
    fit_mass,
    summarize,
)
from lumacryst.analysis.electronic import band_gap
from lumacryst.analysis.kpath import (
    brillouin_zone,
    in_first_zone,
    kpath_from_bands,
    pretty_label,
    standard_kpath,
    vasp_label,
    write_kpoints,
)
from lumacryst.cli.main import main
from lumacryst.core.data import Structure
from lumacryst.core.electronic import Bands, ElectronicStructure
from lumacryst.io.electronic import read_vasprun

DATA = Path(__file__).parent / "data" / "vasp"


@pytest.fixture(scope="module")
def si():
    return read_vasprun(DATA / "si_bands" / "vasprun.xml.gz", projections=False)


def model(mass_e=0.3, mass_h=0.6, step=0.05, offset=0.0, nspin=1, split=0.0):
    k = np.arange(0, 1.0 + 1e-9, step)
    c = 1.0 + HBAR2_OVER_ME / 2 * (k - offset) ** 2 / mass_e
    v = -HBAR2_OVER_ME / 2 * k**2 / mass_h
    eig = np.repeat(np.stack([v, c], axis=1)[None], nspin, axis=0)
    if nspin == 2:
        eig[1] += split  # exchange splitting of the spin-down bands
    occ = np.zeros_like(eig)
    occ[..., 0] = 1
    kpts = np.stack([k, 0 * k, 0 * k], axis=1)
    b = Bands(kpoints=kpts, eigenvalues=eig, occupations=occ, path=True, distances=k,
              labels=((0, "Γ"), (len(k) - 1, "X")))  # fmt: skip
    return ElectronicStructure(efermi=0.5, bands=b, gap=band_gap(eig, occ))


# --------------------------------------------------------------------------- masses
def test_exact_parabolas():
    for offset in (0.0, 0.33):
        masses = effective_masses(model(offset=offset))
        got = {m.carrier: m for m in masses}
        assert got["electron"].mass == pytest.approx(0.3, rel=1e-9)
        assert got["hole"].mass == pytest.approx(0.6, rel=1e-9)
        assert got["hole"].direction == "Γ → X" and got["hole"].location == "Γ"
        assert got["electron"].residual < 1e-9
    assert summarize(effective_masses(model())) == pytest.approx({"electron": 0.3, "hole": 0.6})


def test_fit_mass_forms():
    x = np.array([0.0, 0.05, 0.1])
    e = HBAR2_OVER_ME / 2 * x**2 / 0.5
    assert fit_mass(x, e, symmetric=True)[0] == pytest.approx(0.5)
    xs = np.array([-0.04, 0.01, 0.06])  # minimum between grid points
    e = HBAR2_OVER_ME / 2 * (xs - 0.012) ** 2 / 0.5
    assert fit_mass(xs, e, symmetric=False)[0] == pytest.approx(0.5)
    assert fit_mass(x, np.zeros(3), symmetric=True)[0] == float("inf")


def test_masses_need_a_gapped_path(si):
    _s, al = read_vasprun(DATA / "al_metal" / "vasprun.xml.gz", projections=False)
    with pytest.raises(ValueError, match="path"):
        effective_masses(al)
    metal = ElectronicStructure(efermi=0, bands=si[1].bands, gap=band_gap(
        si[1].bands.eigenvalues, efermi=si[1].gap.cbm + 0.5))  # fmt: skip
    with pytest.raises(ValueError, match="metal"):
        effective_masses(metal)


def test_silicon(si):
    masses = effective_masses(si[1])
    assert all(m.spin == 0 for m in masses)  # non-magnetic: one channel reported
    electrons = [m for m in masses if m.carrier == "electron"]
    assert len(electrons) == 1 and electrons[0].direction == "along Γ–X"
    assert electrons[0].mass == pytest.approx(0.937, abs=0.01)
    holes = {(m.band, m.direction) for m in masses if m.carrier == "hole"}
    # three bands meet at Γ; each direction is reported once although Γ recurs on the path
    assert len(holes) == 9 and {d for _b, d in holes} == {"Γ → X", "Γ → K", "Γ → L"}


def test_magnetic_runs_report_both_spins():
    masses = effective_masses(model(nspin=2, split=0.2))
    # holes come from the raised spin-down valence band, electrons from spin up
    assert {(m.carrier, m.spin) for m in masses} == {("hole", 1), ("electron", 0)}


# --------------------------------------------------------------------------- k-paths
def test_kpath_from_calculation(si):
    kp = kpath_from_bands(si[0], si[1].bands)
    assert kp.text == "Γ–X–W–K–Γ–L–U–W–L–K|U–X" and kp.convention == "calculation"
    assert kp.matches_cell(si[0].cell) and kp.structure is None
    assert np.allclose(kp.points["X"], [0.5, 0.0, 0.5])


@pytest.mark.parametrize("convention", ["setyawan_curtarolo", "hinuma"])
def test_standard_paths(convention):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))  # conventional cell
    kp = standard_kpath(s, convention)
    assert {"Γ", "X", "L", "K"} <= set(kp.points)
    assert len(kp.structure) == 2 and not kp.matches_cell(s.cell)
    faces = brillouin_zone(kp.reciprocal)
    assert len(faces) == 14  # truncated octahedron
    assert in_first_zone(kp.cartesian(kp.points["Γ"]), kp.reciprocal) == 1
    assert in_first_zone(kp.cartesian(kp.points["L"]), kp.reciprocal) == 0
    assert in_first_zone(2 * kp.cartesian(kp.points["L"]), kp.reciprocal) == -1
    hcp = standard_kpath(Structure.from_ase(bulk("Mg", "hcp", a=3.21, c=5.21)), convention)
    assert {"Γ", "M", "K", "A", "L", "H"} <= set(hcp.points)
    assert len(brillouin_zone(hcp.reciprocal)) == 8  # hexagonal prism


def test_standard_path_errors():
    from ase.build import molecule

    with pytest.raises(ValueError):
        standard_kpath(Structure.from_ase(molecule("H2O")))
    with pytest.raises(ValueError):
        standard_kpath(Structure.from_ase(bulk("Cu")), "made_up")


def test_labels_round_trip():
    for lab in ("Γ", "X", "Σ₁", "K"):
        assert pretty_label(vasp_label(lab)) == lab
    assert pretty_label("GAMMA") == pretty_label("\\Gamma") == "Γ"


def test_write_kpoints_reads_back(si, tmp_path):
    from pymatgen.io.vasp.inputs import Kpoints

    from lumacryst.io.electronic import _labels_from_kpoints

    kp = kpath_from_bands(si[0], si[1].bands)
    path = tmp_path / "KPOINTS"
    write_kpoints(kp, path, 25)
    text = path.read_text()
    assert text.isascii() and text.splitlines()[2].lower().startswith("line")
    back = Kpoints.from_file(str(path))
    assert back.num_kpts == 25 and len(back.kpts) == 2 * 10
    # our band reader uses these labels for a run made with this file
    labels = _labels_from_kpoints(path, np.asarray(si[1].bands.kpoints))
    assert set(labels.values()) >= {"\\Gamma", "X", "K", "U"}


def test_zone_figure():
    from lumacryst.visual.brillouin import ZoneSettings, figure

    kp = standard_kpath(Structure.from_ase(bulk("Fe", "bcc", a=2.87)))
    fig = figure(kp, ZoneSettings(show_vectors=True))
    ax = fig.axes[0]
    texts = {t.get_text() for t in ax.texts}
    assert {"Γ", "H", "N", "P"} <= texts and "b$_1$" in texts


# --------------------------------------------------------------------------- CLI
def test_cli_masses(capsys):
    run = str(DATA / "si_bands" / "vasprun.xml.gz")
    assert main(["electronic", run, "--masses"]) == 0
    out = capsys.readouterr().out
    assert "Effective masses" in out and "along Γ–X" in out and "spin" not in out
    assert main(["electronic", run, "--masses", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    electron = next(m for m in data["effective_masses"] if m["carrier"] == "electron")
    assert electron["mass_me"] == pytest.approx(0.937, abs=0.01)
    assert main(["electronic", str(DATA / "al_metal" / "vasprun.xml.gz"), "--masses"]) == 1
