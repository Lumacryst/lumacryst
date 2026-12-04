"""Electronic structure (A03, J01-J03): reader, gap analysis, plots, CLI."""

import json
from pathlib import Path

import numpy as np
import pytest

from lumacryst.analysis.electronic import band_gap, describe_gap
from lumacryst.cli.main import main
from lumacryst.io.electronic import _path_geometry, is_vasprun, read_vasprun
from lumacryst.io.readers import read_structure

DATA = Path(__file__).parent / "data" / "vasp"


@pytest.fixture(scope="module")
def si():
    return read_vasprun(DATA / "si_bands" / "vasprun.xml.gz")[1]


@pytest.fixture(scope="module")
def lfp():
    return read_vasprun(DATA / "lifepo4_spin" / "vasprun.xml.gz")[1]


# --------------------------------------------------------------------------- gap analysis
def _bands(eig, occ=None):
    eig = np.asarray(eig, float)
    if eig.ndim == 2:
        eig = eig[None]
    if occ is not None:
        occ = np.asarray(occ, float)
        occ = occ[None] if occ.ndim == 2 else occ
    return eig, occ


def test_gap_indirect_and_direct():
    # two k-points, two bands: VBM at k0, CBM at k1 -> indirect
    eig, occ = _bands([[0.0, 2.0], [-0.5, 1.5]], [[1, 0], [1, 0]])
    g = band_gap(eig, occ)
    assert not g.is_metal and g.gap == pytest.approx(1.5) and not g.direct
    assert (g.vbm_k, g.cbm_k) == (0, 1) and g.direct_gap == pytest.approx(2.0)
    eig, occ = _bands([[0.0, 1.0], [-0.5, 1.5]], [[1, 0], [1, 0]])
    g = band_gap(eig, occ)
    assert g.direct and g.gap == pytest.approx(1.0) and g.vbm_k == g.cbm_k == 0


def test_partially_filled_band_is_a_metal():
    # band 1 is filled at k0 but empty at k1 (the case pymatgen's estimate misses)
    eig, occ = _bands([[0.0, 1.0, 5.0], [0.2, 4.0, 5.5]], [[1, 1, 0], [1, 0, 0]])
    g = band_gap(eig, occ)
    assert g.is_metal and g.vbm == 1.0 and g.cbm == 4.0
    assert "Metal" in describe_gap(g) and "3.00 eV apart" in describe_gap(g)


def test_overlapping_edges_and_fermi_level_fallback():
    eig, _ = _bands([[0.0, 0.3], [0.4, 0.9]])
    g = band_gap(eig, efermi=0.35)  # occupations from the Fermi level
    assert g.is_metal
    g = band_gap(eig[:, :1], efermi=0.5)
    assert g.is_metal  # everything below E_F: no empty state
    with pytest.raises(ValueError):
        band_gap(eig)


def test_spin_polarised_gaps():
    up = [[0.0, 2.0], [0.1, 2.2]]
    down = [[-1.0, 1.0], [-0.8, 1.1]]
    eig = np.array([up, down])
    occ = np.array([[[1, 0], [1, 0]], [[1, 0], [1, 0]]])
    g = band_gap(eig, occ)
    assert g.gap == pytest.approx(1.0 - 0.1) and g.vbm_spin == 0 and g.cbm_spin == 1
    assert g.spin_gaps[0][0] == pytest.approx(1.9) and g.spin_gaps[1][0] == pytest.approx(1.8)


def test_path_geometry_joins_and_breaks():
    # A -> B (3 steps), B repeated, B -> C, then a jump to D (discontinuity) -> E
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3, 0, 0], [3, 1, 0],
                    [3, 2, 0], [9, 9, 0], [10, 9, 0]], float)  # fmt: skip
    d, breaks = _path_geometry(pts)
    assert breaks == (6,)
    assert d[4] == d[3] == 3.0  # the repeated point adds no length
    assert d[7] == d[6]  # neither does the jump
    assert d[-1] == pytest.approx(6.0)


# --------------------------------------------------------------------------- reader
def test_si_band_structure(si):
    b = si.bands
    assert b.path and b.nk == 160 and b.nspin == 2
    labels = [lab for _k, lab in b.labels]
    assert labels[0] == "Γ" and "X" in labels and "K" in labels and "U" in labels
    assert len(b.breaks) == 1  # K|U
    assert si.gap.gap == pytest.approx(0.6143, abs=1e-4) and not si.gap.direct
    assert describe_gap(si.gap, b).startswith("Indirect gap 0.614 eV (Γ → Γ–X)")
    assert set(b.projections) >= {"Si", "Si s", "Si p"}


def test_labels_without_kpoints_file():
    """An explicit k-point list in the standard primitive cell is labelled by symmetry."""
    _s, es = read_vasprun(DATA / "si_indirect" / "vasprun.xml.gz", projections=False)
    labels = {lab for _k, lab in es.bands.labels}
    assert es.bands.path and {"Γ", "X", "L", "K"} <= labels


def test_meshes_metals_and_projections(lfp):
    _s, al = read_vasprun(DATA / "al_metal" / "vasprun.xml.gz", projections=False)
    assert not al.bands.path and al.gap.is_metal
    assert al.dos.integrated(al.efermi) == pytest.approx(3.0, abs=0.01)
    _s, lif = read_vasprun(DATA / "lif" / "vasprun.xml.gz", projections=False)
    assert lif.gap.direct and lif.gap.gap == pytest.approx(8.726, abs=1e-3)
    assert lif.dos.integrated(lif.efermi) == pytest.approx(10.0, abs=0.01)  # incl. Li 1s
    assert lfp.nspin == 2 and lfp.gap.is_metal
    assert {"Fe d", "O p", "Li s"} <= set(lfp.dos.projected)
    assert lfp.projection_keys[:3] == ["Fe", "Fe s", "Fe p"]
    _s, li = read_vasprun(DATA / "li_no_projected" / "vasprun.xml.gz")
    assert li.bands.projections == {} and li.dos.projected == {}


def test_read_structure_and_pipeline(tmp_path):
    from lumacryst.commands.context import context_for
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import SetVacuum, Wrap

    assert is_vasprun("vasprun.xml") and is_vasprun("run1/vasprun_scf.xml.gz")
    assert not is_vasprun("POSCAR") and not is_vasprun("other.xml")
    data = read_structure(DATA / "si_bands" / "vasprun.xml.gz")
    assert data.structure.formula == "Si2" and context_for(data).has_electronic
    doc = Document.open(DATA / "si_bands" / "vasprun.xml.gz")
    doc.apply(Wrap())
    assert doc.data.electronic is not None
    doc.apply(SetVacuum(vacuum=10.0))
    assert doc.data.electronic is None  # bands belong to the computed cell
    bad = tmp_path / "vasprun.xml"
    bad.write_text("<modeling>")
    with pytest.raises(Exception):  # noqa: B017 - ReadError or a structure error
        read_structure(bad)


# --------------------------------------------------------------------------- plots
def test_plots_and_data_export(si, lfp, tmp_path):
    from lumacryst.visual import plots

    assert plots.available_kinds(si) == ["bands"]  # a band path's own DOS is not shown
    _s, scf = read_vasprun(DATA / "si_indirect" / "vasprun.xml.gz", projections=False)
    both = si.with_dos(scf, "scf")
    assert plots.available_kinds(both) == ["bands", "dos", "both"]
    assert plots.spins_identical(si) and not plots.spins_identical(lfp)
    s = plots.PlotSettings(projections=("Si s", "Si p"))
    fig = plots.figure(both, s, "both")
    bands_ax, _dos_ax = fig.axes
    labels = [t.get_text() for t in bands_ax.get_xticklabels()]
    assert labels[0] == "Γ" and "K|U" in labels
    assert bands_ax.get_ylim() == (-4.0, 4.0) and "VBM" in bands_ax.get_ylabel()
    fig.savefig(tmp_path / "si.png", dpi=80)
    fig = plots.figure(lfp, plots.PlotSettings(projections=("Fe d",), emin=-8, emax=6), "dos")
    ax = fig.axes[0]
    assert ax.get_ylim()[0] < 0 < ax.get_ylim()[1]  # spin down mirrored
    assert "E$_\\mathrm{F}$" in ax.get_xlabel()  # metal: Fermi level is the zero
    with pytest.raises(ValueError):
        plots.figure(lfp, kind="bands")

    csv_path = plots.export_csv(both, s, tmp_path / "bands.csv", "bands")
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert "VBM" in lines[0] and lines[1].startswith("spin,k_index,distance")
    assert len(lines) == 2 + 2 * 160 * 13
    dos_csv = plots.export_csv(lfp, plots.PlotSettings(projections=("O p",)), tmp_path / "d.csv",
                               "dos")  # fmt: skip
    header = dos_csv.read_text(encoding="utf-8").splitlines()[1]
    assert header == "energy,total up,total down,O p up,O p down"


def test_dos_broadening_preserves_area(lfp):
    from lumacryst.visual import plots

    sharp = plots.dos_curves(lfp, plots.PlotSettings())[0][3]
    smooth = plots.dos_curves(lfp, plots.PlotSettings(dos_smearing=0.2))[0][3]
    assert smooth.max() < sharp.max()
    assert smooth.sum() == pytest.approx(sharp.sum(), rel=0.02)


# --------------------------------------------------------------------------- CLI
def test_cli(tmp_path, capsys):
    si_run = str(DATA / "si_bands" / "vasprun.xml.gz")
    assert main(["electronic", si_run]) == 0
    assert "Indirect gap 0.614 eV" in capsys.readouterr().out
    assert main(["electronic", str(DATA / "lif" / "vasprun.xml.gz"), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["direct"] is True and summary["plots"] == ["dos"]
    out = tmp_path / "si.pdf"
    scf = str(DATA / "si_indirect" / "vasprun.xml.gz")
    assert main(["electronic", si_run, "-o", str(out), "--dos-file", scf,
                 "--project", "Si p", "--dpi", "72"]) == 0  # fmt: skip
    assert out.stat().st_size > 5000
    assert main(["electronic", si_run, "-o", str(tmp_path / "x.png"), "--project", "Zr d"]) == 1
    assert "unknown projection" in capsys.readouterr().err
    lif = str(DATA / "lif" / "vasprun.xml.gz")
    assert main(["electronic", lif, "-o", str(tmp_path / "x.png"), "--plot", "bands"]) == 1
    assert main(["electronic", lif, "-o", str(tmp_path / "lif.csv")]) == 0
    assert (tmp_path / "lif.csv").read_text(encoding="utf-8").count("\n") > 300


def test_hybrid_run_path_and_labels(tmp_path):
    """A hybrid band run lists the weighted SCF mesh, then the path with weight 0: the
    reader keeps only the path and labels it from the explicit KPOINTS."""
    from types import SimpleNamespace

    from ase.build import bulk
    from pymatgen.electronic_structure.core import Spin

    from lumacryst.analysis.kpath import (
        irreducible_kpoints,
        path_points,
        standard_kpath,
        write_hybrid_kpoints,
    )
    from lumacryst.core.data import Structure
    from lumacryst.io.electronic import _bands

    s = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    frac, weights = irreducible_kpoints(s, (4, 4, 4))
    pts = path_points(standard_kpath(s), 8)
    write_hybrid_kpoints(tmp_path / "KPOINTS", frac, weights, pts)
    kpts = np.vstack([frac, [k for k, _ in pts]])
    w = np.concatenate([weights / weights.sum(), np.zeros(len(pts))])
    eig = np.zeros((len(kpts), 4, 2))
    eig[..., 0] = np.linspace(-5, 5, 4)
    eig[:, :2, 1] = 1.0
    run = SimpleNamespace(eigenvalues={Spin.up: eig}, actual_kpoints=kpts.tolist(),
                          actual_kpoints_weights=w.tolist(),
                          kpoints=SimpleNamespace(style=SimpleNamespace(name="Reciprocal")),
                          projected_eigenvalues=None)  # fmt: skip
    b = _bands(run, s.to_pymatgen(), tmp_path / "vasprun.xml", None)
    assert b.path and b.nk == len(pts)
    labels = [lab for _k, lab in b.labels]
    assert labels[0] == "Γ" and "X" in labels and "K" in labels and "U" in labels
    assert len(b.breaks) == 1  # K|U


# --------------------------------------------- wavefunction analysis (F12)
def test_inverse_participation_ratio_exact_cases():
    from lumacryst.analysis.wavefunction import inverse_participation_ratio

    assert inverse_participation_ratio(np.full(10, 0.1)) == pytest.approx(0.1)
    assert inverse_participation_ratio([1.0, 0, 0, 0]) == pytest.approx(1.0)
    assert inverse_participation_ratio([0.5, 0.5]) == pytest.approx(0.5)
    assert inverse_participation_ratio([5.0, 5.0]) == pytest.approx(0.5)  # scale-free
    assert inverse_participation_ratio(np.zeros(4)) == 0.0
    assert inverse_participation_ratio([1.0, -0.2, 0.0]) == pytest.approx(1.0)  # negatives drop


def test_state_character_and_localisation():
    from lumacryst.analysis.wavefunction import (
        WavefunctionError,
        character,
        localisation,
        projected_weight,
        request_for,
        states_near,
    )
    from lumacryst.io.electronic import read_vasprun

    _s, es = read_vasprun(DATA / "lifepo4_spin" / "vasprun.xml.gz")
    assert es.bands.site_projections is not None
    loc = localisation(es)
    assert loc.values.shape == es.bands.eigenvalues.shape
    assert loc.values.min() >= 0 and loc.values.max() <= 1
    assert loc.reliable().any()
    top = loc.most_localised(3)
    assert len(top) == 3 and top[0][4] >= top[-1][4]

    state = character(es, *top[0][:3])
    assert "Fe d" in state.main_character()
    assert 0 < state.ipr <= 1 and state.participation >= 1
    assert state.localised  # an Fe d state in a big cell
    assert state.sites is not None and state.sites.sum() == pytest.approx(1.0)
    assert state.top_atoms(2)[0][1] >= state.top_atoms(2)[1][1]
    assert projected_weight(es.bands, *top[0][:3]) > 0

    near = states_near(es, window=0.5, limit=20)
    assert near and all(abs(c.energy - es.efermi) <= 0.5 for c in near)
    assert near[0].ipr >= near[-1].ipr  # most localised first

    request = request_for([state], separate_kpoints=True)
    assert request.bands == (state.band + 1,) and request.separate_kpoints
    lines = dict((tag, value) for tag, value, _c in request.incar_lines())
    assert lines["LPARD"] is True and lines["ISTART"] == 1
    assert lines["IBAND"] == str(state.band + 1) and lines["LSEPK"] is True
    assert "bands" in request.text

    window = request_for([]).incar_lines()
    assert not any(tag == "IBAND" for tag, _v, _c in window)
    from lumacryst.analysis.wavefunction import PartialChargeRequest

    energy = PartialChargeRequest(energy_window=(-0.5, 0.5))
    tags = dict((tag, value) for tag, value, _c in energy.incar_lines())
    assert tags["NBMOD"] == -3 and tags["EINT"] == "-0.5 0.5"
    assert "E_F" in energy.text

    with pytest.raises(WavefunctionError, match="no such state"):
        character(es, 0, 0, 10_000)
    _s2, plain = read_vasprun(DATA / "li_no_projected" / "vasprun.xml.gz")
    with pytest.raises(WavefunctionError, match="LORBIT"):
        localisation(plain)


def test_partial_charge_incar(tmp_path):
    from ase.build import bulk

    from lumacryst.analysis.wavefunction import PartialChargeRequest
    from lumacryst.core.data import Structure
    from lumacryst.io.vasp_inputs import TASKS, VaspSettings, build_incar

    assert "parchg" in TASKS
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    request = PartialChargeRequest(bands=(5, 6), kpoints=(1, 2))
    incar, notes = build_incar(s, VaspSettings(task="parchg", partial_charge=request), [])
    text = incar.text() if hasattr(incar, "text") else str(incar)
    assert "LPARD = .TRUE." in text and "IBAND = 5 6" in text and "KPUSE = 1 2" in text
    assert "ISTART = 1" in text
    assert any("WAVECAR" in n for n in notes)
    # without a request, every occupied state is written and the notes say so
    plain, plain_notes = build_incar(s, VaspSettings(task="parchg"), [])
    plain_text = plain.text() if hasattr(plain, "text") else str(plain)
    assert "LPARD" in plain_text and "IBAND" not in plain_text
    assert any("every occupied state" in n for n in plain_notes)
