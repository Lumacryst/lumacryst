"""Surface electrochemistry (D25-D27) and spectra (H12-H14)."""

import os

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis import electrochemistry as ec
from lumacryst.analysis import spectra as sp
from lumacryst.analysis.surface_energetics import EnergeticsError, lower_envelope

TABLE = """
OH    -110.652   1  1   0.35
O     -105.871   1  0   0.05
OOH   -115.123   2  1   0.40
H     -103.598   0  1   0.24
"""


def electrode(potential=0.0):
    return ec.hydrogen_electrode(ec.parse_adsorbates(TABLE), -100.0, -14.22, -6.80, potential)


# ------------------------------------------------------------------ D25
def test_formation_energies_and_their_shift_with_potential():
    zero = {r.label: r.at_zero for r in electrode().rows}
    assert zero["OH"] == pytest.approx(-110.652 + 0.35 - 3.4 + 100 + 14.22)
    assert zero["H"] == pytest.approx(-103.598 + 0.24 + 100 + 3.4)
    at = {r.label: r.at_potential for r in electrode(0.5).rows}
    assert at["OH"] - zero["OH"] == pytest.approx(-0.5)
    assert at["O"] - zero["O"] == pytest.approx(-1.0)
    assert at["OOH"] - zero["OOH"] == pytest.approx(-1.5)
    assert at["H"] - zero["H"] == pytest.approx(+0.5)


def test_oxygen_steps_and_overpotentials():
    r = electrode()
    assert sum(r.oxygen["steps"]) == pytest.approx(ec.WATER_SPLITTING)
    assert r.oxygen["oer_overpotential"] == pytest.approx(max(r.oxygen["steps"]) - 1.23)
    assert r.oxygen["oer_step"] == "*O → *OOH"
    ideal = ec.oxygen_steps(1.23, 2.46, 3.69)
    assert ideal["oer_overpotential"] == pytest.approx(0) == ideal["orr_overpotential"]
    assert "overpotential" in r.summary()
    only_h = ec.hydrogen_electrode([ec.Adsorbate("H", -103.6, 0, 1, 0.24)], -100, -14.22, -6.8)
    assert not only_h.oxygen and "H" in only_h.summary()


def test_adsorbate_table_errors_are_plain():
    assert isinstance(ec.ElectrochemistryError("x"), EnergeticsError)
    with pytest.raises(ec.ElectrochemistryError, match="line 1"):
        ec.parse_adsorbates("OH -110.6 1")
    with pytest.raises(ec.ElectrochemistryError, match="numbers"):
        ec.parse_adsorbates("OH abc 1 1")
    with pytest.raises(ec.ElectrochemistryError):
        ec.parse_adsorbates("# nothing\n")
    assert [a.label for a in ec.parse_adsorbates("OH, -110.6, 1, 1\n")] == ["OH"]


# ------------------------------------------------------------------ D26
def test_lower_envelope_walks_from_steepest_to_flattest():
    # lines 0, 2 − x, 3 − 2x: the middle one is never lowest; the others cross at 1.5
    found = lower_envelope(np.array([0.0, 2.0, 3.0]), np.array([0.0, -1.0, -2.0]))
    assert [k for _a, _b, k in found] == [0, 2]
    assert found[0][1] == pytest.approx(1.5) and not np.isfinite(found[0][0])


def test_surface_pourbaix_boundaries_and_ph():
    r = electrode()
    g = {row.label: row.at_zero for row in r.rows}
    p = ec.surface_pourbaix(ec.pourbaix_rows(r))
    assert [p.labels[k] for _a, _b, k in p.stable] == ["H", "clean", "OH", "O", "OOH"]
    assert [t[0] for t in p.transitions] == pytest.approx(
        [-g["H"], g["OH"], g["O"] - g["OH"], g["OOH"] - g["O"]]
    )
    assert 1000 * p.slope == pytest.approx(59.16, abs=0.01)
    assert ec.nernst_slope(350.0) == pytest.approx(p.slope * 350 / 298.15)
    # the same RHE potential is a lower SHE potential at high pH
    assert p.labels[int(p.stable_at(0.3, 0.0))] == "clean"
    assert p.labels[int(p.stable_at(0.3, 14.0))] == "O"
    assert "59.2 mV" in p.summary()
    with pytest.raises(ec.ElectrochemistryError):
        ec.surface_pourbaix([])


# ------------------------------------------------------------------ D27
def test_volcano_tops_and_points():
    assert ec.volcano_top("oer") == pytest.approx((1.6, 0.37))
    assert ec.volcano_top("orr") == pytest.approx((0.86, 0.86))
    assert ec.volcano_top("her") == pytest.approx((0.0, 0.0))
    assert ec.volcano_top("oer", 3.0)[1] == pytest.approx(0.27)
    v = ec.volcano("orr", ec.parse_catalysts("Pt 0.80 1.57 4.00\nAu 1.5\n"))
    pt, au = v.points
    assert pt.on_line == pytest.approx(0.80) and pt.own == pytest.approx(0.77)
    assert au.own is None and au.on_line == pytest.approx(4.92 - 1.5 - 3.2)
    assert v.best().label == "Pt" and v.fitted is None
    her = ec.volcano("her", [("a", -0.3), ("b", 0.05)])
    assert her.best().label == "b"
    oer = ec.volcano("oer", ec.parse_catalysts("x 0.85 2.40 3.90\ny 0.6 2.1\n"))
    assert oer.points[0].descriptor == pytest.approx(1.55)
    with pytest.raises(ec.ElectrochemistryError):
        ec.volcano("nope", [("a", 1.0)])
    with pytest.raises(ec.ElectrochemistryError):
        ec.volcano("oer", [("a", 1.0)])  # needs ΔG of *O too


# ------------------------------------------------------------------ H12
def test_pair_distribution_of_fcc():
    a = 3.61
    cu = bulk("Cu", a=a, cubic=True) * (3, 3, 3)
    p = sp.pair_distribution([cu], rmax=5.0, width=0.05)
    assert [r for r, _g in p.peaks(2)] == pytest.approx([a / np.sqrt(2), a], abs=0.011)
    assert p.coordination(2.2, 3.0) == pytest.approx(12, abs=0.05)
    low = (p.r > 0.3) & (p.r < 2.0)
    assert p.reduced[low] == pytest.approx(-4 * np.pi * 4 / a**3 * p.r[low])
    assert p.weights == {"Cu-Cu": pytest.approx(1.0)}
    assert "Peaks at 2.55" in p.summary()
    assert not p.notes and sp.pair_distribution([cu], rmax=12.0).notes


def test_pair_weights_follow_the_radiation():
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    by_number = sp.pair_distribution([nacl], rmax=5.0, weighting="number").weights
    assert sorted(by_number.values()) == pytest.approx([0.25, 0.25, 0.5])
    xray = sp.pair_distribution([nacl], rmax=5.0, weighting="xray").weights
    assert xray["Cl-Cl"] == pytest.approx(0.25 * 17**2 / 14**2)
    assert sum(xray.values()) == pytest.approx(1.0)
    assert sp.scattering_weights(["Na", "Cl"], "neutron")["Na"] == pytest.approx(3.63)
    with pytest.raises(sp.SpectraError):
        sp.scattering_weights(["Na"], "gamma")
    with pytest.raises(sp.SpectraError):
        sp.pair_distribution([], 5.0)


def test_measured_curve_is_read_and_compared(tmp_path):
    cu = bulk("Cu", cubic=True) * (3, 3, 3)
    p = sp.pair_distribution([cu], rmax=5.0)
    path = tmp_path / "measured.gr"
    lines = ["# r  G", "header words"]
    lines += [f"{r:.3f}, {0.5 * g:.6f}" for r, g in zip(p.r, p.reduced, strict=True)]
    path.write_text("\n".join(lines))
    r, g = sp.read_curve(path)
    assert len(r) == len(p.r)
    scale, rw = sp.compare(p, r, g)
    assert scale == pytest.approx(0.5, abs=1e-5) and rw < 1e-4
    with pytest.raises(sp.SpectraError):
        sp.compare(p, r + 100, g)
    (tmp_path / "empty.txt").write_text("nothing here\n")
    with pytest.raises(sp.SpectraError):
        sp.read_curve(tmp_path / "empty.txt")
    with pytest.raises(sp.SpectraError):
        sp.read_curve(tmp_path / "missing.txt")


# ------------------------------------------------------------------ H13
def test_exafs_shells_of_rock_salt_and_a_shaken_crystal():
    b = 5.64
    nacl = bulk("NaCl", "rocksalt", a=b, cubic=True) * (2, 2, 2)
    s = sp.exafs_shells([nacl], "Na", 4.2)
    assert [(x.element, round(x.count)) for x in s.shells] == [("Cl", 6), ("Na", 12)]
    assert s.shells[0].distance == pytest.approx(b / 2) and s.shells[0].spread < 1e-12
    assert "σ²" in s.summary()
    rng = np.random.default_rng(1)
    cu = bulk("Cu", cubic=True) * (4, 4, 4)
    frames = []
    for _ in range(3):
        f = cu.copy()
        f.positions += rng.normal(0, 0.04, f.positions.shape)
        frames.append(f)
    first = sp.exafs_shells(frames, "Cu", 3.1).shells[0]
    assert first.count == pytest.approx(12) and first.spread == pytest.approx(0.0032, rel=0.1)
    with pytest.raises(sp.SpectraError, match="no Fe"):
        sp.exafs_shells([cu], "Fe")


def test_feff_input_for_one_absorber():
    text = sp.feff_input(bulk("Cu", cubic=True), 0, 4.0)
    assert "EDGE K" in text and "POTENTIALS" in text and text.rstrip().endswith("END")
    assert "EDGE L3" in sp.feff_input(bulk("Pt", cubic=True), 0, 4.0, "L3")
    with pytest.raises(sp.SpectraError):
        sp.feff_input(bulk("Cu"), 5)
    with pytest.raises(sp.SpectraError, match="periodic"):
        sp.feff_input(molecule("H2O"), 0)


# ------------------------------------------------------------------ H14
def two_ions(z=1.1):
    m = np.array([22.99, 35.45])
    born = np.array([np.eye(3) * z, -np.eye(3) * z])
    modes = []
    for axis in range(3):
        optical, acoustic = np.zeros((2, 3)), np.zeros((2, 3))
        optical[:, axis] = np.sqrt(m[1] / m.sum()), -np.sqrt(m[0] / m.sum())
        acoustic[:, axis] = np.sqrt(m[0] / m.sum()), np.sqrt(m[1] / m.sum())
        modes += [optical, acoustic]
    return born, np.array(modes), m, np.array([170.0, 0.0] * 3)


def test_infrared_of_two_ions():
    born, modes, m, w = two_ions()
    r = sp.infrared(born, modes, m, w)
    assert r.intensities[::2] == pytest.approx(1.1**2 * m.sum() / m.prod())
    assert r.intensities[1::2] == pytest.approx(0, abs=1e-12)
    assert list(r.active()) == [0, 2, 4] and not r.notes
    x, y = r.curve(width=10.0)
    assert x[np.argmax(y)] == pytest.approx(170.0, abs=0.2)
    assert "3 of them infrared active" in r.summary()
    with pytest.raises(sp.SpectraError):
        r.curve(width=0)


def test_infrared_notes_and_bad_shapes():
    born, modes, m, w = two_ions()
    assert "do not add up" in sp.infrared(born + 0.3 * np.eye(3), modes, m, w).notes[0]
    w2 = w.copy()
    w2[0] = -50.0
    assert "imaginary" in sp.infrared(born, modes, m, w2).notes[0]
    with pytest.raises(sp.SpectraError):
        sp.infrared(born[:1], modes, m, w)
    with pytest.raises(sp.SpectraError):
        sp.infrared(born.reshape(2, 9), modes, m, w)


def test_vasp_units_and_missing_files(tmp_path):
    assert sp.vasp_wavenumbers([-1.0, 0.25]) == pytest.approx([521.4709, -260.73545])
    with pytest.raises(sp.SpectraError, match=r"no vasprun\.xml"):
        sp.read_vasp_modes(tmp_path)


def test_a_run_without_modes_is_refused():
    from pathlib import Path

    run = Path(__file__).parent / "data" / "vasp" / "fe_monomer"  # gzipped, no phonons
    with pytest.raises(sp.SpectraError, match="no vibrational modes"):
        sp.read_vasp_modes(run)


def synthetic_dfpt_run(folder, z=1.05):
    """A run folder in VASP's layout, made from the LiF and Fe test files: LiF's
    vasprun.xml with a <dynmat> block for a two-ion optical and acoustic set, and an
    OUTCAR carrying Born charges ±z. Synthetic: it tests the reading, not VASP."""
    import gzip
    from pathlib import Path

    data = Path(__file__).parent / "data" / "vasp"
    xml = gzip.decompress((data / "lif" / "vasprun.xml.gz").read_bytes()).decode()
    m = np.array([6.941, 18.9984032])
    vectors, values = [], []
    for sign, value in ((-1.0, -0.35), (1.0, 0.0)):
        for axis in range(3):
            e = np.zeros((2, 3))
            if sign < 0:
                e[:, axis] = np.sqrt(m[1] / m.sum()), -np.sqrt(m[0] / m.sum())
            else:
                e[:, axis] = np.sqrt(m[0] / m.sum()), np.sqrt(m[1] / m.sum())
            vectors.append(e.ravel())
            values.append(value)

    def block(rows):
        return "\n".join("<v> " + " ".join(f"{x:.10f}" for x in r) + " </v>" for r in rows)

    dynmat = (
        '<dynmat>\n<varray name="hessian" >\n' + block(np.zeros((6, 6))) + "\n</varray>\n"
        '<v name="eigenvalues">' + " ".join(f"{x:.8f}" for x in values) + " </v>\n"
        '<varray name="eigenvectors" >\n' + block(vectors) + "\n</varray>\n</dynmat>\n"
    )
    k = xml.rindex("</calculation>")
    (folder / "vasprun.xml").write_text(xml[:k] + dynmat + xml[k:], encoding="utf-8")
    outcar = gzip.decompress((data / "fe_monomer" / "OUTCAR.gz").read_bytes()).decode()
    outcar += "\n BORN EFFECTIVE CHARGES (in e, cummulative output)\n" + " " + "-" * 49 + "\n"
    for ion, charge in enumerate((z, -z), 1):
        outcar += f" ion {ion:4d}\n"
        for row in range(3):
            cells = "  ".join(f"{charge if row == c else 0.0:10.5f}" for c in range(3))
            outcar += f"    {row + 1}  {cells}\n"
    (folder / "OUTCAR").write_text(outcar + "\n\n", encoding="utf-8")
    return z * z * m.sum() / m.prod()


def test_a_vasp_run_with_modes_and_born_charges_is_read(tmp_path):
    expected = synthetic_dfpt_run(tmp_path)
    born, vectors, masses, wavenumbers = sp.read_vasp_modes(tmp_path / "vasprun.xml")
    assert born.shape == (2, 3, 3) and vectors.shape == (6, 2, 3)
    assert masses == pytest.approx([6.941, 18.9984032])
    assert wavenumbers[:3] == pytest.approx(np.sqrt(0.35) * sp.VASP_TO_CM)
    r = sp.infrared(born, vectors, masses, wavenumbers)
    assert r.intensities[:3] == pytest.approx(expected, rel=1e-6)
    assert r.intensities[3:] == pytest.approx(0, abs=1e-9)
    (tmp_path / "OUTCAR").write_text((tmp_path / "OUTCAR").read_text().split(" BORN")[0])
    with pytest.raises(sp.SpectraError, match="no Born effective charges"):
        sp.read_vasp_modes(tmp_path)


# ------------------------------------------------------------------ the windows
@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_commands_are_in_their_new_groups(window):
    layout = window.registry.layout() if hasattr(window, "registry") else None
    from lumacryst.commands.catalog import build_registry

    layout = layout or build_registry().layout()
    assert [c.id for c in layout["Surface"]["Electrochemistry"]] == [
        "surface.hydrogen_electrode", "surface.pourbaix", "surface.volcano",
        "surface.constant_potential", "surface.double_layer",
        "surface.potentiostat"]  # fmt: skip
    assert [c.id for c in layout["Analyze"]["Spectra"]] == [
        "analyze.pdf", "analyze.exafs", "analyze.infrared"]  # fmt: skip


def test_electrochemistry_windows(window):
    che = window.show_hydrogen_electrode()
    assert che.compute() is not None and "OER" in che.summary.toPlainText()
    che.potential.setValue(1.0)
    assert che.compute().potential == pytest.approx(1.0)
    che.slab.setText("not a number")
    assert che.compute() is None and che.summary.toPlainText()
    che.slab.setText("-100.000")
    che.text.setPlainText("H -103.598 0 1 0.24\n")
    assert che.compute() is not None  # bars, without the oxygen ladder
    diagram = window.show_surface_pourbaix()
    assert len(diagram.compute().stable) == 5
    volcano = window.show_volcano()
    for k in range(volcano.reaction.count()):
        volcano.reaction.setCurrentIndex(k)
        assert volcano.compute() is not None, volcano.summary.toPlainText()
    volcano.text.setPlainText("mine 0.9\n")
    volcano.reaction.setCurrentIndex(0)
    assert "mine" in volcano.text.toPlainText()  # the user's table is not replaced
    assert window.show_volcano() is volcano


def test_spectra_windows(window, tmp_path):
    assert window.build_new("bulk", name="NaCl", crystalstructure="rocksalt", a=5.64, cubic=True)
    pdf = window.show_pair_distribution()
    assert not pdf.whole_run.isEnabled()
    result = pdf.compute()
    assert result is not None and len(result.weights) == 3
    for k in range(pdf.show_what.count()):
        pdf.show_what.setCurrentIndex(k)
    measured = tmp_path / "m.gr"
    np.savetxt(measured, np.c_[result.r, 2.0 * result.reduced])
    assert pdf.load(measured) is not None and "scale 2.000" in pdf.summary.toPlainText()
    pdf.weighting.setCurrentIndex(1)
    assert pdf.compute().weighting == "neutron"

    exafs = window.show_exafs()
    assert [exafs.absorber.itemText(k) for k in range(exafs.absorber.count())] == ["Na", "Cl"]
    exafs.absorber.setCurrentIndex(1)
    shells = exafs.compute().shells
    assert (shells[0].element, round(shells[0].count)) == ("Na", 6)
    out = tmp_path / "feff.inp"
    assert exafs.write_feff(out) and "EDGE K" in out.read_text()
    symbols = list(window.data.structure.symbols)
    assert symbols[exafs.absorbing_atom()] == "Cl"

    infrared = window.show_infrared()
    assert infrared.open(tmp_path) is None
    assert "vasprun.xml" in infrared.summary.toPlainText()
    run = tmp_path / "run"
    run.mkdir()
    synthetic_dfpt_run(run)
    assert infrared.open(run) is not None
    assert "3 of them infrared active" in infrared.summary.toPlainText()
    infrared.width.setValue(25.0)  # redraws
