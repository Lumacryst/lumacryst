"""R61: a solute on every distinct site of a grain boundary and of its free surface."""

import json
import warnings

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import segregation as an
from lumacryst.builders import segregation as sg
from lumacryst.core.data import DataCollection, Structure


@pytest.fixture(scope="module")
def boundary():
    from lumacryst.builders.boundaries import grain_boundary

    nickel = Structure.from_ase(bulk("Ni", "fcc", a=3.52, cubic=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return grain_boundary(nickel, axis=(0, 0, 1), sigma=5, plane=(2, 1, 0), expand_times=2)[0]


def names(scan, role):
    return [r.name for r in scan.runs if r.role == role]


# ------------------------------------------------------------------------ the scan
def test_the_scan_names_every_run_and_replaces_one_atom_in_each(boundary):
    scan = sg.plan(boundary, "te")
    assert scan.solutes == ("Te",) and scan.host == "Ni" and scan.axis == 2
    assert scan.boundary == pytest.approx(15.7, abs=0.3) and abs(scan.cut - scan.boundary) < 3
    n = len(scan.sites)
    assert n == 5 and [s.label for s in scan.sites] == ["1", "2", "3", "4", "5"]
    assert names(scan, "clean") == ["clean_gb", "clean_surface"]
    assert names(scan, "bulk") == ["Te_bulk"]
    assert names(scan, "gb") == [f"Te_gb_{k}" for k in range(1, n + 1)]
    assert set(scan.surface["Te"]) == {s.label for s in scan.sites}
    for run in scan.runs:
        assert len(run.atoms) == len(boundary)
        assert run.atoms.get_chemical_symbols().count("Te") == (0 if run.role == "clean" else 1)
    # the same atom in the boundary and in the opened cell, and nothing else differs
    gb, surface = (next(r.atoms for r in scan.runs if r.name == f"Te_{w}_3")
                   for w in ("gb", "surface"))  # fmt: skip
    assert gb.get_chemical_symbols() == surface.get_chemical_symbols()
    assert surface.get_volume() > gb.get_volume() * 1.3
    assert "bulk site is 7" in scan.summary() and "covers 0.036" in scan.summary()


def test_the_boundary_is_found_wherever_it_lies(boundary):
    shifted = boundary.copy()
    shifted.positions += 0.25 * shifted.cell[2]
    shifted.wrap()
    here, every = sg.find_boundary(shifted)
    height = shifted.get_volume() / np.linalg.norm(np.cross(shifted.cell[0], shifted.cell[1]))
    assert (len(every) == 2 and here / height == pytest.approx(0.25, abs=0.02)) or (
        here / height == pytest.approx(0.75, abs=0.02)
    )
    # across a: the same crystal with its vectors renamed
    turned = boundary.copy()
    turned.set_cell(boundary.cell.array[[2, 0, 1]], scale_atoms=False)
    scan = sg.plan(turned, "Te")
    assert scan.axis == 0 and len(scan.sites) == 5
    # a slab: one boundary, and its two surfaces are not taken for boundaries
    slab = boundary.copy()
    fraction = slab.get_scaled_positions()[:, 2]
    slab.set_scaled_positions(slab.get_scaled_positions())
    cell = slab.cell.array.copy()
    cell[2] *= 1 + 14 / np.linalg.norm(cell[2])
    slab.set_cell(cell, scale_atoms=False)
    assert fraction.max() < 1 and len(sg.find_boundary(slab)[1]) == 1
    with pytest.raises(sg.SegregationError, match="no grain boundary"):
        sg.find_boundary(bulk("Ni", cubic=True) * (1, 1, 6))


def test_pairs_interstitials_and_a_separate_bulk(boundary):
    pairs = sg.plan(boundary, ["Te", "Cr"], width=1.8)
    assert len(pairs.pairs) >= 3 and "Te+Cr" in pairs.surface
    held = next(r for r in pairs.runs if r.name == "Te_Cr_gb_p1").atoms
    assert {"Te", "Cr"} <= set(held.get_chemical_symbols())
    i, j = (held.get_chemical_symbols().index(e) for e in ("Te", "Cr"))
    assert held.get_distance(i, j, mic=True) < 3.1
    same = sg.plan(boundary, ["Te", "Te"], width=1.8, surface=False)
    assert 0 < len(same.pairs) <= len(pairs.pairs) and not same.surface

    hydrogen = sg.plan(boundary, "H", kind="interstitial", width=2.0)
    assert all(len(r.atoms) == len(boundary) + (r.role != "clean") for r in hydrogen.runs)
    assert len(names(hydrogen, "bulk")) == 2  # octahedral and tetrahedral
    for run in hydrogen.runs:
        if run.role != "clean":
            d = run.atoms.get_distances(-1, range(len(boundary)), mic=True)
            assert 1.3 < d.min() < 2.2, run.name

    crystal = bulk("Ni", "fcc", a=3.52, cubic=True) * (2, 2, 2)
    own = sg.plan(boundary, "Te", bulk=crystal)
    assert names(own, "clean") == ["clean_gb", "clean_surface", "clean_bulk"]
    assert len(next(r for r in own.runs if r.name == "Te_bulk").atoms) == 32


def test_what_cannot_be_scanned_is_said(boundary):
    for solutes, extra, words in ((["Te", "Cr", "S"], {}, "one solute, or two"),
                                  ("Xx", {}, "not an element"),
                                  ("Te", {"host": "Cu"}, "no Cu"),
                                  (["H", "C"], {"kind": "interstitial"},
                                   "substitutional")):  # fmt: skip
        with pytest.raises(sg.SegregationError, match=words):
            sg.plan(boundary, solutes, **extra)


# ------------------------------------------------------------------------- the numbers
def made_up(boundary, solutes="Te", **extra):
    """Energies that make the answers known: bulk 1, boundary 0.4 k, surface 0.1 k less."""
    scan = sg.plan(boundary, solutes, width=2.0, **extra)
    energy = {"clean_gb": -100.0, "clean_surface": -90.0}
    for run in scan.runs:
        if run.role == "bulk":
            energy[run.name] = -100.0 + 1.0
        elif run.role == "gb":
            energy[run.name] = -100.0 + 1.0 - 0.4 * int(run.site)
        elif run.role == "surface":
            energy[run.name] = -90.0 + 1.0 - 0.5
    return scan, energy


def test_energies_potency_work_and_missing_runs(boundary):
    scan, energy = made_up(boundary)
    r = an.from_energies(scan.manifest(), energy)
    assert [s.boundary for s in r.sites] == pytest.approx([-0.4 * k for k in (1, 2, 3)])
    assert [s.potency for s in r.sites] == pytest.approx([0.1, -0.3, -0.7])
    assert r.work_clean == pytest.approx(10 / scan.area * an.EV_A2_TO_J_M2)
    assert r.work(r.sites[0]) < r.work_clean < r.work(r.sites[2])
    assert "strengthens" in r.summary() and r.potency("Te") == pytest.approx(-0.7)
    assert len(r.table().splitlines()) == 4
    del energy["Te_gb_2"]
    left = an.from_energies(scan.manifest(), energy)
    assert len(left.sites) == 2 and "Not finished: Te_gb_2" in left.summary()
    with pytest.raises(an.SegregationReadError, match="clean_gb"):
        an.from_energies(scan.manifest(), {})


def test_mclean():
    assert an.mclean([0.0], 0.01, [500.0])[0] == pytest.approx(0.01)
    cold, hot = an.mclean([-0.5], 0.001, [300.0, 1500.0])
    assert cold > 0.99 and 0.001 < hot < 0.1
    kt = an.KB * 800
    want = 0.02 * np.exp(0.2 / kt) / (0.98 + 0.02 * np.exp(0.2 / kt))
    assert an.mclean([-0.2, 0.0], 0.02, [800.0], [1, 3])[0] == pytest.approx((want + 0.06) / 4)
    with pytest.raises(an.SegregationReadError):
        an.mclean([0.0], 0.0, [300.0])


def test_the_folder_is_written_and_read_back(boundary, tmp_path):
    from ase.io import read, write

    from lumacryst.io.jobscripts import JobSpec

    scan, energy = made_up(boundary)
    folders = sg.write(scan, tmp_path, job=JobSpec(scheduler="slurm", walltime="01:00:00"))
    assert [f.name for f in folders] == [r.name for r in scan.runs]
    assert "ISIF = 2" in (tmp_path / "Te_gb_1" / "INCAR").read_text(encoding="utf-8")
    assert (tmp_path / "Te_gb_1" / "job.sh").is_file() and (tmp_path / "submit_all.sh").is_file()
    assert json.loads((tmp_path / sg.MANIFEST).read_text())["solutes"] == ["Te"]
    assert (tmp_path / "structures.extxyz").is_file()
    with pytest.raises(an.SegregationReadError, match="clean_gb"):
        an.read(tmp_path)
    with pytest.raises(an.SegregationReadError, match="Write Inputs"):
        an.read(tmp_path / "Te_gb_1")

    for run in scan.runs[:-1]:  # the last one has not finished
        where = tmp_path / run.name
        atoms = read(where / "POSCAR")
        if run.name == "Te_gb_2":  # far from the solute, the boundary itself moved
            te = atoms.get_chemical_symbols().index("Te")
            d = atoms.get_distances(te, range(len(atoms)), mic=True)
            atoms.positions[np.flatnonzero(d > 6)[:4]] += (0.9, 0.0, 0.0)
        write(where / "CONTCAR", atoms, format="vasp")
        e = energy[run.name]
        (where / "OSZICAR").write_text(f"   1 F= {e:.8E} E0= {e:.8E}  d E =0.0\n")
    r = an.read(tmp_path)
    assert [s.boundary for s in r.sites] == pytest.approx([-0.4, -0.8, -1.2], abs=1e-5)
    assert any(n.startswith("Not finished: Te_surface_3") for n in r.notes)
    changed = [n for n in r.notes if "changed" in n]
    assert len(changed) == 1 and "changed in Te_gb_2:" in changed[0]


# -------------------------------------------------------------------------- the window
def test_the_segregation_window(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from lumacryst.builders.boundaries import grain_boundary
    from lumacryst.gui.segregation_window import SegregationDftDialog, SegregationWindow

    app = QApplication.instance() or QApplication([])
    copper = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = grain_boundary(copper, axis=(0, 0, 1), sigma=5, plane=(2, 1, 0), expand_times=1)[0]
    win = SegregationWindow()
    win.compute()
    assert "Open a grain-boundary cell" in win.summary.toPlainText()
    win.set_data(DataCollection(structure=Structure.from_ase(atoms)))
    win.compute()
    assert "Type the solute" in win.summary.toPlainText()
    win.solutes.setText("Ag")
    win.width_.setValue(1.8)
    win.compute()
    assert "distinct Cu sites" in win.summary.toPlainText()
    dialog = SegregationDftDialog(win)
    assert "Segregation" in dialog.windowTitle()
    assert dialog.vasp_settings().task == "relax_ions"
    written = win.write_inputs(tmp_path, dialog.vasp_settings(), dialog.job(), dialog.parallel())
    assert len(written) == len(win.scan.runs) and (tmp_path / "submit_all.sh").is_file()
    assert win.read_runs(tmp_path) is None and "clean_gb" in win.summary.toPlainText()
    win.calculator.setCurrentIndex(win.calculator.findData("emt"))
    result = win.compute_now()
    assert result is not None, win.summary.toPlainText()
    assert "a first look" in win.summary.toPlainText() and len(win.figure.axes) == 2
    assert win.save_table(tmp_path / "t.csv").read_text().startswith("solute,site")
    win.where.setText("middle")
    win.compute()
    assert "a height in Å" in win.summary.toPlainText()
    win.close()
    app.processEvents()
