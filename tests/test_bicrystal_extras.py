"""R36: bicrystals fitted to a coincidence, with two different crystals, and boundary
energies read from run folders; and the run-energy reader they use."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write
from ase.neighborlist import neighbor_list

from lumacryst.builders.polycrystal import bicrystal, bicrystal_plan, common_period
from lumacryst.io import run_energy as re_

SIGMA5 = 2 * np.degrees(np.arctan(1 / 3))  # 36.87° about [0 0 1]


def _coordination_away_from_boundaries(atoms, normal: int = 0, margin: float = 3.0):
    """Neighbour counts of the atoms more than ``margin`` Å from both boundaries."""
    x = atoms.positions[:, normal]
    side = atoms.cell[normal][normal]
    far = (np.abs(x - side / 2) > margin) & (x > margin) & (x < side - margin)
    counts = np.bincount(neighbor_list("i", atoms, 2.9), minlength=len(atoms))
    return counts[far]


def test_common_period():
    assert common_period([2.0, 3.0]) == pytest.approx(6.0)
    assert common_period([3.61, 3.61]) == pytest.approx(3.61)
    assert common_period([1.0, np.sqrt(2)], longest=20) == 0.0


def test_a_sigma5_bicrystal_fitted_to_the_coincidence_has_no_seams():
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    fitted, report = bicrystal(cu, box=(40, 20, 10), angle=SIGMA5, coincident=True)
    period = 3.61 * np.sqrt(10)
    assert report.box[1] == pytest.approx(2 * period, abs=1e-6)
    assert report.warnings == []
    assert set(_coordination_away_from_boundaries(fitted)) == {12}  # no seam at the y faces
    plain, report = bicrystal(cu, box=(40, 20, 10), angle=SIGMA5)
    assert report.box[1] == 20.0 and any("seam" in w for w in report.warnings)
    assert set(_coordination_away_from_boundaries(plain)) != {12}
    assert bicrystal_plan(cu, box=(40, 20, 10), angle=SIGMA5, coincident=True).sides[1] == (
        pytest.approx(2 * period)
    )


def test_a_general_angle_has_no_coincidence_and_says_so():
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    _atoms, report = bicrystal(cu, box=(40, 20, 10), angle=20.0, coincident=True)
    assert report.box[1] == 20.0
    assert any("not a coincidence angle" in w for w in report.warnings)


def test_a_twist_boundary_is_fitted_in_both_directions_of_its_plane():
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    _atoms, report = bicrystal(cu, box=(20, 20, 30), normal="z", axis="z", angle=SIGMA5,
                               coincident=True)  # fmt: skip
    period = 3.61 * np.sqrt(10) / 2  # the {001} twist repeats over half of it in fcc
    for side in report.box[:2]:
        assert side / period == pytest.approx(round(side / period), abs=1e-6)
    assert report.warnings == []


def test_two_different_crystals_fill_one_grain_each():
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    ni = bulk("Ni", "fcc", 3.524, cubic=True)
    atoms, report = bicrystal(cu, box=(40, 20, 20), angle=0.0, second=ni, merge=0.001)
    grain = atoms.get_array("grain")
    symbols = np.array(atoms.get_chemical_symbols())
    assert set(symbols[grain == 0]) == {"Cu"} and set(symbols[grain == 1]) == {"Ni"}
    # each grain on its own lattice: the nearest neighbours deep inside it
    i, d = neighbor_list("id", atoms, 3.0)
    for k, a in ((0, 3.61), (1, 3.524)):
        centre = np.array([10.0 if k == 0 else 30.0, 10.0, 10.0])  # far from every face
        mine = np.flatnonzero(grain == k)
        deep = mine[np.argmin(np.linalg.norm(atoms.positions[mine] - centre, axis=1))]
        assert np.min(d[i == deep]) == pytest.approx(a / np.sqrt(2), abs=1e-6)
    assert report.per_grain[0] > 0 and report.per_grain[1] > 0


def test_the_step_keeps_the_second_crystal():
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import BuildBicrystal, Step

    ni = bulk("Ni", "fcc", 3.524, cubic=True)
    step = BuildBicrystal(box=(30.0, 15.0, 15.0), angle=0.0, second_symbols=tuple(ni.symbols),
                          second_positions=tuple(map(tuple, ni.positions)),
                          second_cell=tuple(map(tuple, ni.cell[:])), second_name="Ni")  # fmt: skip
    assert Step.from_dict(step.to_dict()) == step
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", 3.61, cubic=True)))
    out = step.apply(data).structure
    assert {"Cu", "Ni"} <= set(out.symbols)
    assert "second grain Ni" in step.describe()
    assert any("second=second" in line for line in step.python())


def _run(folder, atoms, energy, kind="oszicar"):
    folder.mkdir(parents=True)
    write(folder / "POSCAR", atoms, format="vasp")
    if kind == "oszicar":
        (folder / "OSZICAR").write_text(
            "       N       E                     dE             d eps       ncg     rms\n"
            f"   1 F= {energy + 0.1:.8E} E0= {energy + 0.05:.8E}  d E =-0.1\n"
            f"   2 F= {energy:.8E} E0= {energy:.8E}  d E =-0.1\n"
        )
    else:
        (folder / "log.lammps").write_text(
            "Step PotEng KinEng\n0 -1.0 0.0\n10 " + f"{energy:.6f}" + " 0.0\n"
            f"Loop time of 0.1 on 1 procs for 10 steps with {len(atoms)} atoms\n"
        )


def test_final_energies_from_vasp_and_lammps_folders(tmp_path):
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    _run(tmp_path / "a", cu, -14.5)
    _run(tmp_path / "b", cu * (2, 1, 1), -29.0, kind="lammps")
    (tmp_path / "c").mkdir()
    runs, notes = re_.read_folders(tmp_path)
    assert runs["a"].energy == pytest.approx(-14.5) and runs["a"].atoms == 4
    assert runs["b"].energy == pytest.approx(-29.0) and runs["b"].atoms == 8
    assert len(notes) == 1 and "c:" in notes[0]
    with pytest.raises(re_.RunEnergyError):
        re_.final_energy(tmp_path / "c")


def test_boundary_energy_from_run_folders(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.energetics_windows import BoundaryEnergyWindow

    QApplication.instance() or QApplication([])
    cu = bulk("Cu", "fcc", 3.61, cubic=True)
    cell, _ = bicrystal(cu, box=(20, 10.83, 10.83), angle=SIGMA5, coincident=True)
    e_bulk = -3.5
    for k, extra in enumerate((1.0, 0.6, 0.8)):
        _run(tmp_path / f"shift_{k}", cell, len(cell) * e_bulk + extra)
    window = BoundaryEnergyWindow()
    window.bulk.setText(str(e_bulk))
    result = window.read_runs(tmp_path)
    area = cell.cell[1][1] * cell.cell[2][2]  # the boundary is normal to x
    assert window.area.value() == pytest.approx(area, rel=1e-4)
    assert result.lowest == 1  # shift_1
    best = 0.6 / (2 * area) * 16.021766208
    assert min(result.gamma) * 16.021766208 == pytest.approx(best, rel=1e-3)
    window.close()
    window.deleteLater()


# ======================================================================== R25
def _stepped():
    from lumacryst.builders.stepped import build_stepped, stepped_miller

    return build_stepped("Pt", stepped_miller("111x100", 4), thickness=8, repeat=(3, 1))


def test_step_paths_put_the_adatom_at_a_bond_length_from_its_site():
    from lumacryst.builders import step_paths as sp

    slab = _stepped()
    pairs, found = sp.end_points(slab)
    assert set(pairs) == set(sp.PATHS)
    nn = 3.92 / np.sqrt(2)
    for name, (start, end) in pairs.items():
        assert len(start) == len(end) == len(slab) + 1
        assert sorted(start.get_chemical_symbols()) == sorted(end.get_chemical_symbols())
        for atoms in (start, end):
            closest = atoms.get_distances(len(atoms) - 1, range(len(slab)), mic=True).min()
            if name != "descent_exchange" or atoms is start:
                assert closest == pytest.approx(nn, rel=0.05), name
    assert found.step_height == pytest.approx(3.92 / np.sqrt(3), abs=0.01)  # one (111) layer
    assert not found.notes
    start, end = pairs["descent_exchange"]
    pushed = found.edge_atom
    assert np.allclose(end.positions[-1], slab.positions[pushed])  # the adatom takes its place


def test_step_paths_inputs_and_runs(tmp_path):
    from lumacryst.builders import step_paths as sp

    paths = sp.build_paths(_stepped(), images=3)
    written = sp.write_paths(paths, tmp_path, fixed_below=8.0)
    assert sorted(p.name for p in written) == sorted(sp.PATHS)
    folders = sorted(p.name for p in (tmp_path / "terrace_hop").iterdir() if p.is_dir())
    assert folders == ["00", "01", "02", "03", "04"]
    # a finished band: energies rise to a top and come down
    for name, top in (("terrace_hop", 0.1), ("descent_hop", 0.4), ("descent_exchange", 0.3)):
        for k, extra in enumerate((0.0, top / 2, top, top / 2, 0.02)):
            image = tmp_path / name / f"{k:02d}"
            (image / "OSZICAR").write_text(f"   1 F= {-100 + extra:.6E} E0= {-100 + extra:.6E}\n")
    result = sp.read_runs(tmp_path)
    assert result.barriers["descent_hop"] == pytest.approx(0.4)
    assert result.schwoebel == pytest.approx(0.2)
    assert "Ehrlich-Schwoebel barrier +0.200 eV (descent by exchange)" in result.summary()


def test_step_paths_quick_estimate_with_emt():
    from lumacryst.builders import step_paths as sp

    paths = sp.build_paths(_stepped(), images=3)
    result = sp.estimate(paths, "emt")
    assert set(result.barriers) == set(sp.PATHS)
    assert all(0 < b < 2 for b in result.barriers.values())
    assert result.barriers["descent_hop"] > result.barriers["terrace_hop"]


def test_step_paths_warn_of_a_short_period():
    from lumacryst.builders import step_paths as sp
    from lumacryst.builders.stepped import build_stepped, stepped_miller

    row = build_stepped("Pt", stepped_miller("111x100", 4), thickness=8, repeat=(1, 3))
    assert any("periodic image" in note for note in sp.find_step_sites(row).notes)


def test_wide_terrace_foot_atoms_are_sites():
    from lumacryst.builders import step_paths as sp
    from lumacryst.builders.adsorption import find_sites
    from lumacryst.builders.stepped import build_stepped, stepped_miller
    from lumacryst.core.data import Structure

    for family, foot in (("111x100", 10), ("111x111", 11)):
        slab = build_stepped("Pt", stepped_miller(family, 8), thickness=8, repeat=(3, 1))
        cn, _ = sp._coordination(slab)
        exposed = {a for s in find_sites(Structure.from_ase(slab)) for a in s.atoms}
        assert (cn[sorted(exposed)] == foot).sum() == 3, family


def test_step_paths_refuse_a_flat_slab():
    from ase.build import fcc111

    from lumacryst.builders import step_paths as sp

    with pytest.raises(sp.StepPathError, match="one kind of atom"):
        sp.find_step_sites(fcc111("Pt", (3, 3, 4), vacuum=8.0))


def test_a_noisy_flat_slab_exposes_its_top_layer_only():
    from ase.build import hcp0001

    from lumacryst.builders.adsorption import find_sites
    from lumacryst.core.data import Structure

    slab = hcp0001("Ru", (4, 4, 4), vacuum=9.0)
    rng = np.random.default_rng(3)
    slab.positions += rng.normal(0, 0.06, slab.positions.shape)
    exposed = {a for s in find_sites(Structure.from_ase(slab)) for a in s.atoms}
    z = slab.positions[:, 2]
    assert len(exposed) == 16 and all(z[a] > z.max() - 1.0 for a in exposed)
