"""Swap axes (B28), occupancy (B05), cell charge (B11), energy-strain elastic constants
(K01), CHILL+ (N04) and magnetic anisotropy (L04)."""

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.io import write

from lumacryst.analysis import anisotropy, chill
from lumacryst.analysis import elastic as el
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import (
    ResolveDisorder,
    SetOccupancy,
    Step,
    StepError,
    SwapAxes,
)


def data_of(atoms) -> DataCollection:
    return DataCollection(structure=Structure.from_ase(atoms))


# ------------------------------------------------------------------ swap axes
def test_swapping_axes_keeps_every_distance_and_the_cell_right_handed():
    atoms = bulk("Mg", "hcp", a=3.2, c=5.2) * (2, 2, 1)
    atoms.rattle(0.05, seed=1)
    before = atoms.get_all_distances(mic=True)
    for order in ((1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)):
        step = SwapAxes(order)
        out = step.apply(data_of(atoms)).structure.to_ase()
        assert np.allclose(out.get_all_distances(mic=True), before, atol=1e-10)
        assert np.linalg.det(out.cell.array) > 0
        assert out.get_volume() == pytest.approx(atoms.get_volume())
        assert step.is_mirror == (order in ((1, 0, 2), (0, 2, 1), (2, 1, 0)))
        assert ("mirror" in step.describe()) == step.is_mirror
        assert Step.from_dict(step.to_dict()) == step
    # x <- y, y <- x on plain coordinates
    out = SwapAxes((1, 0, 2)).apply(data_of(molecule("H2O"))).structure.to_ase()
    assert np.allclose(out.positions, molecule("H2O").positions[:, [1, 0, 2]])
    for bad in ((0, 1, 2), (0, 0, 1)):
        with pytest.raises(StepError):
            SwapAxes(bad).apply(data_of(atoms))


def test_a_swap_is_a_mirror_and_a_cyclic_change_is_not():
    """A chiral molecule becomes its other hand under a swap of two axes and stays
    itself under a cyclic change: told apart by the sign of a signed volume."""
    from ase import Atoms

    chiral = Atoms("CHFClBr", positions=[(0, 0, 0), (0.6, 0.6, 0.6), (-0.8, -0.8, 0.8),
                                         (1.0, -1.0, -1.0), (-1.1, 1.1, -1.1)])  # fmt: skip

    def hand(a):
        p = a.positions
        return np.sign(np.linalg.det(p[2:5] - p[1]))

    swapped = SwapAxes((1, 0, 2)).apply(data_of(chiral)).structure.to_ase()
    cycled = SwapAxes((1, 2, 0)).apply(data_of(chiral)).structure.to_ase()
    assert hand(swapped) == -hand(chiral)
    assert hand(cycled) == hand(chiral)


# ------------------------------------------------------------------ occupancy
def test_occupancy_is_set_resolved_and_cleared():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3)
    step = SetOccupancy(tuple(range(54)), (("Cu", 0.5), ("Au", 0.5)))
    out = step.apply(data_of(atoms))
    assert len(out.metadata["occupancy"]) == 54
    assert out.metadata["occupancy"]["0"] == {"Cu": 0.5, "Au": 0.5}
    assert Step.from_dict(step.to_dict()) == step
    ordered = ResolveDisorder(mode="random", seed=3).apply(out)
    symbols = ordered.structure.symbols
    assert 10 < symbols[:54].count("Au") < 44 and "occupancy" not in ordered.metadata
    assert set(symbols[54:]) == {"Cu"}
    # the majority element is the one drawn; a partly vacant site is kept as such
    partly = SetOccupancy((0,), (("Ni", 0.7),)).apply(data_of(atoms))
    assert partly.structure.symbols[0] == "Ni"
    assert partly.metadata["occupancy"]["0"] == {"Ni": 0.7}
    # one element at 1 makes the site ordinary again
    full = SetOccupancy((0,), (("Ni", 1.0),)).apply(partly)
    assert "occupancy" not in full.metadata and full.structure.symbols[0] == "Ni"
    for bad in ((("Xx", 0.5),), (("Cu", 0.7), ("Au", 0.6)), (("Cu", -0.1),), ()):
        with pytest.raises(StepError):
            SetOccupancy((0,), bad).apply(data_of(atoms))
    with pytest.raises(StepError):
        SetOccupancy((), (("Cu", 0.5),)).apply(data_of(atoms))


# ------------------------------------------------------------------ charged cells
def test_a_charged_cell_gets_nelect_from_the_potcars(tmp_path):
    from fake_potcars import make_library
    from lumacryst.io.potcar import PotcarLibrary
    from lumacryst.io.vasp_inputs import VaspSettings, element_order, prepare

    structure = Structure.from_ase(bulk("LiF", "rocksalt", a=4.03, cubic=True))
    library = PotcarLibrary(make_library(tmp_path))
    neutral = prepare(structure, VaspSettings(task="static", spin="off"), library)[0]
    assert not any(x.strip().startswith("NELECT") for x in neutral.incar.splitlines())
    order = element_order(neutral.structure.symbols)
    total = sum(p.zval * neutral.structure.symbols.count(el)
                for p, el in zip(neutral.potcars, order, strict=True))  # fmt: skip
    assert total > 0
    for charge in (1.0, -2.0):
        files = prepare(structure, VaspSettings(task="static", spin="off", charge=charge), library)[
            0
        ]
        line = next(x for x in files.incar.splitlines() if x.strip().startswith("NELECT"))
        assert float(line.split("=")[1].split()[0]) == pytest.approx(total - charge)
        assert any("finite-size correction" in n for n in files.notes)
    # without the POTCARs the number cannot be known, and the INCAR says what to set
    blind = prepare(structure, VaspSettings(task="static", spin="off", charge=1.0), None)[0]
    assert not any(x.strip().startswith("NELECT") for x in blind.incar.splitlines())
    assert "# NELECT" in blind.incar
    assert any("NELECT could not be worked out" in n for n in blind.notes)


# ------------------------------------------------------------------ elastic, by energy
def emt_run(atoms, strain):
    cell = atoms.copy()
    cell.set_cell(cell.cell[:] @ el.deformation_from_strain(strain).T, scale_atoms=True)
    cell.calc = EMT()
    return cell


def test_the_energy_route_gives_the_constants_of_the_stress_route():
    atoms = bulk("Cu", "fcc", a=3.5898, cubic=True)
    strains, energies = (
        [np.zeros((3, 3))],
        [emt_run(atoms, np.zeros((3, 3))).get_potential_energy()],
    )
    names = []
    for name, strain in el.energy_deformations():
        cell = emt_run(atoms, strain)
        strains.append(el.green_lagrange(atoms.cell[:], cell.cell[:]))
        energies.append(cell.get_potential_energy())
        names.append(name)
    assert len(names) == 84 and len(set(names)) == 84 and "xx+yz_+0.0100" in names
    by_energy = el.fit_energy(strains, energies, atoms.get_volume(), Structure.from_ase(atoms))
    pairs = []
    for f in el.deformations():
        cell = atoms.copy()
        cell.set_cell(cell.cell[:] @ f.T, scale_atoms=True)
        cell.calc = EMT()
        pairs.append(el.StrainStress(el.green_lagrange(atoms.cell[:], cell.cell[:]),
                                     cell.get_stress(voigt=False) * el.EV_A3_GPA))  # fmt: skip
    by_stress = el.fit(pairs, Structure.from_ase(atoms))
    for i, j in ((0, 0), (0, 1), (3, 3)):
        assert by_energy.c_sym[i, j] == pytest.approx(by_stress.c_sym[i, j], rel=0.01)
    assert by_energy.stable and by_energy.k_vrh == pytest.approx(by_stress.k_vrh, rel=0.01)
    # too few cells, and cells that never strain two components together
    with pytest.raises(ValueError, match="at least 28"):
        el.fit_energy(strains[:20], energies[:20], atoms.get_volume())
    single = [np.zeros((3, 3))] + [el.green_lagrange(np.eye(3), f) for f in el.deformations()]
    with pytest.raises(ValueError):
        el.fit_energy(single + single[1:8], np.zeros(len(single) + 7), 10.0)


def test_energy_route_inputs_and_runs(tmp_path):
    from lumacryst.io.elastic import ElasticReadError, deformed_structures, fit_energies, read_run

    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.5898, cubic=True))
    items = deformed_structures(structure, route="energy")
    assert len(items) == 84
    frames = [structure.to_ase()] + [s.to_ase() for _n, _e, s in items]
    for frame in frames:
        frame.calc = EMT()
        frame.get_potential_energy()
        frame.get_stress()
    path = tmp_path / "runs.extxyz"
    write(path, frames)
    runs = read_run(path)
    assert len(runs) == 85 and all(r.energy is not None for r in runs)
    result = fit_energies(runs, structure)
    assert result.c_sym[0, 0] == pytest.approx(173.0, abs=3.0)
    with pytest.raises(ElasticReadError):
        fit_energies(runs[:10], structure)
    with pytest.raises(ValueError):
        deformed_structures(structure, route="nonsense")


# ------------------------------------------------------------------ CHILL+
def ice(kind: str):
    if kind == "cubic":
        return bulk("O", "diamond", a=6.37, cubic=True) * (3, 3, 3)
    hexagonal = bulk("ZnS", "wurtzite", a=4.51, c=4.51 * np.sqrt(8 / 3)) * (4, 4, 3)
    hexagonal.set_chemical_symbols(["O"] * len(hexagonal))
    return hexagonal


@pytest.mark.parametrize(
    ("kind", "label"), [("cubic", "cubic ice"), ("hexagonal", "hexagonal ice")]
)
def test_chill_names_the_two_ices(kind, label):
    rng = np.random.default_rng(0)
    atoms = ice(kind)
    for sigma in (0.0, 0.1):
        shaken = atoms.copy()
        shaken.positions += rng.normal(0.0, sigma, shaken.positions.shape)
        codes = chill.chill_plus(shaken)
        assert (codes == chill.LABELS.index(label)).mean() > 0.97
    # the bonds of cubic ice are all staggered (c = -1); hexagonal has one eclipsed in four
    _members, _neighbours, c = chill.bond_correlations(atoms)
    assert np.allclose(np.sort(c, axis=1)[:, :3], -1.0, atol=1e-6)
    last = np.sort(c, axis=1)[:, 3]
    assert np.allclose(last, -1.0 if kind == "cubic" else -1 / 9, atol=1e-6)


def test_chill_looks_at_oxygen_and_refuses_too_little():
    from lumacryst.analysis import structure_id as sid

    atoms = ice("cubic")
    hydrogens = atoms.copy()
    hydrogens.set_chemical_symbols(["H"] * len(hydrogens))
    hydrogens.positions += 0.6
    water = atoms + hydrogens
    report = sid.identify(water, "chill")
    assert report.counts["cubic ice"] == len(atoms)
    assert set(report.codes[len(atoms) :]) == {0}
    # a model with no oxygen is classified atom by atom
    assert sid.identify(hydrogens, "chill").counts["cubic ice"] == len(atoms)
    with pytest.raises(sid.StructureIdError):
        sid.identify(molecule("H2O"), "chill")
    # a slab of ice has an interface that is not bulk ice
    slab = ice("hexagonal")
    slab.center(vacuum=8.0, axis=2)
    codes = chill.chill_plus(slab)
    assert 0 < (codes == 1).sum() < len(slab)


# ------------------------------------------------------------------ anisotropy
def test_anisotropy_of_a_uniaxial_model_and_its_units():
    k1 = 1.2e-3  # eV per cell, easy axis z
    axes = [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 0, 1)]
    runs = [(a, -50.0 + k1 * (1 - (np.array(a) / np.linalg.norm(a))[2] ** 2)) for a in axes]
    r = anisotropy.analyse(runs, n_atoms=4, n_magnetic=2, area=10.0)
    assert r.easy.axis == (0, 0, 1) and r.mae == pytest.approx(k1)
    assert r.k1 == pytest.approx(k1, rel=1e-9) and not r.notes
    text = r.summary()
    assert "1.2000 meV per cell" in text and "600.0 µeV per magnetic atom" in text
    # 1.2 meV over 10 Å² is 1.2e-3 * 16.0218 / 10 J/m²
    assert f"{1.2e-3 * 16.021766 / 10 * 1e3:.4f} mJ/m²" in text

    # a cubic form is not uniaxial about any one axis, and the report says so
    def cubic_energy(axis):
        x, y, z = np.array(axis) / np.linalg.norm(axis)
        return 1e-4 * (x * x * y * y + y * y * z * z + x * x * z * z)

    cubic = [(a, cubic_energy(a)) for a in ((0, 0, 1), (1, 1, 0), (1, 1, 1), (1, 2, 0))]
    assert any("not uniaxial" in n for n in anisotropy.analyse(cubic).notes)
    with pytest.raises(anisotropy.AnisotropyError):
        anisotropy.analyse(runs[:1])
    with pytest.raises(anisotropy.AnisotropyError):
        anisotropy.analyse([((0, 0, 1), -1.0), ((0, 0, -2), -1.0)])


def test_saxis_is_read_from_an_incar():
    assert anisotropy.saxis_of("LSORBIT = .TRUE.\nSAXIS = 1 1 0  # in plane") == (1.0, 1.0, 0.0)
    assert anisotropy.saxis_of("LSORBIT = .TRUE.") == (0.0, 0.0, 1.0)
    assert anisotropy.saxis_of("ISPIN = 2\n# SAXIS = 1 0 0") is None


# ------------------------------------------------------------------ the windows
@pytest.fixture(scope="module")
def window():
    import os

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


def test_tidy_up_swaps_axes_and_sets_occupancy(window, tmp_path):
    from lumacryst.gui.structure_dialogs import CleanDialog

    path = tmp_path / "mg.vasp"
    write(path, bulk("Mg", "hcp", a=3.2, c=5.2) * (2, 1, 1), format="vasp")
    window.open_file(path)
    dialog = CleanDialog(window)
    dialog.action.setCurrentIndex(dialog.action.findData("swap"))
    assert dialog.ok.isEnabled() and "mirror" in dialog.note.text()
    dialog.swap.setCurrentIndex(3)
    assert isinstance(dialog.step(), SwapAxes) and "mirror" not in dialog.note.text()
    assert window.apply_step(dialog.step())
    assert window.data.structure.cell[0][0] == pytest.approx(5.2)  # c is along x now

    dialog = CleanDialog(window)
    dialog.action.setCurrentIndex(dialog.action.findData("occupancy"))
    dialog.occupancy.setText("Mg 0.5 Al 0.3")
    assert not dialog.ok.isEnabled()  # nothing is selected
    window.set_selection([0, 1])
    dialog._update()
    assert dialog.ok.isEnabled()
    assert window.apply_step(dialog.step())
    assert window.data.metadata["occupancy"]["1"] == {"Mg": 0.5, "Al": 0.3}
    dialog.occupancy.setText("Mg 0.5 Al")
    assert not dialog.ok.isEnabled()


def test_chill_and_anisotropy_in_the_window(window, tmp_path, monkeypatch):
    path = tmp_path / "ice.extxyz"
    write(path, ice("cubic"))
    window.open_file(path)
    panel = window.structure_id_window("chill")
    assert panel.cutoff.value() == pytest.approx(3.5) and panel.identify()
    names = [panel.table.item(r, 2).text() for r in range(panel.table.rowCount())]
    row = names.index("cubic ice")
    assert int(panel.table.item(row, 3).text()) == 216
    panel.remove_step()

    from lumacryst.analysis.eos import EosPoint
    from lumacryst.io import eos as eos_io

    energies = {"z": -10.0, "x": -9.9990, "xy": -9.9990}
    for name, axis in (("z", "0 0 1"), ("x", "1 0 0"), ("xy", "1 1 0")):
        (tmp_path / "soc" / name).mkdir(parents=True)
        (tmp_path / "soc" / name / "INCAR").write_text(f"LSORBIT = .TRUE.\nSAXIS = {axis}\n")
    monkeypatch.setattr(eos_io, "read_path",
                        lambda folder: [EosPoint(20.0, energies[folder.name], 2)])  # fmt: skip
    w = window.show_anisotropy()
    w.add(tmp_path / "soc")
    assert w.folders.count() == 3 and w.result is not None
    assert w.result.easy.axis == (0.0, 0.0, 1.0)
    assert w.result.mae == pytest.approx(1e-3)
    assert "1.0000 meV per cell" in w.summary.toPlainText()
    w.close()
