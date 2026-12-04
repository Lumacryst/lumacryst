"""Trajectories (A05), playback through the pipeline (M01), RDF (M02) and MSD (M03)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read, write

from lumacryst.analysis.md import msd, msd_direct, msd_fft, rdf, unwrap
from lumacryst.io.readers import read_structure
from lumacryst.io.trajectory import TrajectoryError, TrajectoryReader, trajectory_format
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import Supercell


def frames(n=12, seed=0):
    base = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = base.copy()
        a.positions += rng.normal(0, 0.05, a.positions.shape)
        a.info["time"] = 2.0 * k
        out.append(a)
    return out


def lammps_dump(path: Path, images) -> Path:
    with open(path, "w") as f:
        for k, a in enumerate(images):
            f.write(f"ITEM: TIMESTEP\n{10 * k}\nITEM: NUMBER OF ATOMS\n{len(a)}\n"
                    "ITEM: BOX BOUNDS pp pp pp\n")  # fmt: skip
            for x in a.cell.lengths():
                f.write(f"0 {x}\n")
            f.write("ITEM: ATOMS id element x y z\n")
            for i, (s, p) in enumerate(zip(a.get_chemical_symbols(), a.positions, strict=True)):
                f.write(f"{i + 1} {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
    return path


def variable_xdatcar(path: Path, images) -> Path:
    """An XDATCAR as VASP writes it for variable-cell runs: a header before each frame."""
    with open(path, "w") as f:
        for k, a in enumerate(images):
            f.write("NaCl\n           1\n")
            for row in a.cell[:]:
                f.write(f"  {row[0]:12.6f}{row[1]:12.6f}{row[2]:12.6f}\n")
            symbols = a.get_chemical_symbols()
            order = list(dict.fromkeys(symbols))
            f.write("  " + "  ".join(order) + "\n  " +
                    "  ".join(str(symbols.count(s)) for s in order) + "\n")  # fmt: skip
            f.write(f"Direct configuration=     {k + 1}\n")
            idx = [i for s in order for i, x in enumerate(symbols) if x == s]
            for p in a.get_scaled_positions(wrap=False)[idx]:
                f.write(f"  {p[0]:.8f}  {p[1]:.8f}  {p[2]:.8f}\n")
    return path


@pytest.mark.parametrize("name", ["md.extxyz", "XDATCAR", "md.traj", "dump.lammpstrj"])
def test_reader_matches_ase(tmp_path, name):
    images = frames()
    path = tmp_path / name
    if name == "dump.lammpstrj":
        lammps_dump(path, images)
    else:
        write(path, images, format="vasp-xdatcar" if name == "XDATCAR" else None)
    reader = TrajectoryReader(path)
    fmt = {"dump.lammpstrj": "lammps-dump-text", "XDATCAR": "vasp-xdatcar"}.get(name)
    reference = read(path, index=":", format=fmt)  # some ASE installs do not guess these
    assert len(reader) == len(reference) == 12
    for k in (11, 0, 5, -1):  # random access, any order
        assert np.allclose(reader[k].positions, reference[k].positions, atol=1e-5)
        assert np.allclose(reader[k].cell[:], reference[k].cell[:], atol=1e-5)
        assert reader[k].get_chemical_symbols() == reference[k].get_chemical_symbols()
    pos, _cells, numbers = reader.positions(2, 10, 3)
    assert pos.shape == (3, 8, 3) and list(numbers) == [2, 5, 8]
    with pytest.raises(IndexError):
        reader[12]


def test_variable_cell_xdatcar(tmp_path):
    images = frames(5)
    for k, a in enumerate(images):
        a.set_cell(a.cell[:] * (1 + 0.02 * k), scale_atoms=True)
    reader = TrajectoryReader(variable_xdatcar(tmp_path / "XDATCAR", images))
    assert len(reader) == 5
    for k in (4, 1):
        assert np.allclose(reader[k].cell.lengths(), images[k].cell.lengths(), atol=1e-5)
        got = sorted(map(tuple, np.round(reader[k].positions, 4)))
        want = sorted(map(tuple, np.round(images[k].positions, 4)))
        assert np.allclose(got, want, atol=1e-4)


def test_formats_and_errors(tmp_path):
    assert trajectory_format(Path("XDATCAR.npt")) == "vasp-xdatcar"
    assert trajectory_format(Path("dump.prod")) == "lammps-dump-text"
    assert trajectory_format(Path("POSCAR")) is None
    bad = tmp_path / "cut.xyz"
    bad.write_text("3\ncomment\nH 0 0 0\n")
    with pytest.raises(TrajectoryError, match="cut short"):
        TrajectoryReader(bad)
    with pytest.raises(TrajectoryError):
        TrajectoryReader(tmp_path / "x.cif")


def test_read_structure_and_frames_through_the_pipeline(tmp_path):
    write(tmp_path / "md.extxyz", frames())
    data = read_structure(tmp_path / "md.extxyz")
    assert data.metadata["n_frames"] == 12 and data.metadata["timestep_fs"] == 2.0
    assert data.trajectory is not None and data.metadata["frame"] == 0
    write(tmp_path / "one.xyz", frames(1))
    assert read_structure(tmp_path / "one.xyz").trajectory is None  # a single frame
    doc = Document.open(tmp_path / "md.extxyz")
    assert doc.n_frames == 12
    doc.apply(Supercell((2, 1, 1)))
    data = doc.set_frame(7)
    assert len(data.structure) == 16 and data.metadata["frame"] == 7
    reference = read(tmp_path / "md.extxyz", index=7).repeat((2, 1, 1))
    assert np.allclose(data.structure.positions, reference.positions, atol=1e-6)
    doc.undo()  # undo keeps the frame
    assert len(doc.data.structure) == 8 and doc.data.metadata["frame"] == 7
    assert doc.set_frame(99).metadata["frame"] == 11  # clamped


def test_rdf_against_ase_and_sum_rule():
    from ase.geometry.rdf import get_rdf

    a = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(3)
    a.rattle(0.08, seed=3)
    res = rdf([a], rmax=7.0, nbins=140)
    assert np.allclose(res.g["total"], get_rdf(a, 7.0, 140)[0], atol=1e-10)
    assert np.allclose(res.g["Na-Cl"], get_rdf(a, 7.0, 140, elements=("Na", "Cl"))[0])
    c = 0.5
    total = c * c * (res.g["Na-Na"] + res.g["Cl-Cl"]) + 2 * c * c * res.g["Na-Cl"]
    assert np.allclose(total, res.g["total"])
    rp, _gp, _rm, n = res.first_shell("Na-Cl")
    assert rp == pytest.approx(2.82, abs=0.1) and n == pytest.approx(6.0, abs=0.01)
    big = rdf([bulk("Cu", "fcc", a=3.6, cubic=True)], rmax=4.0, nbins=400)  # r_max > L/2
    assert np.interp(2.6, big.r, big.coordination["total"]) == pytest.approx(12)
    with pytest.raises(ValueError, match="periodic"):
        rdf([_molecule()])
    with pytest.raises(ValueError, match="no Fe"):
        rdf([a], pairs=[("Fe", "Na")])


def _molecule():
    from ase.build import molecule

    return molecule("H2O")


def test_msd_algorithms():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 5, 3)).cumsum(axis=0)
    assert np.allclose(msd_fft(x), msd_direct(x), rtol=1e-9, atol=1e-8)
    # ballistic: MSD = v² t² exactly, through many periodic crossings
    v = np.array([0.7, -0.2, 0.1])
    t = np.arange(100)
    traj = (t[:, None] * v)[:, None, :] + np.zeros((1, 2, 3))
    cells = np.tile(np.eye(3) * 3.0, (100, 1, 1))
    u = unwrap(traj % 3.0, cells)
    assert np.allclose(u - u[0], traj - traj[0])
    res = msd(u, 1000.0, {"all": np.arange(2)}, remove_drift=False)
    assert np.allclose(res.msd["all"], (v @ v) * t**2)
    # drift removal: a uniform drift does not change D
    steps = rng.normal(0, 0.05, size=(400, 300, 3))
    walk = steps.cumsum(axis=0)
    drifted = walk + (np.arange(400) * 0.03)[:, None, None]
    d0 = msd(walk, 1.0, {"a": np.arange(300)}).diffusion["a"].d
    d1 = msd(drifted, 1.0, {"a": np.arange(300)}).diffusion["a"].d
    assert d1 == pytest.approx(d0, rel=1e-6)
    assert msd(drifted, 1.0, {"a": np.arange(300)}, remove_drift=False).diffusion["a"].d > 2 * d0
    with pytest.raises(ValueError, match="4 frames"):
        msd(walk[:3], 1.0, {"a": np.arange(3)})
    with pytest.raises(ValueError, match="dims"):
        msd(walk, 1.0, {"a": np.arange(3)}, dims="w")


def test_brownian_diffusion_coefficient():
    rng = np.random.default_rng(0)
    d_true, dt = 0.5, 2.0  # Å²/ps, fs
    walk = rng.normal(0, np.sqrt(2 * d_true * dt / 1000), size=(1500, 1500, 3)).cumsum(axis=0)
    res = msd(walk, dt, {"all": np.arange(1500)})
    dif = res.diffusion["all"]
    assert dif.d == pytest.approx(d_true, rel=0.04)
    assert dif.cm2_s == pytest.approx(dif.d * 1e-4)
    assert "D fitted" in res.text and res.fit_window[0] < res.fit_window[1]


# ------------------------------------------- fast indexing and parsing (item 6)
def test_index_is_fast_and_exact(tmp_path):
    """Frames are found by scanning line breaks in blocks, not line by line."""
    import time

    from ase import Atoms
    from ase.io import read as ase_read
    from ase.io import write as ase_write

    from lumacryst.io.trajectory import TrajectoryReader

    rng = np.random.default_rng(4)
    frames = [Atoms("Cu300", positions=rng.random((300, 3)) * 20, cell=[20] * 3, pbc=True)
              for _ in range(60)]  # fmt: skip
    path = tmp_path / "many.xyz"
    ase_write(path, frames, format="extxyz")

    start = time.perf_counter()
    reader = TrajectoryReader(path)
    elapsed = time.perf_counter() - start
    assert len(reader) == 60
    assert elapsed < 2.0  # a readline loop over this file took far longer
    # every frame matches what ASE reads sequentially
    for k in (0, 1, 30, 59):
        ours, theirs = reader[k], ase_read(path, index=k, format="extxyz")
        assert ours.get_chemical_symbols() == theirs.get_chemical_symbols()
        assert np.allclose(ours.positions, theirs.positions, atol=1e-10)
        assert np.allclose(ours.cell.array, theirs.cell.array, atol=1e-12)

    # progress is reported while indexing, and raising from it stops the read
    seen = []
    TrajectoryReader(path, progress=lambda done, total: seen.append((done, total)))
    assert seen and seen[-1][0] == seen[-1][1] == path.stat().st_size

    class Stop(Exception):
        pass

    def stop(_done, _total):
        raise Stop

    with pytest.raises(Stop):
        TrajectoryReader(path, progress=stop)


def test_fast_xyz_parser_matches_ase(tmp_path):
    from ase.build import bulk, molecule
    from ase.io import read as ase_read
    from ase.io import write as ase_write

    from lumacryst.io.trajectory import _fast_xyz_frame

    crystal = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    crystal.set_initial_charges(np.linspace(-1, 1, len(crystal)))
    crystal.set_tags(np.arange(len(crystal)) % 3)
    crystal.info["time"] = 12.5
    water = molecule("H2O")
    plate = bulk("Si", "diamond", a=5.43)
    plate.pbc = (True, True, False)

    for name, atoms in (("crystal", crystal), ("water", water), ("plate", plate)):
        path = tmp_path / f"{name}.xyz"
        ase_write(path, atoms, format="extxyz")
        theirs = ase_read(path, index=0, format="extxyz")
        ours = _fast_xyz_frame(path.read_bytes())
        assert ours is not None, name
        assert ours.get_chemical_symbols() == theirs.get_chemical_symbols()
        assert np.allclose(ours.positions, theirs.positions, atol=1e-10)
        assert np.allclose(ours.cell.array, theirs.cell.array, atol=1e-12)
        assert tuple(ours.pbc) == tuple(theirs.pbc)
        for key in ("initial_charges", "tags"):
            if key in theirs.arrays:
                assert np.allclose(ours.arrays[key], theirs.arrays[key]), (name, key)
    assert _fast_xyz_frame(path.read_bytes()).info.get("time", None) is None  # plate has none
    with_time = _fast_xyz_frame((tmp_path / "crystal.xyz").read_bytes())
    assert with_time.info["time"] == pytest.approx(12.5)

    # anything the fast path does not understand falls back to ASE
    odd = tmp_path / "odd.xyz"
    odd.write_text("2\nProperties=species:S:1:pos:R:3:label:S:1\nCu 0 0 0 a\nCu 1 1 1 b\n")
    assert _fast_xyz_frame(odd.read_bytes()) is None
    assert _fast_xyz_frame(b"not a frame") is None
    short = tmp_path / "short.xyz"
    short.write_text("3\ncomment\nCu 0 0 0\nCu 1 1 1\n")
    assert _fast_xyz_frame(short.read_bytes()) is None


def test_bonds_are_skipped_for_very_large_structures(tmp_path, monkeypatch):
    """A huge frame opens at once; bonds would take seconds and freeze the window."""
    from ase import Atoms
    from ase.io import write as ase_write

    from lumacryst.analysis.bonding import detect_bonds, too_many_for_bonds
    from lumacryst.core.data import Structure
    from lumacryst.io.readers import read_structure

    rng = np.random.default_rng(5)
    n = 400
    atoms = Atoms(f"H{n}", positions=rng.random((n, 3)) * 12, cell=[12] * 3, pbc=True)
    path = tmp_path / "many_atoms.xyz"
    ase_write(path, atoms, format="extxyz")
    monkeypatch.setattr("lumacryst.analysis.bonding.bond_limit", lambda: 100)

    structure = Structure.from_ase(atoms)
    assert too_many_for_bonds(structure)
    assert len(detect_bonds(structure)) == 0  # not above the limit
    assert len(detect_bonds(structure, max_atoms=None)) > 0  # unless asked for
    assert not too_many_for_bonds(structure, max_atoms=0)  # 0 = no limit

    data = read_structure(path)
    assert len(data.bonds or []) == 0
    assert "bonds were not worked out" in data.metadata["warning"]
    assert "100" in data.metadata["warning"]
