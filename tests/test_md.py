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
    assert elapsed < 2.0  # the readline loop it replaces was several times slower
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


def _assert_same_frame(ours, theirs, label=""):
    """Every part of a frame ASE would have given us, to the bit."""
    assert ours.get_chemical_symbols() == theirs.get_chemical_symbols(), label
    assert np.array_equal(ours.positions, theirs.positions), label
    assert np.array_equal(ours.cell.array, theirs.cell.array), label
    assert tuple(ours.pbc) == tuple(theirs.pbc), label
    assert set(ours.arrays) == set(theirs.arrays), label
    for key, mine in ours.arrays.items():
        yours = theirs.arrays[key]
        assert mine.dtype.kind == yours.dtype.kind, (label, key, mine.dtype, yours.dtype)
        if mine.dtype.kind in "OU":
            assert [str(v) for v in mine.ravel()] == [str(v) for v in yours.ravel()]
        else:
            assert np.array_equal(mine, yours), (label, key)
    assert set(ours.info) == set(theirs.info), label
    for key, mine in ours.info.items():
        assert np.array_equal(np.asarray(mine), np.asarray(theirs.info[key])), (label, key)
    mine = ours.calc.results if ours.calc is not None else {}
    yours = theirs.calc.results if theirs.calc is not None else {}
    assert set(mine) == set(yours), label
    for key in mine:
        assert np.array_equal(mine[key], yours[key]), (label, key)
    assert [repr(c) for c in ours.constraints] == [repr(c) for c in theirs.constraints], label


def _hpc_frames():
    """Frames of the kind a run on a cluster writes, as (label, Atoms) pairs."""
    from ase import Atoms
    from ase.build import bulk, fcc111, molecule
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms, FixCartesian

    rng = np.random.default_rng(4)
    out = []

    crystal = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (2, 2, 2)
    crystal.set_initial_charges(np.linspace(-1, 1, len(crystal)))
    crystal.set_tags(np.arange(len(crystal)) % 3)
    crystal.info["time"] = 12.5
    out.append(("crystal", crystal))
    out.append(("water", molecule("H2O")))

    plate = bulk("Si", "diamond", a=5.43)
    plate.pbc = (True, True, False)
    out.append(("plate", plate))

    # an ionic relaxation step: energy, forces and stress on a calculator
    relaxed = bulk("Ti", "hcp", a=2.95, c=4.68) * (2, 2, 1)
    relaxed.calc = SinglePointCalculator(relaxed, energy=-123.456,
                                         forces=rng.normal(size=(len(relaxed), 3)),
                                         stress=rng.normal(size=6))  # fmt: skip
    out.append(("relaxation step", relaxed))

    # a slab with its bottom layers held, as ASE writes constraints (move_mask)
    slab = fcc111("Pt", size=(2, 2, 4), vacuum=8.0)
    slab.info.pop("adsorbate_info", None)  # ASE cannot write it and says so
    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab.calc = SinglePointCalculator(slab, energy=-50.0, forces=np.zeros((len(slab), 3)))
    out.append(("slab, fixed layers", slab))

    sideways = slab.copy()
    sideways.set_constraint([FixCartesian(0, mask=(1, 0, 1))])
    out.append(("slab, one atom in a plane", sideways))

    # a training set: per-atom energies, and the columns LAMMPS dumps carry
    dataset = bulk("Cu") * (2, 2, 2)
    dataset.set_array("energies", np.linspace(-1, -2, len(dataset)))
    dataset.set_array("id", np.arange(1, len(dataset) + 1))
    dataset.set_array("type", np.ones(len(dataset), int))
    dataset.set_array("label", np.array([f"A{k}" for k in range(len(dataset))], dtype=object))
    dataset.set_momenta(rng.normal(size=(len(dataset), 3)))
    dataset.set_masses(dataset.get_masses() * 1.01)
    dataset.set_initial_magnetic_moments(rng.normal(size=len(dataset)))
    out.append(("training set", dataset))

    wide = Atoms("CO", positions=[[1000.5, -2000.25, 0.0], [0.0, 0.0, 1.1]],
                 cell=[4000, 4000, 12], pbc=[True, False, True])  # fmt: skip
    out.append(("mixed pbc, wide coordinates", wide))
    return out


def test_fast_xyz_parser_matches_ase(tmp_path):
    """A frame read by the fast path is the frame ASE would have read, to the bit.

    The columns an HPC run writes — forces, per-atom energies, LAMMPS ids, the
    move_mask of a constrained slab — go through the fast path, and what they carry
    (a calculator, an array, a constraint) lands where ASE puts it.
    """
    from ase.io import read as ase_read
    from ase.io import write as ase_write

    from lumacryst.io.trajectory import _fast_xyz_frame

    for label, atoms in _hpc_frames():
        path = tmp_path / f"{label.replace(' ', '_').replace(',', '')}.xyz"
        ase_write(path, atoms, format="extxyz")
        block = path.read_bytes()
        ours = _fast_xyz_frame(block)
        assert ours is not None, f"{label} fell back to ASE"
        _assert_same_frame(ours, ase_read(path, index=0, format="extxyz"), label)

    # the parts of a frame that used to be dropped on the way through
    step = tmp_path / "relaxation_step.xyz"
    assert _fast_xyz_frame(step.read_bytes()).get_potential_energy() == pytest.approx(-123.456)
    assert _fast_xyz_frame(step.read_bytes()).get_forces().shape == (8, 3)
    held = _fast_xyz_frame((tmp_path / "slab_fixed_layers.xyz").read_bytes())
    assert sorted(held.constraints[0].get_indices()) == [0, 1, 2, 3]
    assert _fast_xyz_frame((tmp_path / "crystal.xyz").read_bytes()).info["time"] == 12.5
    assert "time" not in _fast_xyz_frame((tmp_path / "plate.xyz").read_bytes()).info


def test_fast_xyz_parser_reads_aligned_columns(tmp_path):
    """Columns that line up are read as columns; anything else still reads correctly."""

    from lumacryst.io.trajectory import _aligned_table, _fast_xyz_frame

    head = ('2\nLattice="6.0 0.0 0.0 0.0 6.0 0.0 0.0 0.0 6.0" '
            'Properties=species:S:1:pos:R:3 pbc="T T T"\n')  # fmt: skip
    aligned = head + (
        "Si      1.00000000     -2.00000000      3.50000000\n"
        "Si      1.50000000      0.25000000      4.00000000\n"
    )
    columns = [("symbols", "S", 1), ("positions", "R", 3)]
    body = aligned.encode().split(b"\n", 2)[2]
    assert _aligned_table(body, 2, columns) is not None
    frame = _fast_xyz_frame(aligned.encode())
    assert np.array_equal(frame.positions[:, 1], [-2.0, 0.25])

    # the generic path: ragged widths, exponents, a decimal point that moves
    for body_text in (
        "Si 1.0 -2.0 3.5\nSi 1.5 0.25 4.0\n",
        "Si 1.0e0 -2.0e0 3.5e0\nSi 1.5e0 2.5e-1 4.0e0\n",
    ):
        text = head + body_text
        raw = text.encode().split(b"\n", 2)[2]
        assert _aligned_table(raw, 2, columns) is None  # does not line up
        frame = _fast_xyz_frame(text.encode())
        assert frame is not None
        assert np.array_equal(frame.positions, [[1.0, -2.0, 3.5], [1.5, 0.25, 4.0]])


def test_fast_xyz_parser_leaves_the_unusual_to_ase(tmp_path):
    """Anything the specification does not describe is read by ASE, as before."""
    from lumacryst.io.trajectory import _fast_xyz_frame

    head = "2\nProperties=species:S:1:pos:R:3\n"
    odd = {
        "not a frame": b"not a frame",
        "cut short": b"3\ncomment\nCu 0 0 0\nCu 1 1 1\n",
        "a blank line in the table": (head + "Cu 0 0 0\n\nCu 1 1 1\n").encode(),
        "a decimal comma": (head + "Cu 0,5 0 0\nCu 1 1 1\n").encode(),
        "a sign after a digit": (head + "Cu 1-5 0 0\nCu 1 1 1\n").encode(),
        "two decimal points": (head + "Cu 1.0.5 0 0\nCu 1 1 1\n").encode(),
        "text where a number belongs": (head + "Cu x 0 0\nCu 1 1 1\n").encode(),
        "an unknown column kind": (
            b"2\nProperties=species:S:1:pos:R:3:flag:Q:1\nCu 0 0 0 1\nCu 1 1 1 0\n"
        ),
        "an element that is not one": (head + "Xx 0 0 0\nCu 1 1 1\n").encode(),
        "an atom count that is not one": b"two\ncomment\nCu 0 0 0\nCu 1 1 1\n",
    }
    for label, block in odd.items():
        assert _fast_xyz_frame(block) is None, label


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


def test_compressed_trajectories_keep_their_frames(tmp_path, monkeypatch):
    """A trajectory copied off a cluster is usually compressed (A05).

    The frame index is byte offsets, which a compressed stream cannot seek to, so the
    file is unpacked once and the copy is deleted with the reader.
    """
    import bz2
    import gc
    import glob
    import gzip
    import lzma
    import tempfile

    from ase.build import bulk
    from ase.io import write as ase_write

    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.io.trajectory import (
        TrajectoryReader,
        TrajectoryTooLarge,
        trajectory_format,
    )

    frames = []
    for k in range(5):
        atoms = bulk("Cu", cubic=True) * (2, 2, 2)
        atoms.positions += 0.01 * k
        frames.append(atoms)
    plain = tmp_path / "md.extxyz"
    ase_write(plain, frames, format="extxyz")
    raw = plain.read_bytes()
    left_behind = len(glob.glob(f"{tempfile.gettempdir()}/lumacryst-*"))

    for suffix, pack in ((".gz", gzip.compress), (".bz2", bz2.compress), (".xz", lzma.compress)):
        path = tmp_path / f"md.extxyz{suffix}"
        path.write_bytes(pack(raw))
        assert trajectory_format(path) == "extxyz", suffix

        seen: list[tuple[int, int]] = []

        def note(done: int, total: int, into: list = seen) -> None:
            into.append((done, total))

        reader = TrajectoryReader(path, progress=note)
        assert len(reader) == 5, suffix
        assert seen, suffix
        copy = reader.source
        assert copy != path and copy.is_file()
        for k in (0, 3, 4):
            assert np.allclose(reader[k].positions, frames[k].positions), (suffix, k)

        data = read_structure(path)
        assert data.metadata["n_frames"] == 5
        assert len(data.trajectory) == 5
        del data  # the copy lives as long as the reader that unpacked it
        gc.collect()

        reader.close()
        assert not copy.exists(), suffix
        assert len(glob.glob(f"{tempfile.gettempdir()}/lumacryst-*")) == left_behind, suffix

    # unpacking what would not fit is refused, and reading it whole is not attempted
    monkeypatch.setattr("lumacryst.io.trajectory.decompress_limit", lambda: 1000)
    packed = tmp_path / "md.extxyz.gz"
    with pytest.raises(TrajectoryTooLarge):
        TrajectoryReader(packed)
    with pytest.raises(ReadError, match="unpacks to more than"):
        read_structure(packed)
    assert len(glob.glob(f"{tempfile.gettempdir()}/lumacryst-*")) == left_behind

    # which compressed files are trajectories at all
    assert trajectory_format(tmp_path / "XDATCAR.gz") == "vasp-xdatcar"
    assert trajectory_format(tmp_path / "dump.lammpstrj.bz2") == "lammps-dump-text"
    assert trajectory_format(tmp_path / "one.cif.gz") is None
    assert trajectory_format(tmp_path / "run.traj.gz") is None  # ASE cannot open one


def test_bond_length_and_angle_distributions():
    """M06: the numbers a structure's geometry is known to give."""
    from ase.build import bulk, molecule

    from lumacryst.analysis.distributions import DistributionError, angles, lengths
    from lumacryst.core.data import Structure

    silicon = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    by_length = lengths(silicon)
    assert by_length.total.n == 16
    assert by_length.total.mean == pytest.approx(5.43 * np.sqrt(3) / 4, abs=1e-9)
    assert by_length.total.spread == pytest.approx(0.0, abs=1e-9)
    assert [s.label for s in by_length.series] == ["Si–Si"]
    assert "bond lengths" in by_length.text()

    by_angle = angles(silicon)
    assert by_angle.total.mean == pytest.approx(109.4712, abs=1e-3)  # tetrahedral
    assert by_angle.total.n == 48  # eight atoms, four bonds each, six angles each
    assert [s.label for s in by_angle.series] == ["Si–Si–Si"]

    water = angles(Structure.from_ase(molecule("H2O")))
    assert water.total.n == 1
    assert water.total.mean == pytest.approx(104.0, abs=0.5)
    assert water.series[0].label == "H–O–H"

    # rocksalt: every angle is 90° or 180°, and the middle atom names the group
    salt = angles(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    assert {s.label for s in salt.series} == {"Cl–Na–Cl", "Na–Cl–Na"}
    assert set(np.round(np.unique(salt.total.values), 3)) == {90.0, 180.0}
    assert salt.total.n == 8 * 15  # six bonds on each of eight atoms

    # a lone atom has nothing to measure, and says so rather than returning nothing
    from ase import Atoms

    alone = Structure.from_ase(Atoms("Cu", positions=[[0, 0, 0]], cell=[20] * 3, pbc=True))
    with pytest.raises(DistributionError):
        angles(alone)


def test_distributions_over_a_trajectory(tmp_path):
    """Frames are counted together: the distribution is over the whole run."""
    from ase.build import bulk
    from ase.io import write as ase_write

    from lumacryst.analysis.distributions import angles, lengths
    from lumacryst.core.data import Structure
    from lumacryst.io.trajectory import TrajectoryReader

    rng = np.random.default_rng(7)
    base = bulk("Si", "diamond", a=5.43, cubic=True)
    frames = []
    for _ in range(5):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        frames.append(atoms)
    path = tmp_path / "jitter.extxyz"
    ase_write(path, frames, format="extxyz")
    reader = TrajectoryReader(path)
    structures = [Structure.from_ase(reader[k]) for k in range(len(reader))]

    over_all = lengths(structures)
    assert over_all.frames == 5
    assert over_all.total.n == 5 * lengths(structures[0]).total.n
    assert over_all.total.spread > 0  # the jitter shows up as a width
    assert over_all.total.mean == pytest.approx(5.43 * np.sqrt(3) / 4, abs=0.02)

    spread_of_angles = angles(structures)
    assert spread_of_angles.frames == 5
    assert spread_of_angles.total.mean == pytest.approx(109.47, abs=1.0)
    assert spread_of_angles.total.spread > 0

    # the histogram covers the whole population, and the peak is where it is highest
    assert int(over_all.total.counts.sum()) == over_all.total.n
    assert over_all.total.smallest <= over_all.total.peak() <= over_all.total.largest


def test_distribution_export(tmp_path):
    from ase.build import bulk

    from lumacryst.analysis.distributions import lengths
    from lumacryst.core.data import Structure
    from lumacryst.visual.md import export_distribution

    found = lengths(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    path = export_distribution(found, tmp_path / "bonds.csv")
    text = path.read_text(encoding="utf-8").splitlines()
    assert text[0].startswith("length (Å)")
    assert "Cl–Na" in text[0]  # the pair is named in alphabetical order
    assert "Group,Count,Mean" in "\n".join(text)
    numbers = [line for line in text if line.startswith("all,")]
    assert numbers and numbers[0].split(",")[1] == str(found.total.n)


# ----------------------------------------------- the format comes from the file
_XYZ_FRAME = (
    '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3\n'
    "Fe 0.0 0.0 0.0\nMn 1.0 1.0 1.0\n"
)
_LAMMPS_FRAME = (
    "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
    "ITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\n"
    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n"
)


def test_a_dump_xyz_is_read_as_xyz_not_as_a_lammps_dump(tmp_path):
    """LAMMPS writes XYZ frames to dump.xyz as readily as its own text format.

    The name rule used to read any ``dump.*`` as a LAMMPS text dump, so a 2.6 GB
    dump.xyz was scanned for ITEM: TIMESTEP, no frames were found, and the user was
    told to check or split a file that was perfectly good.
    """
    path = tmp_path / "dump.xyz"
    path.write_text(_XYZ_FRAME * 3)
    assert trajectory_format(path) == "extxyz"
    assert len(TrajectoryReader(path)) == 3


def test_a_lammps_dump_named_xyz_is_read_as_a_lammps_dump(tmp_path):
    """And the other way round: the contents decide, not the extension."""
    path = tmp_path / "weird.xyz"
    path.write_text(_LAMMPS_FRAME * 2)
    assert trajectory_format(path) == "lammps-dump-text"
    assert len(TrajectoryReader(path)) == 2


def test_the_name_still_decides_when_the_file_cannot_be_read(tmp_path):
    """A Save dialog asks about names of files that are not there yet."""
    assert trajectory_format(tmp_path / "nothing-here" / "dump.prod") == "lammps-dump-text"
    assert trajectory_format(tmp_path / "nothing-here" / "XDATCAR.npt") == "vasp-xdatcar"
    assert trajectory_format(tmp_path / "nothing-here" / "POSCAR") is None


def test_the_contents_are_read_through_compression(tmp_path):
    import gzip

    path = tmp_path / "dump.xyz.gz"
    path.write_bytes(gzip.compress((_XYZ_FRAME * 2).encode()))
    assert trajectory_format(path) == "extxyz"


# ------------------------------------------- showing a frame before the scan ends
def _many_xyz_frames(path, frames=400, atoms=400):
    head = f'{atoms}\nLattice="40 0 0 0 40 0 0 0 40" Properties=species:S:1:pos:R:3\n'
    body = "".join(f"Fe {i % 40}.0 {(i // 40) % 40}.0 0.0\n" for i in range(atoms))
    with open(path, "w") as out:
        for _ in range(frames):
            out.write(head)
            out.write(body)


def test_the_first_frame_arrives_before_the_scan_has_finished(tmp_path):
    """The point of the background scan: a structure to look at straight away.

    Indexing a trajectory means reading all of it, which on a far-away mount is
    minutes. The first frame needs only the first block, so it is published as soon
    as its end is known and the rest of the scan carries on behind it.
    """
    path = tmp_path / "dump.xyz"
    _many_xyz_frames(path)
    reader = TrajectoryReader(path, background=True)
    try:
        assert reader.frames_known >= 1
        assert len(reader[0]) == 400  # readable while the scan is still going
        assert reader.wait_indexed(timeout=60)
        assert reader.frames_known == 400
    finally:
        reader.close()


def test_a_background_scan_finds_exactly_what_a_blocking_one_finds(tmp_path):
    path = tmp_path / "dump.xyz"
    _many_xyz_frames(path, frames=50)
    blocking = TrajectoryReader(path)
    background = TrajectoryReader(path, background=True)
    try:
        background.wait_indexed(timeout=60)
        assert len(background) == len(blocking)
        for k in (0, 7, len(blocking) - 1):
            assert background[k].positions == pytest.approx(blocking[k].positions)
    finally:
        blocking.close()
        background.close()


def test_a_lammps_dump_is_scanned_in_the_background_too(tmp_path):
    path = tmp_path / "run.lammpstrj"
    path.write_text(_LAMMPS_FRAME * 30)
    reader = TrajectoryReader(path, background=True)
    try:
        assert reader.frames_known >= 1
        assert reader.wait_indexed(timeout=60)
        assert len(reader) == 30
    finally:
        reader.close()


def test_closing_during_a_scan_stops_it(tmp_path):
    path = tmp_path / "dump.xyz"
    _many_xyz_frames(path, frames=2000)
    reader = TrajectoryReader(path, background=True)
    reader.close()  # must not hang, and must leave no thread reading the file
    assert not reader.indexing
    assert reader._thread is None


def test_a_file_with_no_frames_still_reports_itself(tmp_path):
    """A background scan must fail the same way a blocking one does."""
    path = tmp_path / "dump.xyz"
    path.write_text("this is not a trajectory at all\n")
    with pytest.raises(TrajectoryError):
        TrajectoryReader(path, background=True)


def test_a_document_opened_in_the_background_fills_in_its_frames(tmp_path):
    """Document.open(background=True) hands back a drawable structure at once.

    n_frames is what is known so far and grows to the real total, which is what lets
    the window show frame 0 while the scan for the rest is still running.
    """
    from lumacryst.pipeline.document import Document

    path = tmp_path / "dump.xyz"
    _many_xyz_frames(path, frames=300)
    doc = Document.open(path, background=True)
    assert len(doc.data.structure) == 400  # drawable straight away
    reader = doc.data.trajectory
    assert reader.wait_indexed(timeout=60)
    assert doc.n_frames == 300
    reader.close()


def test_the_count_is_final_when_the_background_was_not_asked_for(tmp_path):
    """Every other caller -- the CLI, analyses, the tests -- still gets the total."""
    from lumacryst.pipeline.document import Document

    path = tmp_path / "dump.xyz"
    _many_xyz_frames(path, frames=120)
    doc = Document.open(path)
    assert doc.n_frames == 120
    assert not doc.data.trajectory.indexing
