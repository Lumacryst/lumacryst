"""Dislocation analysis (N08)."""

import csv
import os

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.io import write

from lumacryst.analysis.dislocation_lines import (
    DislocationError,
    DislocationLine,
    family,
    find_dislocations,
    nearest_lattice_vector,
    smooth_line,
)

A = 3.615


def glide_loop(radius=8.0, size=(14, 16, 9)):
    """A dislocation loop on (111) with b = ½[1̄10], from the solid angle of a circle."""
    atoms = fcc111("Cu", size=size, a=A, orthogonal=True, periodic=True)
    z = np.unique(atoms.positions[:, 2].round(3))
    centre = np.array([atoms.cell[0, 0] / 2 + 0.3, atoms.cell[1, 1] / 2 + 0.2,
                       0.5 * (z[3] + z[4])])  # fmt: skip
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = centre + radius * np.c_[np.cos(phi), np.sin(phi), 0 * phi]
    c = centre - atoms.positions
    cn = np.linalg.norm(c, axis=1)
    omega = np.zeros(len(atoms))
    for i in range(len(ring)):
        a, b = ring[i] - atoms.positions, ring[(i + 1) % len(ring)] - atoms.positions
        an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        num = np.einsum("ij,ij->i", c, np.cross(a, b))
        den = (cn * an * bn + np.einsum("ij,ij->i", c, a) * bn
               + np.einsum("ij,ij->i", c, b) * an + np.einsum("ij,ij->i", a, b) * cn)  # fmt: skip
        omega += 2 * np.arctan2(num, den)
    atoms.positions += np.outer(omega / (4 * np.pi), [A / np.sqrt(2), 0, 0])
    return atoms


def test_nearest_lattice_vector_keeps_to_the_lattice():
    rng = np.random.default_rng(0)
    v = rng.uniform(-6, 6, size=(5000, 3))
    fcc = nearest_lattice_vector(v, "fcc")
    assert not (fcc.sum(axis=1) % 2).any()
    bcc = nearest_lattice_vector(v, "bcc")
    parity = bcc % 2
    assert np.all(parity == parity[:, :1])
    # no lattice point is nearer than the one returned
    grid = np.mgrid[-2:3, -2:3, -2:3].reshape(3, -1).T
    for found, on_lattice in (
        (fcc, lambda g: g.sum() % 2 == 0),
        (bcc, lambda g: len(set(g % 2)) == 1),
    ):
        best = ((v - found) ** 2).sum(axis=1)
        for step in (g for g in grid if on_lattice(g)):
            assert np.all(best <= ((v - found - step) ** 2).sum(axis=1) + 1e-9)
    with pytest.raises(DislocationError):
        nearest_lattice_vector(v, "hcp")


def test_family_names():
    assert family((0.5, -0.5, 0)) == "½<110>"
    assert family((-0.5, 0.5, 0.5)) == "½<111>"
    assert family((0, 0, -1)) == "<100>"
    assert family((1, 0.5, 0.5)) == "½<112>"
    assert family((0, 2, 0)) == "2<100>"
    assert family((0, 0, 0)) == "0"


def test_smoothing_straightens_and_keeps_the_ends():
    z = np.linspace(0, 30, 61)
    zig = np.c_[0.4 * (-1.0) ** np.arange(61), 0.3 * np.sin(np.arange(61) * 2.1), z]
    out = smooth_line(zig, "open", 12)
    assert np.allclose(out[[0, -1]], zig[[0, -1]])
    length = np.linalg.norm(np.diff(out, axis=0), axis=1).sum()
    assert length == pytest.approx(30.0, rel=0.01)
    # a line through the cell still ends one translation from where it starts
    per = smooth_line(zig, "periodic", 12)
    assert np.allclose(per[-1] - per[0], zig[-1] - zig[0])
    assert np.array_equal(smooth_line(zig, "open", 0), zig)
    line = DislocationLine(out, np.array([0.5, 0.5, 0]), np.array([0, 0, 2.5]), "open", 0, 60)
    assert line.character == "screw" and line.angle < 5
    edge = DislocationLine(out, np.array([0.5, 0.5, 0]), np.array([2.5, 0, 0]), "open", 0, 60)
    assert edge.character == "edge"


def test_a_perfect_crystal_has_no_dislocations():
    atoms = bulk("Cu", "fcc", a=A, cubic=True).repeat(5)
    atoms.rattle(0.08, seed=1)
    r = find_dislocations(atoms)
    assert r.lines == [] and r.lattice == "fcc"
    assert r.crystalline.mean() > 0.9 and len(r.crystalline) == len(atoms)
    assert r.a == pytest.approx(A, abs=0.02)
    assert "No dislocations" in r.summary()
    assert r.density == 0.0


def test_a_glide_loop_is_found_with_its_burgers_vector():
    r = find_dislocations(glide_loop())
    assert len(r.lines) == 1
    loop = r.lines[0]
    assert loop.kind == "loop" and loop.family == "½<110>"
    b = np.array([A / np.sqrt(2), 0, 0])
    assert min(np.abs(loop.burgers_lab - b).max(), np.abs(loop.burgers_lab + b).max()) < 0.05
    # a small loop: the line cuts corners and smoothing draws it in a little
    assert loop.length == pytest.approx(2 * np.pi * 8.0, rel=0.1)
    assert r.by_family() == {"½<110>": (1, pytest.approx(loop.length))}
    assert r.density == pytest.approx(loop.length / r.volume * 1e20)
    assert "1 dislocation line" in r.summary()
    # asking for the wrong lattice finds no crystal to work in
    with pytest.raises(DislocationError):
        find_dislocations(glide_loop(), lattice="bcc")


def test_errors():
    with pytest.raises(DislocationError):
        find_dislocations(bulk("Cu", "fcc", a=A, cubic=True))
    with pytest.raises(DislocationError):
        find_dislocations(bulk("Cu", "fcc", a=A, cubic=True).repeat(4), lattice="diamond")
    with pytest.raises(DislocationError):
        find_dislocations(bulk("Cu", "fcc", a=A, cubic=True).repeat(4), max_atoms=100)
    with pytest.raises(DislocationError):
        find_dislocations(bulk("Cu", "fcc", a=A, cubic=True).repeat(4), lattice="sc")
    whole = find_dislocations(bulk("Mg", "hcp", a=3.21, c=5.21).repeat((5, 5, 4)))
    assert whole.lattice == "hcp" and not whole.lines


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
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_window_draws_lists_and_exports(window, tmp_path):
    path = tmp_path / "loop.extxyz"
    write(path, glide_loop())
    window.open_file(path)
    w = window.show_dislocations()
    assert w.compute() is not None, w.summary.text()
    assert w.table.rowCount() == 1 and w.table.item(0, 2).text() == "½<110>"
    assert window._dislocations is not None
    batch = window._dislocation_batch()
    assert len(batch) == len(w.result.lines[0].points) - 1
    w.show_box.setChecked(False)
    assert window._dislocations is None
    w.show_box.setChecked(True)
    out = w.export_data(tmp_path / "lines.csv")
    with open(out, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "line" and len(rows) == len(w.result.lines[0].points) + 1
    assert len(rows[0]) == len(rows[1]) == 13
    from PIL import Image

    def ink(name):  # pixels that are not the background
        img = np.asarray(Image.open(window.export_image(tmp_path / name, scale=1)).convert("RGB"))
        return int((np.abs(img.astype(int) - img[0, 0].astype(int)).sum(axis=2) > 30).sum())

    everything = ink("all.png")
    w.radius.setValue(1.5)  # thick enough to show past the core atoms beside it
    w.hide_box.setChecked(True)
    crystal = set(np.nonzero(w.result.crystalline)[0].tolist())
    assert window.hidden == crystal and 0 < len(crystal) < len(window.data.structure)
    # a saved picture is of the view: hidden atoms are not in it, the lines are
    cores_and_lines = ink("cores.png")
    assert 0 < cores_and_lines < 0.5 * everything
    w.show_box.setChecked(False)
    assert ink("cores-only.png") < cores_and_lines
    w.show_box.setChecked(True)
    w.close()
    assert window._dislocations is None and not window.hidden


# ------------------------------------------------------------------ partials (fcc)
def test_family_names_of_partials_and_what_they_are_called():
    from lumacryst.analysis.dislocation_lines import NAMES, family

    assert family((1 / 6, -1 / 3, 1 / 6)) == "⅙<112>"
    assert family((1 / 3, 1 / 3, 1 / 3)) == "⅓<111>"
    assert family((1 / 6, 1 / 6, 0)) == "⅙<110>" and family((1 / 3, 0, 0)) == "⅓<100>"
    assert NAMES["fcc"]["⅙<112>"] == "Shockley partial"
    assert NAMES["bcc"]["½<111>"] == "perfect"


def test_fault_vectors_and_what_an_edge_may_take():
    from lumacryst.analysis.dislocation_lines import admissible, nearest_fault_vector

    # in units of a/2: a lattice vector, and one shifted by ⅙[11-2]
    found = nearest_fault_vector(np.array([[1.02, 0.97, 0.03], [1.36, 1.30, -0.70]]))
    assert found.tolist() == [[3, 3, 0], [4, 4, -2]]
    assert admissible((3, 3, 0), False) and admissible((4, 4, -2), True)
    assert not admissible((4, 4, -2), False) and not admissible((1, 1, 0), True)


def test_a_dislocation_split_into_partials_is_two_lines():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
    from dislocation_lines import with_fault

    from lumacryst.analysis.dislocation_lines import find_dislocations

    atoms, _total, hcp = with_fault("edge", 30.0)
    assert hcp > 100
    r = find_dislocations(atoms)
    assert [(x.family, x.name, x.kind) for x in r.lines] == [
        ("⅙<112>", "Shockley partial", "periodic")
    ] * 2
    assert "Shockley partial" in r.summary()
    gap = abs(r.lines[0].points[:, 0].mean() - r.lines[1].points[:, 0].mean())
    assert gap == pytest.approx(30.0, abs=3.0)
    whole = find_dislocations(atoms, partials=False)
    assert [x.family for x in whole.lines] == ["½<110>"] and whole.lines[0].name == "perfect"
    assert "one perfect dislocation" in " ".join(whole.notes)


# ------------------------------------------------------------------ hcp and diamond
def _validation():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
    import dislocation_lines as checks

    return checks


def test_hexagonal_names_and_vectors():
    from lumacryst.analysis.dislocation_lines import (
        NAMES,
        _allowed,
        family_hexagonal,
        nearest_hexagonal_vector,
    )

    assert family_hexagonal((1, 0, 0)) == "⅓<11-20>" == family_hexagonal((-1, -1, 0))
    assert family_hexagonal((0, 0, 1)) == "<0001>" and family_hexagonal((1, 0, 1)) == "⅓<11-23>"
    assert family_hexagonal((2 / 3, 1 / 3, 0)) == "⅓<10-10>" and family_hexagonal((0, 0, 0)) == "0"
    assert NAMES["hcp"]["⅓<10-10>"] == "Shockley partial"
    a, c = 3.2, 5.2
    lattice = np.array([[a, 0.0, 0.0], [a / 2, a * np.sqrt(3) / 2, c]])  # a1, and a1 + a2 + c
    across = np.array([[0.0, a / np.sqrt(3), c / 2]])  # to the other sublattice
    none = np.zeros(2, bool)
    assert nearest_hexagonal_vector(lattice + 0.05, a, c, none).tolist() == [[6, 0, 0], [6, 6, 6]]
    found = nearest_hexagonal_vector(across, a, c, np.zeros(1, bool))
    assert found.tolist() == [[2, 4, 3]]
    # told the two ends are on one sublattice, it must be a lattice vector
    same = nearest_hexagonal_vector(across, a, c, np.zeros(1, bool), np.array([0]))
    assert (same % 6 == 0).all()
    assert _allowed((6, 0, 0), False, "hcp", 0) and not _allowed((2, 4, 3), False, "hcp", 0)
    assert _allowed((2, 4, 3), False, "hcp", 1, 1) and not _allowed((2, 4, 3), False, "hcp", 2, 1)
    assert _allowed((2, 4, 0), True, "hcp") and not _allowed((2, 4, 0), False, "hcp")
    assert not _allowed((1, 0, 0), True, "hcp")  # not a vector between sites at all


def test_diamond_vectors():
    from lumacryst.analysis.dislocation_lines import _allowed, nearest_diamond_vector

    quarters = np.array([[2.1, 1.9, 0.1], [0.9, 1.1, 1.0], [-1.1, -0.9, 1.05]])
    found = nearest_diamond_vector(quarters, np.zeros(3, bool))
    assert found.tolist() == [[6, 6, 0], [3, 3, 3], [-3, -3, 3]]
    # a bond that must go the other way round takes the nearest vector that does
    forced = nearest_diamond_vector(quarters[1:2], np.zeros(1, bool), np.array([2]), first=3)
    assert int(forced.sum() // 3) % 4 == 1
    assert _allowed((6, 6, 0), False, "diamond", 0) and not _allowed((3, 3, 3), False, "diamond", 0)
    assert _allowed((3, 3, 3), False, "diamond", 1, 3) and not _allowed(
        (3, 3, 3), False, "diamond", 2, 3
    )
    assert _allowed((8, 8, -4), True, "diamond") and not _allowed((8, 8, -4), False, "diamond")


def test_template_matching_tells_the_sublattices_apart():
    from lumacryst.analysis import ptm

    assert ptm.own_symmetry("fcc").all() and int(ptm.own_symmetry("hcp").sum()) == 6
    assert int(ptm.own_symmetry("cubic diamond").sum()) == 12
    crystal = bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3)
    report = ptm.classify(crystal, kinds=("cubic diamond", "hex diamond"), orientations=True)
    assert np.bincount(report.variant).tolist() == [108, 108]
    # every bond of diamond joins the two
    from ase.neighborlist import neighbor_list

    i, j = neighbor_list("ij", crystal, 2.6)
    assert (report.variant[i] != report.variant[j]).all()
    plain = ptm.classify(crystal, kinds=("cubic diamond",), orientations=False)
    assert len(plain.variant) == 0  # it comes with the orientations


def test_hcp_dislocations_whole_and_split():
    from ase.lattice.hexagonal import HexagonalClosedPacked

    checks = _validation()
    a, c = 3.21, 5.21
    basal = HexagonalClosedPacked(
        directions=[[2, -1, -1, 0], [0, 0, 0, 1], [0, -1, 1, 0]],
        size=(16, 8, 3),
        symbol="Mg",
        latticeconstant={"a": a, "c": c},
        pbc=(False, False, True),
    )
    x0, y0 = basal.cell.lengths()[0] / 2 + 0.31, checks.gap_between_layers(basal)
    whole = find_dislocations(checks.volterra(basal, [(x0, (a, 0, 0))], y0))
    assert whole.lattice == "hcp" and whole.c / whole.a == pytest.approx(c / a, abs=0.02)
    assert [(x.family, x.name) for x in whole.lines] == [("⅓<11-20>", "perfect, a")]
    assert whole.lines[0].burgers_lab == pytest.approx([a, 0, 0], abs=0.05) or whole.lines[
        0
    ].burgers_lab == pytest.approx([-a, 0, 0], abs=0.05)
    assert "c/a" in whole.summary()
    q = a / (2 * np.sqrt(3))
    found = []
    for order in (1, -1):
        split = checks.volterra(basal, [(x0 + 12, (a / 2, 0, order * q)),
                                        (x0 - 12, (a / 2, 0, -order * q))], y0)  # fmt: skip
        found.append(sorted(x.family for x in find_dislocations(split).lines))
    # one order of the partials leaves a fault and is two partials; the other has no
    # fault for them to bound and is the whole dislocation
    assert sorted(found) == [["⅓<10-10>", "⅓<10-10>"], ["⅓<11-20>"]]


def test_diamond_dislocation():
    from ase.lattice.cubic import Diamond

    checks = _validation()
    a = 5.431
    block = Diamond(directions=[[1, -1, 0], [1, 1, 1], [-1, -1, 2]], size=(12, 6, 2),
                    symbol="Si", latticeconstant=a, pbc=(False, False, True))  # fmt: skip
    x0 = block.cell.lengths()[0] / 2 + 0.31
    cut = checks.gap_between_layers(block, widest=True)
    r = find_dislocations(checks.volterra(block, [(x0, (a / np.sqrt(2), 0, 0))], cut))
    assert r.lattice == "diamond"  # found without being told
    assert [(x.family, x.name, x.kind) for x in r.lines] == [("½<110>", "perfect", "periodic")]
    assert not find_dislocations(bulk("Si", "diamond", a=a, cubic=True) * (3, 3, 3)).lines
