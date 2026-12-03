"""Magnetic moments from VASP output (L04) and moment arrows (E07)."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis.magnetism import (
    classify,
    moment_table,
    order_check,
    table_csv,
)
from lumacryst.cli.main import main
from lumacryst.core.data import DataCollection, Structure
from lumacryst.core.magnetism import MagneticMoments, per_atom
from lumacryst.io.magnetism import (
    MagnetismReadError,
    initial_moments,
    is_outcar,
    outcar_next_to,
    read_moments,
)
from lumacryst.io.readers import read_structure
from lumacryst.pipeline.steps import DeleteAtoms, Supercell, Wrap
from lumacryst.visual.build import Style, build_scene
from lumacryst.visual.moments import _cones, arrows, auto_scale

DATA = Path(__file__).parent / "data" / "vasp"


def mm(values, initial=None, **kw):
    return MagneticMoments(np.asarray(values, float), initial=initial, **kw)


# --------------------------------------------------------------------------- data model
def test_per_atom_and_values():
    assert per_atom([1.0, -2.0, 0.5]).shape == (3, 3)  # three atoms, not one vector
    m = mm([1.0, -2.0, 0.5], total=-0.4)
    assert np.allclose(m.values, [1, -2, 0.5]) and m.total_value == pytest.approx(-0.4)
    nc = MagneticMoments(np.array([[0, 0, 2.0], [1.0, 0, 0]]), collinear=False,
                         total=[0.1, 0.0, 0.2])  # fmt: skip
    assert np.allclose(nc.values, [2, 1]) and nc.total_value == pytest.approx(np.hypot(0.1, 0.2))
    t = m.tile(2)
    assert len(t) == 6 and np.allclose(t.values, [1, -2, 0.5] * 2) and t.total_value == -0.8
    assert np.allclose(m.take([2, 0]).values, [0.5, 1.0])
    with pytest.raises(ValueError):
        mm([1, 2], initial=[1, 2, 3])


# --------------------------------------------------------------------------- reading
def test_read_noncollinear_outcar():
    data = read_structure(DATA / "nio_soc" / "OUTCAR.gz")
    m = data.magnetism
    assert data.structure.formula == "Ni2O2" and not m.collinear
    assert np.allclose(m.moments[:2, 2], [1.671, -1.671]) and m.initial is None
    assert m.total.shape == (3,) and m.energy == pytest.approx(-19.60512351)
    assert "INCAR" in m.notes[0]
    assert classify(m, data.structure.symbols).kind == "antiferromagnetic"


def test_read_quenched_run_and_vasprun_pairing():
    data = read_structure(DATA / "fe_monomer" / "OUTCAR.gz")
    m = data.magnetism
    assert m.collinear and len(m) == 1 and np.allclose(m.initial_values, [1.0])
    assert "MAGMOM not set" in m.notes[0]
    check = order_check(m)
    assert check.status == ["quenched"] and not check.kept
    both = read_structure(DATA / "fe_monomer" / "vasprun.xml.gz")
    assert both.electronic is not None and both.magnetism is not None
    with pytest.raises(MagnetismReadError):
        read_moments(DATA / "si_bands" / "vasprun.xml.gz")  # not an OUTCAR at all


def test_outcar_names_and_incar(tmp_path):
    assert is_outcar("OUTCAR") and is_outcar("OUTCAR.relax2.gz") and not is_outcar("INCAR")
    (tmp_path / "vasprun.relax2.xml").write_text("")
    (tmp_path / "OUTCAR").write_text("")
    assert outcar_next_to(tmp_path / "vasprun.relax2.xml").name == "OUTCAR"
    (tmp_path / "OUTCAR.relax2").write_text("")
    assert outcar_next_to(tmp_path / "vasprun.relax2.xml").name == "OUTCAR.relax2"
    (tmp_path / "INCAR").write_text("ISPIN = 2\nMAGMOM = 2*5 -5 4*0.6\n")
    start, note = initial_moments(tmp_path / "OUTCAR", 7, True)
    assert np.allclose(start, [5, 5, -5, 0.6, 0.6, 0.6, 0.6]) and note is None
    start, note = initial_moments(tmp_path / "OUTCAR", 3, True)
    assert start is None and "7 values for 3 atoms" in note
    (tmp_path / "INCAR").write_text("LNONCOLLINEAR = .TRUE.\nMAGMOM = 0 0 3 0 0 -3\n")
    start, _ = initial_moments(tmp_path / "OUTCAR", 2, False)
    assert start.shape == (2, 3) and start[1, 2] == -3


# --------------------------------------------------------------------------- analysis
def test_classify_and_check():
    sym = ["Fe", "Fe", "O", "O"]
    fm = mm([2.1, 2.1, -0.15, 0.02], initial=[5, 5, 0.6, 0.6], total=4.0)
    k = classify(fm, sym)
    assert k.kind == "ferromagnetic" and k.induced == {"O": pytest.approx(0.15)}
    assert "induced: O" in k.text and k.per_element["Fe"] == pytest.approx(2.1)
    assert classify(mm([2.1, -2.1, 0, 0]), sym).kind == "antiferromagnetic"
    assert classify(mm([3.0, -2.0, 0, 0]), sym).kind == "ferrimagnetic"
    assert classify(mm([0.05, -0.02, 0, 0]), sym).kind == "non-magnetic"
    assert classify(mm([-2.0, -2.0, 0, 0]), sym).n_up == 2  # all down: still FM
    spiral = MagneticMoments(np.array([[2, 0, 0], [0, 2, 0], [0, 0, 0], [0, 0, 0.0]]),
                             collinear=False)  # fmt: skip
    assert classify(spiral, sym).kind == "non-collinear"
    assert classify(mm([0.5, 0.0]), ["O", "O"]).kind == "ferromagnetic"  # no 3d: all count
    c = order_check(mm([2.0, 1.9, 0.05, 0.3], initial=[3, -3, 3, 0]))
    assert c.status == ["kept", "flipped", "quenched", "induced"] and not c.kept
    assert "1 flipped, 1 quenched" in c.text
    ok = order_check(mm([2.0, -1.9, 0.0], initial=[3, -3, 0]))
    assert ok.kept and ok.text.startswith("Kept")
    assert order_check(mm([1.0])).text.startswith("Starting moments unknown")


def test_table_and_csv():
    m = mm([2.0, -2.0], initial=[5, -5], orbital={"s": [0.01, -0.01], "d": [1.9, -1.9]})
    header, rows = moment_table(["Ni", "Ni"], m)
    assert header[:3] == ["#", "element", "start (μB)"] and "d (μB)" in header
    assert rows[1][-2:] == [-2.0, "kept"]
    csv = table_csv(header, rows)
    assert csv.splitlines()[2].startswith("1,Ni,-5.0000")
    nc = MagneticMoments(np.array([[0, 0, 2.0]]), collinear=False)
    assert moment_table(["Ni"], nc)[0][3:6] == ["mx (μB)", "my (μB)", "mz (μB)"]


# --------------------------------------------------------------------------- pipeline
def test_steps_carry_moments():
    s = Structure.from_ase(bulk("NiO", "rocksalt", a=4.17))
    data = DataCollection(structure=s, magnetism=mm([2.0, 0.1], initial=[5, 0.6], total=2.1))
    sup = Supercell((2, 1, 1)).apply(data)
    assert len(sup.magnetism) == 4 and np.allclose(sup.magnetism.values, [2, 0.1, 2, 0.1])
    assert sup.magnetism.total_value == pytest.approx(4.2)
    # Atoms of the supercell in ASE's repeat order: image atoms copy their originals
    assert sup.structure.symbols == ["Ni", "O", "Ni", "O"]
    gone = DeleteAtoms((1,)).apply(data)
    assert np.allclose(gone.magnetism.values, [2.0]) and gone.magnetism.total is None
    assert Wrap().apply(data).magnetism is data.magnetism


# --------------------------------------------------------------------------- arrows
def test_arrow_geometry():
    pos = np.array([[0, 0, 0], [3.0, 0, 0], [6.0, 0, 0]])
    moments = per_atom([2.0, -1.0, 0.05])
    radii = np.array([0.8, 0.8, 0.8])
    scale = auto_scale(moments, radii, 0.1)
    assert scale == pytest.approx(2 * (0.8 + 0.7) / 2.0)
    shafts, heads = arrows(pos, np.arange(3), moments, True, radii)
    assert len(shafts) == 2 and len(heads) == 2  # the 0.05 μB atom gets none; up and down
    tip_up = shafts.p0[0, 2] + scale * 2.0  # tail + length
    assert shafts.p0[0, 2] == pytest.approx(-scale * 1.0) and tip_up == pytest.approx(scale)
    assert shafts.p0[1, 2] > shafts.p1[1, 2]  # down arrow points down
    up = next(h for h in heads if h.color[0] > 0.5)
    assert np.isclose(up.vertices[:, 2].max(), scale)  # the head's apex is the tip
    # Closed cones with outward normals: divergence theorem gives the cone volume
    verts, faces, _normals = _cones(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), np.array([0.5]), 0.2,
                                   n=64)  # fmt: skip
    tri = verts[faces]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    assert volume == pytest.approx(np.pi * 0.2**2 * 0.5 / 3, rel=0.01)
    centroid = verts.mean(axis=0)
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(np.einsum("ij,ij->i", face_n, tri.mean(axis=1) - centroid) > 0)


def test_scene_arrows():
    s = Structure.from_ase(bulk("NiO", "rocksalt", a=4.17))
    data = DataCollection(structure=s, magnetism=mm([1.7, 0.0]))
    roles = [m.role for m in build_scene(data, Style(boundary=False)).meshes]
    assert roles == ["arrow"]
    assert not build_scene(data, Style(show_moments=False)).meshes
    # Initial moments stored in the structure are drawn when there is no run
    atoms = s.to_ase()
    atoms.set_initial_magnetic_moments([2.0, 0.0])
    scene = build_scene(DataCollection(structure=Structure.from_ase(atoms)), Style(boundary=False))
    assert [m.role for m in scene.meshes] == ["arrow"]
    fixed = build_scene(data, Style(boundary=False, moment_scale=1.0))
    shaft = fixed.cylinders[-1]
    assert np.linalg.norm(shaft.p1[0] - shaft.p0[0]) == pytest.approx(1.7 - 0.5)  # head ≤ 0.5


# --------------------------------------------------------------------------- CLI
def test_cli(tmp_path, capsys):
    path = DATA / "fe_monomer" / "OUTCAR.gz"
    assert main(["magnetism", str(path), "-o", str(tmp_path / "m.csv")]) == 0
    out = capsys.readouterr().out
    assert "Non-magnetic" in out and "1 quenched" in out
    assert (tmp_path / "m.csv").read_text().startswith("#,element,start")
    assert main(["magnetism", str(DATA / "nio_soc" / "OUTCAR.gz"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["order"] == "antiferromagnetic" and doc["kept_starting_order"] is None
    assert len(doc["sites"]) == 4
    assert main(["magnetism", str(DATA / "si_bands" / "vasprun.xml.gz")]) == 1
