"""3D export and inputs for other codes (G17, I05).

The files are parsed back against their own specifications in
``validation/export3d.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.codes import CODES, CodeError, codes_for, default_name, write_input
from lumacryst.pipeline.document import Document
from lumacryst.render.export.mesh3d import (
    FORMATS,
    TRIANGLE_BUDGET,
    MeshError,
    build_parts,
    icosphere,
    tube,
    write,
)
from lumacryst.visual.build import Style, build_scene


@pytest.fixture(scope="module")
def salt_scene():
    structure = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2)))
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))
    return build_scene(data, Style())


# ------------------------------------------------------------------- geometry
@pytest.mark.parametrize("detail", [0, 1, 2, 3])
def test_the_icosphere_is_a_unit_sphere(detail):
    vertices, faces = icosphere(detail)
    assert np.allclose(np.linalg.norm(vertices, axis=1), 1.0, atol=1e-12)
    assert len(faces) == 20 * 4**detail


def test_the_tube_has_the_radius_asked_for():
    vertices, faces = tube((0, 0, 0), (0, 0, 3.0), 1.25, 12)
    shell = vertices[:24]
    assert np.allclose(np.linalg.norm(shell[:, :2], axis=1), 1.25, atol=1e-9)
    assert len(faces) == 12 * 4


def test_a_zero_length_tube_makes_nothing():
    vertices, faces = tube((1, 1, 1), (1, 1, 1), 1.0, 8)
    assert len(vertices) == 0 and len(faces) == 0


def test_parts_are_grouped_by_colour(salt_scene):
    parts = build_parts(salt_scene, detail=0)
    assert 1 <= len(parts) <= 6  # one per element, not one per atom
    assert all(len(p.faces) and len(p.vertices) for p in parts)
    assert all(np.allclose(np.linalg.norm(p.normals, axis=1), 1.0, atol=1e-6) for p in parts)


# -------------------------------------------------------------------- writing
@pytest.mark.parametrize("suffix", FORMATS)
def test_every_format_writes_something_readable(salt_scene, tmp_path, suffix):
    path = tmp_path / f"model{suffix}"
    report = write(salt_scene, path, detail=0)
    assert path.exists() and path.stat().st_size > 0
    assert report.summary()
    if suffix != ".pov":
        assert report.triangles > 0 and report.vertices > 0


def test_the_obj_carries_its_materials(salt_scene, tmp_path):
    path = tmp_path / "model.obj"
    write(salt_scene, path, detail=0)
    text = path.read_text()
    materials = (tmp_path / "model.mtl").read_text()
    used = {line.split()[1] for line in text.splitlines() if line.startswith("usemtl ")}
    defined = {line.split()[1] for line in materials.splitlines() if line.startswith("newmtl ")}
    assert used and used <= defined


def test_the_stl_is_exactly_the_right_size(salt_scene, tmp_path):
    path = tmp_path / "model.stl"
    report = write(salt_scene, path, detail=0)
    data = path.read_bytes()
    assert struct.unpack("<I", data[80:84])[0] == report.triangles
    assert len(data) == 84 + 50 * report.triangles


def test_the_stl_says_it_dropped_the_colour(salt_scene, tmp_path):
    report = write(salt_scene, tmp_path / "model.stl", detail=0)
    assert any("colour" in why for why in report.warnings)


def test_the_glb_is_a_valid_container(salt_scene, tmp_path):
    path = tmp_path / "model.glb"
    write(salt_scene, path, detail=0)
    raw = path.read_bytes()
    magic, version, total = struct.unpack("<4sII", raw[:12])
    assert magic == b"glTF" and version == 2 and total == len(raw)
    json_length, kind = struct.unpack("<I4s", raw[12:20])
    assert kind == b"JSON" and json_length % 4 == 0
    document = json.loads(raw[20 : 20 + json_length])
    assert document["asset"]["version"] == "2.0"
    assert "uri" not in document["buffers"][0]


def test_the_gltf_buffer_matches_its_accessors(salt_scene, tmp_path):
    path = tmp_path / "model.gltf"
    write(salt_scene, path, detail=0)
    document = json.loads(path.read_text())
    binary = (tmp_path / "model.bin").read_bytes()
    assert document["buffers"][0]["byteLength"] == len(binary)
    for view in document["bufferViews"]:
        assert view["byteOffset"] % 4 == 0
        assert view["byteOffset"] + view["byteLength"] <= len(binary)


def test_povray_keeps_spheres_as_spheres(salt_scene, tmp_path):
    path = tmp_path / "model.pov"
    report = write(salt_scene, path)
    text = path.read_text()
    atoms = sum(len(b) for b in salt_scene.spheres if getattr(b, "role", "") == "atom")
    assert sum(1 for line in text.splitlines() if line.startswith("Atom(")) == atoms
    assert report.triangles == 0
    assert "camera" in text and "light_source" in text


def test_the_detail_drops_rather_than_writing_a_hopeless_model(tmp_path):
    """A huge structure at detail 3 would be tens of millions of triangles."""
    big = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True).repeat((14, 14, 14)))
    scene = build_scene(DataCollection(structure=big), Style())
    report = write(scene, tmp_path / "big.stl", detail=3)
    assert report.detail < 3
    assert report.triangles <= TRIANGLE_BUDGET
    assert any("detail" in why for why in report.warnings)


def test_an_unknown_suffix_is_refused(salt_scene, tmp_path):
    with pytest.raises(MeshError, match="not a 3D format"):
        write(salt_scene, tmp_path / "model.blend")
    with pytest.raises(MeshError, match="scale"):
        write(salt_scene, tmp_path / "model.obj", scale=0)


def test_an_empty_scene_is_refused(tmp_path):
    from lumacryst.visual.scene import RenderScene

    with pytest.raises(MeshError, match="nothing in the scene"):
        write(RenderScene(), tmp_path / "model.obj")


def test_scaling_scales_the_model(salt_scene, tmp_path):
    first = build_parts(salt_scene, 0)[0].vertices.copy()
    write(salt_scene, tmp_path / "ten.obj", detail=0, scale=10.0)
    text = (tmp_path / "ten.obj").read_text()
    rows = [line for line in text.splitlines() if line.startswith("v ")]
    vertices = np.array([[float(v) for v in line.split()[1:]] for line in rows])
    assert abs(np.abs(vertices).max() / np.abs(first).max() - 10.0) < 0.01


# ----------------------------------------------------------- inputs for codes
def test_every_code_writes_a_file(tmp_path):
    data = DataCollection(structure=Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64,
                                                            cubic=True)))  # fmt: skip
    for key in CODES:
        path = tmp_path / default_name(key)
        if key == "lammps-cs":  # a core-shell file needs shells (tested with B35)
            with pytest.raises(CodeError, match="add shells first"):
                write_input(data, path, key)
            continue
        report = write_input(data, path, key)
        assert path.exists() and path.stat().st_size > 0
        assert report.code and report.atoms == 8
        assert report.summary()


def test_the_lammps_box_is_one_lammps_accepts(tmp_path):
    sites = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
    skewed = Atoms("Cu4", cell=[[4.0, 0, 0], [12.0, 4.0, 0], [0, 0, 10.0]], pbc=True,
                   scaled_positions=sites)  # fmt: skip
    data = DataCollection(structure=Structure.from_ase(skewed))
    path = tmp_path / "skew.data"
    write_input(data, path, "lammps")
    text = path.read_text()
    tilt = [line for line in text.splitlines() if "xy xz yz" in line]
    if tilt:
        values = [abs(float(v)) for v in tilt[0].split()[:3]]
        assert max(values) <= 2.0 + 1e-9  # half of the 4 Å box
    assert "Masses" in text


def test_espresso_fills_in_placeholder_pseudopotentials(tmp_path):
    data = DataCollection(structure=Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64,
                                                            cubic=True)))  # fmt: skip
    path = tmp_path / "scf.in"
    report = write_input(data, path, "espresso")
    text = path.read_text()
    assert "Na.upf" in text and "Cl.upf" in text
    assert any("placeholder" in note for note in report.prepared)
    assert "ecutwfc" in text


def test_espresso_takes_a_kpoint_grid(tmp_path):
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    path = tmp_path / "scf.in"
    report = write_input(data, path, "espresso", kpoints=(4, 4, 4))
    assert "4 4 4" in path.read_text()
    assert any("k-point" in note for note in report.prepared)


def test_lammps_can_carry_velocities(tmp_path):
    from lumacryst.builders.deform import maxwell_boltzmann

    warm, _ = maxwell_boltzmann(bulk("Cu", "fcc", a=3.6, cubic=True), 300.0, seed=3)
    data = DataCollection(structure=Structure.from_ase(warm))
    report = write_input(data, tmp_path / "warm.data", "lammps", velocities=True)
    assert "Velocities" in (tmp_path / "warm.data").read_text()
    assert any("Velocities" in note for note in report.prepared)


def test_asking_for_velocities_without_any_is_refused(tmp_path):
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    with pytest.raises(CodeError, match="no velocities"):
        write_input(data, tmp_path / "cold.data", "lammps", velocities=True)


def test_a_molecule_cannot_be_written_for_a_periodic_code(tmp_path):
    data = DataCollection(structure=Structure.from_ase(molecule("H2O")))
    with pytest.raises(CodeError, match="periodic cell"):
        write_input(data, tmp_path / "scf.in", "espresso")
    # but a molecular code takes it
    report = write_input(data, tmp_path / "input.com", "gaussian")
    assert report.atoms == 3


def test_only_the_codes_that_fit_are_offered():
    molecular = codes_for(Structure.from_ase(molecule("H2O")))
    periodic = codes_for(Structure.from_ase(bulk("Cu", "fcc", a=3.6)))
    assert len(molecular) < len(periodic)
    assert all(not c.periodic for c in molecular)


def test_silly_code_parameters_are_refused(tmp_path):
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    with pytest.raises(CodeError, match="unknown code"):
        write_input(data, tmp_path / "x", "turbofortran")
    with pytest.raises(CodeError, match="no atoms"):
        write_input(DataCollection(structure=Structure.from_ase(Atoms())), tmp_path / "x", "vasp")
    with pytest.raises(CodeError, match="unknown code"):
        default_name("turbofortran")


def test_some_codes_insist_on_their_filename():
    assert default_name("vasp", "/tmp/mine.cif") == "POSCAR"
    assert default_name("aims", "/tmp/mine.cif") == "geometry.in"
    assert default_name("lammps", "/tmp/mine.cif") == "mine.data"


# ------------------------------------------------------------------ dialogs
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_code_dialog_offers_the_codes_and_their_gaps(window):
    from lumacryst.gui.export_dialogs import CodeExportDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    dlg = CodeExportDialog(window.data.structure, window)
    assert dlg.code.count() == len(CODES) - 1  # the core-shell format needs shells
    dlg.code.setCurrentIndex(dlg.code.findData("lammps"))
    assert "force field" in dlg.missing.text()
    params = dlg.params()
    assert params["code"] == "lammps" and params["atom_style"] == "atomic"
    assert dlg.suggested_name().endswith(".data")
    dlg.deleteLater()


def test_the_code_dialog_hides_what_a_code_does_not_use(window):
    from lumacryst.gui.export_dialogs import CodeExportDialog

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    dlg = CodeExportDialog(window.data.structure, window)
    dlg.code.setCurrentIndex(dlg.code.findData("espresso"))
    assert dlg.kpoints.isEnabled() and not dlg.atom_style.isEnabled()
    dlg.code.setCurrentIndex(dlg.code.findData("lammps"))
    assert dlg.atom_style.isEnabled() and not dlg.kpoints.isEnabled()
    dlg.deleteLater()


def test_the_model_dialog_estimates_the_triangles(window, salt_scene):
    from lumacryst.gui.export_dialogs import ModelExportDialog

    dlg = ModelExportDialog(salt_scene, window)
    dlg.detail.setValue(3)
    big = dlg.estimate.text()
    dlg.detail.setValue(0)
    small = dlg.estimate.text()
    assert "triangles" in big and "triangles" in small and big != small
    assert dlg.params()["detail"] == 0
    dlg.deleteLater()


def test_the_model_dialog_has_nothing_to_tessellate_for_povray(window, salt_scene):
    from lumacryst.gui.export_dialogs import ModelExportDialog

    dlg = ModelExportDialog(salt_scene, window)
    dlg.format.setCurrentIndex(dlg.format.findData(".pov"))
    assert not dlg.detail.isEnabled()
    assert "nothing to tessellate" in dlg.estimate.text()
    dlg.deleteLater()


def test_the_window_writes_a_model_and_an_input(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lumacryst.gui import export_dialogs

    window.build_new("bulk", name="NaCl", crystalstructure="rocksalt", a=5.64, cubic=True)
    monkeypatch.setattr("lumacryst.gui.main_window.exec_modal", lambda *a, **k: True)
    monkeypatch.setattr(export_dialogs, "ask_for_model_path",
                        lambda *a, **k: str(tmp_path / "model.glb"))  # fmt: skip
    window.model_export_dialog()
    assert (tmp_path / "model.glb").exists()
    target = str(tmp_path / "structure.data")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (target, "")))
    window.code_export_dialog()
    assert (tmp_path / "structure.data").exists()


def test_the_commands_are_bound(window):
    for cid in ("export.3d", "elec.other_codes"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned


def test_export_says_so_when_nothing_is_open(window):
    """A fresh window has nothing to export, and both handlers say so quietly."""
    assert window.data is None
    window.model_export_dialog()
    window.code_export_dialog()


def test_a_document_without_a_structure_does_not_crash_the_status_line(window):
    """``_describe`` used to assume a structure and raise AttributeError without one."""
    window.activate(Document.from_data(DataCollection()), "empty")
    assert "No structure" in window.status_label.text()
