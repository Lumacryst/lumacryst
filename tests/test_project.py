"""Project files (A07): save, open, embedded and linked data files, view state."""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111, molecule

from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.io import project
from lumacryst.io.volumetric import write_volumetric
from lumacryst.pipeline.document import Document, FileSource, PipelineState
from lumacryst.pipeline.steps import DensityDifference, FixLayers, Supercell
from lumacryst.visual.build import Style, style_from_dict, style_to_dict
from lumacryst.visual.isosurface import IsoSettings

DATA = Path(__file__).parent / "data"


def positions(doc: Document) -> np.ndarray:
    return doc.data.structure.positions


def test_built_structure_round_trip(tmp_path):
    doc = Document.build("surface", symbol="Pt", surface="fcc111", size=(2, 2, 4), vacuum=8.0)
    doc.apply(Supercell((2, 1, 1)))
    doc.apply(FixLayers(2))
    view = {"style": style_to_dict(Style(mode="space-filling", repeat=(2, 2, 1)))}
    path = project.save(tmp_path / "pt", doc.state, view)
    assert path.name == "pt.lumacryst" and not list(tmp_path.glob("*.part"))
    proj = project.load(path)
    assert proj.state == doc.state and proj.notes == []
    again = Document.from_state(proj.state)
    assert np.allclose(positions(again), positions(doc))
    assert again.data.structure.fixed.sum() == doc.data.structure.fixed.sum() > 0
    assert again.undo_label == "Fix 2 bottom layers" or again.can_undo
    again.undo()
    again.undo()
    assert not again.can_undo and len(again.data.structure) == 16
    style = style_from_dict(proj.view["style"])
    assert style.mode == "space-filling" and style.repeat == (2, 2, 1)
    with zipfile.ZipFile(path) as z:
        doc_json = json.loads(z.read("project.json"))
    assert doc_json["lumacryst_project"] == 1 and doc_json["files"] == []


def test_embedded_files_and_companions(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(DATA / "vasp" / "fe_monomer", run)
    doc = Document.open(run / "vasprun.xml.gz")
    assert doc.data.magnetism is not None  # from the OUTCAR next to it
    path = project.save(tmp_path / "fe.lumacryst", doc.state)
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.startswith("files/"))
    assert names == ["files/0/INCAR", "files/0/OUTCAR.gz", "files/0/vasprun.xml.gz"]
    shutil.rmtree(run)  # the project must not need the originals
    proj = project.load(path)
    again = Document.from_state(proj.state)
    assert again.data.magnetism is not None
    assert np.allclose(positions(again), positions(doc))
    assert Path(proj.state.source.path).name == "vasprun.xml.gz"
    # opening twice unpacks once
    assert project.load(path).state.source.path == proj.state.source.path


def chgcars(tmp_path):
    slab = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.92, vacuum=5.0))
    rng = np.random.default_rng(1)
    paths = {}
    for name in ("AB", "A", "B"):  # three folders, three files called CHGCAR
        g = VolumetricGrid({"density": rng.random((6, 6, 40))}, slab.cell, kind="charge")
        (tmp_path / name).mkdir()
        paths[name] = write_volumetric(tmp_path / name / "CHGCAR", slab, g)
    return paths


def test_step_files_same_name_different_folders(tmp_path):
    paths = chgcars(tmp_path)
    doc = Document.open(paths["AB"])
    doc.apply(DensityDifference((str(paths["A"]), str(paths["B"]))))
    expected = doc.data.volumetric["difference"].copy()
    path = project.save(tmp_path / "diff.lumacryst", doc.state)
    with zipfile.ZipFile(path) as z:
        assert {n for n in z.namelist() if n.endswith("CHGCAR")} == {
            "files/0/CHGCAR", "files/1/CHGCAR", "files/2/CHGCAR"}  # fmt: skip
    for name in ("AB", "A", "B"):
        shutil.rmtree(tmp_path / name)
    again = Document.from_state(project.load(path).state)
    assert np.allclose(again.data.volumetric["difference"], expected)


def test_linked_files(tmp_path):
    paths = chgcars(tmp_path)
    doc = Document.open(paths["AB"])
    path = project.save(tmp_path / "linked.lumacryst", doc.state, embed=False)
    with zipfile.ZipFile(path) as z:
        assert [n for n in z.namelist() if n.startswith("files/")] == []
    assert project.load(path).state == doc.state
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(path, moved / path.name)
    shutil.move(tmp_path / "AB", moved / "AB")  # project and data moved together
    proj = project.load(moved / path.name)
    assert proj.state.source.path == str((moved / "AB" / "CHGCAR").resolve())
    assert "found next to the project" in proj.notes[0]
    assert np.allclose(positions(Document.from_state(proj.state)), positions(doc))
    shutil.rmtree(moved / "AB")
    with pytest.raises(project.ProjectError, match="missing"):
        project.load(moved / path.name)


def test_memory_source(tmp_path):
    co2 = molecule("CO2")
    co2.center(vacuum=4.0)
    co2.pbc = True
    s = Structure.from_ase(co2)
    doc = Document.from_data(DataCollection(structure=s), key="from a script")
    doc.apply(Supercell((2, 1, 1)))
    path = project.save(tmp_path / "m.lumacryst", doc.state)
    proj = project.load(path)
    assert "only the atoms" in proj.notes[0]
    again = Document.from_state(proj.state)
    assert len(again.data.structure) == 6 and again.can_undo
    assert np.allclose(positions(again), positions(doc), atol=1e-6)


def test_errors(tmp_path):
    with pytest.raises(project.ProjectError, match="not where"):
        project.save(tmp_path / "x", PipelineState(FileSource(str(tmp_path / "gone.cif"))))
    (tmp_path / "bad.lumacryst").write_text("hello")
    with pytest.raises(project.ProjectError, match="not a LumaCryst project"):
        project.load(tmp_path / "bad.lumacryst")
    doc = Document.build("bulk", name="Cu", crystalstructure="fcc", a=3.6)
    path = project.save(tmp_path / "ok", doc.state)
    with zipfile.ZipFile(path) as z:
        d = json.loads(z.read("project.json"))
    d["lumacryst_project"] = 99
    newer = tmp_path / "newer.lumacryst"
    with zipfile.ZipFile(newer, "w") as z:
        z.writestr("project.json", json.dumps(d))
    with pytest.raises(project.ProjectError, match="newer"):
        project.load(newer)
    d["lumacryst_project"] = 1
    d["files"] = [{"name": "../evil", "original": "x", "primary": True, "size": 1}]
    evil = tmp_path / "evil.lumacryst"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("project.json", json.dumps(d))
        z.writestr("../evil", "x")
    with pytest.raises(project.ProjectError, match="unsafe"):
        project.load(evil)
    doc.data.structure.to_ase().write(tmp_path / "cu.cif")
    assert project.is_project(path) and not project.is_project(tmp_path / "cu.cif")
    renamed = tmp_path / "project.zip"
    shutil.copy(path, renamed)
    assert project.is_project(renamed)  # recognised by content too


def test_style_round_trip():
    s = Style(mode="stick", color_scheme=Style().color_scheme, atom_scale=0.3, show_cell=False,
              background=(0, 0, 0, 1), projection="orthographic", repeat=(3, 1, 2),
              complete_bonds=False, moment_scale=0.5,
              iso=IsoSettings(channel="density", level=0.02, signed=True, opacity=0.4))  # fmt: skip
    d = json.loads(json.dumps(style_to_dict(s)))
    assert style_from_dict(d) == s
    assert "slice_plane" not in d
    d["mode"] = "hologram"  # from a future version
    d["atom_scale"] = "big"
    d["unknown"] = 1
    back = style_from_dict(d)
    assert back.mode == Style().mode and back.atom_scale == Style().atom_scale
    assert back.repeat == (3, 1, 2)
    assert style_from_dict({}) == Style()
    assert replace(s, slice_plane=object()) != s  # transient fields are left out on purpose


def test_command_line_reads_projects(tmp_path, capsys):
    from lumacryst.cli.main import main
    from lumacryst.io.readers import ReadError, read_structure

    doc = Document.build("bulk", name="Cu", crystalstructure="fcc", a=3.6)
    doc.apply(Supercell((2, 2, 2)))
    path = project.save(tmp_path / "cu", doc.state)
    assert len(read_structure(path).structure) == 8
    assert main(["vasp-inputs", str(path), "-o", str(tmp_path / "in")]) == 0
    assert (tmp_path / "in" / "POSCAR").read_text().count("\n") > 8
    (tmp_path / "junk.lumacryst").write_text("x")
    with pytest.raises(ReadError, match="not a LumaCryst project"):
        read_structure(tmp_path / "junk.lumacryst")
