"""Nanoparticles (B07), sites on particles (D05) and coverage identification (D08)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from ase.build import fcc111

from lumacryst.analysis.coverage import _formula, identify
from lumacryst.builders.adsorption import (
    DEFAULT_HEIGHTS,
    find_sites,
    is_particle,
    place_adsorbate,
    substrate_mask,
)
from lumacryst.builders.crystals import BuildError
from lumacryst.builders.nanoparticles import SHAPES, build_nanoparticle
from lumacryst.core.data import Structure
from lumacryst.pipeline.document import Document, PipelineState


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_builds(shape):
    atoms = build_nanoparticle(shape, "Pt", size=80, radius=5.0)
    assert len(atoms) > 10 and all(atoms.pbc)
    gap = atoms.cell.lengths() - np.ptp(atoms.positions, axis=0)
    assert np.allclose(gap, 20.0, atol=1e-6)  # 10 Å of vacuum on each side
    assert is_particle(Structure.from_ase(atoms))


def test_builder_errors_and_document():
    with pytest.raises(BuildError, match="octahedra"):
        build_nanoparticle("octahedron", "Fe")  # bcc
    with pytest.raises(BuildError, match="cutoff"):
        build_nanoparticle("octahedron", "Pt", length=4, cutoff=2)
    with pytest.raises(BuildError, match="reference"):
        build_nanoparticle("icosahedron", "Xx")
    with pytest.raises(BuildError):
        build_nanoparticle("wulff", "Pt", surfaces=[(1, 0, 0)], energies=[1.0, 2.0])
    doc = Document.build("nanoparticle", shape="icosahedron", symbol="Au", shells=3)
    assert len(doc.data.structure) == 55
    assert doc.state.source.describe() == "Au icosahedron"
    again = PipelineState.from_json(doc.state.to_json())
    assert again == doc.state  # saveable like the other builders


def test_particle_sites():
    ico = Structure.from_ase(build_nanoparticle("icosahedron", "Pt", shells=3))
    sites = find_sites(ico)
    c = Counter(s.kind for s in sites)
    assert (c["ontop"], c["bridge"], c["fcc"] + c["hcp"]) == (42, 120, 80)
    centre = ico.positions.mean(axis=0)
    for s in sites:  # normals point outwards, sites sit on the surface
        assert np.dot(np.asarray(s.position) - centre, s.normal) > 0
    m = Counter(s.morphology for s in sites if s.kind == "ontop")
    assert m == {"vertex": 12, "edge": 30}
    cubo = Structure.from_ase(build_nanoparticle("octahedron", "Pt", length=5, cutoff=2))
    assert Counter(s.kind for s in find_sites(cubo))["4fold"] == 24


def test_substrate_on_particles():
    p = build_nanoparticle("icosahedron", "Pt", shells=3)
    s = find_sites(Structure.from_ase(p))[0]
    with_co = place_adsorbate(p, "CO", s.position, s.normal, 1.8)
    mask = substrate_mask(Structure.from_ase(with_co))
    assert mask.sum() == 55 and not mask[-2:].any()  # also below the "top" of the box


def test_identify_on_slab():
    slab = fcc111("Pt", (4, 4, 4), vacuum=9.0)
    sites = find_sites(Structure.from_ase(slab))
    top = next(s for s in sites if s.kind == "ontop")
    from ase.geometry import find_mic

    def apart(s):
        d = find_mic(np.subtract(s.position, top.position)[None], slab.cell, slab.pbc)[0]
        return np.linalg.norm(d)

    hcp = max((s for s in sites if s.kind == "hcp"), key=apart)
    atoms = place_adsorbate(slab, "CO", top.position, top.normal, 1.85)
    atoms = place_adsorbate(atoms, "CH3", hcp.position, hcp.normal, DEFAULT_HEIGHTS["hcp"])
    res = identify(Structure.from_ase(atoms))
    assert [(a.formula, a.site.kind) for a in res.adsorbates] == [("CO", "ontop"),
                                                                  ("CH3", "hcp")]  # fmt: skip
    assert res.adsorbates[1].binding_atom == 66  # the C of CH3, not a closer H
    assert res.coverage() == {"CH3": 1 / 16, "CO": 1 / 16, "total": 2 / 16}
    assert res.adsorbates[0].height == pytest.approx(1.85, abs=1e-6)
    assert "ML" in res.text and res.n_surface_atoms == 16
    clean = identify(Structure.from_ase(slab))
    assert clean.adsorbates == () and clean.coverage()["total"] == 0


def test_formulas():
    assert _formula(["O", "H"]) == "OH"
    assert _formula(["H", "O", "H"]) == "H2O"
    assert _formula(["C", "O"]) == "CO"
    assert _formula(["H", "C", "H", "H"]) == "CH3"
    assert _formula(["N", "H", "H", "H"]) == "NH3"
