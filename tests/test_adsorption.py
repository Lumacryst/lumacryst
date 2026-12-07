from collections import Counter

import numpy as np
import pytest
from ase.build import bcc100, bcc110, fcc100, fcc111, fcc211, hcp0001, molecule

from lumacryst.builders.adsorption import (
    ADSORBATES,
    SITE_KINDS,
    SiteError,
    find_sites,
    make_adsorbate,
    place_adsorbate,
    place_adsorbates,
    spaced_sites,
    substrate_mask,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import AddAdlayer, AddAdsorbate, Step, StepError

HEX = {"ontop": 16, "bridge": 48, "fcc": 16, "hcp": 16}
SQUARE = {"ontop": 16, "bridge": 32, "4fold": 16}
STEP = {"ontop": 18, "bridge": 48, "fcc": 12, "hcp": 12, "4fold": 6}
EXPECTED = {  # site counts checked against ACAT (validation/adsorption_sites.py)
    "fcc111": (fcc111("Pt", (4, 4, 4), vacuum=8.0), HEX),
    "fcc100": (fcc100("Pt", (4, 4, 4), vacuum=8.0), SQUARE),
    "fcc211": (fcc211("Pt", (6, 3, 4), vacuum=8.0), STEP),
    "hcp0001": (hcp0001("Ru", (4, 4, 4), vacuum=8.0), HEX),
    "bcc110": (bcc110("Fe", (4, 4, 4), vacuum=8.0), {"ontop": 16, "bridge": 48, "3fold": 32}),
    "bcc100": (bcc100("Fe", (4, 4, 4), vacuum=8.0), SQUARE),
}


@pytest.mark.parametrize("facet", list(EXPECTED))
def test_site_counts(facet):
    slab, expected = EXPECTED[facet]
    sites = find_sites(Structure.from_ase(slab))
    assert dict(Counter(s.kind for s in sites)) == expected
    assert all(s.kind in SITE_KINDS for s in sites)


def test_sites_on_top_side_and_normals_point_up():
    slab = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    s = Structure.from_ase(slab)
    top = s.positions[:, 2].max()
    for site in find_sites(s):
        assert site.position[2] > top - 0.01
        assert site.normal[2] > 0.99


def test_hcp_hollow_has_atom_below_and_fcc_does_not():
    slab = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    s = Structure.from_ase(slab)
    z = s.positions[:, 2]
    second_z = np.unique(z.round(3))[-2]
    second = s.positions[np.isclose(z, second_z, atol=0.01)]
    a, b = slab.cell[0][:2], slab.cell[1][:2]
    images = [i * a + j * b for i in (-1, 0, 1) for j in (-1, 0, 1)]
    for site in find_sites(s):
        if site.kind not in ("fcc", "hcp"):
            continue
        xy = np.array(site.position[:2])
        d = min(np.linalg.norm(second[:, :2] + im - xy, axis=1).min() for im in images)
        assert (d < 0.3) == (site.kind == "hcp")


def test_stepped_surface_morphology():
    sites = find_sites(Structure.from_ase(fcc211("Pt", (3, 1, 4), vacuum=8.0)))
    assert {s.morphology for s in sites} == {"step", "terrace"}


def test_adsorbates_ignored_when_finding_sites():
    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    s = Structure.from_ase(slab)
    clean = find_sites(s)
    site = next(x for x in clean if x.kind == "fcc")
    with_co = Structure.from_ase(place_adsorbate(slab, "CO", site.position, site.normal, 1.3))
    assert substrate_mask(with_co).sum() == len(slab)
    assert Counter(x.kind for x in find_sites(with_co)) == Counter(x.kind for x in clean)


def test_errors():
    with pytest.raises(SiteError):
        find_sites(Structure.from_ase(molecule("H2O")))
    with pytest.raises(SiteError):
        find_sites(Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=8.0)), engine="acat")
    with pytest.raises(SiteError):
        make_adsorbate("Unobtainium")


@pytest.mark.parametrize("name", list(ADSORBATES))
def test_adsorbate_geometry_binding_atom_first_and_up(name):
    mol = make_adsorbate(name)
    assert np.allclose(mol.positions[0], 0)
    if len(mol) > 1:
        assert mol.positions[1:, 2].mean() > 0.2  # everything else above the binding atom


@pytest.mark.parametrize(
    "name, bound", [("CO", "C"), ("OH", "O"), ("OCH3", "O"), ("NH3", "N"), ("CHO", "C")]
)
def test_binding_atom_element(name, bound):
    assert make_adsorbate(name).get_chemical_symbols()[0] == bound


def test_add_adsorbate_step_geometry_and_undo():
    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(slab)))
    site = next(x for x in find_sites(doc.data.structure) if x.kind == "ontop")
    doc.apply(AddAdsorbate("CO", site.position, site.normal, 1.85, site="ontop"))
    s = doc.data.structure
    assert s.symbols.count("Pt") == 27 and s.symbols.count("C") == 1
    c = s.positions[s.symbols.index("C")]
    o = s.positions[s.symbols.index("O")]
    pt = s.positions[site.atoms[0]]
    assert np.linalg.norm(c - pt) == pytest.approx(1.85, abs=1e-6)
    assert o[2] > c[2]  # O points away from the surface
    assert doc.undo_label == "Add CO at ontop site"
    doc.undo()
    assert len(doc.data.structure) == 27


def test_add_adsorbate_errors_and_roundtrip():
    step = AddAdsorbate("O", (1, 2, 3), (0, 0, 1), 1.3, 30, "fcc")
    assert Step.from_dict(step.to_dict()) == step
    doc = Document.from_data(
        DataCollection(structure=Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=8)))
    )
    with pytest.raises(StepError):
        doc.apply(AddAdsorbate("O", (0, 0, 10), (0, 0, 1), 9.0))
    with pytest.raises(StepError):
        doc.apply(AddAdsorbate("Xyz", (0, 0, 10), (0, 0, 1), 1.5))


def test_place_many_matches_placing_one_by_one():
    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    sites = find_sites(Structure.from_ase(slab))[:6]
    names = ["CO", "O", "NH3", "CO", "OH", "CO"]
    one = slab
    for name, site in zip(names, sites, strict=True):
        one = place_adsorbate(one, name, site.position, site.normal, 1.6, 40.0)
    many = place_adsorbates(
        slab, [(n, s.position, s.normal, 1.6) for n, s in zip(names, sites, strict=True)], 40.0
    )
    assert many.get_chemical_symbols() == one.get_chemical_symbols()
    assert np.allclose(many.positions, one.positions, atol=1e-9)
    assert len(place_adsorbates(slab, [])) == len(slab) and len(slab) == 27  # input untouched


def test_spaced_sites_keeps_adsorbates_apart():
    slab = fcc111("Pt", (4, 4, 3), vacuum=8.0)
    sites = find_sites(Structure.from_ase(slab))
    fcc = [i for i, s in enumerate(sites) if s.kind == "fcc"]
    kw = {"cell": slab.cell.array, "pbc": (True, True, False)}
    assert spaced_sites(sites, fcc, **kw) == fcc  # no minimum: every site
    assert spaced_sites(sites, fcc, start=3, **kw) == fcc[3:] + fcc[:3]
    assert spaced_sites(sites, [], minimum=3.0, **kw) == []
    d = slab.get_distance(0, 1)  # nearest-neighbour distance, the fcc-site spacing
    quarter = spaced_sites(sites, fcc, minimum=d * 1.1, **kw)
    assert len(quarter) == 4  # p(2x2): a quarter of the 16 sites
    shifted = spaced_sites(sites, fcc, minimum=d * 1.1, start=1, **kw)
    assert len(shifted) == 4 and set(shifted) != set(quarter)
    # Without the periodic boundary, sites on opposite edges do not see each other.
    assert len(spaced_sites(sites, fcc, minimum=d * 3.5)) > len(
        spaced_sites(sites, fcc, minimum=d * 3.5, **kw)
    )
    # A site already taken keeps its neighbours empty.
    rest = spaced_sites(sites, fcc[1:], minimum=d * 1.1, taken=[fcc[0]], **kw)
    p0 = np.asarray(sites[fcc[0]].position)
    assert all(np.linalg.norm(np.asarray(sites[k].position) - p0) >= d * 1.1 for k in rest)


def test_adlayer_rotation_and_old_projects():
    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    sites = find_sites(Structure.from_ase(slab))[:2]
    kw = {
        "species": ("NH3", "NH3"),
        "positions": tuple(s.position for s in sites),
        "normals": tuple(s.normal for s in sites),
        "heights": (2.0, 2.0),
    }
    turned = AddAdlayer(**kw, rotation=60.0)
    assert Step.from_dict(turned.to_dict()) == turned
    old = {k: v for k, v in AddAdlayer(**kw).to_dict().items() if k != "rotation"}
    assert Step.from_dict(old) == AddAdlayer(**kw)  # saved before rotation existed

    def built(step):
        doc = Document.from_data(DataCollection(structure=Structure.from_ase(slab)))
        doc.apply(step)
        return doc.data.structure.positions

    a, b = built(AddAdlayer(**kw)), built(turned)
    assert np.allclose(a[:12], b[:12]) and np.allclose(a[12], b[12])  # N stays on the site
    assert not np.allclose(a[13:16], b[13:16])  # the H atoms turned about the normal
    with pytest.raises(StepError):
        built(AddAdlayer(**{**kw, "normals": ((0, 0, 0), (0, 0, 1))}))
