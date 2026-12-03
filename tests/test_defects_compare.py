"""Crystals from space groups (B02), point defects (B11) and structure comparison (C09)."""

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis.compare import compare, match_molecules
from lumacryst.builders.crystals import BuildError
from lumacryst.builders.defects import (
    interstitial_sites,
    site_orbits,
    supercell_for,
    widths,
)
from lumacryst.builders.spacegroup import (
    EXAMPLES,
    build_from_spacegroup,
    constrain,
    crystal_system,
    example,
    multiplicity,
    parse_coordinate,
    settings,
)
from lumacryst.core.data import Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import PointDefect, StepError, Supercell


def S(atoms):
    return Structure.from_ase(atoms)


# ------------------------------------------------------------------------ space groups
def test_crystal_systems_and_constraints():
    assert crystal_system(1) == "triclinic" and crystal_system(14) == "monoclinic"
    assert crystal_system(62) == "orthorhombic" and crystal_system(136) == "tetragonal"
    assert crystal_system(166) == "trigonal" and crystal_system(166, 2) == "rhombohedral"
    assert crystal_system(194) == "hexagonal" and crystal_system(225) == "cubic"
    assert constrain("cubic", (4, 5, 6, 80, 85, 95)) == (4, 4, 4, 90, 90, 90)
    assert constrain("hexagonal", (3, 9, 5, 80, 85, 95)) == (3, 3, 5, 90, 90, 120)
    assert constrain("rhombohedral", (5, 1, 1, 55, 1, 1)) == (5, 5, 5, 55, 55, 55)
    assert constrain("monoclinic", (4, 5, 6, 80, 100, 95)) == (4, 5, 6, 90, 100, 90)
    assert settings(227) == {1: "Origin choice 1", 2: "Origin choice 2"}
    assert 2 in settings(167) and settings(225) == {1: "Standard"}
    with pytest.raises(BuildError):
        crystal_system(231)


def test_coordinates_accept_fractions():
    assert parse_coordinate("1/3") == pytest.approx(1 / 3)
    assert parse_coordinate(" -2 / 3 ") == pytest.approx(-2 / 3)
    assert parse_coordinate("0.25") == 0.25 and parse_coordinate(0.5) == 0.5
    for bad in ("", "a", "1/0"):
        with pytest.raises(BuildError):
            parse_coordinate(bad)


@pytest.mark.parametrize("ex", EXAMPLES, ids=lambda e: e.name)
def test_examples_build_with_their_space_group(ex):
    from lumacryst.analysis.symmetry import analyze

    atoms = build_from_spacegroup(**example(ex.name))
    info = analyze(S(atoms), 1e-3)
    assert info.number == ex.spacegroup
    mult = [multiplicity(ex.spacegroup, [parse_coordinate(x) for x in s[1:]], ex.setting)
            for s in ex.sites]  # fmt: skip
    assert sum(mult) == len(atoms)


def test_spacegroup_errors():
    with pytest.raises(BuildError, match="equivalent"):
        build_from_spacegroup(225, [("Na", 0, 0, 0), ("Na", "1/2", "1/2", 0)], 5.0)
    with pytest.raises(BuildError, match="Å from an equivalent copy"):  # 1/3 typed as 0.333
        build_from_spacegroup(186, [("Zn", "0.333", "0.667", "0")], 3.25, c=5.2)
    with pytest.raises(BuildError, match="not an element"):
        build_from_spacegroup(225, [("Xx", 0, 0, 0)], 5.0)
    with pytest.raises(BuildError, match="do not make a cell"):
        build_from_spacegroup(2, [("Na", 0, 0, 0)], 5, 5, 5, 150, 150, 150)
    with pytest.raises(BuildError, match="no setting"):
        build_from_spacegroup(12, [("Na", 0, 0, 0)], 5, setting=2)
    with pytest.raises(BuildError, match="at least one site"):
        build_from_spacegroup(225, [], 5.0)


def test_spacegroup_document_is_saveable(tmp_path):
    from lumacryst.io.project import load, save
    from lumacryst.pipeline.document import source_from_dict

    doc = Document.build("spacegroup", **example("TiO2 (rutile)"))
    assert len(doc.data.structure) == 6
    assert doc.state.source.describe() == "Ti-O (P42/mnm)"
    again = source_from_dict(doc.state.source.to_dict())
    assert again == doc.state.source
    save(tmp_path / "r.lumacryst", doc.state, {})
    project = load(tmp_path / "r.lumacryst")
    assert len(Document.from_state(project.state).data.structure) == 6


# ---------------------------------------------------------------------------- defects
def test_site_orbits():
    rutile = build_from_spacegroup(**example("TiO2 (rutile)"))
    orbits = site_orbits(S(rutile))
    assert [(o.element, o.wyckoff, len(o.atoms)) for o in orbits] == [
        ("Ti", "2a", 2), ("O", "4f", 4)]  # fmt: skip
    assert orbits[1].label == "O (4f)"


@pytest.mark.parametrize(
    "atoms, expected",
    [
        (bulk("Cu", "fcc", a=3.6, cubic=True),
         [("octahedral", 4, 1.8), ("tetrahedral", 8, 3.6 * 3**0.5 / 4)]),
        (bulk("Fe", "bcc", a=2.87, cubic=True),
         [("tetrahedral", 12, 2.87 * 5**0.5 / 4), ("octahedral (distorted)", 6, 1.435)]),
        (bulk("Si", "diamond", a=5.43, cubic=True),
         [("tetrahedral", 8, 5.43 * 3**0.5 / 4), ("hexagonal ring", 16, 5.43 * 11**0.5 / 8)]),
        (bulk("Mg", "hcp", a=3.2, c=3.2 * (8 / 3) ** 0.5),
         [("octahedral", 2, 3.2 / 2**0.5), ("tetrahedral", 4, 3.2 * 6**0.5 / 4)]),
    ],
    ids=["fcc", "bcc", "diamond", "hcp"],
)  # fmt: skip
def test_interstitial_sites_of_simple_crystals(atoms, expected):
    sites = interstitial_sites(S(atoms))
    got = [(s.kind, s.multiplicity, s.distance) for s in sites]
    assert len(got) == len(expected)
    for (k, m, d), (ke, me, de) in zip(got, expected, strict=True):
        assert (k, m) == (ke, me)
        assert d == pytest.approx(de, abs=1e-3)


def test_interstitials_need_a_crystal():
    from lumacryst.builders.defects import DefectError

    with pytest.raises(DefectError):
        interstitial_sites(S(molecule("H2O")))


def test_supercell_size():
    cu = S(bulk("Cu", "fcc", a=3.6, cubic=True))
    assert supercell_for(cu, 10.0) == (3, 3, 3)
    assert supercell_for(cu, 7.2) == (2, 2, 2)
    prim = S(bulk("Cu", "fcc", a=3.6))
    w = widths(prim.cell)
    reps = supercell_for(prim, 10.0)
    assert all(n * wi >= 10.0 and (n - 1) * wi < 10.0 for n, wi in zip(reps, w, strict=True))


def test_point_defect_steps():
    from lumacryst.pipeline.document import DataCollection

    data = DataCollection(structure=S(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    vac = PointDefect("vacancy", (1,), site="Cl (4b)")
    assert len(vac.apply(data).structure) == 7 and vac.describe() == "Vacancy (Cl (4b))"
    sub = PointDefect("substitution", (0, 2), "K", site="selected atoms")
    out = sub.apply(data).structure
    assert out.symbols.count("K") == 2 and sub.describe() == "Substitute K ×2 (selected atoms)"
    inter = PointDefect("interstitial", (), "Li", ((1.41, 1.41, 1.41),), "cubic")
    out = inter.apply(data).structure
    assert out.symbols[-1] == "Li" and inter.describe() == "Li interstitial (cubic)"
    for bad, msg in ((PointDefect("interstitial", (), "Li", ((0.1, 0, 0),)), "Å from an atom"),
                     (PointDefect("substitution", (0,), "Na"), "already Na"),
                     (PointDefect("substitution", (0,), "Qq"), "not an element"),
                     (PointDefect("swap", (0,)), "unknown defect"),
                     (PointDefect("vacancy", (99,)), None)):  # fmt: skip
        with pytest.raises(StepError, match=msg):
            bad.apply(data)


def test_defect_in_a_supercell_keeps_the_site():
    """ASE's repeat puts the original cell first, so indices and positions chosen in the
    unit cell still point at the same site after the supercell step."""
    from lumacryst.pipeline.document import DataCollection

    data = DataCollection(structure=S(bulk("Cu", "fcc", a=3.6, cubic=True)))
    oct_site = interstitial_sites(data.structure)[0]
    data = Supercell((2, 2, 2)).apply(data)
    out = PointDefect("interstitial", (), "H", (oct_site.position,), "octahedral").apply(data)
    s = out.structure.to_ase()
    d = s.get_distances(len(s) - 1, range(len(s) - 1), mic=True)
    assert np.sum(np.isclose(d, 1.8, atol=1e-6)) == 6 and d.min() == pytest.approx(1.8)


# ---------------------------------------------------------------------------- compare
def test_compare_same_crystal_in_other_cells_and_orders():
    prim, conv = bulk("Cu", "fcc", a=3.61), bulk("Cu", "fcc", a=3.61, cubic=True)
    r = compare(S(prim), S(conv))
    assert r.same and r.displacements is None and "different cells" in r.notes[0]
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    b = nacl.copy()
    b.rotate(30, "z", rotate_cell=True)
    b.translate((0.3, 0.2, 0.1))
    b = b[np.random.default_rng(0).permutation(len(b))]
    b.positions[3] += (0.08, 0, 0)
    r = compare(S(nacl), S(b))
    assert r.same and r.max_displacement == pytest.approx(0.08 * 7 / 8, abs=1e-6)
    assert r.rms == pytest.approx(np.sqrt((0.07**2 + 7 * 0.01**2) / 8), abs=1e-6)
    moved = int(np.argmax(r.displacements))
    assert nacl.symbols[moved] == b.symbols[r.mapping[moved]]
    assert sorted(r.mapping) == list(range(8))


def test_compare_different_and_framework():
    nacl = S(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    mgo = S(bulk("MgO", "rocksalt", a=4.21, cubic=True))
    r = compare(nacl, mgo)
    assert not r.same and not r.same_framework and any("volumes" in n for n in r.notes)
    r = compare(nacl, mgo, scale=True)
    assert not r.same and r.same_framework and r.species_map == {"Na": "Mg", "Cl": "O"}
    assert "Na → Mg" in r.verdict
    zb, wz = bulk("ZnS", "zincblende", a=5.41), bulk("ZnS", "wurtzite", a=3.82, c=6.26)
    assert not compare(S(zb), S(wz), scale=True).same
    assert compare(S(zb), S(molecule("H2O"))).notes == ("One is periodic and the other is not.",)


def test_compare_volume_scaling():
    a = S(bulk("Cu", "fcc", a=3.61, cubic=True))
    # within StructureMatcher's length tolerance (20 %): the same, with the volume change
    r = compare(a, S(bulk("Cu", "fcc", a=3.71, cubic=True)))
    assert r.same and r.volume_change == pytest.approx((3.71 / 3.61) ** 3 - 1)
    b = S(bulk("Cu", "fcc", a=4.6, cubic=True))
    assert not compare(a, b).same
    assert compare(a, b, scale=True).same


@pytest.mark.parametrize("name", ["CH3CH2OH", "CH4", "C6H6", "C60", "CH3COOH"])
def test_molecules_match_whatever_orientation_and_order(name):
    rng = np.random.default_rng(len(name))
    m = molecule(name)
    m2 = m.copy()
    m2.rotate(rng.uniform(0, 360), rng.normal(size=3))
    m2.translate(rng.normal(size=3))
    perm = rng.permutation(len(m2))
    m2 = m2[perm]
    r = compare(S(m), S(m2))
    assert r.same and r.rms < 1e-8
    for i, j in enumerate(r.mapping):  # same element; for C60 any equivalent atom will do
        assert m.symbols[i] == m2.symbols[j]


def test_mirror_images_are_not_matched():
    # a chiral centre: C with H, F, Cl, Br on a tetrahedron
    t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    from ase import Atoms

    pos = np.vstack([[0, 0, 0], t * [[1.09], [1.35], [1.77], [1.94]]])
    a = Atoms("CHFClBr", positions=pos)
    b = a.copy()
    b.positions[:, 0] *= -1
    r = compare(S(a), S(b))
    assert not r.same and r.rms > 0.1


def test_kabsch_rmsd_matches_pymatgen():
    from pymatgen.analysis.molecule_matcher import KabschMatcher
    from pymatgen.core import Molecule

    rng = np.random.default_rng(3)
    m = molecule("CH3CH2OH")
    m2 = m.copy()
    m2.rotate(40, (1, 2, 0))
    m2.positions += rng.normal(scale=0.05, size=m2.positions.shape)
    _, _, rmsd = match_molecules(m.positions, m.get_chemical_symbols(), m2.positions,
                                 m2.get_chemical_symbols())  # fmt: skip
    ref = KabschMatcher(Molecule(m.get_chemical_symbols(), m.positions)).fit(
        Molecule(m2.get_chemical_symbols(), m2.positions))[1]  # fmt: skip
    assert rmsd == pytest.approx(ref, abs=1e-9)


def test_compare_cli(tmp_path, capsys):
    from lumacryst.cli.main import main

    a, b = tmp_path / "a.cif", tmp_path / "b.vasp"
    bulk("Cu", "fcc", a=3.6).write(a)
    (bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 1, 1)).write(b, format="vasp")
    assert main(["compare", str(a), str(b)]) == 0
    assert "The same structure" in capsys.readouterr().out
    bulk("Ag", "fcc", a=4.1).write(b, format="vasp")
    assert main(["compare", str(a), str(b), "--json"]) == 1
    assert '"same": false' in capsys.readouterr().out
    assert main(["compare", str(a), str(tmp_path / "missing.cif")]) == 2
