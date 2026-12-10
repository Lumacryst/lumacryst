"""Geometry analyses: coordination polyhedron metrics (H03)."""

import numpy as np
import pytest

from lumacryst.core.data import DataCollection, Structure


# -------------------------------------------------- polyhedron metrics (H03)
def test_polyhedron_metrics_of_ideal_shapes():
    from lumacryst.analysis.polyhedra import metrics_from_vectors

    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                    float) * 2.0  # fmt: skip
    p = metrics_from_vectors(0, "Ti", ["O"] * 6, octa)
    assert p.cn == 6 and p.kind == "octahedron" and p.formula == "O6"
    assert p.mean_length == pytest.approx(2.0)
    assert p.volume == pytest.approx((2 * np.sqrt(2)) ** 3 * np.sqrt(2) / 3)
    assert p.distortion == pytest.approx(0.0) and p.elongation == pytest.approx(1.0)
    assert p.angle_variance == pytest.approx(0.0) and p.econ == pytest.approx(6.0)

    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    tetra = tetra / np.linalg.norm(tetra, axis=1, keepdims=True) * 1.6
    q = metrics_from_vectors(1, "Si", ["O"] * 4, tetra)
    assert q.kind == "tetrahedron" and q.elongation == pytest.approx(1.0)
    assert q.angle_variance == pytest.approx(0.0) and q.econ == pytest.approx(4.0)

    stretched = octa.copy()
    stretched[4:] *= 1.1
    r = metrics_from_vectors(2, "Ti", ["O"] * 6, stretched)
    assert r.distortion > 0.04 and r.elongation > 1.0
    assert r.angle_variance == pytest.approx(0.0)  # the angles are still 90°
    assert r.econ < 5.0

    # ⟨λ⟩ and σ² are only defined for tetrahedra and octahedra
    five = np.vstack([octa[:4], [[0.0, 0.0, 2.0]]])
    s = metrics_from_vectors(3, "Nb", ["O"] * 5, five)
    assert s.elongation is None and s.angle_variance is None and s.volume > 0


def test_polyhedra_of_a_crystal():
    from ase.build import bulk

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.analysis.polyhedra import grouped, polyhedra, table

    a = 5.64
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=a, cubic=True))
    data = DataCollection(structure=s, bonds=detect_bonds(s))
    sites = polyhedra(data, centers=("Na",))
    assert len(sites) == 4
    assert all(p.element == "Na" and p.cn == 6 for p in sites)
    assert sites[0].mean_length == pytest.approx(a / 2)
    assert sites[0].volume == pytest.approx(a**3 / 6)
    rows = grouped(sites)
    assert len(rows) == 1 and rows[0].element == "Na" and rows[0].cn == "6"
    assert "Na" in table(sites) and "ECoN" in table(sites)
    assert table([]) == "No coordination polyhedra found."
    # automatic centres pick the cation
    assert {p.element for p in polyhedra(data)} <= {"Na"}
    # a structure without bonds has no polyhedra
    assert polyhedra(DataCollection(structure=s)) == []


# ------------------------------------------------- bond valence (H04)
def test_bond_valence_of_known_crystals():
    from ase.build import bulk

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.analysis.valence import (
        ValenceError,
        bond_valence,
        bond_valence_parameters,
        grouped,
        oxidation_states,
        table,
    )

    def collection(atoms):
        s = Structure.from_ase(atoms)
        return DataCollection(structure=s, bonds=detect_bonds(s))

    nacl = collection(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    states = oxidation_states(nacl.structure)
    assert sorted(set(states)) == [-1, 1] and sum(states) == 0
    result = bond_valence(nacl)
    assert result.charge == 0 and len(result.sites) == 8
    for site in result.sites:
        assert site.bvs == pytest.approx(1.0, abs=0.3)  # close to the formal valence
        assert site.n_bonds == 6
    rows = grouped(result)
    assert {r.element for r in rows} == {"Na", "Cl"}
    assert all(abs(r.deviation) < 0.3 for r in rows)
    assert "Na" in table(result) and "Total charge: +0" in table(result)

    mgo = bond_valence(collection(bulk("MgO", "rocksalt", a=4.21, cubic=True)))
    assert mgo.charge == 0
    assert all(s.bvs == pytest.approx(2.0, abs=0.35) for s in mgo.sites)

    # a metal has no charge-balanced assignment: the sums come back without states
    cu = collection(bulk("Cu", "fcc", a=3.61, cubic=True))
    with pytest.raises(ValenceError):
        oxidation_states(cu.structure)
    metal = bond_valence(cu)
    assert metal.oxidation_states is None and metal.charge is None
    assert "charge-balanced" in metal.note

    # R0 follows O'Keeffe & Brese and is symmetric in the pair
    r0, b = bond_valence_parameters("Na", 1, "Cl", -1)
    assert 2.0 < r0 < 2.6 and b == pytest.approx(0.37)
    assert bond_valence_parameters("Cl", -1, "Na", 1)[0] == pytest.approx(r0)
    assert bond_valence_parameters("Na", 1, "Xx", -1) is None


# ------------------------------------------------- molecules (B06)
def test_molecule_library_and_smiles():
    from lumacryst.builders.crystals import BuildError
    from lumacryst.builders.molecules import (
        build_molecule,
        from_smiles,
        library,
        search,
        smiles_available,
    )

    entries = library()
    assert len(entries) > 100
    assert [e.formula for e in search("water")] == ["H2O"]
    assert "CH3OH" in [e.formula for e in search("methanol")]
    assert search("benzene")[0].label == "C6H6 — benzene"
    assert search("") == entries  # an empty query lists everything

    water = build_molecule("water")
    assert water.get_chemical_formula() == "H2O"
    assert water.get_distance(0, 1) == pytest.approx(0.97, abs=0.05)
    assert water.cell.rank == 0  # no cell unless asked for
    assert water.positions.mean(axis=0) == pytest.approx(np.zeros(3), abs=1e-9)

    boxed = build_molecule("H2O", vacuum=7.0)
    assert boxed.cell.rank == 3 and min(boxed.cell.lengths()) > 13.0

    hydroxyl = build_molecule("OH")  # from the extra fragments, not in ASE's collection
    assert hydroxyl.get_chemical_formula() == "HO"
    assert build_molecule("C6H6").get_chemical_formula() == "C6H6"

    with pytest.raises(BuildError, match="not in the molecule library"):
        build_molecule("unobtainium oxide")
    with pytest.raises(BuildError, match="name or a SMILES"):
        build_molecule()
    if not smiles_available():
        with pytest.raises(BuildError, match="RDKit"):
            from_smiles("CCO")


def test_molecule_is_a_saveable_source():
    from lumacryst.pipeline.document import Document, source_from_dict

    doc = Document.build("molecule", name="benzene", vacuum=5.0)
    assert doc.data.structure.to_ase().get_chemical_formula() == "C6H6"
    assert doc.state.source.describe() == "benzene"
    again = source_from_dict(doc.state.source.to_dict())
    assert again == doc.state.source
    assert len(again.load().structure) == 12


def test_polarity_of_real_slabs():
    """D03: polar and symmetric checks on surfaces whose answers are known."""
    import numpy as np
    from ase.build import bulk, fcc111

    from lumacryst.analysis.polarity import PolarityError, check, slab_axis
    from lumacryst.core.data import Structure

    # a metal: no formal charges, so no polarity, and both faces the same
    metal = check(Structure.from_ase(fcc111("Pt", size=(2, 2, 6), vacuum=10.0)))
    assert metal.axis == 2 and metal.vacuum > 8
    assert not metal.polar and metal.symmetric is True
    assert metal.charges == "none" and "metal" in metal.notes[0]
    assert metal.top == metal.bottom == ("Pt",)

    def slab(atoms):
        atoms = atoms.copy()
        atoms.center(vacuum=8.0, axis=2)
        atoms.pbc = (True, True, True)
        return atoms

    # rocksalt (001): stoichiometric, both faces mixed, no dipole
    rocksalt = slab(bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (1, 1, 3))
    salt = check(Structure.from_ase(rocksalt))
    assert not salt.polar and salt.symmetric is True
    assert set(salt.top) == set(salt.bottom) == {"Na", "Cl"}
    assert abs(salt.dipole) < 1e-6

    # the same slab with its top chlorine layer taken off: polar, faces differ
    cut = rocksalt.copy()
    height = cut.positions[:, 2]
    del cut[[i for i, a in enumerate(cut) if a.symbol == "Cl" and height[i] > height.max() - 1.0]]
    stripped = check(Structure.from_ase(cut))
    assert stripped.polar and abs(stripped.dipole_per_area) > 0.1
    # the composition no longer balances: the charges are those of the compound it is
    assert stripped.charges == "the charges of NaCl"
    assert stripped.symmetric is False
    assert any("dipole correction" in line for line in stripped.advice)

    # ZnO (0001): the textbook polar surface, Zn on one face and O on the other
    wurtzite = slab(bulk("ZnO", "wurtzite", a=3.25, c=5.21) * (1, 1, 3))
    zinc_oxide = check(Structure.from_ase(wurtzite))
    assert zinc_oxide.polar
    assert set(zinc_oxide.top) != set(zinc_oxide.bottom)
    assert ("Zn",) in (zinc_oxide.top, zinc_oxide.bottom)

    # a bulk cell has no surfaces to compare
    with pytest.raises(PolarityError, match="bulk cell"):
        check(Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True)))

    # the normal is found whichever axis holds the vacuum
    sideways = fcc111("Pt", size=(2, 2, 4), vacuum=9.0)
    sideways.rotate(90, "x", rotate_cell=True)
    sideways.wrap()
    assert slab_axis(Structure.from_ase(sideways)) in (1, 2)
    assert np.isfinite(check(Structure.from_ase(sideways)).dipole)


def test_polarity_skips_the_symmetry_test_on_a_huge_slab(monkeypatch):
    """The two-faces test is a spglib search, which has no time limit of its own."""
    from ase.build import fcc111

    from lumacryst.analysis import polarity
    from lumacryst.core.data import Structure

    monkeypatch.setattr(polarity, "MAX_ATOMS_FOR_SYMMETRY", 4)
    report = polarity.check(Structure.from_ase(fcc111("Pt", size=(2, 2, 4), vacuum=8.0)))
    assert report.symmetric is None
    assert any("not compared" in note for note in report.notes)
    assert "faces not checked" in report.summary()
