"""Structure identification (N01, N03-N07).

The algorithms are pyscal3's, so these tests are not about whether common
neighbour analysis works. They cover the two things that are ours — keeping the
methods apart and not touching the caller's atoms — plus one known answer per
method, so that a change upstream shows up here as a failure rather than as
quietly mislabelled atoms.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import structure_id as sid
from lumacryst.pipeline import steps

pytestmark = pytest.mark.skipif(not sid.available(), reason="pyscal3 is not installed")


def fcc(n=3):
    return bulk("Cu", "fcc", a=3.61, cubic=True) * (n, n, n)


# --------------------------------------------------------------- known answers
@pytest.mark.parametrize(
    ("method", "atoms", "expected"),
    [
        ("cna", bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3), "fcc"),
        ("cna", bulk("Fe", "bcc", a=2.87, cubic=True) * (3, 3, 3), "bcc"),
        ("cna", bulk("Mg", "hcp", a=3.21, c=5.21) * (3, 3, 3), "hcp"),
        ("ackland_jones", bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3), "fcc"),
        ("diamond", bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2), "cubic diamond"),
    ],
)
def test_a_perfect_crystal_is_identified_completely(method, atoms, expected):
    """Every atom, not most of them: a perfect lattice has no excuse."""
    report = sid.identify(atoms, method)
    assert report.counts[expected] == len(atoms), report.text()
    assert report.fractions()[expected] == 1.0


def test_cna_cannot_name_diamond_and_says_so():
    """Not a bug: a diamond atom has four neighbours, and CNA reads that as
    unidentifiable. It is why the diamond method exists, and the reason to run
    both on an unknown structure."""
    report = sid.identify(bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2), "cna")
    assert report.counts[sid.OTHER] == report.n_atoms


def test_q6_matches_the_published_value_for_fcc():
    """q6 = 0.5745 in fcc is the number the literature quotes."""
    values = sid.identify(fcc(), "q6").values
    assert np.allclose(values, 0.5745, atol=2e-4), values[:4]


def test_the_voronoi_volume_is_the_volume_per_atom():
    """fcc holds four atoms in a cubic cell, so each cell is a^3/4 -- and the
    rhombic dodecahedron has twelve faces."""
    report = sid.identify(fcc(), "voronoi_volume")
    assert np.allclose(report.values, 3.61**3 / 4, atol=1e-6)
    assert "12.00 faces" in report.text()


def test_bcc_voronoi_cells_have_fourteen_faces():
    """The truncated octahedron, and a different answer from fcc -- so the face
    count is really being measured and not defaulted."""
    report = sid.identify(bulk("Fe", "bcc", a=2.87, cubic=True) * (3, 3, 3), "voronoi_volume")
    assert np.allclose(report.values, 2.87**3 / 2, atol=1e-6)
    assert "14.00 faces" in report.text()


def test_centrosymmetry_is_zero_in_a_perfect_crystal_and_rings_a_vacancy():
    """A vacancy should light up exactly the atoms that lost a neighbour: the
    twelve nearest neighbours of the site in fcc."""
    perfect = fcc(4)
    assert sid.identify(perfect, "centrosymmetry").values.max() < 1e-9

    with_hole = perfect[[i for i in range(len(perfect)) if i != 20]]
    values = sid.identify(with_hole, "centrosymmetry").values
    assert int(np.count_nonzero(values > 1.0)) == 12


def test_wigner_seitz_counts_the_defects_that_were_planted():
    perfect = fcc(4)
    damaged = perfect.copy()
    del damaged[[10, 40]]  # two vacancies
    damaged.append(damaged[0])
    damaged.positions[-1] = perfect.positions[5] + [0.4, 0.4, 0.4]  # one interstitial

    report = sid.identify(damaged, "wigner_seitz", reference=perfect)
    assert int(np.count_nonzero(report.values == 0)) == 2
    assert int(np.count_nonzero(report.values > 1)) == 1


# ------------------------------------------------------------------ the wrapper
def test_identifying_never_touches_the_caller_s_atoms():
    """pyscal3 writes its neighbour list and its results into the object it is
    given, so everything has to happen on a copy."""
    atoms = fcc()
    before_arrays = set(atoms.arrays)
    before_positions = atoms.positions.copy()
    for method in ("cna", "centrosymmetry", "q6", "voronoi_volume"):
        sid.identify(atoms, method)
    assert set(atoms.arrays) == before_arrays
    assert np.array_equal(atoms.positions, before_positions)


def test_two_methods_do_not_overwrite_each_other():
    """pyscal3 puts several different classifications in one array called
    pyscal_structure: after CNA a 1 means fcc, after diamond identification a 1
    means cubic diamond. Running one then the other must not relabel the first.
    """
    silicon = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    cna = sid.identify(silicon, "cna")
    diamond = sid.identify(silicon, "diamond")
    assert cna.counts[sid.OTHER] == len(silicon)
    assert diamond.counts["cubic diamond"] == len(silicon)
    # The same code, meaning two different things, read through the right labels.
    assert set(cna.names()) == {sid.OTHER}
    assert set(diamond.names()) == {"cubic diamond"}


def test_an_unknown_method_lists_the_ones_there_are():
    with pytest.raises(sid.StructureIdError, match="cna"):
        sid.identify(fcc(), "ptm_but_not_yet")


def test_wigner_seitz_without_a_reference_explains_what_it_needs():
    with pytest.raises(sid.StructureIdError, match="reference"):
        sid.identify(fcc(), "wigner_seitz")


def test_an_empty_structure_is_refused():
    from ase import Atoms

    with pytest.raises(sid.StructureIdError, match="no atoms"):
        sid.identify(Atoms(), "cna")


def test_a_measuring_method_will_not_pretend_to_classify():
    report = sid.identify(fcc(), "centrosymmetry")
    assert not report.method.classifies
    with pytest.raises(sid.StructureIdError, match="does not classify"):
        report.names()


def test_every_method_declares_the_inventory_row_and_the_paper():
    """These are other people's algorithms, so each has to carry its citation
    through to "Cite What I Used" (O08)."""
    for spec in sid.METHODS.values():
        assert spec.feature.startswith("N"), spec.id
        assert spec.reference and spec.summary


# ------------------------------------------------------------------- the step
def test_the_step_stores_the_method_not_the_values():
    """A million stored labels would dominate a project file, and would be wrong
    after the next edit. The step recomputes instead."""
    step = steps.IdentifyStructure(method="cna")
    stored = step.to_dict()
    assert steps.Step.from_dict(stored) == step
    assert not any(isinstance(v, (list, tuple)) and len(v) > 8 for v in stored.values())


def test_the_step_lands_a_property_and_its_labels():
    import tempfile
    from pathlib import Path

    from lumacryst.pipeline.document import Document, FileSource

    path = Path(tempfile.mkdtemp()) / "cu.cif"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(path)

    document = Document(FileSource(str(path)))
    document.apply(steps.Supercell((3, 3, 3)))
    document.apply(steps.IdentifyStructure(method="cna"))

    atoms = document.data.structure.to_ase()
    assert "cna" in atoms.arrays
    assert set(np.unique(atoms.arrays["cna"])) == {1.0}  # all fcc
    named = document.data.metadata["structure_id"]["cna"]
    assert named["labels"][1] == "fcc"

    document.undo()
    assert "cna" not in document.data.structure.to_ase().arrays


def test_the_label_colour_map_is_categorical():
    """A classifier's codes are kinds, not amounts: code 1 must be the same
    colour whether or not code 3 happens to be in the cell, or the same stacking
    fault changes colour between two frames of one trajectory."""
    from lumacryst.visual import colormaps as cm

    both = cm.colors_for(np.array([0.0, 1.0, 2.0, 3.0]), "labels")
    fewer = cm.colors_for(np.array([1.0, 2.0]), "labels")
    assert np.allclose(both[1], fewer[0])
    assert np.allclose(both[2], fewer[1])
    assert len({tuple(np.round(c, 4)) for c in both}) == 4
