"""Polyhedral template matching (N02).

This one is ours rather than a wrapper, so the tests carry more weight. The
templates are checked against the lattices they come from, the matching against
crystals whose answer is known, and the two outputs that justify PTM over CNA --
orientation and strain -- against transformations applied on purpose.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import ptm


def fcc(n=2):
    return bulk("Cu", "fcc", a=3.61, cubic=True) * (n, n, n)


# ------------------------------------------------------------------- templates
@pytest.mark.parametrize("kind", list(ptm.KINDS))
def test_every_template_is_centred_and_unit_sized(kind):
    """Built from a real lattice rather than a typed-in table, so this checks the
    normalisation the matching relies on."""
    points = ptm.template(kind)
    assert len(points) == ptm.KINDS[kind]
    assert np.sqrt((points**2).sum(axis=1).mean()) == pytest.approx(1.0)
    # A neighbour shell surrounds its atom, so the centroid is the origin.
    assert np.linalg.norm(points.mean(axis=0)) < 1e-9


@pytest.mark.parametrize(
    ("kind", "radius"),
    [
        ("fcc", 1 / np.sqrt(2)),  # 12 neighbours at a/sqrt(2)
        ("sc", 1.0),  # 6 at a
        ("hcp", 1.0),  # 12 at a, ideal c/a
        ("bcc", np.sqrt((8 * 0.75 + 6 * 1.0) / 14)),  # 8 at a*sqrt(3)/2, 6 at a
    ],
)
def test_template_radii_are_the_closed_form_values(kind, radius):
    """The size each template had before normalisation, which is what makes a
    volumetric strain measurable."""
    assert ptm.template_radius(kind) == pytest.approx(radius, abs=1e-12)


def test_the_diamond_templates_have_four_then_twelve_neighbours():
    """Four neighbours cannot tell cubic diamond from hexagonal, which is why the
    paper takes both shells."""
    for kind in ("cubic diamond", "hex diamond"):
        distances = np.sort(np.linalg.norm(ptm.template(kind), axis=1))
        assert np.allclose(distances[:4], distances[0], atol=1e-9)
        assert distances[4] > distances[3] * 1.3


def test_an_unknown_template_lists_the_ones_there_are():
    with pytest.raises(ptm.PtmError, match="fcc"):
        ptm.template("perovskite")


# ---------------------------------------------------------------- classifying
@pytest.mark.parametrize(
    ("atoms", "expected"),
    [
        (bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2), "fcc"),
        (bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2), "bcc"),
        (bulk("Mg", "hcp", a=3.21, c=3.21 * np.sqrt(8 / 3)) * (2, 2, 2), "hcp"),
        (bulk("Po", "sc", a=3.35) * (2, 2, 2), "sc"),
        (bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2), "cubic diamond"),
    ],
)
def test_a_perfect_crystal_matches_its_own_template_exactly(atoms, expected):
    # Named explicitly: sc and the diamond lattices are outside DEFAULT_KINDS,
    # which holds the four a metal can be, because each template costs time and
    # offering cubic diamond for a steel sample only invites a wrong match.
    report = ptm.classify(atoms, kinds=(expected,), orientations=False)
    assert report.counts[expected] == len(atoms), report.text()
    # A perfect lattice against its own template leaves machine noise, not a fit
    # (the RMSD is the square root of a difference of two sums, so 1e-16 reads 1e-8).
    assert np.nanmax(report.rmsd) < 1e-6


def test_the_engine_agrees_with_the_exhaustive_search_on_a_perfect_crystal():
    atoms = fcc()
    fast = ptm.classify(atoms, orientations=False)
    thorough = ptm.classify(atoms, orientations=False, thorough=True)
    assert np.array_equal(fast.codes, thorough.codes)
    assert np.allclose(fast.rmsd, thorough.rmsd, atol=1e-6, equal_nan=True)


def test_ptm_identifies_a_hot_crystal_that_cna_gives_up_on():
    """The whole reason PTM exists, as a test rather than a claim.

    At this displacement -- about a tenth of the nearest-neighbour distance,
    which is the Lindemann melting criterion -- common neighbour analysis has
    mostly stopped recognising the crystal it is sitting in.
    """
    from lumacryst.analysis import structure_id as sid

    perfect = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(7)
    hot = perfect.copy()
    hot.positions += rng.normal(0.0, 0.25, hot.positions.shape)

    cna = sid.identify(hot, "cna").fractions().get("fcc", 0.0)
    # A cutoff suited to the temperature: PTM's RMSD rises with it for every atom.
    matched = ptm.classify(
        hot, kinds=("fcc", "hcp", "bcc"), rmsd_max=0.4, orientations=False
    ).fractions()

    assert cna < 0.25, f"CNA was expected to struggle here, got {cna:.2f}"
    assert matched["fcc"] > 2.5 * cna, f"PTM {matched['fcc']:.2f} vs CNA {cna:.2f}"


def test_the_report_suggests_a_cutoff_when_it_rejected_a_crowd():
    """A warm crystal at the default cutoff comes back as nothing but "other",
    which reads like a broken analysis rather than a threshold wanting moved."""
    perfect = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    rng = np.random.default_rng(7)
    hot = perfect.copy()
    hot.positions += rng.normal(0.0, 0.2, hot.positions.shape)

    report = ptm.classify(hot, kinds=("fcc", "hcp", "bcc"), orientations=False)
    suggestion = report.suggested_cutoff()
    assert suggestion is not None and suggestion > report.rmsd_max
    assert "try a cutoff" in report.text()


def test_a_perfect_crystal_suggests_nothing():
    report = ptm.classify(fcc(), kinds=("fcc",), orientations=False)
    assert report.suggested_cutoff() is None
    assert "try a cutoff" not in report.text()


def test_limiting_the_templates_is_honoured():
    report = ptm.classify(fcc(), kinds=("fcc", "bcc"), orientations=False)
    assert set(report.labels) == {ptm.OTHER, "fcc", "bcc"}


def test_an_empty_structure_and_an_unknown_kind_are_refused():
    from ase import Atoms

    with pytest.raises(ptm.PtmError, match="no atoms"):
        ptm.classify(Atoms())
    with pytest.raises(ptm.PtmError, match="no template"):
        ptm.classify(fcc(), kinds=("perovskite",))


# --------------------------------------------------------------- orientations
@pytest.mark.parametrize("angle", [0.0, 10.0, 25.0, 40.0])
def test_every_atom_of_one_grain_reports_one_orientation(angle):
    """Without reducing the orientation into a fundamental zone, atoms in one
    grain differ by a symmetry operation of the lattice and read as many grains,
    which would make the orientation useless for the thing it is for."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec(np.deg2rad(angle) * np.array([0.0, 0.0, 1.0]))
    spun = fcc()
    spun.positions = rotation.apply(spun.positions)
    spun.set_cell(rotation.apply(spun.cell), scale_atoms=False)

    report = ptm.classify(spun, kinds=("fcc",))
    quaternions = report.orientation[report.codes > 0]
    assert len(quaternions) == len(spun)
    misorientation = np.degrees(
        2 * np.arccos(np.clip(np.abs(quaternions @ quaternions[0]), 0.0, 1.0))
    )
    # Not tighter than 1e-4 degrees: arccos loses precision badly near a dot
    # product of 1, where an error of eps in the dot becomes sqrt(2*eps) in the
    # angle, so double precision alone shows up as about 1e-6 degrees here. The
    # number being tested is whether the grain is one orientation, and a
    # millionth of a degree is not a second grain.
    assert misorientation.max() < 1e-4, misorientation.max()


def test_two_grains_report_two_orientations():
    """The case orientations are for: telling grains apart."""
    from scipy.spatial.transform import Rotation

    left = fcc(2)
    right = fcc(2)
    turn = Rotation.from_rotvec(np.deg2rad(30.0) * np.array([0.0, 0.0, 1.0]))
    right.positions = turn.apply(right.positions)

    report_left = ptm.classify(left, kinds=("fcc",))
    report_right = ptm.classify(right, kinds=("fcc",))
    a = report_left.orientation[report_left.codes > 0][0]
    b = report_right.orientation[report_right.codes > 0][0]
    apart = np.degrees(2 * np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))
    assert apart > 1.0, f"the two grains came back {apart:.3f}° apart"


# -------------------------------------------------------------------- strain
@pytest.mark.parametrize("applied", [0.0, 0.01, 0.02, 0.05])
def test_a_uniaxial_strain_comes_back_out(applied):
    """Green-Lagrange, the same convention the elastic constants use (K01)."""
    strained = fcc()
    strained.set_cell(strained.cell @ np.diag([1 + applied, 1.0, 1.0]), scale_atoms=True)

    report = ptm.classify(
        strained,
        kinds=("fcc",),
        strain=True,
        orientations=False,
        lattice_constants={"fcc": 3.61},
    )
    measured = report.strain[report.codes > 0]
    expected = 0.5 * ((1 + applied) ** 2 - 1)
    assert measured[:, 0].mean() == pytest.approx(expected, abs=1e-4)
    assert abs(measured[:, 1].mean()) < 1e-4  # nothing transverse
    assert np.abs(measured[:, 3:]).max() < 1e-9  # and no shear


def test_a_hydrostatic_strain_is_not_lost():
    """The bug this test exists for: with the templates normalised to unit RMS, a
    deformation gradient taken against them has its volumetric part divided out.
    Applying 2 % tension used to measure 1.33 % with -0.66 % transverse -- the
    deviatoric part exactly, and the hydrostatic part gone. The reference lattice
    constant is what puts it back."""
    scaled = fcc()
    scaled.set_cell(scaled.cell * 1.02, scale_atoms=True)

    report = ptm.classify(
        scaled,
        kinds=("fcc",),
        strain=True,
        orientations=False,
        lattice_constants={"fcc": 3.61},
    )
    measured = report.strain[report.codes > 0]
    expected = 0.5 * (1.02**2 - 1)
    assert measured[:, :3].mean() == pytest.approx(expected, abs=1e-4)


def test_without_a_lattice_constant_the_strain_is_relative_and_says_so():
    """A local strain needs a reference length. Lacking one, the structure's own
    median spacing is used -- which is what you want around a defect -- and the
    report has to admit it rather than implying an absolute number."""
    report = ptm.classify(fcc(), kinds=("fcc",), strain=True, orientations=False)
    assert any("median spacing" in note for note in report.notes), report.notes


@pytest.mark.parametrize("kind", ["fcc", "hcp", "bcc", "ico", "cubic diamond"])
def test_the_engine_agrees_with_the_exhaustive_search_where_it_matters(kind):
    """On a shaken crystal and on rubble. Every atom the exhaustive search (all
    frames, Hungarian assignment) puts under an RMSD of 0.12 must come out of the
    engine with the same RMSD, and no other atom may come out under it."""
    from lumacryst.analysis import ptm_engine

    rng = np.random.default_rng(5)
    made = {"fcc": bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3),
            "hcp": bulk("Mg", "hcp", a=3.21, c=3.21 * np.sqrt(8 / 3)) * (4, 4, 3),
            "bcc": bulk("Fe", "bcc", a=2.87, cubic=True) * (4, 4, 4),
            "ico": bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3),
            "cubic diamond": bulk("Si", "diamond", a=5.43, cubic=True) * 2}[kind]  # fmt: skip
    need = ptm.KINDS[kind]
    for sigma in (0.08, 0.2, 0.6):
        atoms = made.copy()
        atoms.positions += rng.normal(0.0, sigma, atoms.positions.shape)
        vectors, _ = ptm_engine.neighbour_table(atoms, need)
        pick = rng.choice(len(atoms), 40, replace=False)
        fast = ptm_engine.match(vectors[pick], kind)[0]
        exact = np.array([ptm._exact(vectors[i], kind)[0] for i in pick])
        good = exact < 0.12
        assert np.allclose(fast[good], exact[good], atol=1e-6), (kind, sigma)
        assert np.all(fast[~good] >= 0.12 - 1e-6), (kind, sigma)


def test_the_rmsd_is_the_one_the_paper_defines():
    """One atom moved by hand: with k + 1 points, mean template distance 1 and the
    best scale, moving one of fcc's twelve neighbours outwards by 10 % of the
    neighbour distance gives an RMSD that can be worked out on paper."""
    from lumacryst.analysis import ptm_engine

    ref = ptm_engine.reference("fcc")
    assert np.linalg.norm(ref, axis=1).mean() == pytest.approx(1.0)
    moved = ref.copy() * 2.5
    moved[3] *= 1.1
    value = ptm_engine.match(moved[None], "fcc")[0][0]
    # by hand: remove the barycentre of the 13 points, fit the scale, no rotation
    u = moved / np.linalg.norm(moved, axis=1).mean()
    x = np.vstack([np.zeros(3), u])
    x -= x.mean(axis=0)
    w = np.vstack([np.zeros(3), ref])
    w -= w.mean(axis=0)
    scale = (x * w).sum() / (x * x).sum()
    assert value == pytest.approx(np.sqrt(((scale * x - w) ** 2).sum() / 13), abs=1e-9)
    assert 0.02 < value < 0.03


def test_a_polycrystal_is_quick():
    """The regression this engine exists for: atoms no template fits (a grain
    boundary) used to go to a slow search, minutes for a real sample."""
    import time

    rng = np.random.default_rng(2)
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (14, 14, 14)  # 5488 atoms
    rubble = atoms.positions[:, 0] < 0.4 * atoms.cell[0, 0]  # a slab of it, like a boundary
    atoms.positions[rubble] += rng.normal(0.0, 0.5, (int(rubble.sum()), 3))
    start = time.perf_counter()
    report = ptm.classify(atoms)
    assert time.perf_counter() - start < 5.0  # it is about 0.4 s
    assert 0.2 < report.fractions()["bcc"] < 0.7
    assert not any("exact" in note for note in report.notes)


def test_every_default_template_classifies_its_own_perfect_crystal():
    """The regression that reduced starts introduced twice: hcp's two sublattices
    order their equidistant neighbours differently, so a start set that reaches
    one misses the other and half a perfect crystal comes back unidentified."""
    cases = [
        (bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2), "fcc"),
        (bulk("Mg", "hcp", a=3.21, c=3.21 * np.sqrt(8 / 3)) * (2, 2, 2), "hcp"),
        (bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2), "bcc"),
    ]
    for atoms, expected in cases:
        counts = ptm.classify(atoms, orientations=False).counts
        assert counts[expected] == len(atoms), f"{expected}: {counts}"
        assert counts[ptm.OTHER] == 0, f"{expected}: {counts}"


def test_the_default_templates_are_the_ones_a_metal_can_be():
    """Each template costs time, and offering cubic diamond for a steel sample is
    a chance of a wrong match for no benefit."""
    assert ptm.DEFAULT_KINDS == ("fcc", "hcp", "bcc")
    assert set(ptm.DEFAULT_KINDS) <= set(ptm.KINDS)


def test_classify_reports_progress_and_can_be_stopped():
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (3, 3, 3)
    seen: list[tuple[int, int, str]] = []
    ptm.classify(atoms, orientations=False, progress=lambda d, t, w="": seen.append((d, t, w)))
    assert seen, "no progress was reported"

    assert seen[-1][0] == seen[-1][1]  # one count over all the templates, to the end
    assert [s[0] for s in seen] == sorted(s[0] for s in seen)

    def stop(done, total, what=""):
        raise ptm.PtmCancelled("stopped")

    # other atoms, or the matching remembered from the run above would be reused
    other = bulk("Fe", "bcc", a=2.9, cubic=True) * (3, 3, 3)
    with pytest.raises(ptm.PtmCancelled):
        ptm.classify(other, orientations=False, progress=stop)
    with pytest.raises(ptm.PtmCancelled):
        ptm.classify(other, orientations=False, cancelled=lambda: True)


def test_settled_atoms_skip_the_other_templates_without_changing_the_answer():
    """Above 30,000 atoms the commonest structure is matched first and atoms within
    SURE of it are not tried against the rest. The labels and RMSDs must be those of
    trying everything, and SURE must stay under half the distance between the two
    nearest templates."""
    from lumacryst.analysis import ptm_engine

    rng = np.random.default_rng(3)
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (25, 25, 25)  # 31,250 atoms
    atoms.positions += rng.normal(0.0, 0.16, atoms.positions.shape)
    ptm._REMEMBERED.clear()
    fast = ptm.classify(atoms, orientations=False)
    vectors, _ = ptm_engine.neighbour_table(atoms, 14)
    best = np.full(len(atoms), np.inf)
    index = np.zeros(len(atoms), int)
    for k, kind in enumerate(("fcc", "hcp", "bcc"), start=1):
        value = ptm_engine.match(vectors[:, : ptm.KINDS[kind]], kind)[0]
        better = value < best
        best[better], index[better] = value[better], k
    assert np.array_equal(fast.codes, np.where(best <= 0.1, index, 0))
    known = np.isfinite(best)
    assert np.array_equal(known, np.isfinite(fast.rmsd))
    assert np.allclose(fast.rmsd[known], best[known], atol=1e-9)
    assert 0.3 < (fast.codes == 3).mean() < 1.0  # warm enough that some are rejected

    # how far apart the templates are: a perfect crystal of one against the others
    nearest = np.inf
    hcp = bulk("Mg", "hcp", a=3.21, c=3.21 * np.sqrt(8 / 3)) * (3, 3, 2)
    for crystal, own in ((bulk("Fe", "bcc", a=2.87, cubic=True) * (3, 3, 3), "bcc"),
                         (bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3), "fcc"),
                         (hcp, "hcp")):  # fmt: skip
        v, _ = ptm_engine.neighbour_table(crystal, 14)
        for kind in ("fcc", "hcp", "bcc", "ico"):
            if kind != own:
                nearest = min(nearest, ptm_engine.match(v[:, : ptm.KINDS[kind]], kind)[0].min())
    assert nearest == pytest.approx(0.145, abs=0.003)
    assert nearest / 2 > ptm_engine.SURE
