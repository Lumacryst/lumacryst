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
    report = ptm.classify(atoms, orientations=False)
    assert report.counts[expected] == len(atoms), report.text()
    # A perfect lattice against its own template leaves machine noise, not a fit.
    assert np.nanmax(report.rmsd) < 1e-12


def test_the_shortcut_agrees_with_the_exhaustive_search():
    """Templates are ranked by their distance spectrum and only the best few are
    matched in full. That is a real shortcut, so it has to be shown not to change
    the answer."""
    atoms = fcc()
    fast = ptm.classify(atoms, orientations=False)
    thorough = ptm.classify(atoms, orientations=False, thorough=True)
    assert np.array_equal(fast.codes, thorough.codes)
    assert np.allclose(fast.rmsd, thorough.rmsd, atol=1e-12, equal_nan=True)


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
