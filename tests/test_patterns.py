"""Adlayer patterns and chemical orderings (D09, D10, D11, D13).

The counts here are ones that can be worked out by hand, which is the only way to
know an enumeration is right: a 3x3 fcc(111) cell has nine on-top sites that are all
equivalent, so one adsorbate on it has exactly one distinct arrangement, and two have
exactly two.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import fcc111, molecule
from ase.cluster import Icosahedron

from lumacryst.builders.adsorption import find_sites, substrate_mask
from lumacryst.builders.orderings import (
    OrderingError,
    layers,
    orbits,
    random_orderings,
    shells,
    symmetric_orderings,
)
from lumacryst.builders.patterns import (
    PatternError,
    random_patterns,
    unique_patterns,
)
from lumacryst.core.data import Structure


@pytest.fixture
def pt111():
    return Structure.from_ase(fcc111("Pt", size=(3, 3, 4), vacuum=10.0))


# --------------------------------------------------------------- D09 random patterns
def test_random_patterns_keep_the_adsorbates_apart(pt111):
    built, report = random_patterns(pt111, "CO", count=4, min_distance=3.0, patterns=3, seed=1)
    assert len(built) == len(report.patterns) >= 1
    sites = find_sites(pt111)
    for pattern in report.patterns:
        positions = np.array([sites[i].position for i in pattern.occupied])
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                delta = positions[i] - positions[j]
                fractional = delta @ np.linalg.pinv(np.asarray(pt111.cell, float))
                fractional[:2] -= np.round(fractional[:2])
                shortest = np.linalg.norm(fractional @ np.asarray(pt111.cell, float))
                assert shortest >= 3.0 - 1e-6


def test_the_same_seed_gives_the_same_patterns(pt111):
    one, _ = random_patterns(pt111, "O", count=3, patterns=2, seed=7)
    two, _ = random_patterns(pt111, "O", count=3, patterns=2, seed=7)
    assert [a.get_positions().tolist() for a in one] == [a.get_positions().tolist() for a in two]
    other, _ = random_patterns(pt111, "O", count=3, patterns=2, seed=8)
    assert [a.positions.tolist() for a in one] != [a.positions.tolist() for a in other]


def test_a_coverage_is_a_whole_number_of_adsorbates(pt111):
    _built, report = random_patterns(pt111, "O", coverage=0.25, kinds="ontop", patterns=1, seed=0)
    # nine on-top sites: 0.25 ML cannot be had, 2/9 can, and the report says so
    assert report.coverage == pytest.approx(2 / 9)
    assert any("0.250 ML was asked for" in n for n in report.notes)


def test_too_many_adsorbates_are_refused_with_the_reason(pt111):
    with pytest.raises(PatternError, match=r"only \d+ sites are available"):
        random_patterns(pt111, "O", count=1000)
    # five on-top sites of a 3x3 cell cannot all be 12 Å apart, and that is a
    # different complaint from there not being enough of them
    with pytest.raises(PatternError, match="cannot be placed"):
        random_patterns(pt111, "O", count=5, min_distance=12.0, kinds="ontop")


def test_an_unknown_adsorbate_is_named(pt111):
    with pytest.raises(PatternError, match="unknown adsorbate"):
        random_patterns(pt111, "Xx", count=1)


# --------------------------------------------------------------- D10 unique patterns
def test_one_adsorbate_on_a_symmetric_cell_has_one_arrangement(pt111):
    """Every on-top site of a 3x3 fcc(111) cell is equivalent to every other."""
    built, report = unique_patterns(pt111, "CO", count=1, kinds="ontop")
    assert len(built) == 1
    assert report.enumerated == 9  # it looked at all nine and kept one
    assert report.complete


def test_two_adsorbates_on_a_three_by_three_cell_have_two_arrangements(pt111):
    """The separations available are nearest neighbour and the next one out; (2,0)
    is (-1,0) through the periodic boundary, so it is not a third."""
    built, report = unique_patterns(pt111, "O", count=2, kinds="ontop")
    assert len(built) == 2
    assert report.enumerated == 36  # 9 choose 2


def test_the_distance_rule_applies_to_the_enumeration_too(pt111):
    few, _ = unique_patterns(pt111, "O", count=2, kinds="ontop", min_distance=0.0)
    fewer, _ = unique_patterns(pt111, "O", count=2, kinds="ontop", min_distance=4.0)
    assert len(fewer) < len(few)


def test_a_cap_is_reported_rather_than_passed_off_as_the_whole_set(pt111):
    _built, report = unique_patterns(pt111, "O", count=3, max_patterns=2)
    assert not report.complete
    assert any("stopped at 2" in n for n in report.notes)


def test_an_enumeration_too_large_to_finish_is_refused_up_front(pt111):
    with pytest.raises(PatternError, match="too many to enumerate"):
        unique_patterns(pt111, "O", count=20)


def test_a_unique_enumeration_takes_one_adsorbate(pt111):
    with pytest.raises(PatternError, match="takes one adsorbate"):
        unique_patterns(pt111, ("CO", "O"), count=1)


# ------------------------------------------------------------------- D11 orderings
def test_random_orderings_have_the_composition_asked_for():
    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 4), vacuum=8.0))
    built, report = random_orderings(slab, ("Pt", "Ni"), fractions=(0.75, 0.25), count=3, seed=2)
    assert len(built) == 3
    for atoms in built:
        symbols = atoms.get_chemical_symbols()
        assert symbols.count("Ni") == 4 and symbols.count("Pt") == 12
    assert report.compositions[0] == {"Pt": 12, "Ni": 4}


def test_layers_and_shells_count_what_they_should():
    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 4), vacuum=8.0))
    assert [len(g) for g in layers(slab)] == [4, 4, 4, 4]
    ico = Structure.from_ase(Icosahedron("Au", 3))  # 55 atoms: 1 + 12 + 42
    sizes = [len(g) for g in shells(ico)]
    assert sum(sizes) == 55
    assert sizes[0] == 1 and sizes[1] == 12
    assert sum(sizes[2:]) == 42  # the outer shell, split by radius into edges and vertices


def test_symmetric_orderings_colour_whole_layers():
    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 4), vacuum=8.0))
    built, report = symmetric_orderings(slab, ("Pt", "Ni"), kind="shells")
    assert len(built) == 2**4 - 2  # every colouring but the two pure ones
    assert report.grouping == "layer"
    for atoms, group in zip(built, report.groups, strict=False):
        symbols = np.array(atoms.get_chemical_symbols())
        assert len(set(symbols[list(group)])) == 1  # one element per layer


def test_a_core_shell_particle_is_one_of_the_orderings():
    ico = Structure.from_ase(Icosahedron("Au", 3))
    built, report = symmetric_orderings(ico, ("Au", "Pd"), kind="shells")
    assert report.grouping == "shell"
    formulas = {a.get_chemical_formula() for a in built}
    # the whole outside one element and the core the other is in there
    assert any(f.startswith("Au") and "Pd" in f for f in formulas)


def test_orderings_by_symmetry_orbit():
    from ase.build import bulk

    crystal = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    groups = orbits(crystal)
    assert sum(len(g) for g in groups) == 4  # all four atoms, in one orbit
    assert len(groups) == 1


def test_one_group_cannot_be_ordered():
    from ase.build import bulk

    crystal = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    with pytest.raises(OrderingError, match="only one group"):
        symmetric_orderings(crystal, ("Cu", "Ni"), kind="orbits")


def test_an_ordering_needs_two_different_elements():
    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 3), vacuum=8.0))
    with pytest.raises(OrderingError, match="at least two elements"):
        random_orderings(slab, ("Pt",))
    with pytest.raises(OrderingError, match="must differ"):
        random_orderings(slab, ("Pt", "Pt"))


# ----------------------------------------------------------- D13 custom surfaces
def test_an_oxide_surface_needs_to_say_which_elements_it_is_made_of():
    """The metal rule calls the topmost oxygens of an oxide adsorbates.

    They are the surface. Naming the elements the slab is made of is what D13 is
    for, and it changes which atoms sites are found on.
    """
    from ase.build import surface as ase_surface
    from ase.spacegroup import crystal as sg_crystal

    rutile = sg_crystal(
        ("Ti", "O"),
        basis=[(0, 0, 0), (0.3053, 0.3053, 0.0)],
        spacegroup=136,
        cellpar=[4.59, 4.59, 2.96, 90, 90, 90],
    )
    slab = ase_surface(rutile, (1, 1, 0), layers=3, vacuum=10.0)
    structure = Structure.from_ase(slab)

    by_the_metal_rule = substrate_mask(structure)
    as_an_oxide = substrate_mask(structure, None, ["Ti", "O"])
    assert as_an_oxide.all()  # every atom is the surface
    assert by_the_metal_rule.sum() < as_an_oxide.sum()  # the rule dropped some oxygens

    sites = find_sites(structure, substrate=["Ti", "O"])
    assert sites, "an oxide surface should have sites once it says what it is made of"


def test_a_custom_surface_refuses_elements_the_structure_does_not_have():
    from lumacryst.builders.adsorption import SiteError

    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 3), vacuum=8.0))
    with pytest.raises(SiteError, match="none of the elements given"):
        find_sites(slab, substrate=["Fe"])
    with pytest.raises(SiteError, match="not an element"):
        find_sites(slab, substrate=["Xx"])


def test_patterns_work_on_a_custom_surface():
    """A pattern on an oxide: the point of D13 feeding D09."""
    from ase.build import surface as ase_surface
    from ase.spacegroup import crystal as sg_crystal

    rutile = sg_crystal(
        ("Ti", "O"),
        basis=[(0, 0, 0), (0.3053, 0.3053, 0.0)],
        spacegroup=136,
        cellpar=[4.59, 4.59, 2.96, 90, 90, 90],
    )
    slab = Structure.from_ase(ase_surface(rutile, (1, 1, 0), layers=3, vacuum=10.0))
    built, report = random_patterns(slab, "H2O", count=2, patterns=1, seed=0, substrate=["Ti", "O"])
    assert len(built) == 1
    assert len(built[0]) == len(slab.numbers) + 2 * len(molecule("H2O"))
    assert report.sites > 0
