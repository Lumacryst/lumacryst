"""Quick relaxation and in-app vibrations (I08, K06).

The dangerous part of both is implying more than a cheap potential can deliver, so
most of these check that the caveat travels with the number and that a potential is
refused for elements it was never fitted to.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule

from lumacryst.analysis.calculators import (
    CALCULATORS,
    CalculatorError,
    available,
    caveat,
    describe,
    installed,
    make,
    single_point,
)
from lumacryst.analysis.relax import RelaxError, relax
from lumacryst.analysis.vibrations import VibrationError, frequencies, thermochemistry
from lumacryst.core.data import Structure


@pytest.fixture
def copper():
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True)
    atoms.rattle(0.12, seed=3)
    return Structure.from_ase(atoms)


# ------------------------------------------------------------------- calculators
def test_emt_is_always_there_and_the_ml_ones_are_optional():
    assert installed("emt")
    assert any(c.key == "emt" for c in available())
    text = describe()
    for calculator in CALCULATORS.values():
        assert calculator.name in text


def test_emt_is_refused_for_elements_it_was_never_fitted_to():
    """ASE runs EMT on anything, using defaults, which is worse than refusing."""
    iron = Structure.from_ase(bulk("Fe", "bcc", a=2.87))
    with pytest.raises(CalculatorError, match="not fitted for Fe"):
        make("emt", iron)


def test_an_uninstalled_calculator_says_how_to_install_it():
    for key in ("mace", "chgnet"):
        if not installed(key):
            with pytest.raises(CalculatorError, match="pip install"):
                make(key)


def test_an_unknown_calculator_lists_the_ones_there_are():
    with pytest.raises(CalculatorError, match="unknown calculator"):
        make("dft-please")


def test_every_number_carries_its_caveat(copper):
    report = single_point(copper, "emt")
    assert "EMT" in report.text()
    assert "not for an energy you would quote" in caveat("emt")


# ------------------------------------------------------------------------- I08
def test_a_rattled_crystal_relaxes_downhill(copper):
    atoms, report = relax(copper, "emt", fmax=0.05, steps=100)
    assert report.converged
    assert report.energy_after < report.energy_before
    assert report.max_force_after <= 0.05 + 1e-9
    assert report.largest_move > 0
    assert len(atoms) == len(copper.numbers)


def test_the_cell_is_held_fixed_unless_asked(copper):
    atoms, report = relax(copper, "emt", fmax=0.1, steps=20)
    assert not report.cell_changed
    assert np.allclose(np.asarray(atoms.cell), np.asarray(copper.cell))
    assert "held fixed" in report.text()


def test_fixed_atoms_do_not_move():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.rattle(0.1, seed=1)
    structure = Structure.from_ase(slab)
    mask = np.zeros(len(slab), bool)
    mask[:4] = True  # hold the bottom layer
    atoms, _report = relax(structure, "emt", fmax=0.1, steps=30, fix_mask=mask)
    assert np.allclose(atoms.get_positions()[:4], structure.positions[:4], atol=1e-9)


def test_running_out_of_steps_is_said_plainly(copper):
    _atoms, report = relax(copper, "emt", fmax=1e-6, steps=2)
    assert not report.converged
    assert "ran out of steps" in report.text()
    assert "NOT converged" in report.text()


def test_nonsense_settings_are_refused(copper):
    with pytest.raises(RelaxError, match="unknown optimiser"):
        relax(copper, "emt", optimiser="downhill")
    with pytest.raises(RelaxError, match="must be positive"):
        relax(copper, "emt", fmax=0.0)
    with pytest.raises(RelaxError, match="at least one step"):
        relax(copper, "emt", steps=0)


def test_relaxing_the_cell_of_a_molecule_is_refused():
    water = molecule("H2O")
    with pytest.raises(RelaxError, match="not periodic"):
        relax(Structure.from_ase(water), "emt", relax_cell=True, steps=5)


def test_the_relaxation_becomes_an_undoable_step(copper):
    from lumacryst.pipeline.steps import Relax

    atoms, report = relax(copper, "emt", fmax=0.1, steps=50)
    step = Relax(
        positions=tuple(tuple(p) for p in atoms.positions),
        calculator=report.calculator,
        steps_taken=report.steps,
        converged=report.converged,
    )
    assert "Relax (emt" in step.describe()
    # and it refuses a structure it was not made for
    from lumacryst.core.data import DataCollection
    from lumacryst.pipeline.steps import StepError

    other = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6)))
    with pytest.raises(StepError, match="different structure"):
        step.apply(other)


# ------------------------------------------------------------------------- K06
def test_frequencies_come_back_with_their_geometry_judged():
    water = molecule("H2O")
    water.center(vacuum=6.0)
    relaxed, _ = relax(Structure.from_ase(water), "emt", fmax=0.01, steps=200)
    report = frequencies(Structure.from_ase(relaxed), "emt")
    assert report.real
    assert report.moving == 3
    assert report.stationary  # it was relaxed first
    assert report.zero_point > 0
    assert len(report.frequencies_cm()) == len(report.real)


def test_an_unrelaxed_geometry_is_marked_as_not_a_stationary_point():
    water = molecule("H2O")
    water.center(vacuum=6.0)
    water.rattle(0.3, seed=2)
    report = frequencies(Structure.from_ase(water), "emt")
    assert not report.stationary
    assert any("NOT a stationary point" in line for line in report.text().splitlines())


def test_fixed_atoms_stay_out_of_the_hessian():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    from ase.constraints import FixAtoms

    slab.set_constraint(FixAtoms(indices=list(range(8))))
    report = frequencies(Structure.from_ase(slab), "emt")
    assert report.moving == 4  # only the top layer


def test_a_structure_with_everything_fixed_says_so():
    from ase.constraints import FixAtoms

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    with pytest.raises(VibrationError, match="every atom is held fixed"):
        frequencies(Structure.from_ase(slab), "emt")


def test_too_many_moving_atoms_is_refused_with_the_cost():
    big = fcc111("Cu", size=(6, 6, 4), vacuum=8.0)
    with pytest.raises(VibrationError, match="energy evaluations"):
        frequencies(Structure.from_ase(big), "emt")


def test_the_frequencies_feed_the_same_thermochemistry_as_d16():
    water = molecule("H2O")
    water.center(vacuum=6.0)
    relaxed, _ = relax(Structure.from_ase(water), "emt", fmax=0.01, steps=200)
    structure = Structure.from_ase(relaxed)
    report = frequencies(structure, "emt")
    result = thermochemistry(report, temperature=298.15, kind="gas", structure=structure)
    assert hasattr(result, "zpe")
    # the ZPE the report computes and the one D16 computes are the same quantity
    assert result.zpe == pytest.approx(report.zero_point, rel=0.02)


def test_an_unknown_thermochemistry_kind_is_refused():
    water = molecule("H2O")
    water.center(vacuum=6.0)
    report = frequencies(Structure.from_ase(water), "emt")
    with pytest.raises(VibrationError, match="unknown kind"):
        thermochemistry(report, kind="solid")


def test_large_structures_relax_with_lbfgs():
    """BFGS keeps a 3N × 3N matrix; past BFGS_UP_TO atoms LBFGS is used (22 Dec: the
    guide's 3,750-atom dislocation ran for many minutes with BFGS)."""
    from ase.build import bulk

    from lumacryst.analysis import relax as rx
    from lumacryst.core.data import Structure

    big = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((5, 5, 6))  # 600 atoms
    big.rattle(0.02, seed=1)
    assert len(big) > rx.BFGS_UP_TO
    _atoms, report = rx.relax(Structure.from_ase(big), optimiser="bfgs", fmax=0.5, steps=3)
    assert report.optimiser == "lbfgs" and any("LBFGS was used" in n for n in report.notes)
    small = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    small.rattle(0.02, seed=1)
    _atoms, report = rx.relax(Structure.from_ase(small), optimiser="bfgs", fmax=0.5, steps=3)
    assert report.optimiser == "bfgs" and not any("LBFGS" in n for n in report.notes)
