"""Bader charges, WAVECAR states, defect energies and piezoelectric tensors.

F08, F10, J10 and K08. The conventions are the dangerous part of all four, so that
is mostly what is checked here: a Bader charge formed against the wrong electron
count, a piezoelectric tensor read in the wrong column order and a defect formation
energy with a sign the wrong way round all look perfectly reasonable and are wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from lumacryst.analysis.bader import BaderError, BaderReport, available
from lumacryst.analysis.defect_energy import (
    ChargeState,
    DefectError,
    build,
    reservoir_term,
    species_balance,
)
from lumacryst.analysis.parchg import QUANTITIES, WavefunctionError, to_grid
from lumacryst.analysis.piezoelectric import (
    PiezoError,
    PiezoReport,
    _from_voigt,
    from_vasp_order,
    longitudinal,
    symmetry_note,
    to_d,
)


# ------------------------------------------------------------------- K08 piezoelectric
def test_vasps_column_order_is_not_the_standard_one():
    """VASP prints xx yy zz xy yz xz; standard Voigt is xx yy zz yz xz xy.

    Reading one as the other misassigns all three shear columns, which is silent.
    pymatgen's own from_vasp_voigt is the reference.
    """
    from pymatgen.analysis.piezo import PiezoTensor

    rng = np.random.default_rng(0)
    vasp = rng.normal(size=(3, 6))
    ours = _from_voigt(from_vasp_order(vasp))
    theirs = np.asarray(PiezoTensor.from_vasp_voigt(vasp))
    assert np.allclose(ours, theirs, atol=1e-12)


def test_the_full_tensor_is_symmetric_in_its_last_two_indices():
    rng = np.random.default_rng(1)
    full = _from_voigt(rng.normal(size=(3, 6)))
    assert np.allclose(full, np.transpose(full, (0, 2, 1)))


def test_shear_columns_are_not_halved():
    """For e the factor of two lives in the strain, so e_i4 is e_i23 itself."""
    voigt = np.zeros((3, 6))
    voigt[0, 3] = 1.0  # standard Voigt column 4 is yz
    full = _from_voigt(voigt)
    assert full[0, 1, 2] == pytest.approx(1.0)
    assert full[0, 2, 1] == pytest.approx(1.0)


def test_d_is_e_times_the_compliance():
    e = np.zeros((3, 6))
    e[2, 2] = 1.0  # e33 = 1 C/m^2
    stiffness = np.eye(6) * 100.0  # 100 GPa everywhere on the diagonal
    d = to_d(e, stiffness)
    # d33 = e33 / C33 = 1/100 GPa^-1 C/m^2 = 1e-11 C/N = 10 pC/N
    assert d[2, 2] == pytest.approx(10.0)


def test_an_elastic_tensor_that_cannot_be_inverted_is_refused():
    with pytest.raises(PiezoError, match="cannot be inverted"):
        to_d(np.zeros((3, 6)), np.zeros((6, 6)))
    with pytest.raises(PiezoError, match="6x6"):
        to_d(np.zeros((3, 6)), np.eye(3))


def test_a_wrongly_shaped_tensor_is_refused():
    with pytest.raises(PiezoError, match="3x6"):
        from_vasp_order(np.zeros((3, 5)))


def test_the_longitudinal_coefficient_along_z_is_e33():
    e = np.zeros((3, 6))
    e[2, 2] = 1.5
    assert longitudinal(e, np.array([0.0, 0.0, 1.0])) == pytest.approx(1.5)
    assert longitudinal(e, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0)


def test_a_centrosymmetric_crystal_has_no_piezoelectric_response():
    assert "not piezoelectric" in symmetry_note(np.zeros((3, 6)))


def test_wurtzite_has_the_three_components_its_class_allows():
    """6mm keeps e15, e31 and e33 and nothing else."""
    e = np.zeros((3, 6))
    e[0, 4] = 0.3  # e15
    e[2, 0] = e[2, 1] = -0.5  # e31, e32
    e[2, 2] = 1.3  # e33
    note = symmetry_note(e)
    for name in ("e15", "e31", "e32", "e33"):
        assert name in note


def test_the_report_names_the_largest_component():
    e = np.zeros((3, 6))
    e[2, 2] = 1.46
    report = PiezoReport(e={"total": e}, source="OUTCAR")
    assert report.largest("total") == ("e33", pytest.approx(1.46))
    assert "e33" in report.text()
    with pytest.raises(PiezoError, match="no ionic"):
        report.largest("ionic")


# --------------------------------------------------------------------- F10 wavefunctions
def test_a_density_is_normalised_to_one_electron():
    cell = np.diag([4.0, 4.0, 4.0])
    psi = np.zeros((8, 8, 8), complex)
    psi[2, 2, 2] = 3 + 4j
    data, integral = to_grid(psi, "density", cell)
    assert integral == pytest.approx(1.0)
    assert (data >= 0).all()


def test_the_signed_components_keep_their_sign():
    cell = np.diag([4.0, 4.0, 4.0])
    psi = np.zeros((4, 4, 4), complex)
    psi[1, 1, 1] = -2 + 5j
    real, _ = to_grid(psi, "real", cell)
    imaginary, _ = to_grid(psi, "imaginary", cell)
    assert real[1, 1, 1] == pytest.approx(-2.0)
    assert imaginary[1, 1, 1] == pytest.approx(5.0)
    assert (real < 0).any()  # a density never would be


def test_an_unknown_quantity_lists_the_ones_there_are():
    with pytest.raises(WavefunctionError, match="unknown quantity"):
        to_grid(np.zeros((2, 2, 2), complex), "charge density please", np.eye(3))
    assert set(QUANTITIES) == {"density", "real", "imaginary"}


def test_a_missing_wavecar_is_named():
    from lumacryst.analysis.parchg import states

    with pytest.raises(WavefunctionError, match="not a file"):
        states("no-such-WAVECAR")


# ------------------------------------------------------------------------- F08 Bader
def test_bader_says_where_to_get_the_program_when_it_is_missing():
    ok, why = available("/definitely/not/here")
    if not ok:
        assert "theory.cm.utexas.edu" in why
        assert "does not ship it" in why


def test_a_population_is_not_a_charge():
    """The number people quote is valence minus population, and without the valence
    electron count there is no charge to report -- saying so beats guessing."""
    report = BaderReport(population=np.array([7.2, 6.8]), symbols=("O", "O"))
    with pytest.raises(BaderError, match="valence electron count"):
        _ = report.charge
    report.valence = np.array([6.0, 6.0])
    assert report.charge == pytest.approx([-1.2, -0.8])
    assert report.per_element()["O"] == pytest.approx(-1.0)


def test_the_report_says_whether_the_core_density_was_used():
    valence_only = BaderReport(population=np.array([1.0]), symbols=("H",), used_core=False)
    assert "valence density alone" in valence_only.text()
    with_core = BaderReport(population=np.array([1.0]), symbols=("H",), used_core=True)
    assert "all-electron" in with_core.text()


# ------------------------------------------------------------------ J10 defect energies
def test_a_formation_energy_is_built_term_by_term():
    states = [ChargeState(charge=0, energy=-100.5)]
    report = build(
        "V_O", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0,
        balance={"O": 1}, potentials={"O": -4.5},
    )  # fmt: skip
    # -100.5 - (-110.0) + (1 * -4.5) = 5.0
    assert report.formation_energies([0.0])[0][0] == pytest.approx(5.0)


def test_a_charged_state_moves_with_the_fermi_level():
    states = [ChargeState(charge=-1, energy=-100.2)]
    report = build("V", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0)
    at_zero = report.formation_energies([0.0])[-1][0]
    at_one = report.formation_energies([1.0])[-1][0]
    assert at_one - at_zero == pytest.approx(-1.0)  # q = -1, so slope is -1


def test_the_transition_level_is_where_two_stable_states_cross():
    states = [
        ChargeState(charge=+1, energy=-100.0),
        ChargeState(charge=0, energy=-100.5),
        ChargeState(charge=-1, energy=-100.2),
    ]
    report = build(
        "V_O", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0,
        balance={"O": 1}, potentials={"O": -4.5},
    )  # fmt: skip
    levels = report.transition_levels()
    # +1 is never the lowest anywhere in the gap, so it has no level of its own
    assert [(q, p) for q, p, _ in levels] == [(0, -1)]
    assert levels[0][2] == pytest.approx(0.3, abs=1e-3)
    assert report.stable_charge(0.1) == 0
    assert report.stable_charge(2.9) == -1


def test_the_levels_do_not_depend_on_the_chemical_potential():
    """A reservoir term shifts every line by the same amount, so the crossings stay."""
    states = [ChargeState(charge=0, energy=-100.5), ChargeState(charge=-1, energy=-100.2)]
    without = build("V", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0)
    with_mu = build(
        "V", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0,
        balance={"O": 1}, potentials={"O": -4.5},
    )  # fmt: skip
    assert without.transition_levels()[0][2] == pytest.approx(with_mu.transition_levels()[0][2])


def test_a_vacancy_removes_an_atom_and_the_balance_says_so():
    assert species_balance(["Si"] * 8, ["Si"] * 7) == {"Si": 1}
    assert species_balance(["Si"] * 8, ["Si"] * 7 + ["P"]) == {"Si": 1, "P": -1}
    assert species_balance(["Si"] * 8, ["Si"] * 8) == {}


def test_a_missing_chemical_potential_is_named_rather_than_assumed():
    with pytest.raises(DefectError, match="no chemical potential given for O"):
        reservoir_term({"O": 1}, {"Si": -5.0})


def test_an_uncorrected_charged_state_is_flagged():
    states = [ChargeState(charge=-2, energy=-100.0)]
    report = build("V", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=2.0)
    assert any("finite-size correction" in n for n in report.notes)


def test_nonsense_charge_states_are_refused():
    with pytest.raises(DefectError, match="no charge states"):
        build("V", bulk_energy=0.0, states=[], vbm=0.0, band_gap=1.0)
    with pytest.raises(DefectError, match="same charge state"):
        build(
            "V", bulk_energy=0.0, band_gap=1.0, vbm=0.0,
            states=[ChargeState(0, -1.0), ChargeState(0, -2.0)],
        )  # fmt: skip
    with pytest.raises(DefectError, match="almost certainly a mistake"):
        build("V", bulk_energy=0.0, states=[ChargeState(99, -1.0)], vbm=0.0, band_gap=1.0)
