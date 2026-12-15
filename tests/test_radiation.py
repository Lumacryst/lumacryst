"""Radiation damage (R37-R40): the physics; validation/radiation.py has the long checks."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import radiation as rad
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import SetRecoil, SetVelocities


def test_a_recoil_has_the_energy_and_direction_asked_for():
    atoms = bulk("Fe", cubic=True, a=2.87) * (3, 3, 3)
    out, report = rad.set_recoil(atoms, 4, 750.0, (1, 3, 5), crystal=True)
    v = out.get_velocities()[4]
    assert 0.5 * out.get_masses()[4] * float(v @ v) == pytest.approx(750.0)
    assert np.allclose(report.direction, np.array([1, 3, 5]) / np.sqrt(35))
    assert report.timestep * report.speed == pytest.approx(rad.STEP_LENGTH)
    assert "at rest" in report.summary() and "small for 750 eV" in report.summary()
    with pytest.raises(rad.RadiationError, match="no atom 99"):
        rad.set_recoil(atoms, 98, 10.0, (1, 0, 0))
    with pytest.raises(rad.RadiationError, match="no length"):
        rad.set_recoil(atoms, 0, 10.0, (0, 0, 0))
    with pytest.raises(rad.RadiationError, match="negative"):
        rad.set_recoil(atoms, 0, -1.0, (1, 0, 0))
    assert rad.format_energy(2500) == "2.5 keV" and rad.format_energy(40) == "40 eV"


def test_the_recoil_step_keeps_thermal_velocities_and_writes_itself_out():
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", cubic=True) * (3, 3, 3)))
    warm = SetVelocities(temperature=300.0, seed=2).apply(data)
    before = warm.structure.to_ase().get_velocities()
    step = SetRecoil(atom=5, energy=200.0, direction=(0.0, 0.0, 1.0), crystal=False)
    after = step.apply(warm).structure.to_ase().get_velocities()
    assert np.allclose(np.delete(after, 5, axis=0), np.delete(before, 5, axis=0))
    assert after[5, 2] > before[5, 2] and np.allclose(after[5, :2], before[5, :2])
    replaced = SetRecoil(atom=5, energy=200.0, direction=(0.0, 0.0, 1.0), crystal=False,
                         keep_thermal=False).apply(warm).structure.to_ase()  # fmt: skip
    assert np.allclose(replaced.get_velocities()[5, :2], 0.0)
    assert step.describe() == "Recoil of 200 eV on atom 6"
    scope = {"atoms": warm.structure.to_ase()}
    exec("\n".join(step.python()), scope)
    assert np.allclose(scope["atoms"].get_velocities(), after)


def test_displacements_per_atom():
    # Stoller's pair for iron: a 13.7 keV recoil is a 10 keV cascade; NRT gives 100
    assert rad.damage_energy(13700.0, 26, 55.845) == pytest.approx(10000.0, rel=0.005)
    assert [rad.nrt(t, 40.0) for t in (39, 40, 100, 1000)] == [0.0, 1.0, 1.0, 10.0]
    report = rad.displacements(13700.0, "Fe")
    assert report.nrt == pytest.approx(100.0, rel=0.005) and 0.3 < report.efficiency < 0.4
    assert "arc-dpa: 33." in report.summary()
    direct = rad.displacements(10000.0, "Fe", is_damage_energy=True)
    assert direct.damage == 10000.0 and direct.nrt == 100.0
    silicon = rad.displacements(5000.0, "Si", threshold=36.0)
    assert silicon.arc is None and "no constants" in silicon.summary()
    with pytest.raises(rad.RadiationError, match="give one"):
        rad.displacements(5000.0, "Si")
    with pytest.raises(rad.RadiationError, match="not an element"):
        rad.displacements(5000.0, "Xx")
    assert set(rad.ARC_DPA) == {"Fe", "Ni", "Cu", "Pd", "W", "Pt"}


def _damaged(perfect, donor: int, host: int):
    out = perfect.copy()
    positions = out.get_positions()
    positions[donor] = positions[host] - (0.5, 0.0, 0.0)
    positions[host] = positions[host] + (0.5, 0.0, 0.0)
    out.set_positions(positions)
    return out


def test_frenkel_pairs_and_clusters():
    perfect = bulk("Fe", cubic=True, a=2.87) * (5, 5, 5)
    warm = perfect.copy()
    warm.rattle(0.05, seed=1)
    assert rad.frame_defects(perfect, warm).n_vacancies == 0
    one = _damaged(warm, donor=10, host=200)
    found = rad.frame_defects(perfect, one)
    assert found.vacancies.tolist() == [10] and found.interstitial_sites.tolist() == [200]
    assert found.n_interstitials == 1
    two = _damaged(one, donor=12, host=202)
    series = rad.frenkel_pairs(perfect, [warm, one, two, one, warm], timestep=50.0)
    assert series.vacancies.tolist() == [0, 1, 2, 1, 0]
    assert (series.peak, series.peak_frame, series.surviving) == (2, 2, 0)
    assert series.times.tolist() == [0.0, 0.05, 0.1, 0.15, 0.2]
    assert "peak: 2 Frenkel pairs (frame 3, 0.1 ps)" in series.summary()
    assert series.table().splitlines()[3] == "3,0.1,2,2"
    with pytest.raises(rad.RadiationError, match="no frames"):
        rad.frenkel_pairs(perfect, [])

    lattice = rad.SiteLattice(perfect)
    cutoff = rad.suggested_cluster_cutoff(perfect)
    assert 2.87 < cutoff < 2.87 * np.sqrt(2)
    groups = rad.defect_clusters(lattice, lattice.defects(two), cutoff)
    # atoms 10 and 12 are second neighbours in this cell: one divacancy
    assert groups.vacancy_sizes.tolist() == [2] and groups.interstitial_sizes.tolist() == [2]
    assert "100 % in clusters of two or more" in groups.summary()
    assert groups.table().splitlines() == ["kind,cluster_size,clusters", "vacancies,2,1",
                                           "interstitials,2,1"]  # fmt: skip
    missing = perfect.copy()
    del missing[3]
    alone = rad.frenkel_pairs(perfect, [missing])
    assert alone.vacancies.tolist() == [1] and alone.interstitials.tolist() == [0]
    assert "different numbers of atoms" in alone.summary()
