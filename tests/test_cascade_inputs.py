"""R41: LAMMPS inputs for a cascade, and dumps that give atom types only."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import radiation as rad
from lumacryst.io import cascade_inputs as ci
from lumacryst.io import trajectory as tr


def _kicked(atoms, index=0, energy=1000.0):
    rng = np.random.default_rng(3)
    atoms = atoms.copy()
    atoms.set_velocities(rng.normal(0, 0.01, (len(atoms), 3)))
    out, _report = rad.set_recoil(atoms, index, energy, (1, 3, 5), crystal=True)
    return out


def test_the_data_file_keeps_the_recoil_in_lammps_units(tmp_path):
    atoms = _kicked(bulk("Fe", "bcc", 2.855, cubic=True) * (8, 8, 8), index=100)
    result = ci.write(atoms, tmp_path, ci.CascadeSettings(potential="Fe.eam.fs",
                                                          pair_style="eam/fs"))  # fmt: skip
    assert [p.name for p in result.files] == ["cascade.data", "in.lammps"]
    data = (tmp_path / "cascade.data").read_text()
    row = next(line.split() for line in data.split("Velocities")[1].splitlines()
               if line.split()[:1] == ["101"])  # fmt: skip
    speed = np.linalg.norm([float(x) for x in row[1:4]])  # Å/ps in metal units
    from ase import units

    expected = np.linalg.norm(atoms.get_velocities()[100]) * units.fs * 1000  # Å/ps
    assert speed == pytest.approx(expected, rel=1e-6)
    assert speed == pytest.approx(rad.recoil_speed(55.845, 1000.0) * 1000, rel=0.01)
    # the first step moves the recoil no more than the set distance
    assert result.first_step * speed <= ci.STEP_LENGTH * (1 + 1e-9)


def test_the_script_has_what_a_cascade_needs():
    atoms = _kicked(bulk("Fe", "bcc", 2.855, cubic=True) * (8, 8, 8))
    settings = ci.CascadeSettings(potential="Fe.eam.fs", pair_style="eam/fs",
                                  stopping_table="Fe.stop", run_time=5.0)  # fmt: skip
    text = ci.script(atoms, settings)
    for line in ("read_data cascade.data", "pair_style eam/fs", "pair_coeff * * Fe.eam.fs Fe",
                 "fix dt all dt/reset 1 NULL 0.002 0.02 units box",
                 "fix stopping all electron/stopping 10 Fe.stop",
                 "group border subtract all inner", "fix integrate all nve",
                 "fix stop all halt 10 v_simtime > 5 error continue",
                 "dump frames all custom 100 cascade.dump id type element x y z"):  # fmt: skip
        assert line in text, line
    assert "dump_modify frames element Fe sort id every/time 0.1 first yes" in text
    assert "velocity" not in text  # the velocities come from the data file


def test_zbl_and_the_type_order():
    atoms = _kicked(bulk("FeNi", "cesiumchloride", 2.9) * (6, 6, 6))
    settings = ci.CascadeSettings(potential="FeNi.eam.alloy", zbl=True, elements=("Fe", "Ni"))
    lines = ci.pair_lines(settings, ci.type_order(atoms, settings.elements))
    assert lines[0] == "pair_style hybrid/overlay eam/alloy zbl 1 2"
    assert lines[1] == "pair_coeff * * eam/alloy FeNi.eam.alloy Fe Ni"
    assert lines[2:] == ["pair_coeff 1 1 zbl 26 26", "pair_coeff 1 2 zbl 26 28",
                         "pair_coeff 2 2 zbl 28 28"]  # fmt: skip
    with pytest.raises(ci.CascadeInputError, match="leaves out Ni"):
        ci.type_order(atoms, ("Fe",))
    custom = ci.CascadeSettings(pair_style="custom", custom_lines="pair_coeff * * x Fe")
    with pytest.raises(ci.CascadeInputError, match="pair_style line"):
        ci.pair_lines(custom, ["Fe"])


def test_the_border_is_a_shell_of_the_thickness_asked_for_in_a_tilted_box_too():
    for atoms in (bulk("Cu", "fcc", 3.61, cubic=True) * (8, 8, 8),
                  bulk("Cu", "fcc", 3.61) * (10, 10, 10)):  # fmt: skip
        cell = ci._lammps_cell(atoms)
        region, _f = ci.inner_region(cell, 4.0)
        values = [float(x) for x in region.split()[3:12]]
        xlo, xhi, ylo, yhi, zlo, zhi, xy, xz, yz = values
        inner = np.array([[xhi - xlo, 0, 0], [xy, yhi - ylo, 0], [xz, yz, zhi - zlo]])
        origin = np.array([xlo, ylo, zlo])
        # every face of the inner prism is 4 Å inside the matching face of the box
        for k in range(3):
            j, m = (k + 1) % 3, (k + 2) % 3
            normal = np.cross(cell[j], cell[m])
            normal /= np.linalg.norm(normal)
            assert abs(origin @ normal) == pytest.approx(4.0, abs=1e-5)
            far = cell[k] @ normal - (origin + inner[k]) @ normal
            assert far == pytest.approx(4.0, abs=1e-5)
    with pytest.raises(ci.CascadeInputError, match="too little"):
        ci.inner_region(ci._lammps_cell(bulk("Cu", "fcc", 3.61, cubic=True) * (2, 2, 2)), 4.0)


def test_inputs_are_refused_without_velocities_or_a_periodic_box(tmp_path):
    settings = ci.CascadeSettings(potential="Cu.eam.alloy")
    with pytest.raises(ci.CascadeInputError, match="no velocities"):
        ci.write(bulk("Cu", cubic=True) * (6, 6, 6), tmp_path, settings)
    slab = _kicked(bulk("Cu", cubic=True) * (6, 6, 6))
    slab.pbc = (True, True, False)
    with pytest.raises(ci.CascadeInputError, match="periodic"):
        ci.write(slab, tmp_path, settings)


_DUMP = ("ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n3\nITEM: BOX BOUNDS pp pp pp\n"
         "0 5\n0 5\n0 5\nITEM: ATOMS id type x y z\n1 1 0 0 0\n2 2 1 1 1\n3 1 2 2 2\n")  # fmt: skip


def test_a_dump_with_types_only_is_read_with_the_elements_chosen(tmp_path):
    path = tmp_path / "run.lammpstrj"
    path.write_text(_DUMP.format(step=0) + _DUMP.format(step=10))
    assert tr.dump_types(path) == [1, 2]
    assert tr.TrajectoryReader(path)[0].get_chemical_symbols() == ["H", "He", "H"]  # as it was
    with pytest.raises(tr.TrajectoryError, match="Qq is not an element"):
        tr.check_species({1: "Fe", 2: "qq"}, [1, 2])
    tr.remember_species(path, tr.check_species({1: "fe", 2: "CR"}, [1, 2]))
    reader = tr.TrajectoryReader(path)
    frame = reader[1]
    assert frame.get_chemical_symbols() == ["Fe", "Cr", "Fe"]
    assert frame.get_masses()[1] == pytest.approx(51.996, abs=0.01)
    # a dump that names its elements is left alone
    named = tmp_path / "named.lammpstrj"
    named.write_text(_DUMP.format(step=0).replace("id type x y z", "id type element x y z")
                     .replace("1 1 0 0 0", "1 1 Fe 0 0 0").replace("2 2 1 1 1", "2 2 Cr 1 1 1")
                     .replace("3 1 2 2 2", "3 1 Fe 2 2 2"))  # fmt: skip
    assert tr.dump_types(named) is None


def test_the_elements_are_guessed_from_the_lammps_files_beside_the_dump(tmp_path):
    path = tmp_path / "dump.cascade"
    path.write_text(_DUMP.format(step=0))
    (tmp_path / "in.cascade").write_text(
        "units metal\npair_style eam/alloy\npair_coeff * * FeCr.eam.alloy Fe Cr # comment\n"
    )
    assert tr.guess_species(path, [1, 2]) == {1: "Fe", 2: "Cr"}
    other = tmp_path / "b"
    other.mkdir()
    (other / "dump.x").write_text(_DUMP.format(step=0))
    (other / "start.data").write_text("Masses\n\n1 58.69 # Ni\n2 55.845 # Fe\n")
    assert tr.guess_species(other / "dump.x", [1, 2]) == {1: "Ni", 2: "Fe"}
