"""What is drawn for large models and fixed atoms, and the training set's DFT folders
(the owner's report of 21 Dec, evening)."""

from __future__ import annotations

import numpy as np
from ase.build import bulk
from ase.constraints import FixAtoms

from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual import build as vb


def _fe(repeat: int) -> DataCollection:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True).repeat(repeat)
    atoms.set_initial_magnetic_moments([2.2] * len(atoms))
    return DataCollection(structure=Structure.from_ase(atoms))


def test_starting_moments_get_arrows_only_on_small_models() -> None:
    small, large = _fe(3), _fe(7)  # 54 and 686 atoms
    assert len(large.structure) >= vb.SOLID_FROM_ATOMS > len(small.structure)
    style = vb.Style()
    assert vb._vector_field(small, style) is not None
    assert vb._vector_field(large, style) is None
    chosen = vb._vector_field(large, vb.Style(vector_source="moments"))
    assert chosen is not None  # View → Vectors → Magnetic moments still draws them


def _per_atom(scene, n: int) -> np.ndarray:
    batch = next(b for b in scene.spheres if b.role == "atom")
    ids = np.asarray(batch.ids)
    return np.array([batch.colors[int(np.argmax(ids == i))] for i in range(n)])


def test_fixed_atoms_keep_a_colour_that_carries_data() -> None:
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    atoms.set_array("kind", np.arange(len(atoms), dtype=float))
    data = DataCollection(structure=Structure.from_ase(atoms))
    n = len(atoms)
    plain = _per_atom(vb.build_scene(data, vb.Style()), n)
    assert not np.allclose(plain[0], plain[5])  # element colours: fixed ones muted
    style = vb.Style(color_by="kind")
    coloured = _per_atom(vb.build_scene(data, style), n)
    expected = vb.atom_colors(data, style)
    assert np.allclose(coloured[:, :3], expected[:, :3])  # not muted
    ruled = vb.Style(colour_rules=(("index == 1", "#ffffff", "white"),))  # counts from 1
    colours = _per_atom(vb.build_scene(data, ruled), n)
    assert np.allclose(colours[0, :3], 1.0)  # the rule's white, not a grey
    assert not np.allclose(colours[1, :3], plain[5, :3])  # the other fixed one is muted


def test_previews_are_ball_and_stick_size_in_space_filling() -> None:
    numbers = np.array([6, 8])
    ball = vb.atom_radii(numbers, vb.Style())
    for mode in ("space-filling", "ball-and-stick", "stick", "wireframe"):
        assert np.allclose(vb.preview_radii(numbers, vb.Style(mode=mode)), ball), mode


def test_training_set_folders_carry_dipole_spin_and_job_scripts(tmp_path) -> None:
    from lumacryst.builders import training_set as ts
    from lumacryst.io.jobscripts import JobSpec

    recipe = ts.Recipe(families=("equilibrium", "surface", "isolated"))
    training = ts.generate(bulk("Cu", "fcc", a=3.61, cubic=True), recipe)
    ts.write_dft(training, tmp_path, job=JobSpec(scheduler="slurm", walltime="01:00:00"))
    folders = sorted(p for p in tmp_path.iterdir() if p.is_dir())
    kinds = {p.name.split("_", 1)[1]: p for p in folders}
    surface = next(p for p in folders if "surface" in p.name)
    atom = next(p for p in folders if "IsolatedAtom" in p.name)
    bulk_run = kinds["equilibrium"]
    assert "LDIPOL" in (surface / "INCAR").read_text()
    assert "LDIPOL" not in (bulk_run / "INCAR").read_text()
    assert "ISPIN = 2" in (atom / "INCAR").read_text().replace("  ", " ")
    assert "vasp_gam" in (atom / "job.sh").read_text()
    assert "vasp_std" in (bulk_run / "job.sh").read_text()
    submit = (tmp_path / "submit_all.sh").read_text()
    assert all(p.name in submit for p in folders) and "sbatch job.sh" in submit
    plain = tmp_path / "plain"
    ts.write_dft(training, plain, settings=ts.default_settings().__class__(
        task="static", dipole="off"))  # fmt: skip
    assert not (plain / "submit_all.sh").exists()
    assert all("LDIPOL" not in (p / "INCAR").read_text() for p in plain.iterdir() if p.is_dir())


def test_noble_gases_fill_their_space():
    """A potentiostat's Ne layer looked full of holes in space-filling: Ne was drawn
    from its covalent radius (0.58 Å). It is now its van der Waals size (22 Dec)."""
    from ase import Atoms
    from ase.build import fcc111

    from lumacryst.core.data import Structure
    from lumacryst.visual.build import Style, atom_radii

    slab = fcc111("Mg", (3, 4, 4), a=4.5, vacuum=10.0)
    top = slab.positions[:, 2].max() + 16.0
    slab += Atoms("Ne12", positions=[[3.19 * x, 3.19 * y, top] for x in range(3) for y in range(4)])
    s = Structure.from_ase(slab)
    r = atom_radii(np.asarray(s.numbers), Style(mode="space-filling"), s)
    assert abs(r[-1] - 1.54) < 1e-5 and 2 * r[-1] > 3.0  # neighbours 3.19 Å apart
    assert r[0] < 1.7  # the metal is still drawn touching, not at its vdW size
