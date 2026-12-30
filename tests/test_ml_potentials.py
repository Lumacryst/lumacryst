"""Machine-learned potentials: training set (R01), training files (R02), errors (R03)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from lumacryst.analysis import ml_errors as me
from lumacryst.builders import training_set as ts
from lumacryst.io import ml_training as mt


@pytest.fixture(scope="module")
def copper():
    return bulk("Cu", "fcc", a=3.61, cubic=True)


@pytest.fixture(scope="module")
def default_set(copper):
    return ts.generate(copper)


def test_default_recipe_families_and_sizes(default_set):
    counts = default_set.counts()
    expected = {"equilibrium": 1, "volume": 8, "shear": 6, "rattle": 12, "strain+rattle": 6,
                "vacancy": 3, "surface": 6, "IsolatedAtom": 1}  # fmt: skip
    assert counts == expected
    assert default_set.supercell == (3, 3, 3)
    assert all(len(f) <= 200 for f in default_set.frames)
    for f in default_set.frames:
        assert set(f.arrays) == {"numbers", "positions"} and f.calc is None


def test_strains_rattles_and_vacancies_are_what_they_say(copper, default_set):
    v0 = copper.repeat((3, 3, 3)).get_volume()
    volumes = sorted(f.get_volume() / v0 for f in default_set.frames
                     if f.info["config_type"] == "volume")  # fmt: skip
    expected = sorted((1 + s) ** 3 for s in (-0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04))
    assert np.allclose(volumes, expected)
    ref = copper.repeat((3, 3, 3)).positions
    nn = 3.61 / np.sqrt(2)
    for fraction in (0.02, 0.05, 0.10):
        moves = np.concatenate([f.positions - ref for f in default_set.frames
                                if f.info["config_type"] == "rattle"
                                and f.info["sigma"] == round(fraction * nn, 4)])  # fmt: skip
        assert moves.std() == pytest.approx(fraction * nn, rel=0.1)
    holes = [f for f in default_set.frames if f.info["config_type"] == "vacancy"]
    assert all(len(f) == 107 for f in holes)
    surfaces = [f for f in default_set.frames if f.info["config_type"] == "surface"]
    assert {f.info["miller"] for f in surfaces} == {"100", "110", "111"}
    for slab in surfaces:
        z = slab.positions @ (np.cross(slab.cell[0], slab.cell[1])
                              / np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))  # fmt: skip
        assert slab.cell.lengths()[2] - np.ptp(z) == pytest.approx(12.0, abs=0.6)
    lone = next(f for f in default_set.frames if f.info["config_type"] == "IsolatedAtom")
    assert len(lone) == 1 and np.allclose(lone.cell.lengths(), 15.0)


def test_seed_makes_it_reproducible(copper):
    a = ts.generate(copper, ts.Recipe(families=("rattle",), seed=3))
    b = ts.generate(copper, ts.Recipe(families=("rattle",), seed=3))
    c = ts.generate(copper, ts.Recipe(families=("rattle",), seed=4))
    assert all(np.allclose(x.positions, y.positions) for x, y in zip(a.frames, b.frames,
                                                                    strict=True))  # fmt: skip
    assert not np.allclose(a.frames[0].positions, c.frames[0].positions)


def test_substitutions_and_limits(copper):
    t = ts.generate(copper, ts.Recipe(families=("substitution",),
                                      substitutions=(("Cu", "Ni", 0.25),)))  # fmt: skip
    symbols = t.frames[0].get_chemical_symbols()
    assert symbols.count("Ni") == 27 and len(t.frames) == 2
    small = ts.generate(copper, ts.Recipe(families=("equilibrium", "isolated"), max_atoms=50))
    assert small.counts() == {"IsolatedAtom": 1} and any("limit" in n for n in small.notes)
    with pytest.raises(ts.TrainingSetError, match="unknown"):
        ts.generate(copper, ts.Recipe(families=("bogus",)))


def _fake_runs(training, folder):
    """Each structure's folder gets an EMT 'run' in extended XYZ, as a stand-in."""
    for k, atoms in enumerate(training.frames):
        x = atoms.copy()
        x.calc = EMT()
        results = {"energy": x.get_potential_energy(), "forces": x.get_forces(),
                   "stress": x.get_stress()}  # fmt: skip
        x.calc = SinglePointCalculator(x, **results)
        name = atoms.info["config_type"].replace(" ", "_").replace("+", "_")
        sub = folder / f"{k:04d}_{name}"
        sub.mkdir(parents=True, exist_ok=True)
        write(sub / "result.extxyz", x)


def test_dft_folders_collect_and_split(copper, tmp_path):
    t = ts.generate(copper, ts.Recipe(families=("equilibrium", "volume", "isolated")))
    written = ts.write_dft(t, tmp_path)
    assert len(written) == len(t.frames)
    assert all((p / "INCAR").is_file() and (p / "POSCAR").is_file() for p in written)
    assert "NSW = 0" in (written[0] / "INCAR").read_text().replace("  ", " ")
    assert len(read(tmp_path / "structures.extxyz", index=":")) == len(t.frames)
    lreal = {
        line.split("!")[0].replace(" ", "")
        for p in written
        for line in (p / "INCAR").read_text().splitlines()
        if line.startswith("LREAL")
    }
    assert lreal == {"LREAL=.FALSE."}  # the 108-atom cells as well as the free atom
    _fake_runs(t, tmp_path)
    (tmp_path / "9999_unfinished").mkdir()
    got = ts.collect(tmp_path)
    assert len(got.frames) == len(t.frames) and any("unfinished" in n for n in got.notes)
    first = got.frames[0]
    assert {"REF_energy", "REF_stress", "config_type"} <= set(first.info)
    assert first.arrays["REF_forces"].shape == (len(first), 3)
    train, test = ts.split(got.frames, 0.25)
    assert len(test) == 2 and all(f.info["config_type"] == "volume" for f in test)
    assert any(f.info["config_type"] == "IsolatedAtom" for f in train)


@pytest.fixture(scope="module")
def collected(copper, tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    t = ts.generate(copper, ts.Recipe(families=("equilibrium", "volume", "rattle",
                                                "isolated")))  # fmt: skip
    _fake_runs(t, folder)
    return ts.collect(folder).frames


def test_mace_files(collected, tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    train, test = ts.split(collected, 0.2)
    job = JobSpec(scheduler="slurm", gpus_per_node=1, partition="gpu")
    written = mt.write_mace(train, test, tmp_path, mt.MaceSettings(size="small", epochs=50), job)
    script = (tmp_path / "train.sh").read_text()
    for flag in ("--energy_key=REF_energy", "--forces_key=REF_forces", "--stress_key=REF_stress",
                 "--E0s=isolated", "--hidden_irreps='64x0e'", "--max_num_epochs=50",
                 "--start_swa=40", "mace_eval_configs --configs=test.xyz"):  # fmt: skip
        assert flag in script
    # owner, 26 Dec: train.sh evaluated model.model, stage one's checkpoint from before
    # stage two (copper: 279 against 98.7 meV/atom on a volume cell); now the final model
    assert "--model=model_stagetwo.model" in script
    assert "create_lammps_model.py model_stagetwo.model" in script
    assert mt.mace_model_file(mt.MaceSettings(swa=False)) == "model.model"
    assert mt.mace_model_file(mt.MaceSettings(foundation="medium")) == "model.model"
    job = (tmp_path / "job.sh").read_text()
    assert "#SBATCH --gpus-per-node=1" in job and "bash train.sh" in job
    assert "#SBATCH --ntasks-per-node=1" in job
    back = read(tmp_path / "train.xyz", index=":")
    assert len(back) == len(train) and "REF_energy" in back[0].info
    assert "REF_forces" in back[1].arrays
    assert [p.name for p in written.files][:2] == ["train.xyz", "test.xyz"]


def test_nep_files_and_virial_sign(collected, tmp_path):
    train, test = ts.split(collected, 0.2)
    written = mt.write_nep(train, test, tmp_path, mt.NepSettings(cutoff=(5.0, 4.0)))
    assert "type        1 Cu" in (tmp_path / "nep.in").read_text()
    assert any("isolated" in n for n in written.notes)
    lines = (tmp_path / "train.xyz").read_text().splitlines()
    n = int(lines[0])
    assert "properties=species:S:1:pos:R:3:force:R:3" in lines[1]
    words = dict(w.split("=", 1) for w in lines[1].replace('"', "").replace(
        "lattice=", "lattice=").split(" ") if "=" in w)  # fmt: skip
    first = next(f for f in train if len(f) > 1)
    assert float(words["energy"]) == pytest.approx(first.info["REF_energy"])
    assert len(lines[2].split()) == 7 and len(lines) >= n + 2
    # compressed copper: GPUMD's virial is positive when compressed
    squeezed = next(f for f in collected if f.info["config_type"] == "volume"
                    and f.get_volume() < 0.95 * first.get_volume())  # fmt: skip
    text = mt.nep_frame(squeezed)
    virial = [float(x) for x in text.splitlines()[1].split('virial="')[1].split('"')[0].split()]
    assert virial[0] > 0 and virial[4] > 0 and virial[8] > 0
    assert np.allclose(virial[0], -squeezed.get_volume() * squeezed.info["REF_stress"][0])


def test_run_files(copper, tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    script, data = mt.lammps_run(copper, "mace", "cu.model-lammps.pt", ["Cu"])
    assert "pair_style    mace no_domain_decomposition" in script
    assert "pair_coeff    * * cu.model-lammps.pt Cu" in script and "1 atom types" in data
    nep, _ = mt.lammps_run(copper, "nep", "nep.txt", ["Cu"])
    assert "pair_style    nep\n" in nep and "pair_coeff    * * nep.txt" in nep
    with pytest.raises(mt.TrainingFilesError, match="does not know"):
        mt.lammps_run(copper, "nep", "nep.txt", ["Ni"])
    w = mt.write_run(copper, tmp_path, "gpumd", "nep.txt", job=JobSpec(gpus_per_node=1))
    assert (tmp_path / "run.in").read_text().splitlines()[1] == "potential     nep.txt"
    assert "gpumd" in (tmp_path / "job.sh").read_text() and len(w.files) == 3


def test_parity_from_predictions_with_known_errors(collected, tmp_path):
    rng = np.random.default_rng(1)
    frames = []
    for f in collected:
        g = f.copy()
        g.info = dict(f.info)
        g.arrays["REF_forces"] = f.arrays["REF_forces"]
        g.info["MACE_energy"] = f.info["REF_energy"] + 0.002 * len(f)  # +2 meV/atom
        g.arrays["MACE_forces"] = f.arrays["REF_forces"] + rng.normal(0, 0.05, (len(f), 3))
        if "REF_stress" in f.info:
            g.info["MACE_stress"] = np.asarray(f.info["REF_stress"]) + 0.001
        frames.append(g)
    write(tmp_path / "pred.xyz", frames, format="extxyz", write_results=False)
    p = me.from_extxyz(tmp_path / "pred.xyz")
    assert p.energy.stats()["rmse"] == pytest.approx(2.0, abs=1e-6)
    assert p.forces.stats()["rmse"] == pytest.approx(50.0, rel=0.05)
    assert p.stress.stats()["mae"] == pytest.approx(0.160218, rel=1e-4)
    assert "by config_type" in p.summary() and "rattle" in p.summary()
    exact = me.evaluate([f for f in collected if len(f) > 1][:3], "emt")
    assert exact.energy.stats()["max"] < 1e-6 and exact.forces.stats()["max"] < 1e-3


def test_parity_from_gpumd_and_learning_curves(tmp_path):
    (tmp_path / "test.xyz").write_text(
        '2\nenergy=-1 lattice="3 0 0 0 3 0 0 0 3" config_type=bulk '
        "properties=species:S:1:pos:R:3:force:R:3\nCu 0 0 0 0 0 0\nCu 1.5 1.5 1.5 0 0 0\n"
        '1\nenergy=-1 lattice="3 0 0 0 3 0 0 0 3" config_type=surface_slab '
        "properties=species:S:1:pos:R:3:force:R:3\nCu 0 0 0 0 0 0\n"
    )
    np.savetxt(tmp_path / "energy_test.out", [[-3.01, -3.0], [-2.5, -2.52]])
    np.savetxt(tmp_path / "force_test.out", [[0.1, 0, 0, 0.0, 0, 0]] * 3)
    np.savetxt(tmp_path / "virial_test.out", [[0.1] * 6 + [0.12] * 6, [0.0] * 6 + [-1e6] * 6])
    p = me.from_gpumd(tmp_path)
    assert p.energy.stats()["rmse"] == pytest.approx(np.sqrt((10**2 + 20**2) / 2))
    assert set(p.energy.kinds) == {"bulk", "surface slab"}
    assert p.forces.stats()["n"] == 9 and p.stress.stats()["n"] == 6
    assert p.stress.stats()["mae"] == pytest.approx(20.0)
    loss = ("# version 1\n# generation total L1 L2 ...\n"
            "100 1 0.1 0.1 0.01 0.1 0.02 0.012 0.11 0.03\n"
            "200 0.5 0.1 0.1 0.005 0.08 0.01 0.006 0.09 0.02\n")  # fmt: skip
    (tmp_path / "loss.out").write_text(loss)
    curve = me.learning_curve(tmp_path)
    assert curve.label == "generation" and curve.series["energy, test"][-1] == 0.006
    results = tmp_path / "mace" / "results"
    results.mkdir(parents=True)
    lines = [{"mode": "opt", "epoch": 0, "loss": 1.0},
             {"mode": "eval", "epoch": 0, "rmse_e_per_atom": 0.05, "rmse_f": 0.2},
             {"mode": "eval", "epoch": 10, "rmse_e_per_atom": 0.01, "rmse_f": 0.08}]  # fmt: skip
    (results / "model_run-1_train.txt").write_text("\n".join(json.dumps(x) for x in lines))
    curve = me.learning_curve(tmp_path / "mace")
    assert curve.label == "epoch" and list(curve.x) == [0, 10]
    assert curve.series["rmse_f"][-1] == 0.08


# ---------------------------------------------------- concentrated alloys (17 Dec 2026)
RHEA = "Nb 5-35 Mo 5-35 Ta 5-35 W 5-35"


@pytest.fixture(scope="module")
def tungsten():
    return bulk("W", "bcc", a=3.17, cubic=True)


@pytest.fixture(scope="module")
def alloy_set(tungsten):
    recipe = ts.Recipe(
        families=(*ts.DEFAULT_FAMILIES, "random alloy"), alloy=ts.parse_alloy(RHEA), alloy_cells=12
    )
    return ts.generate(tungsten, recipe)


def test_alloy_ranges_are_read_and_checked():
    assert ts.parse_alloy("Nb 5-35, Mo 5-35; ta 30 W 5-35%") == (
        ("Nb", 5.0, 35.0), ("Mo", 5.0, 35.0), ("Ta", 30.0, 30.0), ("W", 5.0, 35.0),
    )  # fmt: skip
    bad = {
        "Nb 5-35 Mo": "an element and a range",
        "Xx 5-35 W 5-35": "not an",
        "Nb 10-20 W 10-20": "no composition fits",
        "W 100": "two elements",
        "Nb 5-35 Nb 5-35": "twice",
        "Nb 35-5 W 65-95": "between 0 and 100",
    }
    for text, why in bad.items():
        with pytest.raises(ts.TrainingSetError, match=why):
            ts.parse_alloy(text)


def test_random_alloy_cells_stay_inside_the_ranges(alloy_set):
    cells = [f for f in alloy_set.frames if f.info["config_type"] == "random alloy"]
    assert len(cells) == 4 * 12  # as made, rattled, strained, with a vacancy
    made = cells[::4]
    one_atom = 100 / len(made[0])
    shares = []
    for f in made:
        symbols = np.array(f.get_chemical_symbols())
        share = {e: 100 * np.mean(symbols == e) for e in ("Nb", "Mo", "Ta", "W")}
        assert all(5 - one_atom <= x <= 35 + one_atom for x in share.values()), share
        shares.append(share)
    # the first third is pushed to the edges: some element at its largest share
    assert all(max(s.values()) >= 35 - one_atom for s in shares[:4])
    vacancies = cells[3::4]
    assert all(len(v) == len(made[0]) - 1 for v in vacancies)
    assert {v.info["vacancy"] for v in vacancies} == {"Mo", "Nb", "Ta", "W"}


def test_random_alloy_volumes_follow_vegard(alloy_set, tungsten):
    made = [f for f in alloy_set.frames if f.info["config_type"] == "random alloy"][::4]
    v_w = tungsten.get_volume() / len(tungsten)
    for f in made:
        symbols = f.get_chemical_symbols()
        expected = v_w * np.mean([ts.atomic_volume(e) for e in symbols]) / ts.atomic_volume("W")
        assert f.get_volume() / len(f) == pytest.approx(expected, rel=1e-9)


def test_alloy_surfaces_and_isolated_atoms(alloy_set):
    surfaces = [f for f in alloy_set.frames if f.info["config_type"] == "alloy surface"]
    assert len(surfaces) == 3 * 6  # three low-index faces at six compositions
    for slab in surfaces:
        assert len(set(slab.get_chemical_symbols())) == 4
        heights = slab.positions[:, 2]
        assert heights.max() - heights.min() < slab.cell[2, 2] - 8  # the vacuum is kept
    isolated = {f.get_chemical_symbols()[0] for f in alloy_set.frames
                if f.info["config_type"] == "IsolatedAtom"}  # fmt: skip
    assert isolated == {"Nb", "Mo", "Ta", "W"}


def test_every_element_of_the_ranges_is_also_built_alone(tungsten, alloy_set):
    unaries = [f for f in alloy_set.frames if f.info["config_type"] == "unary"]
    by_element = {}
    for f in unaries:
        (element,) = set(f.get_chemical_symbols())
        by_element.setdefault(element, []).append(f)
    assert set(by_element) == {"Nb", "Mo", "Ta"}  # W is the open crystal: it has its own
    for element, frames in by_element.items():
        assert len(frames) == 8, element
        sizes = sorted(len(f) for f in frames)
        assert sizes[0] == sizes[-1] - 1  # one of them has a vacancy
        assert len(frames[0]) == len(tungsten.repeat((3, 3, 3)))  # the alloy's own lattice
    recipe = ts.Recipe(families=("random alloy",), alloy=ts.parse_alloy(RHEA), alloy_cells=3,
                       unaries=False)  # fmt: skip
    assert not [f for f in ts.generate(tungsten, recipe).frames
                if f.info["config_type"] == "unary"]  # fmt: skip


def test_alloy_sites_of_a_compound_are_the_named_ones():
    salt = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    recipe = ts.Recipe(families=("random alloy",), alloy=ts.parse_alloy("Na 40-60 K 40-60"),
                       alloy_cells=3)  # fmt: skip
    frames = ts.generate(salt, recipe).frames
    pure = [f for f in frames if f.info["config_type"] == "unary"]
    assert pure and all(set(f.get_chemical_symbols()) == {"K", "Cl"} for f in pure)  # KCl
    for f in [f for f in frames if f.info["config_type"] != "unary"][::4]:
        symbols = np.array(f.get_chemical_symbols())
        assert np.sum(symbols == "Cl") == len(f) // 2  # the anions untouched
        assert set(symbols) == {"Na", "K", "Cl"}


def test_a_disordered_cell_gets_vacancies_per_element():
    cell = bulk("W", "bcc", a=3.22, cubic=True).repeat((3, 3, 3))
    symbols = np.array(["Nb", "Mo", "Ta", "W"] * 14)[: len(cell)]
    np.random.default_rng(0).shuffle(symbols)
    cell.set_chemical_symbols(list(symbols))
    got = ts.generate(cell, ts.Recipe(families=("vacancy",)))
    assert got.counts() == {"vacancy": 4 * 2 * 3}  # 2 sites per element, as made + 2 rattles
    assert any("disordered" in n for n in got.notes)
    ordered = ts.generate(bulk("Cu", "fcc", a=3.61, cubic=True), ts.Recipe(families=("vacancy",)))
    assert ordered.counts() == {"vacancy": 3}  # one orbit, as before


def _md_run(folder, temperature, frames=30):
    from ase import units
    from ase.md.langevin import Langevin

    folder.mkdir(parents=True)
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    atoms.calc = EMT()
    dyn = Langevin(atoms, 2 * units.fs, temperature_K=temperature, friction=0.02,
                   rng=np.random.default_rng(1))  # fmt: skip
    out = []
    for _ in range(frames):
        dyn.run(3)
        x = atoms.copy()
        results = {"energy": atoms.get_potential_energy(), "forces": atoms.get_forces(),
                   "stress": atoms.get_stress()}  # fmt: skip
        x.calc = SinglePointCalculator(x, **results)
        out.append(x)
    write(folder / "md.extxyz", out)


def test_md_runs_are_collected_frame_by_frame_and_split_by_run(tmp_path):
    for t in (600, 900, 1200, 1500):
        _md_run(tmp_path / "melt" / f"run_{t}K", t)
    got = ts.collect(tmp_path / "melt", every=5, skip=10)
    assert len(got.frames) == 4 * 4  # frames 10, 15, 20, 25 of each run
    assert {f.info["frame"] for f in got.frames} == {10, 15, 20, 25}
    assert {f.info["config_type"] for f in got.frames} == {"run_600K", "run_900K", "run_1200K",
                                                           "run_1500K"}  # fmt: skip
    for f in got.frames:
        f.info["config_type"] = "melt"  # one kind with four runs
    train, test = ts.split(got.frames, 0.25, seed=3)
    test_runs = {f.info["run"] for f in test}
    assert len(test_runs) == 1 and len(test) == 4  # one whole run, never parts of runs
    assert not test_runs & {f.info["run"] for f in train}
    one = ts.collect(tmp_path / "melt" / "run_600K", every=2)
    _train, end = ts.split(one.frames, 0.2)
    assert [f.info["frame"] for f in end] == [f.info["frame"] for f in one.frames][-3:]
    assert len(ts.collect(tmp_path / "melt").frames) == 4  # the last frame of each


def test_finetuning_commands():
    def command(**kw):
        return " ".join(mt.mace_command(mt.MaceSettings(epochs=100, **kw), True))

    mp = command(foundation="medium")
    assert "--foundation_model=medium --multiheads_finetuning=True" in mp
    assert "--pt_train_file" not in mp and "--hidden_irreps" not in mp and "--r_max" not in mp
    assert "--E0s=isolated" in mp and "--swa" not in mp
    assert "--pt_train_file=omat" in command(foundation="medium-omat-0")
    assert "--pt_train_file=matpes_pbe" in command(foundation="mace-matpes-pbe-0")
    assert "--multiheads_finetuning=False" in command(foundation="medium-mpa-0")
    assert "--multiheads_finetuning=False" in command(foundation="medium", multihead=False)
    assert "--multiheads_finetuning=False" in command(foundation="/models/mine.model")
    no_atoms = " ".join(mt.mace_command(mt.MaceSettings(foundation="medium"), False))
    assert "--E0s=estimated" in no_atoms  # multihead refuses "average"


def test_finetuning_files_say_what_they_download(collected, tmp_path):
    train, test = ts.split(collected, 0.2)
    written = mt.write_mace(train, test, tmp_path / "a", mt.MaceSettings(foundation="medium"))
    script = (tmp_path / "a" / "train.sh").read_text()
    assert "mace_mp(model='medium')" in script and "replay data" in script
    written = mt.write_mace(train, test, tmp_path / "b", mt.MaceSettings(foundation="medium-mpa-0"))
    assert any("naively" in n for n in written.notes)
    assert "replay data" not in (tmp_path / "b" / "train.sh").read_text()


def test_strained_copies_of_the_supercell_share_its_k_mesh(copper, tmp_path):
    """Reported 26 Dec: at k-spacing 0.20 the -4 % volume cell of copper got 4x4x4 and
    the other volume cells 3x3x3 (2*pi/(L*0.20) = 3.02 against 2.99), a step in the
    E(V) curve. Every strained copy of the supercell now keeps its mesh; slabs keep
    their own."""
    from dataclasses import replace

    t = ts.generate(copper, ts.Recipe(families=("equilibrium", "volume", "shear", "rattle",
                                                "vacancy", "surface", "isolated")))  # fmt: skip
    ts.write_dft(t, tmp_path, settings=replace(ts.default_settings(), kspacing=0.20))
    meshes = {}
    for sub in sorted(p for p in tmp_path.iterdir() if p.is_dir()):
        family = sub.name.split("_", 1)[1]
        meshes.setdefault(family, set()).add((sub / "KPOINTS").read_text().splitlines()[3])
    bulk = set().union(*(meshes[f] for f in ("equilibrium", "volume", "shear", "rattle",
                                             "vacancy")))  # fmt: skip
    assert bulk == {"3 3 3"}
    assert all(m.endswith(" 1") for m in meshes["surface"])
    assert meshes["IsolatedAtom"] == {"1 1 1"}


def test_cores_grow_with_the_structure_and_ncore_follows():
    """Owner, 26 Dec: 32 cores for a one-atom structure make no sense, and the writer
    should set NCORE. Tasks: about one per four atoms, a power of two, 4 to the job's."""
    assert [ts.tasks_for(n, 32) for n in (1, 8, 32, 72, 108, 200)] == [4, 4, 8, 32, 32, 32]
    assert ts.tasks_for(200, 128) == 64 and ts.tasks_for(1, 2) == 2
    assert [ts.ncore_for(t) for t in (1, 4, 8, 16, 32, 64, 40)] == [1, 1, 2, 4, 4, 8, 5]
    assert ts.ncore_for(32, kpar=2) == 4  # 16 tasks a group
    big = ts.allocate(500, 27, ts.Parallel(nodes=4, tasks_per_node=48))
    assert (big.tasks, big.nodes, big.tasks_per_node, big.ncore) == (144, 3, 48, 12)
    fixed = ts.allocate(108, 27, ts.Parallel(ncore=6, kpar=2))
    assert fixed.kpar == 2 and 16 % fixed.ncore == 0 and fixed.ncore == 4
    gamma = ts.allocate(1, 1, ts.Parallel(kpar=4))
    assert gamma.kpar is None and gamma.ncore == 1 and gamma.tasks == 4
    assert ts.allocate(108, 27, ts.Parallel(ncore="off")).ncore is None
    same = ts.allocate(1, 1, ts.Parallel(scale=False, nodes=2, tasks_per_node=32))
    assert (same.tasks, same.nodes) == (64, 2)


def test_each_folder_gets_its_own_job_size_and_ncore(copper, tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    t = ts.generate(copper, ts.Recipe(families=("equilibrium", "rattle", "isolated")))
    job = JobSpec(scheduler="slurm", nodes=1, tasks_per_node=32, walltime="01:00:00")
    ts.write_dft(t, tmp_path, job=job, parallel=ts.Parallel(kpar=2))
    folders = {p.name.split("_", 1)[1]: p for p in tmp_path.iterdir() if p.is_dir()}

    def tags(folder):
        text = (folder / "INCAR").read_text()
        return {k.strip(): v.split("!")[0].strip() for k, v in
                (line.split("=", 1) for line in text.splitlines() if "=" in line)}  # fmt: skip

    atom, cell = folders["IsolatedAtom"], folders["equilibrium"]
    assert "--ntasks-per-node=4" in (atom / "job.sh").read_text()
    assert "--ntasks-per-node=32" in (cell / "job.sh").read_text()
    assert tags(atom)["NCORE"] == "1" and "KPAR" not in tags(atom)  # Γ only: no KPAR
    assert tags(cell)["NCORE"] == "4" and tags(cell)["KPAR"] == "2"
    assert "32 tasks on 1 node, NCORE 4, KPAR 2" in ts.plan(t, ts.Parallel(kpar=2), 0.25)
    plain = tmp_path / "plain"
    ts.write_dft(t, plain, job=job)  # no parallel: as before, every job the same size
    for p in (q for q in plain.iterdir() if q.is_dir()):
        assert "--ntasks-per-node=32" in (p / "job.sh").read_text()
        assert "NCORE" not in (p / "INCAR").read_text()


def test_writing_reports_each_folder_stops_cleanly_and_touches_the_library_once(
    tmp_path, monkeypatch
):
    """Owner, 26 Dec: writing to HPC storage froze the window. The writer now reports
    each folder (the window's progress bar), stops at a report that raises, reads no
    file back, and reads the POTCAR library once rather than once per folder."""
    import pytest

    from fake_potcars import make_library
    from lumacryst.core.cancel import Cancelled
    from lumacryst.io import potcar as pot
    from lumacryst.io.jobscripts import JobSpec

    nickel = bulk("Ni", "fcc", a=3.52, cubic=True)
    t = ts.generate(nickel, ts.Recipe(families=("equilibrium", "rattle", "isolated")))
    library = pot.PotcarLibrary(make_library(tmp_path / "potcars"))
    calls = {"list": 0, "header": 0, "concatenate": 0}
    for name, key in (("_symbols_in", "list"), ("read_header", "header"),
                      ("potcar_text", "concatenate")):  # fmt: skip
        real = getattr(pot, name)

        def counted(*args, _real=real, _key=key, **kwargs):
            calls[_key] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(pot, name, counted)
    seen = []
    job = JobSpec(scheduler="slurm", walltime="01:00:00")
    out = tmp_path / "all"
    ts.write_dft(t, out, library=library, job=job,
                 report=lambda done, total, what="": seen.append((done, total, what)))  # fmt: skip
    n = len(t.frames)
    assert [d for d, _, _ in seen] == list(range(n + 1))
    assert {total for _, total, _ in seen} == {n + 1} and seen[-1][2] == "structures.extxyz"
    assert calls == {"list": 1, "header": 1, "concatenate": 1}, calls  # not once a folder
    folders = [p for p in out.iterdir() if p.is_dir()]
    assert len(folders) == n and all((p / "POTCAR").is_file() for p in folders)
    assert "vasp_gam" in (next(out.glob("*IsolatedAtom")) / "job.sh").read_text()
    assert "vasp_std" in (next(out.glob("*equilibrium")) / "job.sh").read_text()

    def stop_at_two(done, total, what=""):
        if done == 2:
            raise Cancelled

    stopped = tmp_path / "stopped"
    with pytest.raises(Cancelled):
        ts.write_dft(t, stopped, library=library, job=job, report=stop_at_two)
    assert len([p for p in stopped.iterdir() if p.is_dir()]) == 2
    assert not (stopped / "submit_all.sh").exists()
    assert not (stopped / "structures.extxyz").exists()


def test_vasp_build_from_texts_matches_the_folder(tmp_path):
    from lumacryst.io import jobscripts

    gamma = "Automatic\n0\nGamma\n1 1 1\n"
    mesh = "Automatic\n0\nGamma\n3 3 3\n"
    for incar, kpoints, build in (("ENCUT = 400\n", gamma, "vasp_gam"),
                                  ("ENCUT = 400\n", mesh, "vasp_std"),
                                  ("LSORBIT = .TRUE.\n", gamma, "vasp_ncl")):  # fmt: skip
        (tmp_path / "INCAR").write_text(incar)
        (tmp_path / "KPOINTS").write_text(kpoints)
        assert jobscripts.vasp_binary_for(incar, kpoints)[0] == build
        assert jobscripts.vasp_binary(tmp_path)[0] == build


def test_collect_reports_each_folder(default_set, tmp_path):
    from lumacryst.core.cancel import Cancelled

    ts.write_dft(default_set, tmp_path)
    _fake_runs(default_set, tmp_path)
    seen = []
    got = ts.collect(tmp_path, report=lambda done, total, what="": seen.append(what))
    assert len(seen) == len([p for p in tmp_path.iterdir() if p.is_dir()])
    assert len(got.frames) == len(default_set.frames)

    def stop(done, total, what=""):
        raise Cancelled

    import pytest

    with pytest.raises(Cancelled):
        ts.collect(tmp_path, report=stop)


def test_collect_from_the_command_line(default_set, tmp_path, capsys):
    """Owner, 26 Dec: Collect Runs over the network share read 13 of 43 runs in the time
    it took to ask. `lumacryst collect` runs where the runs are, on the cluster, and
    writes the one file the window opens with Choose a Set."""
    from ase.io import read

    from lumacryst.cli.main import main

    ts.write_dft(default_set, tmp_path)
    _fake_runs(default_set, tmp_path)
    assert main(["collect", str(tmp_path)]) == 0
    got = read(tmp_path / "collected.extxyz", index=":")
    assert len(got) == len(default_set.frames)
    assert all("REF_energy" in a.info and "REF_forces" in a.arrays for a in got)
    out = capsys.readouterr().out
    assert "Saved as" in out and "Choose a Set" in out
    other = tmp_path / "elsewhere.extxyz"
    assert main(["collect", str(tmp_path), "-o", str(other)]) == 0 and other.is_file()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["collect", str(empty)]) == 2


def test_the_stacking_fault_family_for_dislocations():
    """R60: faults, a twin and the slide between them, as made and rattled."""
    from lumacryst.analysis import planar_faults as pf
    from lumacryst.analysis.structure_id import identify

    nickel = bulk("Ni", "fcc", a=3.52, cubic=True)
    assert "stacking fault" not in ts.DEFAULT_FAMILIES
    t = ts.generate(nickel, ts.Recipe(families=("stacking fault",)))
    assert t.counts() == {"stacking fault": 23} and not t.notes
    named: dict[str, list] = {}
    for f in t.frames:
        named.setdefault(f.info["fault"], []).append(f)
    assert len(named) == 3 + 7
    assert [len(named[k]) for k in ("intrinsic", "extrinsic", "twin", "slide 0.500")] == [3] * 3 + [
        2
    ]
    # the frames as made hold the fault they are named after
    for kind, fault, planes in (("intrinsic", pf.ISF, 2), ("extrinsic", pf.ESF, 2),
                                ("twin", pf.TWIN, 2)):  # fmt: skip
        found = identify(named[kind][0].repeat((3, 3, 1)), "fcc_faults").counts
        assert found.get(fault, 0) == 9 * planes, (kind, found)
    # nothing is pushed together on the way, and the volume per atom stays
    for f in t.frames:
        d = f.repeat((3, 3, 1)).get_all_distances(mic=True)
        np.fill_diagonal(d, 9.0)
        assert d.min() > 0.85 * 3.52 / np.sqrt(2)
        assert f.get_volume() / len(f) == pytest.approx(3.52**3 / 4)


def test_stacking_faults_in_alloys_hcp_and_where_there_are_none():
    nickel = bulk("Ni", "fcc", a=3.52, cubic=True)
    ranges = ts.parse_alloy("Ni 30-60 Co 20-40 Cr 20-40")
    recipe = ts.Recipe(families=("random alloy", "stacking fault"), alloy=ranges, alloy_cells=6,
                       alloy_surface_cells=5, unaries=False)  # fmt: skip
    t = ts.generate(nickel, recipe)
    alloy = [f for f in t.frames if f.info["config_type"] == "alloy stacking fault"]
    assert [f.info["fault"] for f in alloy] == ["intrinsic", "extrinsic", "twin", "slide 0.500",
                                                "intrinsic"]  # fmt: skip
    assert all(set(f.get_chemical_symbols()) == {"Ni", "Co", "Cr"} for f in alloy)
    titanium = ts.generate(bulk("Ti"), ts.Recipe(families=("stacking fault",)))
    assert {f.info["fault"] for f in titanium.frames} >= {"I1", "I2", "E", "slide 0.125"}
    iron = ts.generate(
        bulk("Fe", cubic=True), ts.Recipe(families=("equilibrium", "stacking fault"))
    )
    assert len(iron.frames) == 1 and "fcc crystal" in iron.notes[0]


def test_stacking_fault_folders_are_collected_under_their_own_name(tmp_path):
    assert ts._family("0012_stacking_fault") == "stacking fault"
    assert ts._family("0040_alloy_stacking_fault") == "alloy stacking fault"
