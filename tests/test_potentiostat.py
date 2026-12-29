"""The computational potentiostat (R44): cell, controller, results, window.

VASP is not run here: a stand-in (validation/potentiostat_standin.py) reads what the
controller wrote, as VASP would, and answers with a model cell in VASP's formats.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import hcp0001, molecule
from ase.geometry import get_distances

from lumacryst.builders import potentiostat_cell as pc
from lumacryst.io import potentiostat as po
from lumacryst.io import potentiostat_driver as drv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
from potentiostat_standin import Model, StandIn, fake_potcar  # noqa: E402


@pytest.fixture(scope="module")
def mg():
    return hcp0001("Mg", a=3.19, c=5.18, size=(3, 4, 4), orthogonal=True, vacuum=8)


@pytest.fixture(scope="module")
def paper_cell(mg):
    return pc.build_cell(mg, pc.CellSettings(count=64))


def test_the_paper_cell(paper_cell):
    c = paper_cell
    a, roles = c.atoms, c.roles
    assert c.gap == pytest.approx(16.65) and c.n_counter == 12
    assert a.get_chemical_formula(mode="hill") == "H128Mg48Ne12O64"
    assert list(dict.fromkeys(a.get_chemical_symbols())) == ["Mg", "O", "H", "Ne"]
    assert c.counter_spacing[0] == pytest.approx(3.19, abs=0.01)  # solid Ne: 3.16 Å
    # 64 H2O in the paper's 3 x 4 face at 16.65 Å: a liquid's density
    mass = a[roles == pc.ROLE_ELECTROLYTE].get_masses().sum()
    density = mass / (c.gap * c.area * 0.602214076)
    assert density == pytest.approx(1.09, abs=0.01)
    e = np.flatnonzero(roles == pc.ROLE_ELECTROLYTE)
    rest = np.flatnonzero(roles != pc.ROLE_ELECTROLYTE)
    assert get_distances(a.positions[e], a.positions[rest], cell=a.cell, pbc=True)[1].min() > 2.0
    held = set(a.constraints[0].index)
    assert set(np.flatnonzero(roles == pc.ROLE_COUNTER)) <= held
    assert len(held) == 12 + 24  # Ne and the two back layers of 12 Mg
    assert c.dipol == (0.5, 0.5, 0.5) and c.sheet_frac == 0.0
    # empty parallel-plate cell: q d / (eps0 A) volts for q electrons
    assert c.capacitance_estimate == pytest.approx(c.area / (180.9512 * c.gap))


def test_salts_density_and_errors(mg):
    c = pc.build_cell(mg, pc.CellSettings(electrolyte="FLiNaK", density=2.02))
    formula = c.atoms[c.roles == pc.ROLE_ELECTROLYTE].get_chemical_formula()
    assert set(formula.replace("F", " ").split()) and "Li" in formula and "K" in formula
    assert pc.salt_density("FLiNaK") == pytest.approx(2.02)
    empty = pc.build_cell(mg, pc.CellSettings(electrolyte="none"))
    assert empty.empty and not (empty.roles == pc.ROLE_ELECTROLYTE).any()
    with pytest.raises(pc.CellError, match="gap"):
        pc.build_cell(mg, pc.CellSettings(gap=3))
    with pytest.raises(pc.CellError, match="not a slab"):
        pc.build_cell(hcp0001("Mg", size=(2, 2, 2), vacuum=0.0, a=3.19, c=5.18).repeat((1, 1, 1)))


def test_a_cell_is_found_again_in_shuffled_shifted_atoms(paper_cell):
    a = paper_cell.atoms.copy()
    a.positions += [0, 0, 7.3]
    a.wrap()
    b = a[np.random.default_rng(0).permutation(len(a))]
    c = pc.cell_from_atoms(b)
    assert c.gap == pytest.approx(16.65, abs=1e-6) and c.n_counter == 12
    assert c.sheet_frac == pytest.approx(7.3 / a.cell.lengths()[2], abs=1e-3)
    assert len(c.atoms.constraints[0].index) == 36
    assert list(dict.fromkeys(c.atoms.get_chemical_symbols()))[-1] == "Ne"


def test_potcar_charge_goes_into_both_valences():
    base = fake_potcar(["Mg", "O", "H", "Ne"])
    out = drv.potcar_with_charge(base, "Ne", 8.0, 0.0125)
    z = drv.zvals(out)
    assert z["Ne"] == pytest.approx(8.0125, abs=1e-9) and z["Mg"] == 2.0
    ne = out.split("End of Dataset")[3].strip().splitlines()
    assert float(ne[1]) == pytest.approx(8.0125, abs=1e-12)
    with pytest.raises(RuntimeError, match="no Ne"):
        drv.potcar_with_charge(fake_potcar(["Mg"]), "Ne", 8.0, 0.1)


def test_a_charge_on_the_metal_takes_electrons_through_the_ne_valence(paper_cell, tmp_path):
    """q is the metal's charge: Ne ZVAL = 8 - q/n, the electrons going with it being
    the metal's (Ne's shell is full). The first real run showed the opposite sign was
    wrong: 0.034 electrons added through ZVAL lowered U by 0.11 V (owner, 28 Dec)."""
    folder = _run_folder(paper_cell, tmp_path / "run", kind="constant", target=1.0,
                         ramp_step=0.0, total_ps=4.0, hold_ps=1.0)  # fmt: skip
    state = drv.run(folder, runner=StandIn(Model()))
    assert state["q_on_metal"] and state["charge_sign"] == 1 and state["flips"] == 0
    assert state["q"] > 0  # U_oc is below 1 V, so the metal is made positive
    potcar = (folder / "work" / "POTCAR").read_text()
    last = state["history"][-1]["q"]
    assert drv.zvals(potcar)["Ne"] == pytest.approx(8.0 - last / 12, abs=1e-9)


def test_a_run_folder_from_before_the_sign_fix_carries_on_with_the_same_valences(
    paper_cell, tmp_path
):
    folder = _run_folder(paper_cell, tmp_path / "run", kind="constant", target=1.0,
                         ramp_step=0.0, total_ps=3.0, hold_ps=1.0)  # fmt: skip
    drv.run(folder, runner=StandIn(Model()))
    state = json.loads((folder / "state.json").read_text())
    zval = drv.zvals((folder / "work" / "POTCAR").read_text())["Ne"]
    # as an earlier version would have left it: q the Ne's, of the opposite sign
    old = {**state, "q": -state["q"], "history": [{**r, "q": -r["q"]} for r in state["history"]]}
    del old["q_on_metal"], old["charge_sign"]
    (folder / "state.json").write_text(json.dumps(old))
    csv = (folder / "potentiostat.csv").read_text()
    steps = (folder / "potentiostat_steps.csv").read_text()
    after = drv.run(folder, runner=StandIn(Model()))  # nothing left to run: only the fix
    assert after["q"] == pytest.approx(state["q"]) and after["q_on_metal"]
    assert [r["q"] for r in after["history"]] == pytest.approx([r["q"] for r in state["history"]])
    assert (folder / "potentiostat.before-sign-fix.csv").read_text() == csv
    assert (folder / "potentiostat_steps.before-sign-fix.csv").read_text() == steps
    run = po.read_run(folder)
    q_csv = [r["q"] for r in run.segments]
    assert q_csv == pytest.approx([-r["q"] for r in state["history"]], abs=1e-5)
    assert np.allclose(run.q[-1], -state["history"][-1]["q"], atol=1e-6)
    assert any("q is now the charge on the metal" in line for line in run.log)
    assert zval == pytest.approx(8.0 - state["history"][-1]["q"] / 12, abs=1e-9)


def test_schedules():
    sweep = {"kind": "sweep", "start": 0.86, "step": 0.17, "every_ps": 5.0, "hold_ps": 1.0}
    assert drv.target_at(sweep, 0.5, None) is None
    assert drv.target_at(sweep, 1.0, None) == pytest.approx(0.86)
    assert drv.target_at(sweep, 11.0, None) == pytest.approx(1.20)
    ramp = {"kind": "constant", "target": 1.0, "ramp_step": 0.2, "every_ps": 5.0}
    assert drv.target_at(ramp, 0.0, 0.2) == pytest.approx(0.4)
    assert drv.target_at(ramp, 100.0, 0.2) == pytest.approx(1.0)
    table = {"kind": "table", "points": [[0, 0.5], [5, 1.0]]}
    assert drv.target_at(table, 4.9, None) == 0.5 and drv.target_at(table, 5.0, None) == 1.0


def _run_folder(cell, path, **kw):
    po.write_run(cell, path, po.PotentiostatSettings(**kw))
    elements = (path / "POSCAR.initial").read_text().splitlines()[5].split()
    (path / "POTCAR.base").write_text(fake_potcar(elements))
    return path


def test_the_loop_holds_a_sweep_and_answers_a_proton(paper_cell, tmp_path):
    folder = _run_folder(paper_cell, tmp_path / "run", kind="sweep", start=0.86, step=0.17,
                         every_ps=5.0, total_ps=21.0, hold_ps=1.0)  # fmt: skip
    model = Model(event_ps=11.0, event_charge=0.08)
    state = drv.run(folder, runner=StandIn(model))
    run = po.read_run(folder)
    assert state["scale"] == pytest.approx(1.0, abs=1e-3) and state["flips"] == 0
    for level in (1.03, 1.37):  # not the first level, nor the one the proton arrives in
        rows = [r for r in run.segments if r["target"] is not None
                and abs(r["target"] - level) < 1e-6]  # fmt: skip
        late = [r for r in rows if r["t_start"] >= rows[-1]["t_end"] - 2.0]
        # a 2 ps average of the model's noise is itself uncertain by about 0.1 V
        assert np.mean([r["u_mean"] for r in late]) == pytest.approx(level, abs=0.2)
    q = {round(r["target"], 2): r["q"] for r in run.segments if r["target"] is not None}
    # past the proton (11 ps) the step from 1.03 to 1.20 V took far more charge
    assert q[1.2] - q[1.03] > 0.06 > q[1.03] - q[0.86]
    assert len(run.t) == 21000 and np.isnan(run.target[:1000]).all()
    t, _i = run.current
    assert len(t) == len(run.segments) - 1
    assert "open circuit" in run.summary() and "gain" in run.summary()
    frames, times = po.read_frames(folder)
    assert frames and np.all(np.diff(times) > 0)


def test_the_other_vasp_sign_and_no_locpot(paper_cell, tmp_path):
    folder = _run_folder(paper_cell, tmp_path / "a", kind="constant", target=1.0,
                         ramp_step=0.0, total_ps=6.0, hold_ps=1.0)  # fmt: skip
    state = drv.run(folder, runner=StandIn(Model(sign=-1)))
    assert state["scale"] == pytest.approx(-1.0, abs=1e-3)
    folder = _run_folder(paper_cell, tmp_path / "b", kind="constant", target=1.0,
                         ramp_step=0.0, total_ps=15.0, hold_ps=1.0)  # fmt: skip
    state = drv.run(folder, runner=StandIn(Model(sign=-1, write_locpot=False)))
    run = po.read_run(folder)
    assert state["flips"] == 1 and any("flipped" in line for line in run.log)
    late = [r["u_mean"] for r in run.segments if r["t_start"] > 10]
    assert np.mean(late) == pytest.approx(1.0, abs=0.15)


def test_a_killed_job_carries_on_where_it_stopped(paper_cell, tmp_path):
    whole = _run_folder(paper_cell, tmp_path / "whole", kind="constant", target=1.0,
                        total_ps=4.0, hold_ps=1.0)  # fmt: skip
    drv.run(whole, runner=StandIn(Model()))
    cut = _run_folder(paper_cell, tmp_path / "cut", kind="constant", target=1.0,
                      total_ps=4.0, hold_ps=1.0)  # fmt: skip
    model = Model()
    standin = StandIn(model)

    def killed_once(work, folder):
        model.stop_after = 100 if standin.calls == 6 else None
        standin(work, folder)

    drv.run(cut, runner=killed_once)
    assert json.loads((cut / "state.json").read_text())["segment"] == 6
    model.stop_after = None
    drv.run(cut, runner=standin)
    a, b = po.read_run(whole), po.read_run(cut)
    assert len(a.t) == len(b.t) and np.allclose(a.u, b.u) and np.allclose(a.q, b.q)


def _blow_up(oszicar: str, at_step: int, nelm: int = 120) -> str:
    """OSZICAR text where the electrons stop converging at ``at_step`` and the atoms are
    thrown: the owner's first run, 27 Dec (steps 82-83 at NELM, T = 34096 K, then
    Infinity)."""
    out = []
    for line in oszicar.splitlines(True):
        if " T= " in line and int(line.split()[0]) >= at_step:
            out += [f"RMM: {i + 1:3d}   -0.9E+03   0.1E+00   -0.1E-01  2200   0.3E-01\n"
                    for i in range(nelm)]  # fmt: skip
            hot = "34096." if int(line.split()[0]) == at_step else "Inf"
            line = line.replace("T=   450.", f"T= {hot:>6s}")
        out.append(line)
    return "".join(out)


def test_a_segment_whose_atoms_ran_away_is_not_used(paper_cell, tmp_path):
    """VASP moves the atoms on after an MD step whose electrons did not converge in
    NELM iterations. When that throws them (the temperature above three times the
    thermostat's, or not finite), the controller does not build on the segment: it
    stops and says why, finished or not."""
    folder = _run_folder(paper_cell, tmp_path / "hot", kind="constant", target=1.0,
                         total_ps=3.0, hold_ps=1.0)  # fmt: skip
    standin = StandIn(Model())

    def blows_up(work, folder):
        standin(work, folder)
        if standin.calls == 3:
            text = (work / "OSZICAR").read_text()
            (work / "OSZICAR").write_text(_blow_up(text, 200))

    state = drv.run(folder, runner=blows_up)
    assert state["segment"] == 2  # segments 0 and 1 kept, 2 refused
    log = (folder / "potentiostat.log").read_text()
    assert "segment 2 is not used" in log and "ran away from step 200" in log
    assert "NELM = 120" in log and "ALGO = Normal" in log
    assert len(po.read_run(folder).segments) == 2

    cut = _run_folder(paper_cell, tmp_path / "crash", kind="constant", target=1.0,
                      total_ps=3.0, hold_ps=1.0)  # fmt: skip
    model = Model(stop_after=83)
    crashing = StandIn(model)

    def crashes(work, folder):
        crashing(work, folder)
        (work / "OSZICAR").write_text(_blow_up((work / "OSZICAR").read_text(), 82))

    drv.run(cut, runner=crashes)
    log = (cut / "potentiostat.log").read_text()
    assert "segment 0 did not finish (83 of 250 steps)" in log
    assert "MD steps 82, 83" in log and "not finite" in log


def test_one_unconverged_step_is_only_a_warning(paper_cell, tmp_path):
    folder = _run_folder(paper_cell, tmp_path / "w", kind="constant", target=1.0,
                         total_ps=1.5, hold_ps=1.0)  # fmt: skip
    standin = StandIn(Model())

    def one_slow_step(work, folder):
        standin(work, folder)
        if standin.calls == 2:
            lines = (work / "OSZICAR").read_text().splitlines(True)
            k = next(i for i, x in enumerate(lines) if x.split()[:1] == ["10"])
            lines[k:k] = [f"RMM: {i + 1:3d} x\n" for i in range(120)]
            (work / "OSZICAR").write_text("".join(lines))

    state = drv.run(folder, runner=one_slow_step)
    assert state["segment"] == 6  # every segment kept
    assert "segment 1: warning, the electrons did not converge" in (
        folder / "potentiostat.log").read_text()  # fmt: skip


def test_scf_trouble_reads_vasp_numbers():
    text = "DAV: 1 a\n     1 T=   450. E= -1\nRMM: 1 a\nRMM: 2 b\n     2 T=    Inf E= x\n"
    t = drv.scf_trouble(text, 2, 450.0)
    assert t == {"unconverged": [2], "runaway": 2, "hottest": float("inf"), "steps": 2}
    assert drv.scf_trouble("", 60, 300.0)["steps"] == 0


def test_the_run_folder(paper_cell, tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    job = JobSpec(scheduler="slurm", nodes=2, tasks_per_node=64, partition="cpu")
    w = po.write_run(paper_cell, tmp_path / "f", po.PotentiostatSettings(), job=job)
    names = {p.name for p in w.files}
    assert {"POSCAR.initial", "POTCAR.spec", "INCAR.template", "KPOINTS", "potentiostat.json",
            "potentiostat.py", "job.sh", "README.txt"} <= names  # fmt: skip
    incar = (tmp_path / "f" / "INCAR.template").read_text()
    tags = (
        "LDIPOL = .TRUE.",
        "IDIPOL = 3",
        "DIPOL = 0.5 0.5 0.5",
        "LVHAR = .TRUE.",
        "ENCUT = 500",
        "ISMEAR = -1",
        "SIGMA = 0.1",
        "TEBEG = 450",
        "POTIM = 1",
        "ALGO = Normal",
    )
    for tag in tags:
        assert tag in incar
    assert "NELECT =" not in incar
    settings = json.loads((tmp_path / "f" / "potentiostat.json").read_text())
    assert settings["vasp_command"] == "srun vasp_gam" and settings["n_counter"] == 12
    job_text = (tmp_path / "f" / "job.sh").read_text()
    assert "python3 potentiostat.py" in job_text and "--nodes=2" in job_text
    assert "NCORE = 8 " in incar  # 128 tasks: the training sets' rule (R01)


def test_the_run_folder_sets_ncore_and_runs_the_setup_line(paper_cell, tmp_path):
    """Owner, 27 Dec: 140 tasks on a Genoa node, VASP modules with no Python 3.8+ and
    NumPy for the controller. NCORE follows the job's size; the set-up line runs after
    the modules, before potentiostat.py."""
    from lumacryst.io.jobscripts import JobSpec

    job = JobSpec(scheduler="slurm", nodes=1, tasks_per_node=140, partition="genoa",
                  modules=["openmpi/5.0.9", "vasp/6.6.1"],
                  setup="source ~/envs/py/bin/activate")  # fmt: skip
    po.write_run(paper_cell, tmp_path / "f", po.PotentiostatSettings(), job=job)
    incar = (tmp_path / "f" / "INCAR.template").read_text()
    assert "NCORE = 10 " in incar  # largest divisor of 140 not above its square root
    script = (tmp_path / "f" / "job.sh").read_text()
    order = [script.index(t) for t in ("module load openmpi/5.0.9", "source ~/envs/py/bin",
                                        "python3 potentiostat.py")]  # fmt: skip
    assert order == sorted(order), script
    po.write_run(paper_cell, tmp_path / "plain", po.PotentiostatSettings())
    assert "NCORE" not in (tmp_path / "plain" / "INCAR.template").read_text()  # no job
    by_hand = po.PotentiostatSettings(extra_incar="NCORE = 4")
    po.write_run(paper_cell, tmp_path / "hand", by_hand, job=job)
    assert (tmp_path / "hand" / "INCAR.template").read_text().count("NCORE") == 1
    spec = (tmp_path / "f" / "POTCAR.spec").read_text().split()
    assert spec[-1] == "Ne"
    with pytest.raises(po.PotentiostatError, match="holds a potentiostat run"):
        (tmp_path / "f" / "state.json").write_text("{}")
        po.write_run(paper_cell, tmp_path / "f")


def test_the_controller_runs_on_python_38_syntax():
    import ast

    tree = ast.parse(po.DRIVER.read_text(), feature_version=(3, 8))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "lumacryst" not in imported  # runs where LumaCryst is not installed
    standard = {"__future__", "json", "math", "os", "re", "shutil", "subprocess", "sys",
                "time", "pathlib"}  # fmt: skip
    assert imported - standard == {"numpy"}


def test_species_at_the_interface():
    from lumacryst.analysis.interface_species import classify, timeline

    slab = hcp0001("Mg", a=3.19, c=5.18, size=(3, 4, 3), orthogonal=True, vacuum=10)
    top = slab.positions[:, 2].max()

    def put(m, x, y, z):
        m = m.copy()
        m.positions += np.array([x, y, z]) - m.positions.mean(0)
        return m

    parts = [put(molecule("H2O"), 2, 2, top + 6),
             put(Atoms("OH", positions=[(0, 0, 0), (0, 0, 0.97)]), 5, 5, top + 1.4),
             put(Atoms("OHHH", positions=[(0, 0, 0), (0.98, 0, 0), (-0.49, 0.85, 0),
                                          (-0.49, -0.85, 0)]), 7, 3, top + 9),
             put(molecule("H2"), 3, 8, top + 7),
             Atoms("H", positions=[(6, 8, top + 1.0)]),
             Atoms("O", positions=[(8, 8, top + 1.2)])]  # fmt: skip
    system = slab.copy()
    for p in parts:
        system += p
    found = classify(system)
    assert {k: len(v) for k, v in found.items() if v} == {
        "H2O": 1, "OH": 1, "O": 1, "H3O+": 1, "H2": 1, "H": 1}  # fmt: skip
    later = system.copy()
    later.positions[0] += [0, 0, top + 6 - later.positions[0, 2]]  # a Mg atom leaves
    tl = timeline([system, later], [0.0, 1.0], metal={"Mg"})
    assert list(tl.counts["dissolved metal"]) == [0, 1]
    assert tl.heights["OH"][0][1] == pytest.approx(0.915, abs=0.01)


def test_the_window(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.gui.app import create_window
    from lumacryst.pipeline.document import Document

    app, window = create_window()
    window.confirm_discard = False
    try:
        slab = hcp0001("Mg", a=3.19, c=5.18, size=(3, 4, 4), orthogonal=True, vacuum=8)
        doc = Document.from_data(DataCollection(structure=Structure.from_ase(slab),
                                                source="Mg"), "Mg")  # fmt: skip
        window.activate(doc, "Mg")
        w = window.show_potentiostat()
        w.count.setValue(64)
        assert w.build() is not None and "12 Ne" in w.cell_summary.toPlainText()
        w.open_cell()
        assert "Ne" in window.data.structure.symbols
        w.set_data(window.data)
        assert w.use_open() is not None and w.cell.n_counter == 12
        w.show_page("run")
        w.kind.setCurrentIndex(w.kind.findData("sweep"))
        assert any("+0.860 V" in line for line in w.preview())
        w.scheduler.setCurrentIndex(1)
        w.setup.setText("source ~/envs/py/bin/activate; export OMP_NUM_THREADS=1")
        folder = tmp_path / "run"
        assert w.write_run(folder) is not None and (folder / "job.sh").is_file()
        assert "source ~/envs/py/bin/activate\nexport OMP_NUM_THREADS=1" in (
            folder / "job.sh").read_text()  # fmt: skip
        w.remember_job()
        again = type(w)(window)
        assert again.setup.text().startswith("source ~/envs/py") and again.scheduler.currentData()
        again.close()
        elements = (folder / "POSCAR.initial").read_text().splitlines()[5].split()
        (folder / "POTCAR.base").write_text(fake_potcar(elements))
        settings = json.loads((folder / "potentiostat.json").read_text())
        settings["total_ps"] = 3.0
        (folder / "potentiostat.json").write_text(json.dumps(settings))
        drv.run(folder, runner=StandIn(Model()))
        assert w.write_run(folder) is None  # a run that has started is not written over
        assert "holds a potentiostat run" in w.run_summary.toPlainText()
        w.show_page("results")
        assert w.read_run(folder) is not None and len(w.figure.axes) >= 2
        assert w.show_species() is not None
        assert w.open_trajectory() is not None
    finally:
        window.close()
        app.processEvents()


def test_the_log_never_shows_minus_zero():
    """A charge that was zero, turned round by the sign fix, was logged q = -0.00000."""
    from lumacryst.io.potentiostat_driver import signed

    assert signed(-0.0, 5) == "+0.00000"
    assert signed(-3e-7, 5) == "+0.00000"
    assert signed(-0.15479, 5) == "-0.15479"
    assert signed(1.318, 3) == "+1.318"


def test_the_climb_to_a_target_does_not_keep_raising_the_gain():
    """Owner's run 8342008 (29 Dec): after <U> first crossed +0.86 V at segment 25 the
    errors swung round the target, yet the gain rose 20 % a segment, because the climb
    from open circuit (segments 16-24, all errors positive) was still in its window."""
    u = [
        -1.454,
        -1.444,
        -1.266,
        -0.597,
        -0.593,
        -0.277,
        -0.051,
        0.144,
        0.028,
        1.318,
        0.424,
        0.725,
        0.952,
        0.445,
    ]  # segments 16-29
    history = [{"target": None, "u_mean": -1.2}] + [{"target": 0.86, "u_mean": x} for x in u]
    errors = drv.gain_errors(history, 0.86, 1.703)  # segment 30
    assert errors == pytest.approx([0.86 - x for x in (1.318, 0.424, 0.725, 0.952, 0.445,
                                                      1.703)])  # fmt: skip
    # while still climbing, the whole climb counts (a slow loop should speed up)
    assert len(drv.gain_errors(history[:8], 0.86, -0.2)) == 8


def test_a_step_from_open_circuit_settles_without_overshooting(paper_cell, tmp_path):
    """The owner's case in the stand-in: open circuit -1.29 V, dU/dq 1.72 V/e in the
    steady state, a target 2.15 V away and a first gain that corrects a fifth of an
    error a segment. The gain must grow on the climb and stop growing once there."""
    folder = _run_folder(paper_cell, tmp_path / "run", kind="constant", target=0.86,
                         ramp_step=0.0, total_ps=14.0, hold_ps=1.0)  # fmt: skip
    model = Model(u_oc=-1.29, capacitance=0.6 / 1.72, screen=0.4, noise=0.5, seed=11)
    drv.run(folder, runner=StandIn(model))
    run = po.read_run(folder)
    charged = [r for r in run.segments if r["target"] is not None]
    share = [0.8 * r["capacitance"] * 1.72 for r in charged]  # of an error per segment
    assert share[0] < 0.3 and max(share) < 1.25  # unstable at 2; the old rule reached 2.4
    assert max(x for x, r in zip(share, charged, strict=True) if r["t_start"] >= 6.0) <= 1.0
    late = [r["u_mean"] for r in charged if r["t_start"] >= 10.0]
    assert np.mean(late) == pytest.approx(0.86, abs=0.2)
