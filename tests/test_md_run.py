"""MD in the app and batch-job scripts (I07)."""

import os
import shutil
import subprocess

import numpy as np
import pytest
from ase.build import bulk, fcc111

from lumacryst.analysis.md_run import ENSEMBLES, MDError, MDSettings, run_md
from lumacryst.core.cancel import Cancelled
from lumacryst.core.data import Structure
from lumacryst.io import jobscripts as js


@pytest.fixture
def cu():
    return Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2))


def test_every_ensemble_runs_and_writes_frames(cu, tmp_path):
    from ase.io import read

    for ensemble in ENSEMBLES:
        path = tmp_path / f"{ensemble}.extxyz"
        report = run_md(cu, MDSettings(ensemble=ensemble, steps=40, interval=10), path)
        assert report.frames == 5 and report.steps_done == 40
        frames = read(path, ":")
        assert len(frames) == 5
        last = frames[-1]
        assert last.get_forces().shape == (len(cu), 3)
        assert last.info["step"] == 40 and last.info["time"] == pytest.approx(80.0)
        assert "momenta" in last.arrays
        assert "EMT" in report.text()


def test_stop_keeps_what_was_written(cu, tmp_path):
    seen = []

    def progress(step, total):
        seen.append(step)
        if step >= 20:
            raise Cancelled

    path = tmp_path / "run.extxyz"
    report = run_md(cu, MDSettings(steps=200, interval=10), path, progress=progress)
    assert report.stopped and report.steps_done == 20
    assert "stopped early" in report.text()
    from ase.io import read

    assert len(read(path, ":")) == report.frames == 3


def test_fixed_atoms_do_not_move(tmp_path):
    from ase.constraints import FixAtoms

    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    bottom = [a.index for a in slab if a.tag == 3]
    slab.set_constraint(FixAtoms(indices=bottom))
    s = Structure.from_ase(slab)
    path = tmp_path / "slab.extxyz"
    run_md(s, MDSettings(steps=30, interval=10), path)
    from ase.io import read

    frames = read(path, ":")
    moved = np.abs(frames[-1].positions[bottom] - slab.positions[bottom]).max()
    assert moved < 1e-6  # the file keeps 8 decimals


def test_refusals(cu, tmp_path):
    with pytest.raises(MDError):
        MDSettings(ensemble="nvz").check()
    with pytest.raises(MDError):
        MDSettings(timestep=50).check()
    with pytest.raises(MDError):
        MDSettings(interval=0).check()
    with pytest.raises(MDError):  # EMT has no parameters for silicon
        run_md(Structure.from_ase(bulk("Si")), MDSettings(steps=5, interval=5), tmp_path / "x")
    from ase.build import molecule

    with pytest.raises(MDError):  # constant pressure without a cell
        run_md(Structure.from_ase(molecule("CO")), MDSettings(ensemble="npt_berendsen",
               steps=5, interval=5), tmp_path / "x.extxyz")  # fmt: skip


def test_cli_md_and_job_script(tmp_path, capsys):
    from ase.io import write

    from lumacryst.cli.main import main

    src = tmp_path / "cu.cif"
    write(src, bulk("Cu", "fcc", a=3.61, cubic=True))
    out = tmp_path / "run.extxyz"
    assert main(["md", str(src), "-o", str(out), "--steps", "20", "--interval", "10"]) == 0
    assert out.exists() and "Langevin" in capsys.readouterr().out
    (tmp_path / "INCAR").write_text("ENCUT = 400\nLNONCOLLINEAR = .TRUE.\n")
    script = tmp_path / "job.sh"
    assert main(["job-script", str(tmp_path), "-p", "short", "-o", str(script)]) == 0
    text = script.read_text()
    assert "srun vasp_ncl" in text and "#SBATCH --partition=short" in text
    assert "POTCAR" in capsys.readouterr().err  # named as missing


# --------------------------------------------------------------------- job scripts
def test_walltimes():
    assert js.walltime_seconds("24:00:00") == 86400
    assert js.walltime_seconds("1-12:00:00") == 129600
    assert js.walltime_seconds("2:30") == 9000
    for bad in ("24h", "1:2:3:4", "00:00:00", "12:60:00"):
        with pytest.raises(js.JobScriptError):
            js.walltime_seconds(bad)


def test_slurm_and_pbs_scripts():
    spec = js.JobSpec(nodes=2, tasks_per_node=48, cpus_per_task=2, memory_gb=180,
                      partition="cpu", account="proj", modules=["vasp/6.4.3"],
                      walltime="1-00:00:00")  # fmt: skip
    slurm = js.render(spec)
    assert slurm.startswith("#!/bin/bash\n")
    for line in ("#SBATCH --nodes=2", "#SBATCH --ntasks-per-node=48", "#SBATCH --cpus-per-task=2",
                 "#SBATCH --mem=180G", "#SBATCH --time=1-00:00:00", "module load vasp/6.4.3",
                 "export OMP_NUM_THREADS=2", "srun vasp_std"):  # fmt: skip
        assert line in slurm
    pbs = js.render(js.replace(spec, scheduler="pbs"))
    assert "#PBS -l select=2:ncpus=96:mpiprocs=48:ompthreads=2:mem=180G" in pbs
    assert "#PBS -l walltime=24:00:00" in pbs  # PBS has no day field
    assert "mpirun -np 96 vasp_std" in pbs and 'cd "$PBS_O_WORKDIR"' in pbs
    assert "set -eo pipefail" in pbs and "set -u" not in pbs
    assert js.submit_command(spec) == "sbatch job.sh"


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="needs a real bash (on Windows `bash` may be the WSL launcher with no distro)",
)
def test_scripts_are_valid_bash(tmp_path):
    for scheduler in js.SCHEDULERS:
        for code in js.CODES:
            spec = js.JobSpec(scheduler=scheduler, code=code, command="my_prog -x" if code ==
                              "custom" else "", setup="export A=1", email="me@uni.edu")  # fmt: skip
            path = js.write(spec, tmp_path / f"{scheduler}-{code}.sh")
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            if os.name != "nt":
                assert os.access(path, os.X_OK)


def test_checks_and_warnings():
    with pytest.raises(js.JobScriptError):
        js.check(js.JobSpec(name="has space"))
    with pytest.raises(js.JobScriptError):
        js.check(js.JobSpec(nodes=0))
    with pytest.raises(js.JobScriptError):
        js.check(js.JobSpec(code="custom"))
    with pytest.raises(js.JobScriptError):
        js.check(js.JobSpec(extra_directives=["--exclusive"]))
    warnings = js.check(js.JobSpec(tasks_per_node=4, gpus_per_node=2, email="nobody"))
    assert any("GPU" in w for w in warnings) and any("e-mail" in w for w in warnings)


def test_vasp_build_from_inputs(tmp_path):
    assert js.vasp_binary(tmp_path)[0] == "vasp_std"
    (tmp_path / "KPOINTS").write_text("Gamma only\n0\nGamma\n1 1 1\n0 0 0\n")
    assert js.vasp_binary(tmp_path)[0] == "vasp_gam"
    (tmp_path / "KPOINTS").write_text("mesh\n0\nGamma\n4 4 1\n")
    assert js.vasp_binary(tmp_path)[0] == "vasp_std"
    (tmp_path / "INCAR").write_text("LSORBIT = T ! spin-orbit\n")
    assert js.vasp_binary(tmp_path)[0] == "vasp_ncl"
    spec, notes = js.for_folder(js.JobSpec(), tmp_path)
    assert spec.command == "vasp_ncl" and any("POTCAR" in n for n in notes)
    # a command given by hand wins
    spec, _ = js.for_folder(js.JobSpec(command="vasp_std_gpu"), tmp_path)
    assert spec.command == "vasp_std_gpu"
    roundtrip = js.JobSpec.from_dict({**js.JobSpec(nodes=3).to_dict(), "unknown": 1})
    assert roundtrip.nodes == 3


# --------------------------------------------------------------------- the window
@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_md_window_runs_and_opens_the_run(window, tmp_path, monkeypatch):
    from ase.io import write

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "cfg"))
    src = tmp_path / "cu.cif"
    write(src, bulk("Cu", "fcc", a=3.61, cubic=True))
    window.open_file(src)
    tabs = window.doc_tabs.count()
    dialog = window.md_dialog(wait=True)
    dialog.steps.setValue(30)
    dialog.interval.setValue(10)
    dialog.path.setText(str(tmp_path / "run.extxyz"))
    dialog.start(wait=True)
    assert dialog.report is not None and dialog.report.frames == 4
    assert window.doc_tabs.count() == tabs + 1  # the run opened as its own tab
    import time

    from PySide6.QtWidgets import QApplication

    deadline = time.time() + 20  # frames are indexed on a thread after the first shows
    while window.document.n_frames < 4 and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    assert window.document.n_frames == 4
    dialog.close()


def test_job_script_window(window, tmp_path, monkeypatch):
    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "cfg"))
    dialog = window.job_script_dialog()
    dialog.partition.setText("gpu")
    dialog.gpus.setValue(4)
    dialog.tasks.setValue(4)
    dialog.folder.setText(str(tmp_path))
    text = dialog.preview.toPlainText()
    assert "--gpus-per-node=4" in text and "--partition=gpu" in text
    dialog.walltime.setText("forever")
    assert not dialog.save_button.isEnabled()
    dialog.walltime.setText("12:00:00")
    written = dialog.save(tmp_path / "job.sh")
    assert written.exists()
    from lumacryst.core import settings

    assert settings.get("job_script")["partition"] == "gpu"
    dialog.close()
