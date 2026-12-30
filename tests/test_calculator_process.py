"""Potentials in a process of their own (owner, 29 Dec: turning the view stuttered for
the first seconds of a relaxation, while PyTorch and MACE were being loaded).

A small stand-in for the ``mace`` package gives EMT's numbers, so the process, the line
to it and every way it can end are tested without PyTorch."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis import calculator_process as cp
from lumacryst.analysis import calculators
from lumacryst.core.data import Structure

FAKE = """
import os, time
from ase.calculators.emt import EMT

class Model(EMT):
    def calculate(self, atoms=None, properties=("energy",), system_changes=("positions",)):
        what = atoms.info.get("do")
        if what == "crash":
            print("a segfault would look like this", flush=True)
            os._exit(9)
        if what == "wait":
            time.sleep(60)
        if what == "raise":
            raise RuntimeError("shape mismatch")
        super().calculate(atoms, properties, system_changes)

def mace_mp(**options):
    return Model()
"""


@pytest.fixture
def remote(tmp_path, monkeypatch):
    package = tmp_path / "mace"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "calculators.py").write_text(FAKE)
    monkeypatch.syspath_prepend(str(tmp_path))
    paths = [str(tmp_path), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in paths if p))
    monkeypatch.setenv(calculators.DEVICE_ENV, "cpu")
    monkeypatch.setattr(calculators, "IN_A_PROCESS", True)
    cp.shutdown()
    yield
    cp.shutdown()


def copper(seed=1):
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    atoms.rattle(0.05, seed=seed)
    return atoms


def alive(pid):
    import psutil

    return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE


def gone(pid, within=15):
    until = time.monotonic() + within
    while alive(pid) and time.monotonic() < until:
        time.sleep(0.1)  # Windows lists a killed process a moment longer
    return not alive(pid)


def test_the_numbers_are_the_potentials_own(remote):
    atoms = copper()
    calc = calculators.make("mace", Structure.from_ase(atoms))
    assert isinstance(calc, cp.RemoteCalculator)
    here = atoms.copy()
    atoms.calc, here.calc = calc, EMT()
    assert atoms.get_potential_energy() == pytest.approx(here.get_potential_energy(), abs=1e-10)
    assert np.allclose(atoms.get_forces(), here.get_forces(), atol=1e-10)
    assert np.allclose(atoms.get_stress(), here.get_stress(), atol=1e-10)
    assert "mace.calculators" not in sys.modules  # nothing was loaded in this process
    # it is ready for the next run, and EMT never needed it
    pid = cp.helper().pid
    calculators.make("mace", Structure.from_ase(atoms))
    assert cp.helper().pid == pid
    assert isinstance(calculators.make("emt"), EMT)


def test_a_relaxation_ends_where_it_did_before(remote, monkeypatch):
    from lumacryst.analysis import relax

    structure = Structure.from_ase(copper())
    there, report = relax.relax(structure, calculator="mace", fmax=0.01, relax_cell=True)
    here, _ = relax.relax(structure, calculator="emt", fmax=0.01, relax_cell=True)
    assert report.converged
    assert np.allclose(there.positions, here.positions, atol=1e-6)
    assert np.allclose(there.cell, here.cell, atol=1e-6)


def test_an_error_keeps_its_words_and_the_helper(remote):
    atoms = copper()
    atoms.calc = calculators.make("mace")
    atoms.info["do"] = "raise"
    with pytest.raises(calculators.CalculatorError, match="shape mismatch"):
        atoms.get_potential_energy()
    assert cp.helper().running


def test_a_crash_is_reported_and_the_next_run_works(remote):
    atoms = copper()
    atoms.calc = calculators.make("mace")
    atoms.info["do"] = "crash"
    with pytest.raises(calculators.CalculatorError, match="a segfault would look like this"):
        atoms.get_potential_energy()
    del atoms.info["do"]
    assert np.isfinite(atoms.get_potential_energy())


def test_one_that_ended_for_lack_of_work_is_started_again(remote):
    atoms = copper()
    atoms.calc = calculators.make("mace")
    process = cp.helper()._process
    # what serve() does after IDLE seconds: it returns, and the process ends with 0
    cp.helper()._line.send(("load",))  # swallowed below by the closed line
    cp.helper()._line.recv()
    process.terminate()
    process.wait(timeout=10)
    process.returncode = 0
    assert np.isfinite(atoms.get_potential_energy())
    assert cp.helper()._process is not process


def test_the_loop_ends_when_nothing_comes():
    from multiprocessing import Pipe

    ours, theirs = Pipe()
    started = time.monotonic()
    cp.serve(theirs, models=object(), idle=0.1)
    assert time.monotonic() - started < 5
    ours.close()


def test_closing_lets_go_of_a_calculation_that_is_waiting(remote):
    atoms = copper()
    atoms.calc = calculators.make("mace")
    atoms.info["do"] = "wait"
    pid, said = cp.helper().pid, []

    def work():
        try:
            atoms.get_potential_energy()
        except calculators.CalculatorError as e:
            said.append(str(e))

    thread = threading.Thread(target=work)
    thread.start()
    time.sleep(0.5)
    assert not cp.helper().resting
    cp.shutdown(only_resting=True)  # an add-on is being installed: not now
    assert cp.helper().pid == pid
    cp.shutdown()
    thread.join(timeout=15)
    assert not thread.is_alive() and said == ["The calculation was ended."]
    assert gone(pid)


def test_the_helper_goes_when_the_program_does(remote):
    pytest.importorskip("psutil")
    code = (
        "import os\nfrom lumacryst.analysis import calculators, calculator_process as cp\n"
        "calculators.IN_A_PROCESS = True\ncalculators.make('mace')\n"
        "print(cp.helper().pid, flush=True)\nos._exit(1)\n"  # as a crash would: no clean-up
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    pid = int(done.stdout.split()[-1])
    assert gone(pid)


def test_through_the_packaged_launcher(remote, monkeypatch):
    import json

    from lumacryst.core import child

    monkeypatch.setenv(child.COMMAND_ENV, json.dumps([sys.executable, "-m", "lumacryst"]))
    atoms = copper()
    atoms.calc = calculators.make("mace")
    assert np.isfinite(atoms.get_potential_energy())


def test_a_trained_model_still_refuses_elements_it_never_saw():
    with pytest.raises(calculators.CalculatorError, match="trained without Fe"):
        calculators.check_elements("model:/x/ni.model", {"Ni"}, ["Ni", "Fe"])
    calculators.check_elements("model:/x/ni.model", set(), ["Fe"])  # it cannot say
