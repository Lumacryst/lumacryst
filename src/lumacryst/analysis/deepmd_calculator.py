"""DeePMD-kit models as a calculator, run by the Python that has DeePMD-kit (R58).

DeePMD-kit's wheel is built for one exact PyTorch (2.11 for version 3.2.1), so it cannot
share an environment with whatever PyTorch MACE or CHGNet brought. It stays in an
environment of its own (conda, a virtual environment, DeePMD-kit's own installer) and
LumaCryst is told once where that environment's Python is. A small worker started with that
Python loads the model and answers with energies, forces and virials; it stays for the next
run, ends with LumaCryst or after :data:`IDLE` seconds without work, and if it crashes the
window is still there. Nothing of DeePMD-kit (LGPL-3.0) is part of LumaCryst.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

SETTING = "calculators/deepmd_python"
ENV = "LUMACRYST_DEEPMD_PYTHON"
SUFFIXES = (".pth", ".pb", ".pt2")
IDLE = 900.0

_workers: dict[tuple[str, str], _Worker] = {}
_guard = threading.Lock()


def is_deepmd(path) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


def python() -> str:
    """The Python that has DeePMD-kit: the one set, or this one if it has it; "" if none."""
    from lumacryst.core import child, settings

    chosen = str(os.environ.get(ENV) or settings.get(SETTING, "") or "")
    if chosen and Path(chosen).is_file():
        return chosen
    if not child.packaged() and importlib.util.find_spec("deepmd") is not None:
        return sys.executable
    return ""


def set_python(path) -> str:
    """Remember the Python of the environment with DeePMD-kit, after asking it. Returns the
    version of DeePMD-kit; raises :class:`CalculatorError` if it has none."""
    from lumacryst.analysis.calculators import CalculatorError
    from lumacryst.core import settings

    path = Path(path).expanduser()
    if path.is_dir():  # the environment's folder will do
        inside = [path / "bin" / "python", path / "python.exe", path / "Scripts" / "python.exe"]
        path = next((p for p in inside if p.is_file()), path)
    ask = "import importlib.metadata as m; print(m.version('deepmd-kit'))"
    try:
        # not resolved: a virtual environment's python is a link, and the link is the point
        done = subprocess.run([str(path), "-c", ask], capture_output=True, text=True, timeout=60,
                              check=False, **_quiet())  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CalculatorError(f"{path} could not be run as a Python ({error})") from error
    if done.returncode != 0:
        raise CalculatorError(f"DeePMD-kit is not installed for {path}")
    settings.set(SETTING, str(path))
    return done.stdout.strip()


def _quiet() -> dict:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


class _Worker:
    def __init__(self, interpreter: str, model: Path):
        from importlib import resources

        self.model = model
        self._lock = threading.Lock()
        self._words = tempfile.TemporaryFile()  # noqa: SIM115  (closed with the worker)
        # the text, not a path: in a packaged app the file may not be one
        source = (resources.files("lumacryst.analysis") / "deepmd_worker.py").read_text("utf-8")
        clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        self._process = subprocess.Popen(
            [interpreter, "-c", source, str(model)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self._words,
            env={**clean, "TF_CPP_MIN_LOG_LEVEL": "3"}, **_quiet(),
        )  # fmt: skip
        self._timer: threading.Timer | None = None
        about, _ = self._hear()
        self.elements = list(about["elements"])
        self._rest()

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def _last_words(self) -> str:
        with contextlib.suppress(OSError, ValueError):
            self._words.seek(0)
            lines = self._words.read().decode("utf-8", "replace").strip().splitlines()
            if lines:
                return f" Its last words: {lines[-1][:300]}"
        return ""

    def _hear(self) -> tuple[dict, list[np.ndarray]]:
        from lumacryst.analysis.calculators import CalculatorError

        line = self._process.stdout.readline()
        if not line:
            words = self._last_words()
            self.close()
            raise CalculatorError(f"The process that runs {self.model.name} stopped.{words}")
        head = json.loads(line)
        arrays = []
        for shape in head.get("shapes", []):
            size = 8 * int(np.prod(shape))
            arrays.append(np.frombuffer(self._process.stdout.read(size), "<f8").reshape(shape))
        if not head["ok"]:
            raise CalculatorError(f"DeePMD-kit: {head['error']}")
        return head, arrays

    def _rest(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(IDLE, self.close)
        self._timer.daemon = True
        self._timer.start()

    def compute(self, positions, cell, types) -> tuple[float, np.ndarray, np.ndarray]:
        from lumacryst.analysis.calculators import CalculatorError

        with self._lock:
            ask = {"n": len(positions), "periodic": cell is not None, "types": list(types)}
            try:
                pipe = self._process.stdin
                pipe.write(json.dumps(ask).encode() + b"\n")
                pipe.write(np.asarray(positions, "<f8").tobytes())
                if cell is not None:
                    pipe.write(np.asarray(cell, "<f8").tobytes())
                pipe.flush()
            except (OSError, ValueError) as error:
                raise CalculatorError(f"The process that runs {self.model.name} stopped."
                                      f"{self._last_words()}") from error  # fmt: skip
            head, (forces, virial) = self._hear()
            self._rest()
            return float(head["energy"]), forces.copy(), virial.copy()

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        with contextlib.suppress(OSError):
            self._process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=10)
        for pipe in (self._process.stdin, self._process.stdout, self._words):
            with contextlib.suppress(OSError, ValueError):
                pipe.close()


def shutdown(only_resting: bool = False) -> None:
    """End the workers (those not computing, with ``only_resting``)."""
    with _guard:
        for key, worker in list(_workers.items()):
            if not (only_resting and worker.busy):
                worker.close()
                del _workers[key]


atexit.register(shutdown)


class DeepmdCalculator(Calculator):
    """Energy, forces and (in a periodic cell) stress of a frozen Deep Potential."""

    implemented_properties = ("energy", "free_energy", "forces", "stress")

    def __init__(self, model):
        super().__init__()
        self.implemented_properties = list(type(self).implemented_properties)
        self.model = Path(model).expanduser().resolve()
        self.elements = frozenset(self._worker().elements)

    def _worker(self) -> _Worker:
        from lumacryst.analysis.calculators import CalculatorError

        interpreter = python()
        if not interpreter:
            raise CalculatorError(MISSING)
        if not self.model.is_file():
            raise CalculatorError(f"the model file {self.model} is not there any more")
        key = (interpreter, str(self.model))
        with _guard:
            worker = _workers.get(key)
            if worker is None or not worker.alive:
                worker = _workers[key] = _Worker(interpreter, self.model)
            return worker

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        from lumacryst.analysis.calculators import CalculatorError

        super().calculate(atoms, properties, system_changes)
        worker = self._worker()
        index = {e: k for k, e in enumerate(worker.elements)}
        unknown = sorted(set(self.atoms.get_chemical_symbols()) - set(index))
        if unknown:
            raise CalculatorError(f"{self.model.name} was trained without {', '.join(unknown)}; "
                                  f"it covers {', '.join(sorted(index))}.")  # fmt: skip
        pbc = np.asarray(self.atoms.pbc)
        if pbc.any() and not pbc.all():
            raise CalculatorError("DeePMD-kit takes a cell that is periodic in all three "
                                  "directions or in none: give the slab its vacuum and make the "
                                  "cell periodic along it")  # fmt: skip
        cell = self.atoms.cell.array if pbc.all() else None
        types = [index[s] for s in self.atoms.get_chemical_symbols()]
        energy, forces, virial = worker.compute(self.atoms.positions, cell, types)
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}
        if cell is not None:
            stress = -0.5 * (virial + virial.T) / self.atoms.get_volume()
            self.results["stress"] = stress.ravel()[[0, 4, 8, 5, 2, 1]]


MISSING = (
    "This is a DeePMD model, and DeePMD-kit runs it. Install DeePMD-kit in an environment of "
    "its own, then choose that environment's Python with A model file… in any calculator list."
)
