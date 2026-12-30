"""Machine-learned potentials in a process of their own (I08).

Loading PyTorch and MACE holds Python's interpreter lock for seconds at a time, and a
thread does not help: while one thread loads a library no other can run, so the window
stood still at the start of the first relaxation of a session (owner's report, 29 Dec:
up to 9 s measured from a cold disk). In the window's process :func:`calculators.make`
therefore returns a :class:`RemoteCalculator`, an ordinary ASE calculator that has its
energies computed by a helper process. Relaxations, MD, phonons, vibrations and the
searches use it without knowing.

The helper is started the first time it is needed and keeps its models loaded, so the
next run starts at once. It ends when the window's process does (the connection
closes), or after :data:`IDLE` seconds without work, which gives its memory back; it is
started again when needed. If PyTorch crashes, or the machine kills it for want of
memory, the window is still there and says so.

The two talk over ``multiprocessing.connection`` (a named pipe on Windows, a socket file
elsewhere) with a key made for the occasion, not over standard input and output, which
a windowed launcher on Windows may not have.
"""

from __future__ import annotations

import contextlib
import logging
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

log = logging.getLogger(__name__)

#: Seconds without work after which the helper ends.
IDLE = 900.0
#: Seconds the helper is given to say where it listens. A first start after an install
#: compiles modules, on a slow disk.
START_WITHIN = 120.0
KEY_ENV = "LUMACRYST_CALCULATOR_KEY"
ADDRESS = "address.txt"
OUTPUT = "output.txt"


class HelperError(RuntimeError):
    """The helper is gone or could not be started."""


# --------------------------------------------------------------- the window's side
class Helper:
    """The helper process and the line to it. One request at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._line = None
        self._folder: Path | None = None
        self._closed = False
        self._real_pid: int | None = None
        self._loaded = {}  # key -> what the helper said about it
        self._asked = 0.0

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def resting(self) -> bool:
        """Not answering, and not between two steps of a run either."""
        return not self._lock.locked() and time.monotonic() - self._asked > 5.0

    @property
    def pid(self) -> int | None:
        return self._real_pid

    def _start(self) -> None:
        from multiprocessing.connection import Client

        from lumacryst.core import child

        self._folder = Path(tempfile.mkdtemp(prefix="lumacryst-calc-"))
        key = secrets.token_bytes(32)
        options = {}
        if sys.platform == "win32":
            # below normal: the arithmetic must not take the window's turn either
            options["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            )
        else:
            options["start_new_session"] = True  # Ctrl+C in a terminal is the window's
        started = time.monotonic()
        with open(self._folder / OUTPUT, "wb") as output:
            self._process = subprocess.Popen(
                child.command("lumacryst.analysis.calculator_process", str(self._folder)),
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                env={**os.environ, KEY_ENV: key.hex()}, **options,
            )  # fmt: skip
        address = self._folder / ADDRESS
        while not address.exists():
            if self._closed or self._process.poll() is not None:
                raise HelperError(self._last_words("ended as it started"))
            if time.monotonic() - started > START_WITHIN:
                raise HelperError(self._last_words("did not start in time"))
            time.sleep(0.02)
        pid, where = address.read_text(encoding="utf-8").split("\n", 1)
        self._real_pid = int(pid)
        self._line = Client(where, authkey=key)
        log.info("calculator helper %s started in %.1f s", self.pid, time.monotonic() - started)

    def _last_words(self, what: str) -> str:
        text = ""
        with contextlib.suppress(OSError):
            text = (self._folder / OUTPUT).read_text(encoding="utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        code = self._process.poll() if self._process is not None else None
        ending = f" (code {code})" if code is not None else ""
        return f"The process that runs the potential {what}{ending}." + (
            f" Its last words: {lines[-1][:300]}" if lines else ""
        )

    def _kill(self) -> None:
        process, pid = self._process, self._real_pid
        if process is None:
            return
        # in a virtual environment on Windows python.exe only starts the real one, which
        # would go on without it
        if pid is not None and pid != process.pid and process.poll() is None:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        with contextlib.suppress(OSError):
            process.kill()

    def _drop(self) -> None:
        line, self._line = self._line, None
        self._kill()
        process, self._process, self._real_pid = self._process, None, None
        folder, self._folder = self._folder, None
        self._loaded.clear()
        if line is not None:
            with contextlib.suppress(OSError):
                line.close()
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)

    def ask(self, *request):
        """The helper's answer. Its refusals are raised as :class:`CalculatorError`."""
        from lumacryst.analysis.calculators import CalculatorError

        with self._lock:
            for attempt in (1, 2):
                if self._closed:
                    raise CalculatorError("The calculation was ended.")
                fresh = self._line is None
                try:
                    if fresh:
                        self._start()
                    self._line.send(request)
                    good, answer = self._line.recv()
                    break
                except HelperError as e:
                    self._drop()
                    raise CalculatorError(str(e)) from e
                except (EOFError, OSError) as e:
                    if self._closed:
                        raise CalculatorError("The calculation was ended.") from e
                    # one that had been waiting may have ended for lack of work, in the
                    # moment before it was asked: start another, once
                    with contextlib.suppress(Exception):
                        self._process.wait(timeout=5)
                    idle = self._process.poll() == 0
                    words = self._last_words("stopped")
                    self._drop()
                    if attempt == 1 and not fresh and idle:
                        continue
                    raise CalculatorError(
                        f"{words} It may have run out of memory; the structure is as it was."
                    ) from e
        self._asked = time.monotonic()
        if not good:
            raise CalculatorError(answer)
        return answer

    def load(self, key: str, symbols) -> dict:
        about = self.ask("load", key, sorted(set(symbols)) if symbols is not None else None)
        self._loaded[key] = about
        return about

    def note(self, key: str) -> str:
        return self._loaded.get(key, {}).get("note", "")

    def close(self) -> None:
        """End it now, whatever it is doing."""
        self._closed = True
        self._kill()  # a call that is waiting for an answer lets go of the lock
        with self._lock:
            self._drop()


_helper: Helper | None = None
_guard = threading.Lock()


def helper() -> Helper:
    """The one helper of this process."""
    global _helper
    with _guard:
        if _helper is None:
            _helper = Helper()
        return _helper


def shutdown(only_resting: bool = False) -> None:
    """End the helper, if there is one. The next calculation starts a new one.
    ``only_resting`` leaves it alone while a calculation is using it."""
    global _helper
    from lumacryst.analysis import deepmd_calculator

    deepmd_calculator.shutdown(only_resting)
    with _guard:
        if only_resting and _helper is not None and not _helper.resting:
            return
        old, _helper = _helper, None
    if old is not None:
        old.close()


class RemoteCalculator(Calculator):
    """An ASE calculator whose numbers are computed by the helper."""

    def __init__(self, key: str, structure=None):
        super().__init__()
        self.key = str(key)
        about = helper().load(self.key, structure.symbols if structure is not None else None)
        self.implemented_properties = list(about["properties"])
        #: The elements the model was trained on, where it can say.
        self.elements = frozenset(about["elements"])

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = helper().ask("compute", self.key, pack(self.atoms), list(properties))


def pack(atoms) -> dict:
    """What a potential may look at, without constraints or a calculator."""
    from lumacryst.analysis.calculators import plain_info

    bare = atoms.copy()
    bare.calc = None
    plain_info(bare)
    return {
        "arrays": {k: v for k, v in bare.arrays.items() if v.dtype != object},
        "cell": np.asarray(bare.cell), "pbc": np.asarray(bare.pbc), "info": dict(bare.info),
    }  # fmt: skip


def unpack(packed: dict):
    from ase import Atoms

    arrays = packed["arrays"]
    atoms = Atoms(arrays["numbers"], positions=arrays["positions"], cell=packed["cell"],
                  pbc=packed["pbc"], info=packed["info"])  # fmt: skip
    for name, values in arrays.items():
        if name not in ("numbers", "positions"):
            atoms.arrays[name] = values
    return atoms


# --------------------------------------------------------------- the helper's side
class _Models:
    def __init__(self):
        self.loaded = {}

    def get(self, key: str):
        from lumacryst.analysis import calculators

        if key not in self.loaded:
            self.loaded[key] = calculators.make(key)
        return self.loaded[key]

    def load(self, key: str, symbols) -> dict:
        from lumacryst.analysis import calculators

        calc = self.get(key)
        covered = calculators.model_elements(calc)
        if symbols is not None and calculators.is_model(key):
            calculators.check_elements(key, covered, symbols)
        return {"properties": list(calc.implemented_properties), "elements": sorted(covered),
                "note": calculators.device_note(key)}  # fmt: skip

    def compute(self, key: str, packed: dict, properties) -> dict:
        calc = self.get(key)
        atoms = unpack(packed)
        with contextlib.suppress(AttributeError):
            calc.reset()
        for name in properties:
            calc.get_property(name, atoms)
        results = {}
        for name, value in calc.results.items():
            if isinstance(value, (int, float, np.ndarray, np.generic)):
                results[name] = value
        return results


def serve(line, models=None, idle: float = IDLE) -> None:
    """Answer requests until the line closes or nothing comes for ``idle`` seconds."""
    models = models or _Models()
    while line.poll(idle):
        what, *args = line.recv()
        try:
            answer = (True, getattr(models, {"load": "load", "compute": "compute"}[what])(*args))
        except Exception as e:
            text = str(e).strip() or type(e).__name__
            if type(e).__name__ != "CalculatorError":
                import traceback

                traceback.print_exc()
                text = f"{type(e).__name__}: {text}"
            answer = (False, text)
        line.send(answer)


def main(argv=None) -> int:
    from multiprocessing.connection import Listener

    argv = sys.argv[1:] if argv is None else list(argv)
    key = os.environ.pop(KEY_ENV, "")
    if len(argv) != 1 or not key:
        print("started by LumaCryst's window, not by hand", file=sys.stderr)
        return 2
    folder = Path(argv[0])
    if hasattr(os, "nice"):
        with contextlib.suppress(OSError):
            os.nice(5)  # the arithmetic must not take the window's turn
    from lumacryst.core import addons

    addons.activate()
    # if nobody connects (the window was closed meanwhile) there is nothing to wait for
    lonely = threading.Timer(START_WITHIN, os._exit, args=(3,))
    lonely.daemon = True
    lonely.start()
    with Listener(authkey=bytes.fromhex(key)) as listener:
        part = folder / "address.part"
        part.write_text(f"{os.getpid()}\n{listener.address}", encoding="utf-8")
        os.replace(part, folder / ADDRESS)
        line = listener.accept()
        lonely.cancel()
    with contextlib.suppress(EOFError, OSError):  # the window has gone
        serve(line)
    return 0


if __name__ == "__main__":
    # os._exit: PyTorch's own clean-up at exit can hang or crash, and nothing is left to do
    code = main()
    sys.stdout.flush()
    os._exit(code)
