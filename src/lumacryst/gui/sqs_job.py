"""An SQS search as a background job of its tab (B09).

The work is done by ``builders.sqs_job`` in a process of its own; this thread starts
it, reads its progress file, and can stop it at once, together with any ATAT
programs it started.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from lumacryst.builders import sqs_job
from lumacryst.core import child

POLL = 0.25


def kill_tree(process) -> None:
    """Stop a helper and everything it started."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, timeout=15, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        process.kill()
    with contextlib.suppress(Exception):
        process.wait(timeout=10)


class SqsJob(QThread):
    """One search. Every signal carries the job, so the receiver knows which tab."""

    progressed = Signal(object, int, int, str)  # job, done, of, what it is doing
    done = Signal(object, object)  # job, list of candidates (best first)
    failed = Signal(object, str)

    def __init__(self, structure, settings: dict, parent=None):
        super().__init__(parent)
        self.structure = structure
        self.settings = dict(settings)
        self.started_at = time.monotonic()
        self._stop = False
        self.folder = Path(tempfile.mkdtemp(prefix="lumacryst-sqs-"))

    @property
    def seconds(self) -> float | None:
        """How long an ATAT search was asked to run, or None for the built-in one."""
        if self.settings.get("engine") == "mcsqs":
            return 60.0 * float(self.settings.get("minutes", 1.0))
        return None

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # reported in the status bar, not raised on a thread
            self.failed.emit(self, str(e))
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)

    def _run(self) -> None:
        sqs_job.write_request(self.folder, self.structure, self.settings)
        options = {}
        if sys.platform == "win32":
            options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )
        else:
            options["start_new_session"] = True
        process = subprocess.Popen(
            child.command("lumacryst.builders.sqs_job", str(self.folder)),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            **options,
        )  # fmt: skip
        last = None
        while process.poll() is None:
            if self._stop:
                kill_tree(process)
                break
            with contextlib.suppress(OSError, ValueError, KeyError):
                state = json.loads((self.folder / sqs_job.PROGRESS).read_text(encoding="utf-8"))
                now = (int(state["done"]), int(state["total"]), str(state["text"]))
                if now != last:
                    last = now
                    self.progressed.emit(self, *now)
            time.sleep(POLL)
        if self._stop:
            found = sqs_job.read_result(self.folder) or sqs_job.salvage(self.folder, self.settings)
            self.done.emit(self, found)
            return
        error = self.folder / sqs_job.ERROR
        if error.exists():
            self.failed.emit(self, error.read_text(encoding="utf-8").strip())
            return
        found = sqs_job.read_result(self.folder)
        if not found:
            self.failed.emit(
                self, f"the search ended (code {process.returncode}) without a structure"
            )
            return
        self.done.emit(self, found)
