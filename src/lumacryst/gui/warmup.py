"""Load the heavy libraries in the background once the window is up.

The window opens quickly because pymatgen, the bulk of ASE's builders, SciPy and the
input writers are imported only when first needed (R43). The price was paid at the
first use instead: VASP Inputs took two seconds to open the first time (pymatgen's
input sets), Bulk Crystal nearly one (ase.build), more in the installed Windows app.
A few seconds after start, while the user is still looking at the window, a
background thread imports them, so those dialogs open at once.

Only imports happen in the thread: no Qt object is made there, and nothing is
computed. Python's import machinery locks each module, so the main thread asking
for the same module meanwhile simply waits for it to finish loading, which is no
slower than loading it itself. LUMACRYST_WARMUP=0 turns it off (the tests).
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time

log = logging.getLogger(__name__)

#: Seconds after the window is shown before the thread starts.
DELAY_MS = 2500

#: In the order they are most often needed.
MODULES = (
    "ase.build",
    "ase.neighborlist",
    "lumacryst.builders.crystals",
    "pymatgen.core",
    "pymatgen.io.vasp.sets",
    "lumacryst.io.potcar",
    "lumacryst.io.vasp_inputs",
    "lumacryst.io.qe_inputs",
    "lumacryst.io.pseudopotentials",
    "pymatgen.symmetry.analyzer",
    "spglib",
    "scipy.spatial",
    "scipy.optimize",
    "lumacryst.builders.polycrystal",
    "lumacryst.builders.wulff",
    "matplotlib.figure",
)

_started = False


def enabled() -> bool:
    return os.environ.get("LUMACRYST_WARMUP", "").strip().lower() not in ("0", "off", "no", "false")


def start(modules=MODULES) -> threading.Thread | None:
    """Import ``modules`` in a daemon thread, once per process."""
    global _started
    if _started or not enabled():
        return None
    _started = True
    thread = threading.Thread(target=_load, args=(tuple(modules),), name="lumacryst-warmup",
                              daemon=True)  # fmt: skip
    thread.start()
    return thread


def _load(modules) -> None:
    began = time.perf_counter()
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            log.debug("warm-up: %s not loaded", name, exc_info=True)
    log.info("warm-up: %d modules loaded in %.1f s", len(modules), time.perf_counter() - began)
