"""Where the examples write their results: the folder given on the command line,
or ``output/`` next to the scripts."""

from __future__ import annotations

import sys
from pathlib import Path


def output_folder() -> Path:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "output"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
