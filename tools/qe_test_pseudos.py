"""Make the PAW pseudopotentials ``validation/qe_inputs.py`` runs with (R50).

    python tools/qe_test_pseudos.py FOLDER [ELEMENT ...]

pslibrary (Dal Corso, Comput. Mater. Sci. 95, 337 (2014); github.com/dalcorso/
pslibrary, GPL) is a set of ld1.x inputs, kept in shell scripts. This reads those
scripts **as text only** (they are never run), takes out the inputs of the chosen
elements at version 1.0.0, checks that each names only plain output files, and runs
the ld1.x on the PATH (or in ``LUMACRYST_QE_BIN``) on them. The pseudopotentials
are made where they are used and are not part of LumaCryst.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/dalcorso/pslibrary/master/{}"
JOBS = ("paw_ps_low.job", "paw_ps_high.job")  # low cutoff first
ELEMENTS = ("Si", "Al", "H", "Fe", "Cr", "Ni", "O")
SAFE = re.compile(r"[A-Za-z0-9._-]+")


def inputs(text: str, elements: set[str]) -> dict[str, str]:
    """The ld1.x inputs in a pslibrary job script, by element: PBE, scalar-relativistic,
    version 1.0.0, PAW. Nothing in the script is executed."""
    out: dict[str, str] = {}
    for m in re.finditer(r"cat > (\S+)\.in << EOF\n(.*?)\nEOF", text, re.S):
        name, body = m.group(1), m.group(2)
        element = name.split(".")[0]
        if element not in elements or element in out or "1.0.0" not in name or \
                "kjpaw" not in name:  # fmt: skip
            continue
        body = body.replace("$fct", "pbe").replace("$gfun", "pbe").replace("$nrel", "1")
        if "$" in body:
            continue
        files = re.findall(r"file_\w+\s*=\s*'([^']*)'", body)
        if not files or not all(SAFE.fullmatch(f) for f in files):
            continue
        out[element] = body + "\n"
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    folder = Path(argv[0]).resolve()
    wanted = set(argv[1:] or ELEMENTS)
    folder.mkdir(parents=True, exist_ok=True)
    binary = os.environ.get("LUMACRYST_QE_BIN")
    ld1 = str(Path(binary) / "ld1.x") if binary else shutil.which("ld1.x")
    if not ld1 or not Path(ld1).is_file():
        print("ld1.x not found (PATH or LUMACRYST_QE_BIN)", file=sys.stderr)
        return 1
    found: dict[str, str] = {}
    for job in JOBS:
        with urllib.request.urlopen(SOURCE.format(job), timeout=60) as response:
            text = response.read().decode("utf-8")
        for element, body in inputs(text, wanted - set(found)).items():
            found[element] = body
    for element, body in sorted(found.items()):
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        result = subprocess.run([ld1], input=body, text=True, cwd=folder, capture_output=True,
                                timeout=600, env=env)  # fmt: skip
        name = re.search(r"file_pseudopw\s*=\s*'([^']*)'", body).group(1)
        ok = (folder / name).is_file()
        print(f"{element}: {name}" + ("" if ok else f" FAILED\n{result.stdout[-500:]}"))
    missing = wanted - set(found)
    if missing:
        print(f"not in pslibrary 1.0.0 PAW: {', '.join(sorted(missing))}", file=sys.stderr)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
