"""Write the structure files of the ``examples`` folder from the app's own gallery.

    python tools/examples.py           # write examples/structures
    python tools/examples.py --check   # fail if a file is missing or out of date

The files are the structures of Help -> Examples, saved in common formats, so the
example scripts have something to read and a new user has something to open. They
are built by the app's builders, not collected from anywhere, and are committed.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "examples" / "structures"

#: gallery key -> file name (the suffix chooses the format)
FILES = {
    "nacl": "NaCl.cif",
    "silicon": "Si.cif",
    "perovskite": "SrTiO3.cif",
    "rutile": "TiO2_rutile.cif",
    "pt111": "Pt111_slab.vasp",
    "co_pt": "CO_on_Pt111.vasp",
    "cu211": "Cu211_stepped.vasp",
    "ribbon": "graphene_ribbon.xyz",
    "nanotube": "nanotube.xyz",
    "cluster": "nanoparticle.xyz",
    "water": "water.xyz",
}
RUN = "run.extxyz"


def write(folder: Path) -> list[Path]:
    from ase.io import write as ase_write

    from lumacryst.io.writers import write_structure
    from lumacryst.support import gallery

    folder.mkdir(parents=True, exist_ok=True)
    written = [
        write_structure(gallery.by_key(key).build(), folder / name) for key, name in FILES.items()
    ]
    run = gallery.by_key("run").build()
    frames = [run.trajectory[k] for k in range(len(run.trajectory))]
    ase_write(folder / RUN, frames, format="extxyz")
    written.append(folder / RUN)
    return written


def _same(ours: Path, fresh: Path) -> bool:
    """The same structures in both files. Not the same bytes: how a number or a
    symmetry line is written out changes with the versions of the libraries."""
    import numpy as np
    from ase.io import read

    old, new = read(ours, index=":"), read(fresh, index=":")
    return len(old) == len(new) and all(
        len(a) == len(b)
        and (a.numbers == b.numbers).all()
        and np.allclose(a.cell.array, b.cell.array, atol=1e-5)
        and np.allclose(a.positions, b.positions, atol=1e-5)
        for a, b in zip(old, new, strict=True)
    )


def main(argv: list[str]) -> int:
    if "--check" not in argv:
        for path in write(OUT):
            print(f"wrote {path.relative_to(OUT.parents[1])}")
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        stale = [
            path.name
            for path in write(Path(scratch))
            if not (OUT / path.name).is_file() or not _same(OUT / path.name, path)
        ]
    if stale:
        print("out of date, run `python tools/examples.py`: " + ", ".join(sorted(stale)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
