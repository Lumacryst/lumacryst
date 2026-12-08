"""Radial distribution function of the short run in ``structures/run.extxyz``.

    python 05_trajectory_rdf.py [output-folder]

In the window: open the file, then Dynamics -> RDF.
"""

from pathlib import Path

import numpy as np
from _common import output_folder
from ase.io import read

from lumacryst.analysis.md import rdf

out = output_folder()

frames = read(Path(__file__).parent / "structures" / "run.extxyz", index=":")
result = rdf(frames, rmax=6.0, nbins=120)
total = result.g["total"] if isinstance(result.g, dict) else result.g
peak = result.r[int(np.argmax(total))]
print(f"{result.n_frames} frames; first peak of g(r) at {peak:.2f} A")

np.savetxt(out / "rdf.csv", np.column_stack([result.r, total]), delimiter=",", header="r_A,g")
print("wrote:", out / "rdf.csv")
