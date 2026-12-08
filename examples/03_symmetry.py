"""Space group and Wyckoff positions of the structures in ``structures/``.

    python 03_symmetry.py [output-folder]

In the window: Analyze -> Symmetry.
"""

from pathlib import Path

from _common import output_folder

from lumacryst.analysis.symmetry import analyze
from lumacryst.io.readers import read_structure

out = output_folder()
lines = []
for path in sorted((Path(__file__).parent / "structures").glob("*.cif")):
    info = analyze(read_structure(path).structure, symprec=0.01)
    lines.append(f"{path.name}: {info.symbol} (no. {info.number}), {info.crystal_system}")
    for site in info.sites:
        lines.append(
            f"    {site.element:2s} {site.multiplicity}{site.letter}  symmetry {site.site_symmetry}"
        )
report = "\n".join(lines)
print(report)
(out / "symmetry.txt").write_text(report + "\n", encoding="utf-8")
