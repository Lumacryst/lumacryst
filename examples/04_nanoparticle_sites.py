"""Build a 147-atom gold icosahedron and count its adsorption sites.

    python 04_nanoparticle_sites.py [output-folder]

In the window: Build -> Nanoparticle, then Surface -> Adsorption Sites.
"""

from collections import Counter

from _common import output_folder

from lumacryst.builders.adsorption import find_sites
from lumacryst.io.writers import write_structure
from lumacryst.pipeline.document import Document

out = output_folder()

document = Document.build("nanoparticle", shape="icosahedron", symbol="Au", shells=4, vacuum=10.0)
atoms = document.data.structure.to_ase()
print("atoms:", len(atoms))

sites = find_sites(document.data.structure)
for (kind, where), count in sorted(Counter((s.kind, s.morphology) for s in sites).items()):
    print(f"  {kind:7s} {where:8s} {count:4d}")

print("wrote:", write_structure(document.data, out / "Au147.xyz"))
