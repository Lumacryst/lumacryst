"""Build a Pt(111) slab, find its adsorption sites and put CO on an fcc hollow.

    python 01_slab_and_adsorbate.py [output-folder]

The same three things in the window: Build -> Surface, Surface -> Adsorption Sites,
then click a site.
"""

from collections import Counter

from _common import output_folder

from lumacryst.builders.adsorption import find_sites
from lumacryst.io.writers import write_structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import AddAdsorbate

out = output_folder()

# a 3 x 3 slab, four layers thick, with 15 A of vacuum
document = Document.build("surface", surface="fcc111", symbol="Pt", size=(3, 3, 4), vacuum=15.0)

sites = find_sites(document.data.structure)
print("adsorption sites:", dict(Counter(site.kind for site in sites)))

# CO, carbon down, 1.3 A above the first fcc hollow
hollow = next(site for site in sites if site.kind == "fcc")
document.apply(
    AddAdsorbate(
        species="CO",
        position=tuple(float(x) for x in hollow.position),
        normal=tuple(float(x) for x in hollow.normal),
        height=1.3,
        site="fcc",
    )
)

atoms = document.data.structure.to_ase()
print("built:", atoms.get_chemical_formula())
print("wrote:", write_structure(document.data, out / "CO_on_Pt111.vasp"))
