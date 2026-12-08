"""A structure as one web page that turns with the mouse.

    python 06_web_page.py [output-folder]

In a Jupyter notebook the last line of a cell, ``view(atoms)``, shows the same
thing in the notebook. In the window: Home -> Web Page.
"""

from pathlib import Path

from _common import output_folder

from lumacryst.jupyter import view

out = output_folder()
perovskite = Path(__file__).parent / "structures" / "SrTiO3.cif"
page = view(str(perovskite), mode="polyhedral", repeat=(2, 2, 2), title="SrTiO3")
print("wrote:", page.save(out / "SrTiO3.html"))
