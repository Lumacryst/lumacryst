"""Make a vacancy in a copper supercell, and write the steps out as a script.

    python 02_supercell_and_vacancy.py [output-folder]

Every change is a step of the document's pipeline: it can be undone, and the whole
pipeline can be written as a Python script that rebuilds the structure with ASE
(Home -> Python Script in the window).
"""

from _common import output_folder

from lumacryst.io.writers import write_structure
from lumacryst.pipeline import codegen
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import PointDefect, Rattle, Supercell

out = output_folder()

document = Document.build("bulk", name="Cu", cubic=True)
document.apply(Supercell((3, 3, 3)))
document.apply(PointDefect(kind="vacancy", indices=(0,)))
document.apply(Rattle(amplitude=0.02, seed=7))
print("atoms:", len(document.data.structure.to_ase()), "(108 less one)")

document.undo()  # take the rattle back ...
document.redo()  # ... and put it on again

print("wrote:", write_structure(document.data, out / "Cu_vacancy.vasp"))
script = codegen.script(document.state, output="Cu_vacancy.vasp")
(out / "rebuild_Cu_vacancy.py").write_text(script, encoding="utf-8")
print("wrote:", out / "rebuild_Cu_vacancy.py")
