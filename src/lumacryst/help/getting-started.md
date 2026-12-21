# Your first ten minutes

This page takes you once round the program. It uses a structure that comes with
LumaCryst, so you need no file of your own.

## 1. Open a structure

With nothing open, the window shows the welcome page: your recent files, a few
examples and what is new. Click **Rock salt (NaCl)** there, or choose
**Home → Examples**. The left list holds thirteen structures (crystals,
surfaces, nanostructures, a molecule, a short trajectory); the right holds five
short tutorials whose steps are buttons. Open **Rock salt (NaCl)**.

To open your own file instead: **Home → Open** (Ctrl+O), or drag the file onto the
window. CIF, POSCAR/CONTCAR, XYZ, PDB, LAMMPS and some seventy other formats open
directly; so do VASP outputs such as `vasprun.xml`, `OUTCAR`, `CHGCAR` and
`XDATCAR`. Every file opens in its own tab.

## 2. Look around

| Do this | To |
|---|---|
| Drag with the left button | turn the structure |
| Drag with the right button | move it sideways |
| Scroll | zoom |
| Press **R** | put the whole structure back in view |
| Press **O** | switch between perspective and orthographic |

**View → Along a**, **View → Along b** and **View → Along c** look down the cell
axes.

## 3. Change how it is drawn

On the **View** tab:

- **View → Ball & Stick**, **View → Space Filling**, **View → Stick**,
  **View → Wireframe** and **View → Polyhedral** are the five drawing styles.
- **View → Unit Cell** shows or hides the cell edges.
- **View → Repeat Images** draws more cells without changing the structure.
- **View → Colour** colours atoms by element (Jmol, CPK or VESTA colours) or by any
  property, and checks the colours for colour-blind readers.
- **View → Dark Canvas** gives a dark background.

## 4. Select atoms

Click an atom to select it; hold **Shift** to add more. **B** starts a box
selection and **L** a lasso. **Home → Same Element** extends the selection to
every atom of the selected elements, and **Home → By Expression** takes a rule such
as `element == 'Cl' and z > 2`.

Right-click the selection for what can be done with it. **Analyze → Atom Info**
shows the element, index and coordinates of what is selected.

## 5. Measure

Press **M** (**Analyze → Measure**) and click two atoms for a distance, three for an
angle, four for a dihedral. The measurements are listed in a panel you can copy
from.

## 6. Change the structure, and change your mind

**Build → Supercell** repeats the cell for real. Every change is a *step*: Ctrl+Z
undoes it, and **View → Pipeline** lists the steps so you can switch one off, edit
its numbers or remove it later.

## 7. Ask what the program knows

**Analyze → Symmetry** gives the space group and Wyckoff positions;
**Analyze → Coordination** the coordination numbers.

## 8. Save a picture and your work

- **Home → Export Image** (Ctrl+E) saves the view at high resolution, with a
  transparent background if you want one.
- **Home → Save** (Ctrl+S) saves a *project* (`.lumacryst`): the structure, every
  step, the look and the camera, so tomorrow you continue where you stopped.
- **Home → Export Structure** writes the structure in another format.

## Where next

The five tutorials in **Home → Examples** walk through coordination polyhedra,
putting a molecule on a surface, a trajectory, and a figure for a paper. The rest of
this guide goes through the program tab by tab, starting with
[the window](guide/window.md).
