# Viewing and pictures

Everything on this page changes the picture only. The structure, its steps and what
gets written to a file stay as they are.

## Styles

| Tool | Draws |
|---|---|
| **View → Ball & Stick** | Atoms as balls, bonds as sticks |
| **View → Space Filling** | Atoms at their van der Waals size |
| **View → Stick** | Bonds only |
| **View → Wireframe** | Bonds as lines: the lightest view of a very large cell |
| **View → Polyhedral** | Coordination polyhedra, with the atoms shrunk back |

## What is shown

- **View → Unit Cell**, **View → Bonds**, **View → Labels**, **View → Axes**,
  **View → Legend** and **View → Scale Bar** switch those items on and off. Legend
  and scale bar also appear in saved pictures. Labels are for up to 1,000 atoms; on a
  larger structure the button is off.
- **View → Bond Rules** decides what counts as a bond: a factor on the covalent
  radii, distance ranges for chosen pairs of elements, metal–metal bonds, hydrogen
  bonds (drawn dashed).
- **View → Polyhedra** chooses the central atoms of the polyhedra;
  **View → Lattice Planes** draws (hkl) planes; **View → Display Options** gathers
  these settings in one dialog. On its Lattice Planes page, *Preview* shows a plane
  before it is added. A new (h k l) is placed through the middle of the cell, where
  it cuts the largest section; the page says when a plane is seen edge-on from the
  view or misses the cell, and *Face It* turns the view to look straight at it.
  *Through Selected Atoms* finds the lattice plane that
  best passes through three or more atoms selected in the view. An atom on a
  corner, edge or face of the cell is drawn several times; a click selects it where
  it was clicked, and only that copy is highlighted. Shift-click another copy of the
  same atom to add it too, so a plane can run through two corners and the centre.
  Box, lasso and expression selections choose whole atoms.
- **View → Vectors** draws arrows for forces, velocities, magnetic moments or any
  three-component property the file carries.
- **View → Thermal Ellipsoids** draws the displacement ellipsoids of a refined CIF.
- **View → Scene** lists the cell, the bonds and each element with a tick box.

## Colour

**View → Colour** colours by element (Jmol, CPK or VESTA scheme) or by a per-atom
property through a colour map with a colour bar. At the bottom, the colour-blind and
greyscale check says whether the colours stay distinct for colour-blind readers and
in greyscale, names the pairs that clash, and offers a safe palette.

### Fade the host to see what is inside

*From version 0.1.3.* The *Fade* row of **View → Colour** draws an element as a veil, so the other atoms show through it:
the solutes in an alloy, a segregated grain boundary, a cluster inside a crystal. Choose
the element from the list, or type a selection expression such as `structure == 'bcc'`
or `element in ('Fe', 'Cr')`. The percentage says how much of the faded atoms is left.
The *Fade These* button of **Home → By Expression** does the same with the expression
you have there.

Only the nearest faded layer is drawn, so an impurity shows equally well behind three
atoms or thirty, and large structures turn as quickly as before. Clicks go through faded
atoms to the solid ones, and a selected atom is always solid. The setting stays when you
open another structure; choose *Nothing* to end it. Saved pictures, path tracing
and SVG files show the same veil; PDF and EPS draw the faded atoms pale, behind the
others. 3D models and web pages have solid atoms only.

### Colour rules

A colour rule draws the atoms that match a selection expression in one colour, over
whatever the colour scheme gives them, and names them in the legend. It is OVITO's
select-then-assign-colour, but kept: the rule is applied again after every edit and on
every frame, saved with the project, and carried over to the next structure you open,
so the panels of one figure come out alike. Make one with the *Colour These…* button of
**Home → By Expression**, or edit the *Colour rules* list in **View → Colour** (add, remove,
reorder; the Atoms column counts the matches). A later rule wins over an earlier one,
and the legend counts each atom once, under the last rule that took it.

A structure's own numeric per-atom properties can be used by name too. A polycrystal
has `grain` (the grain each atom belongs to) and, with two phases, `phase` (0 for the
open crystal, 1 for the second), so `phase == 1` selects or colours the second phase.
An unknown name's message lists the properties the structure has.

After **Analyze → Identify**, the name `structure` in an expression is the label each
atom was given (`bcc`, `fcc`, `hcp`, `other` ...; capitals do not matter). To show
solute segregation to grain boundaries as in a PTM figure:

1. **Analyze → Identify** with PTM.
2. Add the rules, in this order: `structure == 'bcc'` (dark green, "Bulk Fe"),
   `structure == 'other'` (white, "GB Fe"), then `element == 'Mn'` and
   `element == 'P'`, each in its own colour.
3. Turn on **View → Legend**.

The solutes come last, so they keep their colour whether they sit in a grain or a
boundary, and the Bulk Fe and GB Fe rows count iron only. To show only the boundary
solutes, use `structure == 'other' and element == 'Mn'` instead.

**View → Atom Properties** shows what each atom carries (charges, forces, tags and
computed values such as coordination), lets you import a column from a text file,
and set or remove a property.

## Periodic images

A crystal is drawn as its stored cell; these tools decide what else appears.

| Tool | Effect |
|---|---|
| **View → Boundary Atoms** | Repeats atoms on faces, edges and corners on the opposite side |
| **View → Bonded Neighbours** | Draws the images that complete molecules cut by the cell |
| **View → Repeat Images** | Shows several cells along a, b and c |
| **View → Drawing Range** | A fractional box per axis, as in VESTA (0 to 1 is the cell) |
| **View → Slice** | Cuts away one side of a plane, or keeps a slab, to look inside |

To repeat the cell *for real*, use **Build → Supercell**.

## The camera

**View → Orthographic** (O) removes perspective, which is what a paper figure
usually wants. **View → Along [uvw]** looks down any lattice direction and
**View → Normal to (hkl)** faces any lattice plane. **Home → Reset View** (R) brings
everything back into view. Right-clicking the empty canvas has a *View* menu with
the directions along a, b and c (the crystal's axes) and along x, y and z (fixed in
space).

These commands turn the view to its new direction in about a third of a second, so
you can see where it went, instead of jumping. Pressing a mouse button or scrolling
during the move stops it where it is. **View → Smooth Camera Moves** turns this off.

**Double-click an atom** to make it the centre of the view: the view turns about that
atom from then on, which helps when looking at a defect deep in a large cell.
**View → Centre on Selection** does the same for the middle of the selected atoms
(also in the right-click menu), and Reset View goes back to the whole structure.

**Rest the pointer on an atom** for half a second and the status bar names it: its
element and index, position, number of bonds, the kind given by the last
**Analyze → Identify** (bcc, fcc, other, a twin boundary, ...), whether it is fixed,
and its properties such as charge, magnetic moment or the force on it. Nothing is
looked up while the pointer moves or a button is held, so turning the view is as
fast as before.

A structure of 500 atoms or more opens with full-size atoms
(space-filling), so that a polycrystal or a large cell is solid and its inside and
far side are not seen through it. Choose another style for that tab if you want one;
smaller structures still open in the style you last chose.

## Hiding atoms

**Home → Hide Selected** (H) hides the selected atoms, **Home → Show All** (Shift+H)
brings them back, and **Undo** (Ctrl+Z) takes back the last hiding. Hidden atoms stay
hidden in saved pictures.

## Saving what you see

**Home → Export Image** (Ctrl+E) saves at up to several times the screen
resolution:

- a PDF of the picture (the first choice), or PNG, TIFF or JPEG. The type chosen in
  the file dialog decides the file's ending, whatever the name typed;
- a transparent background, or white whatever the canvas colour is;
- drag on the preview to save only part of the view;
- **SVG, PDF or EPS as a vector drawing**, with every atom a circle and every bond a
  shape you can recolour in Illustrator or Inkscape.

**Home → Copy Picture** (Ctrl+Shift+C) puts the view on the clipboard at twice the
window's size, to paste straight into slides, a document, a chat or an e-mail with
Ctrl+V. It is also in the right-click menu of the canvas. For a file, a transparent
background or another size, use Export Image.

For other destinations:

- **Home → 3D Model** writes glTF/GLB (web, AR), OBJ, STL (3D printing) or a POV-Ray
  scene;
- **Home → Web Page** writes one self-contained HTML file, with the structure to
  turn in any browser: good for supplementary information.

For the best-looking pictures, see [Publication rendering](rendering.md).
