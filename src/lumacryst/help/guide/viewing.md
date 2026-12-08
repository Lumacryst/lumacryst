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
  and scale bar also appear in saved pictures.
- **View → Bond Rules** decides what counts as a bond: a factor on the covalent
  radii, distance ranges for chosen pairs of elements, metal–metal bonds, hydrogen
  bonds (drawn dashed).
- **View → Polyhedra** chooses the central atoms of the polyhedra;
  **View → Lattice Planes** draws (hkl) planes; **View → Display Options** gathers
  these settings in one dialog.
- **View → Vectors** draws arrows for forces, velocities, magnetic moments or any
  three-component property the file carries.
- **View → Thermal Ellipsoids** draws the displacement ellipsoids of a refined CIF.
- **View → Scene** lists the cell, the bonds and each element with a tick box.

## Colour

**View → Colour** colours by element (Jmol, CPK or VESTA scheme) or by a per-atom
property through a colour map with a colour bar. The same dialog simulates how the
colours look to colour-blind readers and in greyscale, names the pairs that clash,
and offers a safe palette.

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
everything back into view.

## Hiding atoms

**Home → Hide Selected** (H) hides the selected atoms, **Home → Show All** (Shift+H)
brings them back. Hidden atoms stay hidden in saved pictures.

## Saving what you see

**Home → Export Image** (Ctrl+E) saves at up to several times the screen
resolution:

- PNG, TIFF or JPEG, or a PDF of the same picture;
- a transparent background, or white whatever the canvas colour is;
- drag on the preview to save only part of the view;
- **SVG, PDF or EPS as a vector drawing**, with every atom a circle and every bond a
  shape you can recolour in Illustrator or Inkscape.

For other destinations:

- **Home → 3D Model** writes glTF/GLB (web, AR), OBJ, STL (3D printing) or a POV-Ray
  scene;
- **Home → Web Page** writes one self-contained HTML file, with the structure to
  turn in any browser: good for supplementary information.

For the best-looking pictures, see [Publication rendering](rendering.md).
