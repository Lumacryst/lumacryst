# Analysis

## Geometry

- **Analyze → Measure** (M): click two atoms for a distance, three for an angle,
  four for a dihedral. Periodic images are measured as you clicked them.
- **Analyze → Set Distance / Angle** (from version 0.1.1): pick two atoms for a
  distance, three for an angle or four for a dihedral, in order, and type the value.
  The first atoms stay; the last moves, alone or with everything bonded to it.
- **Analyze → Coordination**: coordination numbers from the bonds that are drawn.
- **Analyze → Polyhedron Metrics**: volume, distortion index, quadratic elongation
  and angle variance of each polyhedron.
- **Analyze → Bond Valence**: bond-valence sums against expected oxidation states.
- **Analyze → Surface Mesh**: the surface of a structure as a mesh, with its area,
  the solid volume and any closed voids.

## Symmetry

| Tool | Gives |
|---|---|
| **Analyze → Symmetry** | Space group, Wyckoff positions, or the point group of a molecule; a tolerance to adjust |
| **Analyze → Symmetrize** | Moves atoms onto the exact symmetry found |
| **Analyze → Setting** | The crystal in another setting of its space group, or on axes you type |
| **Analyze → Symmetry Elements** | Draws axes, mirror and glide planes and inversion centres in the cell |
| **Analyze → Compare Structures** | Are two structures the same? Displacements after the best match |
| **Analyze → Compare in the View** | Draws a second structure behind, over or beside this one |

## Simulated experiments

| Tool | Simulates |
|---|---|
| **Analyze → XRD Pattern** | Powder X-ray and neutron diffraction, with a broadened profile |
| **Analyze → Electron Diffraction** | Single-crystal SAED patterns down any direction |
| **Analyze → LEED Pattern** | Where the LEED spots of a slab are, with Wood's notation |
| **Analyze → STM Image** | A Tersoff–Hamann STM image from a partial charge density |
| **Analyze → Pair Distribution** | G(r) as total scattering measures it, to lay over a measured curve |
| **Analyze → EXAFS Shells** | Neighbours, distances and spreads round an element; a FEFF input |
| **Analyze → Infrared Spectrum** | Infrared intensities from a VASP run with Born effective charges |

## Identifying structure in large systems

For simulations of thousands to millions of atoms.

- **Analyze → Identify** opens a side panel that names the local structure of every
  atom (fcc, hcp, bcc, diamond, ice…) by a method you choose: polyhedral template
  matching, common neighbour analysis and others. Each type has a colour and a
  count; you can select or hide types.
  The method *fcc planar faults* names the stacking faults and twin boundaries of
  an fcc crystal: after template matching, each hcp-like atom is placed in its
  {111} layer, and the number of adjacent hcp-like layers names the fault (one, a
  twin boundary; two, an intrinsic stacking fault; two with an fcc layer between, an
  extrinsic one; three or more, a multi-layer fault). The notes give the area of
  each kind, and an expression such as `structure == 'intrinsic stacking fault'`
  selects one.

  It finds faults only in an fcc crystal, and only where atoms are really in hcp
  stacking: a bcc metal has no stable stacking fault, and a dislocation straight
  from the builder has not split yet. A worked example that shows one:

  1. **Build → Bulk Crystal**: Cu, fcc, a = 3.615 Å, *Conventional cubic cell* ticked.
  2. **Build → Dislocation**: the preset `fcc edge ½[1̄10](111)`, radius 40 Å. About
     3,750 atoms; the outer 5 Å are held fixed.
  3. **Electronic → Quick Relax** with EMT and LBFGS (chosen for you at this size),
     largest force 0.02 eV/Å. The edge dislocation splits into two Shockley partials
     with a ribbon of stacking fault between them, about 3 nm wide (about 140 steps,
     under a minute).
  4. **Analyze → Identify**, method *fcc planar faults*, Identify. About 100 atoms
     are named intrinsic stacking fault, in two {111} layers between the partials.
     Before step 3 there are none. To see the fault alone, click the fcc row,
     *Select*, and **Home → Hide Selected** (H).
- **Analyze → Grains** splits a polycrystal into grains by orientation.
- **Analyze → Dislocations** finds dislocation lines in fcc, bcc, hcp and diamond
  crystals, with their Burgers vectors, partials, lengths and the dislocation
  density, and draws them in the view.
- **Analyze → Voronoi**, **Analyze → Centrosymmetry**, **Analyze → Common Neighbour**
  and **Analyze → Rings** give per-atom or network measures.

## Local order and pores

- **Analyze → Short-Range Order**: Warren–Cowley parameters of an alloy, shell by
  shell, with the scatter a random alloy would show.
- **Analyze → Environment Similarity**: how alike each atom's surroundings are to
  those of an atom you select.
- **Analyze → Angular Order**: tetrahedral and planar bond-orientational order.
- **Analyze → Pore Size**, **Analyze → Accessible Volume** and
  **Analyze → Channels**: the largest cavity, the largest sphere that can pass
  through, where a probe molecule fits and in which directions it can travel.

## Reading the results

Most windows have a summary you can copy, a figure you can save (PNG, PDF, SVG) and
a table you can export as CSV. Many can colour the atoms by the quantity they
computed, or select the atoms that match.

Each physics result in LumaCryst is checked against known answers in the project's
validation suite. Where a method has known limits, the window says so: read the note
at the bottom.
