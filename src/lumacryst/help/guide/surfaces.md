# Surfaces and catalysis

The **Surface** tab works on a slab or a particle. Its tools are greyed out for a
bulk crystal: cut a slab first.

## Making a slab

| Tool | Does |
|---|---|
| **Surface → Cleave Slab** | Cuts any (hkl) surface from the open crystal, with a choice of termination, thickness and vacuum |
| **Surface → Standard Surface** | Builds common metal surfaces directly: fcc(111), fcc(100), fcc(211), bcc(110), hcp(0001)… |
| **Surface → Stepped Surface** | A vicinal surface by terraces and steps, such as 4(111)×(100) |
| **Surface → Kinked Surface** | A kinked, chiral surface from its microfacets |
| **Surface → Reconstruction** | Missing-row or dimer-row reconstruction of the top layer |
| **Surface → Vacuum** | Sets the vacuum thickness |
| **Surface → Fix Layers** | Fixes the bottom layers, as before a relaxation |
| **Surface → Rectangular Cell** | From version 0.1.1. Changes a hexagonal or oblique surface cell into the smallest rectangular one, keeping the slab: a (111) or (0001) slab becomes a 1 × √3 cell with twice the atoms |
| **Surface → Polarity Check** | Says whether the slab is polar and what to do about it |

## Adsorbates

1. **Surface → Adsorption Sites** finds the sites of the surface (on-top, bridge,
   fcc and hcp hollows, four-fold, step and terrace) and shows them as coloured
   markers, with a panel beside the view.
2. Choose a molecule in the panel. A faded preview shows where it would go.
3. Step through the sites with the arrow buttons or the Left and Right keys, or
   click a marker. **Place** (or Enter, or a second click) adds it as one step.

The same panel can fill every free site of a kind, keeping the adsorbates a chosen
distance apart, for a full or partial layer.

| Tool | Does |
|---|---|
| **Surface → Coverage Patterns** | Random layers at a coverage |
| **Surface → Unique Configurations** | Every arrangement the surface's symmetry keeps distinct |
| **Surface → Adlayer Search** | Searches for the lowest-energy arrangement with a built-in calculator |
| **Surface → Identify Coverage** | Reads a relaxed structure: which adsorbates sit on which sites |

## Energies you bring

These windows do the arithmetic on energies from your own calculations. You type or
paste the numbers; the window shows the formula it uses.

| Tool | Gives |
|---|---|
| **Surface → Surface Energy** | Surface energy from slab and bulk energies, converged against thickness |
| **Surface → Grain-Boundary Energy** | Grain-boundary energy from the energies of bicrystal cells and the bulk energy per atom; one line per cell, so a scan of shifts shows which is lowest |
| **Surface → Adsorption Energy** | Adsorption energy against coverage, average and differential |
| **Surface → Surface Phase Diagram** | Which coverage is stable against temperature and gas pressure |
| **Surface → Free-Energy Corrections** | ZPE, heat capacity and entropy terms from vibrational frequencies |
| **Surface → Reaction Diagram** | A free-energy diagram with barriers and the limiting step |
| **Surface → d-Band Centre** | Centre, width and filling of a projected band |
| **Surface → Wulff Shape** | The equilibrium crystal shape from surface energies |

## Electrochemistry

| Tool | Gives |
|---|---|
| **Surface → Hydrogen Electrode** | Adsorbate free energies against potential; the oxygen steps and overpotentials |
| **Surface → Surface Pourbaix** | The stable surface against potential and pH |
| **Surface → Volcano Plot** | Activity against a descriptor, with your catalysts placed on it |

The example numbers in these windows are placeholders. Solvation, field and coverage
effects are whatever corrections you enter.
