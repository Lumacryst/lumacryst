# Feature Inventory — LumaCryst

*v0.5 · 7 Dec 2026 · working name: **LumaCryst** · license: **BSD-3-Clause***

This document lists every feature we intend to cover, where the idea comes from (VESTA, OVITO, VASPKIT, ACAT, ASE, pymatgen), whether the backbone libraries already provide it, and which development phase it belongs to. It is the master checklist for the project. Priorities were assigned on 2 Dec 2026 (see *Priority rules* below); change any you disagree with.

## Legend

**Backbone** — what already exists, so we don't write it ourselves:
- `ASE` / `pmg` / `ACAT` = available in that library (function names verified in a live install of ASE 3.30 + current pymatgen + ACAT, Dec 2026)
- `dep: name` = available in another permissively licensed package we can depend on
- **Write** = we implement it ourselves (from papers and docs, never copied source)

**Phase** (from the kickoff plan):
- **P0** skeleton — open files, fast beautiful rendering on Win/Linux/macOS
- **P1** VESTA-core visualization
- **P2** builders and editing
- **P3** calculation setup, post-processing, trajectories
- **P4** advanced rendering, advanced analysis, plugins, paper
- **Later** — after the first paper

**Pri** — H = must be in the 1.0 release and first paper · M = 1.x releases · L = later / nice to have

---

## Licensing summary (affects architecture)

| Package | License | How we use it |
|---|---|---|
| ASE | LGPL-2.1+ | Core dependency |
| pymatgen (+ analysis-defects, analysis-diffusion, mp-api) | MIT / BSD | Core dependency |
| ACAT | **LGPLv3** | Can be a direct dependency — no need to rewrite it |
| ase-ga | LGPL (split out of ASE) | GA operators, via ACAT |
| spglib, seekpath | BSD-3 / MIT | Symmetry, k-paths |
| PySide6 (Qt) | LGPL-3 | GUI |
| wgpu-py, pygfx | BSD-2 | GPU rendering (Vulkan / Metal / DX12) |
| scikit-image | BSD | Marching cubes |
| phonopy | BSD-3 | Phonons |
| sumo, IFermi, easyunfold | MIT | Band plots / effective mass, Fermi surfaces, band unfolding |
| icet | MPL-2.0 | SQS / cluster expansion (file-level copyleft, fine as a dependency) |
| RDKit | BSD-3 | SMILES → molecule (optional) |
| Mitsuba 3 | BSD | Publication path tracer (wheels for Win x64, Linux, macOS Apple silicon) |
| Intel Open Image Denoise (`oidn`) | Apache-2.0 | Denoising path-traced images |
| trimesh, pygltflib | MIT | 3D export |
| sentry-sdk | MIT | Opt-in crash reports |
| **abTEM** | **GPL-3** | Optional external plugin only |
| **BoltzTraP2** | **GPL-3** | Optional external plugin only, not bundled, so our core can stay MIT/BSD |
| **VASPKIT** | unclear (AFL vs GPLv3; binaries) | Not used. Its *functions* are clean-room reimplemented |
| VASP POTCARs | proprietary | Never bundled; user points to their own library |
| asap3 (ACAT optional) | LGPL | **No Windows support**, so we need a fallback path |

**Decided: BSD-3-Clause** for our own code (permissive like MIT, plus a clause preventing others from using the project name to endorse derived products; same license as spglib, phonopy, NumPy and SciPy).

---

## A. File I/O and data handling

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| A01 | Read/write 50+ formats (CIF, POSCAR/CONTCAR, XYZ/extXYZ, PDB, cube, XSF, LAMMPS data/dump, QE, CASTEP, Gaussian, FHI-aims…) ✅ | VESTA, OVITO | `ASE ase.io.read/write`, `pmg Structure.from_file` | Format autodetect, open dialog, drag-and-drop | P0 | H |
| A02 | CIF with partial occupancy / disorder ✅ | VESTA | `pmg CifParser` | Display mixed sites | P1 | H |
| A03 | VASP outputs: vasprun.xml, OUTCAR, OSZICAR, XDATCAR, PROCAR, EIGENVAL, DOSCAR ✅ | VASPKIT | `pmg Vasprun, Outcar, Oszicar, Xdatcar, Procar, outputs.Eigenval` | Background parsing with progress | P3 | H |
| A04 | Volumetric files: CHGCAR, LOCPOT, ELFCAR, PARCHG, AECCAR, cube, XSF grids ✅ | VESTA, VASPKIT | `pmg Chgcar, Locpot, VolumetricData`; `ASE cube` | Fast/lazy loading for large grids | P1 | H |
| A05 | Large trajectories with frame streaming (dump, XDATCAR, extXYZ, .traj) ✅ | OVITO | `ASE iread` (slow for huge files) | **Write** indexed frame reader | P3 | H |
| A06 | Batch format conversion ✅ | VASPKIT, VESTA | ASE / pmg | Batch dialog + CLI | P0 | H |
| A07 | Session/project file (scene, styles, pipeline) ✅ | VESTA .vesta, OVITO .ovito | — | **Write** (JSON + NumPy archive) | P1 | H |
| A08 | Tabs, multiple windows, recent files ✅ | VESTA | — | Qt | P0 | H |
| A09 | Open remote files over SSH (e.g. CHGCAR on a cluster) · reading a large file *from* a mounted remote filesystem at speed ✅ | — | — | **Write** (differentiator) | P4 | M |
| A10 | Gather snapshots into one file / split multi-frame files; convert whole file lists ✅ | Atomsk | ASE io | Batch dialog + CLI | P2 | M |
| A11 | Match atom IDs between two systems; copy per-atom properties across ✅ | Atomsk | — | **Write** | P3 | M |
| A12 | Per-atom auxiliary properties (charges, forces, velocities, custom) — import, edit, remove, colour by ✅ | Atomsk, OVITO | ASE `Atoms.arrays` | Property table UI | P1 | H |
| A13 | Unit conversion (Å, nm, Bohr) and round-off of coordinates ✅ | Atomsk | — | **Write** (trivial) | P1 | M |

## B. Structure building and editing

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| B01 | Bulk crystals from prototypes (fcc, bcc, hcp, rocksalt, perovskite, …) ✅ | ASE | `ASE ase.build.bulk` | Builder dialog | P2 | H |
| B02 | Crystal from space group + Wyckoff positions ✅ | VESTA | `ASE ase.spacegroup.crystal`, `pmg Structure.from_spacegroup` | Form-based editor | P2 | H |
| B03 | Supercell / arbitrary transformation matrix ✅ | VESTA, VASPKIT | `ASE make_supercell`, `pmg make_supercell` | Matrix dialog with live preview | P1 | H |
| B04 | Primitive ↔ conventional; Niggli reduction ✅ | VASPKIT | `pmg SpacegroupAnalyzer`, `ASE niggli_reduce` | Menu actions | P2 | H |
| B05 | Add / delete / move / substitute atoms; edit occupancy ✅ | VESTA | ASE Atoms | Interactive editing tools + undo/redo | P2 | H |
| B06 | Molecule library; SMILES input; 2D sketcher ✅ | ASE | `ASE molecule` (G2 set); `dep: RDKit` | Search box | P2 | M |
| B07 | Nanoparticles: Wulff, icosahedron, decahedron, octahedron ✅ | ASE | `ASE ase.cluster.*`, `wulff_construction` | Builder dialog | P2 | H |
| B08 | Nanotubes, nanoribbons, 2D TMDs ✅ | ASE | `ASE nanotube, graphene_nanoribbon, mx2` | Builder dialog | P2 | M |
| B09 | Special quasirandom structures (SQS) ✅ | — | `pmg SQSTransformation` (needs mcsqs); `dep: icet` | Wrap icet | P3 | M |
| B10 | Enumerate orderings of disordered sites ✅ | — | `pmg EnumerateStructureTransformation` (needs enumlib binary) | Ship enumlib or use icet | P3 | M |
| B11 | Point defects: vacancies, substitutions, interstitials; charged cells (NELECT) ✅ | VASPKIT | `dep: pymatgen-analysis-defects` | Defect builder | P2 | H |
| B12 | Apply strain / deform cell ✅ | VASPKIT | ASE `set_cell(scale_atoms)`, pmg `apply_strain` | Dialog | P2 | M |
| B13 | Fix atoms / selective dynamics by layer or selection ✅ | VASPKIT | `ASE FixAtoms`, pmg Poscar selective dynamics | Layer picker GUI | P2 | H |
| B14 | Wrap, center, add vacuum ✅ | VASPKIT | `ASE center, wrap` | Menu actions | P1 | H |
| B15 | Sort atoms, remove duplicates, rename species ✅ | VESTA | partial | **Write** small utilities | P2 | M |
| B16 | NEB image interpolation (linear, IDPP) and path preview ✅ | VASPKIT | `ASE NEB.interpolate(method='idpp')` | Path visualization | P3 | M |
| B17 | Heterostructure / interface builder with lattice matching ✅ | — | `pmg CoherentInterfaceBuilder, ZSLGenerator` | Builder wizard | P3 | M |
| B18 | Grain boundaries: CSL tilt/twist builder, Σ list, GB plane selection ✅ | — | `pmg GrainBoundaryGenerator` | GB wizard with Σ browser | P3 | M |
| B19 | Dislocations: insert edge/screw/mixed dislocations (anisotropic elastic displacement field) ✅ | Atomsk | ours: Volterra (isotropic) and Stroh (anisotropic) fields | Builder dialog; pairs with DXA (N08) | P4 | M |
| B20 | Nanowires: cut along [uvw] with circular/hexagonal/faceted cross-section ✅ | — | — | **Write** | P2 | M |
| B21 | Faceted nanocrystals of any material (Wulff or user facets, cut from bulk) ✅ | — | `pmg WulffShape` for shape | **Write** bulk carving (extends B07 beyond metals) | P3 | M |
| B22 | Generic 2D nanoribbons (any 2D sheet, zigzag/armchair/chiral edges) ✅ | — | `ASE graphene_nanoribbon` covers graphene only | **Write** general version | P2 | M |
| B23 | Twisted bilayers and hexagonal moiré superlattices (commensurate-angle search, strain report) ✅ | — | — | **Write** (differentiator) | P3 | H |
| B24 | 2D van der Waals stacking: layer order, registry (AA/AB), interlayer spacing ✅ | — | builds on B17 | **Write** | P3 | M |
| B25 | Passivate dangling bonds (H or pseudo-H) on wires, ribbons, slabs, clusters ✅ | — | — | **Write** | P2 | M |
| B26 | Polycrystals by Voronoi tessellation (grain count/size, random or given orientations) ✅ | Atomsk | — | **Write** | P3 | M |
| B27 | Orient crystal along arbitrary [hkl] axes; find an equivalent orthogonal cell ✅ | Atomsk | partial (pmg transformations) | **Write** | P2 | H |
| B28 | Selection-based transforms: rotate, mirror, shift part of the system, swap axes ✅ | Atomsk | ASE `rotate`, `translate` | Gizmo-based UI | P2 | H |
| B29 | Roll/bend sheets around an axis; apply torsion ✅ | Atomsk | — | **Write** | P3 | M |
| B30 | Merge / stack systems along an axis ✅ | Atomsk | `ASE ase.build.stack` | UI | P2 | H |
| B31 | Random displacements (rattle); separate atoms that are too close ✅ | Atomsk | `ASE Atoms.rattle` | **Write** separate | P2 | M |
| B32 | Cracks (mode I/II/III displacement fields) | Atomsk | — | **Write** | P4 | L |
| B33 | Apply stress (via elastic tensor) rather than strain | Atomsk | pmg `ElasticTensor` | **Write** | P4 | L |
| B34 | Unskew / reduce / rebox cells ✅ | Atomsk | partial | **Write** | P3 | L |
| B35 | Core–shell models for shell-model potentials (add, bind, remove shells) | Atomsk | — | **Write** | Later | L |
| B36 | Initial velocities from a Maxwell–Boltzmann distribution ✅ | Atomsk | `ASE MaxwellBoltzmannDistribution` | UI | P3 | M |
| B37 | Fill a region with atoms or molecules at a count or a density (solvent over a slab, gas in a pore) ✅ | Materials Studio, V_ASE, Packmol | ours (random sequential insertion) | New | P3 | M |
| B38 | Formal ionic charges for a salt (per element, editable, neutrality check); LAMMPS data written with atom_style charge ✅ | Materials Studio | ASE lammps-data writer | **Write** | P3 | M |

## C. Symmetry and crystallography

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| C01 | Space-group detection with adjustable tolerance ✅ | VESTA, VASPKIT | `pmg SpacegroupAnalyzer` (spglib) | Info panel | P1 | H |
| C02 | Wyckoff positions, equivalent sites, symmetrized structure ✅ | VESTA | pmg `get_symmetrized_structure` | Site table | P2 | H |
| C03 | Symmetrize / refine a slightly distorted structure ✅ | VASPKIT | spglib refine via pmg | Menu action | P2 | M |
| C04 | **Draw symmetry elements** (rotation axes, mirror planes, inversion centres) ✅ | — | symmetry ops from spglib | **Write** (differentiator) | P4 | M |
| C05 | Point group of molecules / clusters ✅ | — | `pmg PointGroupAnalyzer` | Info panel | P2 | M |
| C06 | Non-standard settings / setting transformations | VESTA | partial | **Write** | Later | L |
| C07 | High-symmetry k-paths (Setyawan–Curtarolo, Hinuma, Latimer–Munro) ✅ | VASPKIT | `pmg HighSymmKpath`, `dep: seekpath` | Selector | P3 | H |
| C08 | 3D Brillouin zone with k-path ✅ | VASPKIT plots | pmg `Lattice.get_wigner_seitz_cell` | **Write** renderer | P3 | H |
| C09 | Structure comparison ("are these the same?") ✅ | — | `pmg StructureMatcher` | Compare dialog | P2 | H |

## D. Surfaces, interfaces and catalysis (ACAT + VASPKIT catalysis features)

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| D01 | Cleave slab by (hkl): terminations, thickness, vacuum ✅ | VASPKIT | `pmg SlabGenerator`, `ASE surface` | Slab wizard with termination preview | P2 | H |
| D02 | Standard metal surfaces incl. stepped (fcc111, fcc211, bcc110, hcp0001…) ✅ | ASE | `ASE fcc111, fcc211, …` | Builder | P2 | H |
| D03 | Polar / symmetric slab checks ✅ | — | pmg `Slab.is_polar, is_symmetric` | Warnings in wizard | P2 | H |
| D04 | Adsorption-site identification on slabs (top/bridge/fcc/hcp/4-fold, steps) ✅ | ACAT, pmg | `ACAT SlabAdsorptionSites`, `pmg AdsorbateSiteFinder` | — | P2 | H |
| D05 | Adsorption sites on nanoparticles ✅ | ACAT | `ACAT ClusterAdsorptionSites` | — | P2 | H |
| D06 | **Site overlay**: coloured markers per site type, clickable ✅ | — | site list from D04/D05 | **Write** | P2 | H |
| D07 | Place adsorbate on a clicked site with orientation control ✅ | ACAT, ASE | `ACAT add_adsorbate_to_site`, `ASE add_adsorbate` | Click-to-place UI | P2 | H |
| D08 | Identify adsorbate coverage on relaxed structures ✅ | ACAT | `ACAT SlabAdsorbateCoverage, ClusterAdsorbateCoverage` | Coverage report | P3 | H |
| D09 | Random adlayer patterns with minimum-distance rules ✅ | ACAT | `ACAT RandomPatternGenerator` | Batch generator UI | P3 | M |
| D10 | Systematic enumeration of unique adsorbate configurations ✅ | ACAT, pmg | `ACAT SystematicPatternGenerator`, pmg `generate_adsorption_structures` | Gallery view of results | P3 | M |
| D11 | Alloy chemical orderings (random, symmetric slab/cluster) ✅ | ACAT | `ACAT RandomOrderingGenerator, SymmetricSlabOrderingGenerator, SymmetricClusterOrderingGenerator` | UI | P3 | M |
| D12 | Genetic-algorithm global optimization (nanoalloys, adlayers) ✅ (chemical ordering on fixed sites; ACAT's adlayer search still to do) | ACAT | `ACAT acat.ga`, `dep: ase-ga` | Job launcher + live progress | P4 | M |
| D13 | Custom surfaces (oxides, mixed metal oxides) ✅ | ACAT | `ACAT CustomSurface` | UI | P3 | M |
| D14 | Wulff shapes from surface energies ✅ | VESTA (morphology) | `pmg WulffShape` | Nicer 3D rendering | P3 | M |
| D15 | d-band centre / width from projected DOS ✅ | common need | PDOS from pmg | **Write** | P3 | M |
| D16 | Free-energy corrections (ZPE, TS, Cp) for adsorbates and gases ✅ | VASPKIT | `ASE HarmonicThermo, IdealGasThermo, Vibrations` | Calculator panel | P3 | H |
| D17 | Work function and planar-averaged potential ✅ | VASPKIT | pmg `Locpot.get_average_along_axis` | **Write** vacuum-level detection + plot | P3 | H |
| D18 | Free-energy / reaction-pathway diagrams ✅ | — | — | **Write** | P4 | L |

## E. Structure visualization

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| E01 | Styles: ball-and-stick, space-filling, stick, wireframe, polyhedral ✅ | VESTA | — | **Write** renderer | P0–P1 | H |
| E02 | GPU impostor spheres/cylinders + instancing (millions of atoms) ✅ | OVITO | `dep: wgpu/pygfx` | **Write** shaders | P0 | H |
| E03 | Unit cell, repeated images, fractional drawing boundaries ✅ | VESTA | — | **Write** | P1 | H |
| E04 | Bond rules: per-pair min/max, covalent radii, H-bonds, across PBC ✅ | VESTA, OVITO | `ASE NeighborList`, `pmg CrystalNN` | Rules editor | P1 | H |
| E05 | Coordination polyhedra (transparency, edges) ✅ | VESTA, OVITO | pmg local env + SciPy ConvexHull | **Write** | P1 | H |
| E06 | Lattice planes (hkl) with opacity ✅ | VESTA | — | **Write** | P1 | H |
| E07 | Vectors on atoms: magnetic moments, forces, displacements ✅ | VESTA | — | **Write** | P2 | H |
| E08 | Thermal ellipsoids (ADPs) ✅ | VESTA | CIF ADP parsing partial | **Write** | P3 | M |
| E09 | Colour schemes (CPK, Jmol, VESTA) + colour-by-property with colour bar ✅ | VESTA, OVITO | — | **Write** | P1 | H |
| E10 | Labels, legend, axis triad, scale bar ✅ | VESTA, OVITO | — | **Write** | P1 | H |
| E11 | Select / hide by type, index, or expression; box and lasso selection ✅ | OVITO | — | **Write** | P1 | H |
| E12 | Slice / cutoff planes ✅ | VESTA, OVITO | — | **Write** | P2 | H |
| E13 | Overlay or side-by-side comparison of structures ✅ | VESTA, OVITO Pro | — | **Write** | P3 | M |
| E14 | Partial occupancy display (pie-chart spheres) ✅ | VESTA | — | **Write** | P2 | M |
| E15 | Trajectory lines ✅ | OVITO | — | **Write** | P3 | M |
| E16 | Surface mesh / solvent-accessible surface ✅ | OVITO | — | **Write** (alpha shapes) | P4 | L |
| E17 | Phonon / vibrational mode animation ✅ | — | phonopy / ASE Vibrations eigenvectors | **Write** | P4 | M |
| E18 | Scene panel: the cell, the bonds and each element with a visibility tick box; double-click selects ✅ | V_ASE, OVITO | ours | New | P3 | M |

## F. Volumetric data

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| F01 | Isosurfaces (±levels, colours, smoothing) ✅ | VESTA, OVITO | `dep: scikit-image marching_cubes` | GPU mesh rendering | P1 | H |
| F02 | 2D sections / slices with colour maps and contours ✅ | VESTA | — | **Write** | P2 | H |
| F03 | Volumetric arithmetic (charge-density difference A − B − C) ✅ | VESTA, VASPKIT | pmg `VolumetricData` +/− | Dialog | P2 | H |
| F04 | Spin density (up − down) ✅ | VASPKIT | pmg Chgcar spin data | Toggle | P2 | H |
| F05 | Planar and macroscopic averages ✅ | VASPKIT | pmg planar average | **Write** macroscopic average | P3 | H |
| F06 | Isosurface coloured by a second field (e.g. potential on density) ✅ | VESTA | — | **Write** | P3 | M |
| F07 | Direct volume rendering ✅ (viewport and image export; not yet in the path tracer) | — | — | **Write** (differentiator) | P4 | M |
| F08 | Bader charge integration ✅ | OVITO Pro | pmg `bader_analysis_from_path` (needs bader binary) | Bundle or reimplement | P3 | M |
| F09 | ELF display ✅ | VASPKIT | as F01 | — | P2 | H |
| F10 | Wavefunctions / partial charge in real space from WAVECAR ✅ | VASPKIT | `pmg Wavecar` | UI | P3 | M |
| F11 | Grid conversion (CHGCAR ↔ cube ↔ XSF) ✅ | VASPKIT | ASE / pmg | Menu action | P2 | H |
| F12 | Wavefunction analysis: band- and k-resolved partial charge, orbital character, inverse participation ratio (localization) ✅ | VASPKIT | `pmg Wavecar, Procar` | **Write** IPR + selector UI | P3 | M |
| F13 | Potential analysis: electrostatic-potential alignment for defects and band offsets, site-averaged potentials ✅ | VASPKIT | `pmg Locpot` | **Write** | P3 | M |

## G. Rendering and publication output

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| G01 | Real-time PBR materials, SSAO, soft shadows, outlines ✅ | OVITO (AO) | `dep: pygfx` | **Write** custom passes | P0–P1 | H |
| G02 | Export above screen resolution (offscreen / tiled); drag-to-crop ✅ | VESTA | — | **Write** | P1 | H |
| G03 | Publication path tracer: physically based, spectral, global illumination, soft shadows, glass/metal materials ✅ | OVITO Pro (OSPRay) | `dep: Mitsuba 3` (BSD; CPU everywhere, NVIDIA GPU via CUDA) | Scene translator from our renderer to Mitsuba | P3 | H |
| G04 | Transparent PNG; SVG/PDF for 2D plots and views ✅ | VESTA | Matplotlib for plots | **Write** | P2 | M |
| G05 | Movies (MP4/GIF) of trajectories and rotations ✅ | OVITO | `dep: imageio-ffmpeg` | **Write** | P3 | M |
| G06 | Cover-art mode: depth of field, ground plane with reflections, gradient/HDRI backgrounds ✅ | — | Mitsuba 3 | **Write** presets | P4 | M |
| G07 | Journal-ready style presets; saved themes ✅ | — | — | **Write** | P2 | H |
| G08 | Orthographic/perspective; view along [uvw] or normal to (hkl) ✅ | VESTA | — | **Write** | P1 | H |
| G09 | Multi-viewport layouts ✅ | OVITO | — | Qt docking | P3 | M |
| G10 | AI denoising so path-traced images converge in seconds ✅ | — | `dep: oidn` (Intel Open Image Denoise, Apache-2.0) | Integration | P3 | H |
| G11 | Progressive path tracing inside the viewport ("render mode" toggle) ✅ (with the publication renderer, not a wgpu compute one) | — | — | **Write** (wgpu compute) | P4 | M |
| G12 | Material library (matte, glossy, metallic, glass, translucent polyhedra/isosurfaces) + lighting presets (studio three-point, HDRI environments) ✅ | — | — | **Write** | P2 | H |
| G13 | Line-art / outline mode with silhouette edges for print journals ✅ | — | — | **Write** shader | P2 | H |
| G14 | Colour-blind-safe and greyscale-safe palettes with a checker ✅ | — | — | **Write** | P2 | H |
| G15 | Figure composer: multi-panel layouts, (a)(b) labels, identical scale/camera across panels, export at journal column widths and 300/600 DPI ✅ | — | — | **Write** (differentiator) | P3 | H |
| G16 | Render recipes: save camera + style + lighting as a file to regenerate a figure exactly ✅ | — | — | **Write** | P2 | H |
| G17 | 3D export: glTF/GLB (web, AR), OBJ/STL (3D printing), Blender and POV-Ray scenes ✅ | VESTA, ASE | `dep: trimesh, pygltflib` (MIT); ASE POV-Ray writer | **Write** | P3 | M |
| G18 | Interactive HTML export: one self-contained web page with a rotatable 3D model, for supplementary information ✅ | — | — | **Write** (differentiator) | P3 | H |
| G19 | Batch rendering of many structures with one style ✅ | — | — | **Write** | P3 | M |

## H. Interaction and measurement

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| H01 | Click to measure distances, angles, dihedrals ✅ | VESTA, OVITO | ASE geometry | **Write** picking | P1 | H |
| H02 | Atom info panel (frac/cart coords, site symmetry, neighbours) ✅ | VESTA | pmg | UI | P1 | H |
| H03 | Polyhedron metrics: volume, distortion index, quadratic elongation, bond-angle variance ✅ | VESTA | — | **Write** (published formulas) | P3 | M |
| H04 | Bond-valence sums, oxidation-state guess ✅ | VESTA | `pmg BVAnalyzer` | UI | P3 | M |
| H05 | Undo/redo with history ✅ | — | — | **Write** | P1 | H |
| H06 | Simulated powder XRD / neutron patterns ✅ | VESTA | `pmg XRDCalculator, NDCalculator` | Interactive plot | P3 | M |
| H07 | Coordination numbers / neighbour lists ✅ | VESTA, OVITO | `pmg CrystalNN, VoronoiNN` | Colour-by-CN | P2 | H |
| H08 | Simulated STM images (Tersoff–Hamann; constant current / constant height) from partial charge ✅ | — | pmg `Chgcar` | **Write** | P3 | M |
| H09 | Electron diffraction (SAED) patterns ✅ | — | `pmg TEMCalculator` | Interactive viewer | P3 | M |
| H10 | LEED patterns for surfaces ✅ | — | — | **Write** | P4 | L |
| H11 | TEM/STEM image simulation | — | abTEM (**GPL-3**) | Optional external plugin only | Later | L |

## I. Calculation setup

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| I01 | INCAR templates by task (relax, static, bands, DOS, optics, elastic, MD, NEB, phonons, HSE, SOC, DFT+U) ✅ | VASPKIT | pmg input sets (`MPRelaxSet` etc.) | Wizard with editable templates | P3 | H |
| I02 | KPOINTS by k-spacing/density; line mode; slab-aware ✅ | VASPKIT | `pmg Kpoints` | UI | P3 | H |
| I03 | POTCAR assembly from the user's own library ✅ | VASPKIT | `pmg Potcar` | Settings for library path | P3 | H |
| I04 | MAGMOM, LDAU, constraints GUI ✅ (MAGMOM incl. antiferromagnetic orders, LDAU; constraints via selective dynamics from the structure) | VASPKIT | pmg, spglib | UI | P3 | M |
| I05 | Inputs for other codes (QE, CP2K, LAMMPS, CASTEP, GPAW, …) ✅ | — | ASE io / calculators | Export menu | P3 | M |
| I06 | HSE band-structure inputs via zero-weight k-points ✅ | VASPKIT | spglib | **Write** | P3 | M |
| I07 | HPC job scripts (SLURM/PBS templates) ✅ | — | — | **Write** | P4 | L |
| I08 | Quick in-app relaxation and short MD runs with EMT or ML potentials (MACE, CHGNet…) ✅ | — | ASE calculators + optional ML packages | Optional plugin (differentiator) | P3 | M |

## J. Electronic-structure post-processing

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| J01 | Band structures: spin, projections, fat bands ✅ | VASPKIT | `pmg BSPlotter, BSPlotterProjected`, `dep: sumo` | Interactive plots | P3 | H |
| J02 | DOS / PDOS by element, orbital, site ✅ | VASPKIT | `pmg DosPlotter, CompleteDos` | Interactive plots | P3 | H |
| J03 | Band gap, VBM/CBM, direct/indirect ✅ | VASPKIT | pmg `get_band_gap` | Summary panel | P3 | H |
| J04 | Carrier effective masses ✅ | VASPKIT | `dep: sumo` | Validate against reference | P3 | H |
| J05 | Band unfolding for supercells ✅ | VASPKIT | ours (Popescu–Zunger weights from pymatgen's WAVECAR reader) | UI | P4 | L |
| J06 | 3D Fermi surfaces ✅ | VASPKIT | ours (spglib mesh unfolding, Fourier interpolation, scikit-image) | Matplotlib 3D view | P4 | M |
| J07 | 3D band structures (2D materials) ✅ | VASPKIT | — | **Write** | P4 | L |
| J08 | COHP / COOP from LOBSTER ✅ | — | `pmg CompleteCohp` | Plots | P4 | L |
| J09 | Spin texture, Berry curvature, Wannier-based | VASPKIT (advanced) | — | **Write** | Later | L |
| J10 | Semiconductor defects: formation energies, charge-transition levels, finite-size corrections (Freysoldt) ✅ | — | `dep: pymatgen-analysis-defects FormationEnergyDiagram, get_freysoldt_correction` | Plots + workflow | P3 | M |
| J11 | Band alignment and offsets at interfaces; deformation potentials ✅ | VASPKIT | uses F13 | **Write** | P3 | M |

## K. Mechanical and thermodynamic properties

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| K01 | Elastic constants (stress–strain / energy–strain), strained-structure generation ✅ | VASPKIT | `pmg ElasticTensor, DeformedStructureSet` | Workflow wizard | P3 | H |
| K02 | Derived moduli (VRH, Poisson, Debye T), Born stability check ✅ | VASPKIT | `pmg ElasticTensor` | Report | P3 | H |
| K03 | 3D elastic anisotropy surfaces (Young's modulus, etc.) ✅ | VASPKIT | — | **Write** | P4 | L |
| K04 | Equation-of-state fits (Birch–Murnaghan, Vinet, …) ✅ | VASPKIT | `ASE EquationOfState`, `pmg EOS` | Plot + workflow | P3 | H |
| K05 | Phonons: displacements, bands, DOS, thermal properties ✅ | VASPKIT (phonopy) | `dep: phonopy` | UI + mode animation (E17) | P4 | M |
| K06 | Vibrational frequencies + thermochemistry ✅ | VASPKIT | `ASE Vibrations`, thermochemistry | Panel | P3 | M |
| K07 | Phase diagrams, formation energies, Pourbaix diagrams ✅ | — | `pmg PhaseDiagram, PourbaixDiagram` | Interactive plots | P4 | L |
| K08 | Piezoelectric tensors: read from OUTCAR, convert e ↔ d, 3D tensor-surface plot ✅ | — | `pmg PiezoTensor`, `Outcar.read_piezo_tensor` | **Write** visualization | P3 | M |

## L. Optical, transport and magnetic

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| L01 | Absorption coefficient, refractive index, reflectivity, loss from the dielectric function ✅ | VASPKIT | dielectric data via pmg `Vasprun` | **Write** formulas + plots | P3 | M |
| L02 | Boltzmann transport | VASPKIT | BoltzTraP2 (**GPL**) | Optional external plugin only | Later | L |
| L03 | Magnetic moment display; magnetic ordering enumeration ✅ | VESTA (vectors) | `pmg MagneticStructureEnumerator, CollinearMagneticStructureAnalyzer` | UI | P3 | M |
| L04 | Magnetic analysis: site/total moments from OUTCAR/PROCAR (✅ OUTCAR), magnetic space groups, anisotropy energy from SOC runs (✅), exchange constants via Heisenberg mapping (waits for pymatgen's new HeisenbergMapper release) | VASPKIT | `pmg Outcar, MagneticSpaceGroup, HeisenbergMapper` | Panel + spin-vector display (E07) | P3 | M |

## M. Trajectories and MD analysis (OVITO territory)

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| M01 | Timeline playback, scrubbing, frame caching ✅ | OVITO | — | **Write** | P3 | H |
| M02 | RDF (total and partial) ✅ | OVITO, VASPKIT | `ASE get_rdf` (slow) | **Write** vectorized version | P3 | H |
| M03 | MSD and diffusion coefficients ✅ | OVITO Pro, VASPKIT | `dep: pymatgen-analysis-diffusion` | UI | P3 | H |
| M04 | Displacement vectors ✅ | OVITO | — | **Write** | P3 | M |
| M05 | Atomic strain ✅ | OVITO | — | **Write** | P4 | L |
| M06 | Bond-length and bond-angle distributions ✅ | OVITO Pro | — | **Write** | P3 | M |
| M07 | Unwrap, centre-of-mass correction, smoothing, time averaging ✅ | OVITO | — | **Write** | P3 | M |
| M08 | Histogram, scatter plot, time series, spatial binning ✅ | OVITO | — | **Write** | P3 | M |
| M09 | Cluster analysis ✅ | OVITO | `dep: SciPy / NetworkX` | **Write** | P4 | L |
| M10 | Spatial correlation, structure factor ✅ | OVITO | — | **Write** | P4 | L |
| M11 | Velocity autocorrelation → vibrational DOS ✅ | — | — | **Write** | P4 | L |
| M12 | Energy / temperature / pressure vs time ✅ | VASPKIT | pmg `Oszicar, Outcar`; LAMMPS log parse | Plots | P3 | M |
| M13 | Composition profile of each element across an interface; alloy atoms that dissolved into a salt, per frame ✅ | — | — | **Write** | P3 | M |
| M14 | Coordination of one element by another over a run (e.g. F round Cr or Be) ✅ | OVITO | `ASE neighbor_list` | **Write** | P3 | M |

## N. Structure identification and defect analysis

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| N01 | (Adaptive) common neighbour analysis ✅ | OVITO | — | **Write** | P4 | L |
| N02 | Polyhedral template matching ✅ | OVITO | — | **Write** (complex) | Later | L |
| N03 | Centrosymmetry parameter ✅ | OVITO | — | **Write** | P4 | L |
| N04 | Ackland–Jones, diamond identification, Chill+ ✅ | OVITO | — | **Write** | P4 | L |
| N05 | Steinhardt order parameters ✅ | OVITO Pro | — | **Write** | P4 | L |
| N06 | Voronoi analysis ✅ | OVITO | `pmg VoronoiNN` (slow), SciPy | **Write** fast version | P4 | L |
| N07 | Wigner–Seitz defect analysis ✅ | OVITO | — | **Write** | P4 | L |
| N08 | Dislocation analysis: lines, Burgers vectors, density ✅ | OVITO (DXA) | — | **Written** from the DXA papers: Burgers circuits on a Delaunay triangulation; fcc and bcc; perfect dislocations only (partials are not told apart) | Later | L |
| N09 | Grain segmentation ✅ | OVITO | — | **Write** | Later | L |
| N10 | Ring statistics ✅ | OVITO Pro | `dep: NetworkX` | **Write** | P4 | L |

## O. Scripting, workflow and extensibility

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| O01 | **Embedded Python console synced live with the viewer** ✅ | OVITO Pro | — | **Write** — this is how "all ASE/pymatgen/ACAT functions" become available | P1 | H |
| O02 | **Non-destructive pipeline** (every operation is an editable, reorderable step) ✅ | OVITO | — | **Write** — must be designed in P0 | P1 | H |
| O03 | Generate Python code from GUI actions (reproducibility) ✅ | OVITO Pro | — | **Write** | P2 | H |
| O04 | Plugin API (panels, readers, pipeline steps) + plugin manager ✅ | OVITO extensions | — | **Write** | P2 | H |
| O05 | Headless CLI with chainable Atomsk-style options (`lumacryst in.cif --duplicate 2 2 1 --orient ... -o out.vasp`) and batch rendering ✅ | VESTA, OVITO, Atomsk | — | **Write** | P3 | H |
| O06 | Jupyter widget | OVITO | — | **Write** | P4 | L |
| O07 | Command palette (Ctrl/Cmd+K) to search every action and builder ✅ | — | — | **Write** | P1 | H |
| O08 | **"Cite what you used"**: auto-generated BibTeX for every library/method used in a session, plus draft Methods-section text ✅ | — | — | **Write** (differentiator) | P2 | H |
| O09 | Structure history with named snapshots and diffs between versions ✅ | — | — | **Write** | P3 | M |
| O10 | Example gallery and built-in interactive tutorials ✅ | — | — | **Write** | P2 | H |
| O11 | Light/dark themes, HiDPI, translations (i18n) (light/dark window chrome ✅, follows the desktop ✅, dark canvas ✅, remembered between sessions ✅; translations: the groundwork is in (language choice, Qt's own translations, locale-aware numbers), the app's own strings are not translated yet) | — | Qt | **Write** | P1 | M |
| O12 | Update checker (notifies; never auto-installs) ✅ | — | — | **Write** | P2 | M |

## P. External databases

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| P01 | Materials Project search and download ✅ | — | `pmg MPRester` / `dep: mp-api` | Search panel (user API key) | P3 | M |
| P02 | COD, OQMD, AFLOW, … via OPTIMADE ✅ | — | `pmg OptimadeRester` | Same search panel | P3 | M |
| P03 | Browse local ASE databases ✅ | — | `ASE ase.db` | Table browser | P3 | M |

## Q. Support, bug reporting and community

| ID | Feature | Seen in | Backbone | Our work | Phase | Pri |
|---|---|---|---|---|---|---|
| Q01 | **Report a Bug button** (Help menu + toolbar): opens a pre-filled GitHub issue with version, OS, GPU/driver, library versions and recent log; user previews and edits before sending; optional structure attachment; nothing is sent without consent ✅ | — | — | **Write** | P0 | H |
| Q02 | Crash handler: catches unhandled errors and GPU failures, saves a local report, offers to file a bug ✅ | — | — | **Write** | P0 | H |
| Q03 | Diagnostics panel: "Copy system info", GPU capability test ✅ | — | — | **Write** | P0 | H |
| Q04 | Safe mode: software-rendering fallback when the GPU driver fails ✅ | — | wgpu fallback adapter | **Write** | P1 | H |
| Q05 | Feature-request / feedback button (GitHub Discussions) ✅ | — | — | **Write** | P1 | H |
| Q06 | Opt-in anonymous crash reporting (default off) ✅ | — | `dep: sentry-sdk` (MIT) | Integration | P3 | L |

---

## Rough tally

| | Count |
|---|---|
| Total features | 215 |
| Backbone does the science; we add GUI only | 95 (45 %) |
| Backbone helps, but we write significant code on top | 38 (18 %) |
| No backbone; we write from scratch | 77 (37 %) — mostly rendering, interaction, MD/structure-ID analysis, nanostructure builders |
| Priority H / M / L | 97 / 80 / 33 |

## Rendering architecture (three tiers)

1. **Interactive** (wgpu: Vulkan / Metal / DX12): ray-cast impostor atoms and bonds, instancing for millions of atoms, PBR materials, ambient occlusion, shadows, outlines, anti-aliasing.
2. **Publication** (Mitsuba 3 + Open Image Denoise): one-click path-traced figures at up to 8K with transparent backgrounds, glass and metal materials, depth of field and HDRI lighting. CPU rendering works on all supported platforms; NVIDIA GPUs are much faster. Mitsuba and OIDN publish no Intel-Mac wheels, so Intel Macs fall back to tier 1 at high resolution.
3. **Hand-off**: glTF, OBJ/STL, Blender, POV-Ray and interactive HTML exports for users with their own pipelines.

The heaviest original work is in **E/F/G (rendering)**, **O (pipeline + console)** and **M/N (OVITO-style analysis)**. VASPKIT-style and ACAT-style features are mostly thin GUI wrappers over pymatgen, ACAT and a few permissive packages.

## Priority rules (used to fill the Pri column)

- **H**: everything in P0–P1, the core P2 builders (including all catalysis/adsorption features), the everyday DFT post-processing (bands, DOS, gap, effective mass, k-paths, elastic, EOS, work function, free-energy corrections), basic MD (playback, RDF, MSD), moiré builders, and path-traced rendering, since beauty is a headline goal.
- **M**: remaining P2–P3 features, plus a few P4 differentiators worth pulling forward (symmetry-element display, phonon modes, Fermi surfaces, volume rendering, remote files, GA, dislocation builder, defect thermodynamics).
- **L**: remaining P4 and *Later* items; also BoltzTraP2 (GPL) and DXA/grain segmentation (very large effort, and OVITO already does them well).

## Implementation status

| Date | Built and tested |
|---|---|
| 2 Dec 2026 | A01, A08 (file reading, drag-and-drop) · E01, E02, E03 (styles, impostor renderer, unit cell) · E09 (Jmol/CPK colours) · G02 (high-resolution export) · G08 (part: perspective/orthographic, view along a/b/c) · Q01–Q04 (bug report, crash handler, diagnostics, safe mode) · ribbon with all tools (placeholders for the rest) |
| 2 Dec 2026 | O02 (part: pipeline), H05 (undo/redo), E11 (part: click/shift-click selection, select all/invert/same element), H02 (atom info), B03 (supercell), B05 (part: delete, replace element), B14 (part: wrap) |
| 2 Dec 2026 | **E03** periodic display: boundary atoms, bonded neighbours (whole molecules), repeat images |
| 2 Dec 2026 | **B01** bulk crystals (11 prototypes incl. cubic perovskite) · **D02** 11 standard surfaces · **D01** cleave any (hkl) with terminations · **D03** polar/symmetric check · **B13** fix layers / fix selected · **B14** vacuum · **A06** export (POSCAR with selective dynamics, CIF, XYZ, PDB, XSF, LAMMPS, traj, gen, JSON) |
| 2 Dec 2026 | **D04, D06, D07**: adsorption sites (on-top, bridge, fcc, hcp, 3-fold, 4-fold; step/terrace) on any slab, validated against ACAT; coloured markers with filters; click-to-place 19 adsorbates with undo |
| 2 Dec 2026 | **F02** 2D slices through any (hkl) plane: periodic cubic interpolation over the plane's 2D cell(s), sequential/diverging/log colour maps, contours, atoms in the plane, the plane drawn in the 3D view, figure and CSV export — validated in `validation/volumetric.py` |
| 2 Dec 2026 | **I01** INCAR templates (relax, relax ions, static, bands workflow, DOS; PBE, PBEsol, r²SCAN, HSE06; D3/D3BJ; annotated) · **I02** k-meshes from a spacing (VASP KSPACING rule, slab and molecule aware) · **I03** POTCARs from the user's own library (remembered folder, VASP and pymatgen layouts, three pymatgen choice sets, per-element variants with ENMAX/ZVAL, ENCUT 1.3 × ENMAX, NELECT; POTCAR.spec without a library) · **I04** (part: MAGMOM and Materials Project +U defaults, dipole correction for slabs) · VASP Inputs window and `lumacryst vasp-inputs` — validated in `validation/vasp_inputs.py` |
| 2 Dec 2026 | **I06** HSE band structures: `1-scf` (writes WAVECAR) then `2-bands` with ISTART = 1 and an explicit KPOINTS (irreducible SCF mesh with weights + Setyawan–Curtarolo path with weight 0, labelled); hybrid DOS is a self-consistent run — validated in `validation/vasp_inputs.py` |
| 2 Dec 2026 | **I04** (rest) antiferromagnetic orders: every compensated collinear order with q in {0, ½}³, one per symmetry class, with Wollan–Koehler (A/C/G) and fcc type I/II names; inputs for the magnetic cell, magnetic k-paths and hybrid meshes; Magnetic order in the VASP Inputs window, `--list-orders` / `--order` on the CLI — validated in `validation/vasp_inputs.py` |
| 3 Dec 2026 | **B07** nanoparticles: Mackay icosahedra, Ino/Marks decahedra, octahedra / truncated octahedra / cuboctahedra, Wulff shapes from surface energies, spheres cut from the bulk; in a vacuum box; saveable builder · **D05** adsorption sites on particles: top, bridge, fcc, hcp, 3-fold and 4-fold, labelled vertex / edge / facet, outward normals; placing adsorbates works as on slabs · **D08** Identify Coverage window: adsorbate molecules, binding atoms, occupied sites with height and sideways offset, coverage in ML per species, CSV export — validated in `validation/catalysis.py` |
| 3 Dec 2026 | **A05** trajectories with random access: extended XYZ, XDATCAR (constant and variable cell), LAMMPS text dumps (indexed by byte offset, one pass), ASE .traj; frame cache · **M01** timeline under the view (slider, play/pause, every n frames, speed, loop); editing steps apply to every frame; the frame is saved with the project · **M02** RDF window: total and partial g(r) and running coordination numbers over a range of frames, first peak and first-shell coordination · **M03** MSD window: unwrapped trajectories, drift removed, FFT MSD over all time origins per element, along xyz or planes/axes, diffusion coefficients with a chosen fit window, in Å²/ps and cm²/s — validated in `validation/md.py` |
| 3 Dec 2026 | **E05** coordination polyhedra (convex hulls of the bonded neighbours, coplanar faces merged, edges, opacity; centres automatic or chosen per element) · **E06** lattice planes (h k l) at any distance in units of d_hkl, cut to the displayed cells, with d shown · **E10** atom labels (element and number, element, or number; size in Å; in the view and exported images) and an axis triad (a, b, c or x, y, z) in the corner of the view · Display Options dialog; all saved with the project |
| 3 Dec 2026 | **H01** Measure tool: click 2, 3 or 4 atoms for a distance, angle or dihedral, using the periodic images that were clicked; dashed lines drawn over the view; a table of measurements to copy; with atoms already selected, they are measured in selection order (minimum images) · **C01/C02** Symmetry window: space group, Hall symbol, crystal system, point group, atoms in the primitive and conventional cells, Wyckoff positions (letter, multiplicity, site symmetry) per orbit, with a tolerance; selecting a row selects those atoms · **C05** point group of molecules · **B04** primitive and conventional cells and **C03** symmetrize, as undoable steps — validated in `validation/symmetry.py` |
| 3 Dec 2026 | **A07** project files: Save / Save As / Open `.lumacryst` (a zip of the pipeline, the display style and camera, and the data files the pipeline reads, with the files read next to them: OUTCAR, INCAR, KPOINTS, vasprun.xml); files embedded by default so a project opens on another computer, or linked for very large data (found again next to the project if moved); every saved step can be undone after opening; unsaved-changes marker and prompt; command-line tools accept projects (`lumacryst vasp-inputs session.lumacryst`) |
| 3 Dec 2026 | **B05** (rest) add atoms by element at typed Cartesian or fractional coordinates, or above the centre of the selected atoms along the surface normal; move selected atoms · **B28** rotate the selection about x, y, z, a, b, c or any axis through its centre, the cell centre or the origin; mirror it through a plane; all undoable steps · **E11** (rest) select by expression (`element == 'O' and z > 10`, `layer <= 2`, `cn < 9`, fractional a b c, index, fixed …) with a live count, replacing, adding to, intersecting with or removing from the selection; select slab layers from the top (with or without adsorbates); hide selected atoms (H) and show all (Shift+H) |
| 3 Dec 2026 | **B02** crystals from a space group (1–230, with origin choices and hexagonal/rhombohedral axes), lattice parameters constrained by the crystal system, and one row per Wyckoff position (fractions such as 1/3 accepted), with each site's multiplicity, checks for repeated orbits and atoms too close, the detected space group, nine worked examples (rock salt, diamond, rutile, wurtzite, perovskite, spinel, corundum, quartz, hcp); saveable builder · **B11** point defects: vacancies and substitutions on each symmetry-distinct site (Wyckoff label) or on the selected atoms, interstitials at the voids of the host (Voronoi vertices and face centres, grouped by symmetry and named tetrahedral, octahedral, hexagonal ring …, with distance to the nearest atom), optionally on every equivalent site; supercell chosen so the defect is at least a given distance from its images; one undoable step each · **C09** Compare Structures window and `lumacryst compare`: same structure / same framework with other elements / different, whatever the cell, setting, orientation or atom order (crystals: pymatgen StructureMatcher; molecules: Hungarian + Kabsch), per-atom displacements after the best match, RMS and largest, volume and cell changes, select the atoms that moved; compare with a file or with the structure before any edits — validated in `validation/editing.py` |
| 3 Dec 2026 | **O11** (part) the ribbon, icons and coloured messages follow the desktop's light or dark theme (readable enabled and disabled tools on dark desktops), and switch when the desktop does · opening or building a new structure resets what belonged to the previous one: selection, hidden atoms, measurements, its isosurface/slice/lattice-plane/repeat settings, and closes panels and windows that do not apply (isosurface panel without volumetric data, adsorption panel for bulk, RDF/MSD without a trajectory …); drawing preferences carry over · **B05** Replace Element and element fields (Add Atom, Point Defects, Nanoparticle) choose from a clickable periodic table in the view's colours, with the structure's elements outlined |
| 4 Dec 2026 | **A08** document tabs: every opened file, project or built structure gets its own tab with its own structure and undo history, selection, hidden atoms, display style (isosurface level included), camera and ribbon tab; switching tabs switches all of them and the tools available (a slab tab enables the Surface tools, a CHGCAR tab the Electronic ones); a new file opens on the ribbon tab its data needs (trajectories → Dynamics, DFT output and volumetric data → Electronic, slabs and clusters → Surface); tabs can be moved and closed (Ctrl+W; Ctrl+Tab / Ctrl+Shift+Tab to switch), unsaved tabs show * and are asked about when closed or on quitting; several files dropped at once open in several tabs · isosurface settings now survive edits such as a supercell, and a freshly opened volumetric file is no longer marked as modified |
| 4 Dec 2026 | **E04** Bond Rules: the covalent factor, a shortest distance, metal–metal bonds, distance ranges for chosen element pairs (which replace the covalent rule for them) and hydrogen bonds (D–H···A, drawn dashed), as an undoable step kept with the data, so later edits, other frames and projects use it · **H07** Coordination window: mean coordination and average environment per element, atoms grouped by coordination number, selection from either table · **A12** Atom Properties window: what the file brought (charges, forces, velocities, tags) and computed values (coordination, height, fractional coordinates, distance from the centre), importing a column from a text or CSV file, setting a value on the selected atoms, removing a property · **E09** Colour dialog: colour atoms by any of those properties with seven colour maps, a colour bar and a fixed or fitted range · **G14** the same dialog checks the colours for colour-blind readers (protanopia, deuteranopia, tritanopia) and greyscale, names the pairs that clash and offers a safe palette chosen per structure |
| 4 Dec 2026 | **E12** Slice: cut away everything on one side of a plane, or keep a slab between two of them, to look inside a structure. The normal is given as Miller indices (a*, b*, c*, the diagonal, or any h k l) or as a direction in Å without a cell, the position as a slider over the structure's own span; the side can be flipped and the cutting plane drawn. Display only: the structure, exports of it and the undo history are unchanged, and repeated cells are cut copy by copy |
| 4 Dec 2026 | **B12** Strain: hydrostatic, uniaxial, biaxial or shear, or all six Voigt components by hand, with or without carrying the atoms along, and the volume change shown before you apply it · **B15** Tidy Up: sort the atoms by element or along x, y, z, a, b or c; remove duplicate atoms within a distance (periodic images included, optionally only of the same element); rename an element · **B27** Orient Crystal: cut a new cell along chosen lattice directions, with a search for an orthogonal cell whose c lies along a given [u v w] (and the standard orientation, a along x, for plane-wave codes) · **B30** Merge or Stack: another structure stacked along a, b or c with a gap (in-plane mismatch strained away) or merged into this cell at an offset; the file travels with the project · **B31** Rattle: random displacements with a seed (all atoms or the selected ones), and pushing apart atoms that are closer than a given distance |
| 4 Dec 2026 | **O07** command palette (Ctrl+K, Find Tool): search every tool by name, tab, group or what it does, with a fuzzy match for the letters in order; unavailable tools are listed too, greyed out with the reason ("Needs a slab or cluster", "Coming in a future version"), and Enter runs the one that is highlighted · **O11** (part) the canvas colour can be white, light grey, mid grey, dark, black, a colour of the user's own, or set to follow the app's light/dark theme (View → Colour, or the Dark Canvas switch); the unit-cell edges and atom labels pick black or white to stay readable, in the view and in exported images |
| 4 Dec 2026 | **O03** Python Script (Home → File): the steps taken so far as a script that runs on its own. Each step writes plain ASE where it has a short equivalent (repeat, delete, rename, strain, vacuum, rattle, cut, stack, add atoms, wrap, sort) and falls back to calling the LumaCryst step otherwise, marked in the code, so it is clear which parts need the app; the header says which of the two it is. A second flavour writes the pipeline itself (`Document.open`, `document.apply(...)`), which is exactly what the app ran. The script can write the result to a file, and is shown, copied or saved from the dialog |
| 4 Dec 2026 | **A02** partial occupancy and disorder in CIFs: mixed sites (Fe 0.6 / Ni 0.4) and partly empty ones are read with pymatgen and carried beside the structure, which keeps one atom per site with its majority element; the status bar shows the real composition (Cu0.75Fe0.6Ni0.4) and how many sites are disordered, occupancy is a per-atom property, and a warning says that exports keep the majority element · **Build → Resolve Disorder** makes an ordered copy, either keeping the majority element of each site or drawing at random from the occupancies (a random alloy, vacancies included) with a seed · **E14** those sites are drawn as pie spheres, one wedge per element with the empty fraction pale, in the viewport and in path-traced images |
| 3 Dec 2026 | **D16** free-energy corrections from vibrational frequencies: the OUTCAR of a frequency run (IBRION = 5–8; each mode once, imaginary modes separated; structure, energy and spin from the same file), a list file or typed values; adsorbates (harmonic: ZPE, ∫Cv dT, TS, F) and gases (ideal gas, rigid rotor: ZPE, ∫Cp dT, TS, G at any pressure; geometry and symmetry number from the point group; translations and rotations dropped); optional floor for soft modes; per-mode table, entropy by kind, correction against temperature · Free-Energy Corrections window, `lumacryst thermo` — validated in `validation/thermo.py` |
| 3 Dec 2026 | **K01** elastic constants from the stresses of strained runs (VASP folders, vasprun.xml, OUTCAR, frames with stresses): strains computed from the cells (Green–Lagrange, against the open structure or the `reference/` run, whose residual stress is subtracted), least-squares Cij, symmetrised by the point group; strained VASP inputs for bulk crystals (24 cells at ±½ and ±1 × the chosen strain, ions relaxed or clamped, `deformations.json`) · **K02** Voigt/Reuss/Hill K and G, Young's modulus, Poisson's ratio, universal anisotropy, Debye temperature, Zener ratio and Cauchy pressure (cubic), Born stability from the eigenvalues; Cij map and directional Young's modulus plot · Elastic Constants window, `lumacryst elastic`, `lumacryst elastic-inputs` — validated in `validation/elastic.py` |
| 4 Dec 2026 | **G13** Line Art (Render → Look): flat, banded shading with a silhouette rim, the rim colour following the canvas, for printing in one colour · **G07** figure presets (Screen, Journal figure, Greyscale print, Dark slide, Poster) that set the look in one click · **G16** render recipes: the whole look and, if wanted, the camera saved as a small .lcrecipe JSON file and applied to any structure, so every figure in a paper can be made the same way (settings that belong to the structure, such as how many cells are drawn, stay out of a recipe) · **F11** grid conversion between CHGCAR/CHG/LOCPOT/ELFCAR, Gaussian cube and XCrySDen XSF, in the GUI (Electronic → Convert Grid) and as `lumacryst convert-grid`; densities are kept in e/Å³ whichever format they come from, so levels and round trips agree · **G08** Along [uvw] and Normal to (hkl): look down any lattice direction or face any lattice plane, with a live preview and Cancel putting the camera back · **O08** Cite What I Used (Home → Export): BibTeX for every library and published method the tab actually used, and a draft Methods paragraph with \cite keys · **H03** Polyhedron Metrics (Analyze → Geometry): hull volume, Baur's distortion index, quadratic elongation, bond angle variance and Hoppe's effective coordination number, per element and per site, validated against exact shapes and known crystal geometry · **H04** Bond Valence: bond-valence sums over the drawn bonds with O'Keeffe–Brese parameters, against the charge-balanced oxidation states pymatgen finds · **B06** Molecule (Build → Molecules): ASE's G2 collection plus common fragments, searchable by formula or plain name, in a box of vacuum if wanted, with SMILES through RDKit when it is installed · **A06** Batch Convert (Home → File) and `lumacryst convert`: many structure files to one format at once, every file attempted and its error reported |
| 4 Dec 2026 | **G15** Figure Composer (Render → Publication): the open tabs laid out as one multi-panel figure — (a) (b) labels in any corner, captions, a real journal column width (85, 114, 180 or 190 mm) at 150–1200 dpi, the same camera and the same ångströms per pixel in every panel, a live preview, and PNG, PDF, SVG, TIFF or EPS out; the plan can be saved as a small .lcfigure file and rebuilt with `lumacryst figure --spec` · **G19** Batch Render and `lumacryst batch-render`: many files drawn with the current tab's style (and its camera if wanted), one image each · **F13** Potential Alignment (Electronic → Potential): the potential averaged in a sphere around every atom, the shift ΔV between a defect supercell and the perfect one measured on the sites far from the defect (with the qΔV term for a charged defect and a plot against distance), and band offsets from the macroscopic lineup · **F12** Wavefunction Analysis (Electronic → Volumetric): what each state is made of, how localised it is (inverse participation ratio, read as "lives on N atoms"), the states near the Fermi level or the most localised ones in a table, clicking a row selects the atoms carrying the state, and the INCAR settings (LPARD, IBAND, KPUSE) to have VASP write those states out as PARCHG · **B23** Moiré Bilayer (Build → 2D & Interfaces): twisted bilayers of graphene, hBN, MoS₂ or WSe₂ at the angles that actually fit, listed with their atom counts (graphene 21.787° → 28 atoms, 13.174° → 76, 9.430° → 148 …), built with no strain at all |
| 4 Dec 2026 | **Polish from the first user session.** **O11** Dark Theme is built: the window chrome follows the desktop by default and can be forced light or dark, saved between sessions (the canvas keeps its own switch, because a figure's background is a separate choice) · the canvas now shows the chosen colour before the first file is opened and after the last tab is closed, and the canvas settings (colour, drawing style, scheme, projection, sizes) are remembered between sessions · the **ribbon fits the window**: four small tools per column, group names no longer hold a group open, shorter tool names, and any tab that would not fit drops its labels to icons (with the name in the tooltip) rather than forcing the window wider or hiding tools behind a scrollbar — View → Tool Labels can force names or icons · **tools that are not built yet are disabled** rather than clickable, with the feature they belong to in the tooltip · a **scikit-image built against another NumPy** no longer looks like a crash: the structure and grid still open, only the isosurfaces are skipped, and the message says how to reinstall it; the diagnostics report lists compiled packages that cannot run · **large files no longer freeze the window**: frames are indexed by scanning line breaks in blocks with NumPy (0.15 s for 336 MB, four times faster than the readline loop it replaces), extended-XYZ frames are parsed with NumPy (the row below has the measurements, which correct this row), bonds are not worked out automatically above 50,000 atoms (Bond Rules still can), and a big file is read in a worker thread behind a progress dialog with Cancel · **Cleave Slab previews the termination** you select, drawn beside the settings · a trajectory frame of a different shape (a bulk cell after a slab) **frames the view again** so the structure stays centred |
| 4 Dec 2026 | **Trajectories from a cluster read as fast as the ones we wrote** (**A05**, **A01**). A frame with forces, a total energy, per-atom energies, LAMMPS ids or a held-down slab used to be handed back to ASE one atom at a time — and the energy, the forces and the constraints were quietly dropped when it was not. Frames are now read column by column with every column kind the format defines, and the parts of a frame land where ASE puts them, to the bit: a 9 MB frame of 88,000 atoms takes 57 ms instead of 193 ms, three to five times faster than ASE across frame shapes, and anything unusual (an exponent, a ragged column, a stray character) still falls back to ASE rather than being guessed at. The speed-ups claimed in the row above were measured wrongly and are corrected here. |
| 4 Dec 2026 | **Compressed trajectories open with their frames** (**A05**). `md.extxyz.gz` off a cluster was read as a single structure with no timeline; `.gz`, `.bz2` and `.xz` trajectories are now read frame by frame (the file is unpacked once to a temporary copy, deleted when the tab closes, because frame offsets cannot be seeked to in a compressed stream), the Open dialog offers them, and a file that would unpack to more than there is room for says so instead of filling the disk or the memory. |
| 4 Dec 2026 | **Large trajectories play at speed, and the ribbon is as it was.** Stepping a frame took **52.7 s** on a 2.8 GB run and opening it 57 s: the status bar's space group ran a fresh symmetry search on every refresh, which costs seconds on an MD frame and half a minute on a cell with vacancies, with the window frozen throughout. The space group is now cached and looked up in a child process with a time budget, and a trajectory is not searched at all (Analyze → Symmetry still does it on demand) — stepping a frame is **0.04 s**, and reading 2.8 GB takes 1.3 s. A file over 2.1 GB no longer crashes the window (its size overflowed a 32-bit Qt signal, which left an error that closed the app when the message box was dismissed), and one repeating fault is reported once instead of hundreds of times. The **ribbon is back to what it was**: full tool names, three small tools per column, nothing shrinking itself as the window narrows; icons-only is a choice under View → Tool Labels, off by default. |
| 4 Dec 2026 | **Vectors on atoms, a drawing range, polar slabs and a feedback button.** **E07** View → Vectors draws arrows for whatever the file carries — the forces of a relaxation step, velocities or momenta from an MD frame, magnetic moments, any three-component column — with the length scaled so one field is as readable as another (and the forces of a frame no longer vanish on the way in: they were being dropped between the reader and the viewer). **M04** Dynamics → Displacements draws what moved since a reference frame, measured the short way round the periodic boundary, with the largest move and the RMS written out. **E03** View → Drawing Range takes a fractional box along a, b and c, VESTA's boundary: 0 to 1 is the cell, 0 to 0.5 is half of it, −0.5 to 1.5 centres it; the structure itself is untouched. **D03** Surface → Polarity Check says whether a slab is polar, whether its two faces are alike, what the dipole is, and what to do about it. **Q05** Help → Feedback opens a pre-filled feature request on GitHub, with nothing about your machine attached. |
| 4 Dec 2026 | **Bond distributions, materials and movies.** **M06** Dynamics → Bond Distributions plots bond lengths and bond angles over a frame or a whole run, split by element pair and triple, with the count, mean, spread, range and peak of each, and a CSV of the histogram. **G12** Render → Materials gives the atoms, bonds, polyhedra and isosurfaces each their own finish — matte, glossy, metallic, glass or translucent — shown at once in the viewport and drawn in full by the path tracer, with five lighting presets (studio, soft, dramatic, daylight, rim). **G05** Dynamics → Movie writes the run playing or the structure turning, as an animated GIF, a numbered PNG sequence, or MP4 where the machine already has an ffmpeg (LumaCryst does not ship one: ffmpeg is GPL and LumaCryst is BSD). |
| 5 Dec 2026 | **Ambient occlusion, gradient canvases, and nanostructures.** **G01** Render → Ambient Occlusion darkens what the light cannot reach — the gap between two shells of atoms, a channel through a framework, a step on a slab — from the depth buffer, with the reach set in Å; it needs a working GPU backend and says so plainly where there is none (a path-traced render has true occlusion anyway). **G12** View → Background adds a gradient between two colours to the presets and the custom colour. **B08/B22/B20** Build → Nanotube, Nanoribbon and Nanowire make an (n, m) tube of any element, a zigzag or armchair ribbon (or a strip of any 2D sheet you have open), and a wire cut out of a crystal along [uvw] with a round, hexagonal or square cross-section — each with a picture of what you will get before you build it. **B25** Build → Passivate caps whatever bonds are left dangling with hydrogen, as an undoable step. |
| 5 Dec 2026 | **Every P0 feature is now done.** **A01** The Open and Save dialogs, the batch converter and the diagnostics all list the formats the installed ASE actually supports — 77 to open, 59 to save — instead of the dozen that were written out by hand; CASTEP, Gaussian, FHI-aims, Quantum ESPRESSO and the rest of the row's list are there, POSCAR and CONTCAR are still recognised by name, and a file whose extension two codes share (`.in`) is tried as the other one rather than refused. **A08** File → Open Recent remembers the last ten files between sessions, greying out any that have gone, and File → New Window (Ctrl+Shift+N) opens a second window with its own tabs, undo history and camera. **E01** View → Style gains **Wireframe** (bonds as coloured lines, atoms as vertices: the cheapest way to look at a cell too large for cylinders) and **Polyhedral** (coordination polyhedra with the bonds hidden and the atoms shrunk back); where a structure has no polyhedron the bonds come back with a note saying why. **G01** Render → Occlusion & Shadows now has both: soft shadows march the depth buffer towards the key light, so an atom resting on a slab darkens it instead of floating over it. Both effects go into a saved picture, both need a GPU backend that can read depth and say so plainly where there is none. |
| 5 Dec 2026 | **The P1 features themselves.** **O01** View → Python Console (Ctrl+`): the open structure as `atoms`, with ASE, pymatgen and NumPy to hand. Change it and the change appears in the view and in the undo history like any other edit; `scene.show(...)` puts something else on screen, `app.run("view.cell")` works any tool by name, `app.help()` lists the rest. **O02, H05** View → Pipeline: the steps behind the structure, with a checkbox each — switch one off to see the structure without it, with its settings kept — and buttons to reorder, edit or remove. Order matters: a delete above a supercell is one hole, below it is a hole in every copy. Underneath is the history, oldest first, with the current state marked; click an entry to go there. **E09** View → Colours gains **VESTA**, the colours a VESTA user expects. **E10** View → Show gains a **Legend** (each element with how many of it there are, in the colours on screen) and a **Scale Bar** (a round number of Å or nm, about a quarter of the view wide), in any corner, in the window and in saved pictures. **B14** Build → Centre: in the unit cell, on the origin, or in a box of vacuum, along any of a, b, c. **A13** Build → Tidy Up gains **Round the coordinates** (fractional or Cartesian, to any number of places, cleaning up relaxation noise such as 2.4999999873) and **Read the coordinates as another unit** (Bohr, nanometres, picometres → Å, for a file whose numbers were never ångströms). **O11** View → Language remembers a language and uses Qt's own translations for standard buttons and file dialogs, and numbers are written the way the chosen locale writes them; LumaCryst's own labels are not translated yet, and the dialog says so. |
| 5 Dec 2026 | **P2 is done: plugins, examples, updates and vector figures.** **O04** A plugin is a single .py file in your plugin folder, or an installed package that declares an entry point; it can add readers, writers, pipeline steps, builders, exporters, colour schemes, tools and panels, and what it adds behaves like the app's own — a plugin's step undoes, saves in a project and replays on every frame. Help → Plugins lists what loaded, what each one added, and **why** one did not: a plugin that is broken, out of date or asking for a newer LumaCryst is explained rather than silently missing. **O10** Help → Examples has thirteen structures to open — crystals, slabs, an adsorbate, a ribbon, a tube, a cluster, a molecule, a 24-frame run — each saying what it is good for trying, and five short tutorials whose steps are buttons that run the tool they name. **O12** Help → Check for Updates asks GitHub for the latest release when you press the button, and never before: no check at startup, nothing about your machine sent, and nothing ever installed. **A10** `lumacryst gather` writes a folder of snapshots into one multi-frame file you can scrub through (skipping and naming any file that cannot be read), and `lumacryst split` writes one file per frame, every Nth if you like. **G04** The view saves as **real vector art** — SVG, PDF or EPS, with every atom a circle and every bond a polygon — so a figure can be recoloured and relabelled in Illustrator or Inkscape and scaled to any size. Also ticked after checking them against the code: B01, B08, B13, B20, B22, B25, D01–D04, D06, D07, F02, F04, F09 and G12, all built in earlier sessions but never marked. |
| 5 Dec 2026 | **Large files on a far-away mount (A05, A09).** The 2.6 GB trajectory that read at about 2.9 MB/s from HPC storage, against OVITO's ~130 MB/s from the same folder, was never a parsing problem — the same file indexes at 2.2 GB/s locally. It was **waiting**: one 8 MB request at a time, each one idle for a round trip. LumaCryst now keeps several reads in flight while it indexes, and decides for itself whether to: it times the first block, and only spreads the reads over threads when that block came back slower than 60 MB/s, so a local disk pays nothing (measured: on a cached file, four threads are 2.5× *slower* than one). Simulated at a 20 ms round trip, reading is 3.3× faster with four threads and 5× with eight. XDATCAR indexing no longer reads the file a line at a time either. **`lumacryst benchmark-read FILE`** measures your own storage over a grid of block sizes and thread counts and says which setting is fastest, so the HPC number can be checked rather than guessed; `read_workers` in the settings file overrides the choice. |
| 2 Dec 2026 | **K04** equation-of-state fits (pymatgen's seven forms) of E(V) from VASP runs (folders, vasprun.xml, OUTCAR), multi-frame files with energies or a table; per atom or per cell (primitive and conventional cells together); V0, E0, B0, B0', RMS, residual panel, a0 of the scaled reference cell; checks (points, minimum inside the range, ±range); strained VASP inputs for bulk crystals (V_0.940 …) · Equation of State window, `lumacryst eos`, `lumacryst eos-inputs` — validated in `validation/eos.py` |
| 2 Dec 2026 | **F03** density differences: current grid + Σ weight × other files (default AB − A − B) as an undoable pipeline step, with grid/cell checks and electron counts of every term; charge displacement Δq(z); results written as CHGCAR-style files or cube; Density Difference dialog, `lumacryst density-difference` — validated in `validation/volumetric.py` |
| 2 Dec 2026 | **F05** planar averages over the lattice planes of any axis (distances along the normal, any cell), macroscopic average (one or two boxes, default the layer spacing) · **D17** vacuum level(s) and work function of slabs, with dipole steps (two surfaces) and a flatness check; E_F from the OUTCAR or vasprun.xml next to the LOCPOT · Work Function window, `lumacryst planar-average` · spin-polarised LOCPOTs read as one potential per spin — validated in `validation/volumetric.py` |
| 2 Dec 2026 | **L04** (part) site and cell moments from OUTCAR (collinear and non-collinear; on its own or next to a vasprun.xml), order (non-magnetic / FM / AFM / ferrimagnetic / non-collinear, induced moments apart) and check against the starting MAGMOM (kept / flipped / quenched / induced) · **E07** (moments) arrows through the atoms in the viewport and the path tracer · Magnetism window with CSV export, `lumacryst magnetism`, `render --no-moments/--moment-scale` — validated in `validation/electronic.py` |
| 2 Dec 2026 | **J04** effective masses (parabolic fits at the band edges along every path direction, degenerate bands, per spin; table and CLI) · **C08** Brillouin zone with the k-path (from the calculation, Setyawan–Curtarolo, or Hinuma/seekpath), rotatable figure with export · **I02** (part: line-mode KPOINTS for any of these paths, with the matching primitive POSCAR) — validated in `validation/electronic.py` |
| 2 Dec 2026 | **A03** (part: vasprun.xml with KPOINTS labels; eigenvalues, occupations, DOS, PDOS, projections) · **J01** band structures with fat bands · **J02** DOS/PDOS (spin mirrored, broadening) · **J03** band gap (own analysis: direct/indirect, edges, k-locations, metals) · Electronic Structure window with figure (PNG/PDF/SVG, 300 dpi) and CSV export · `lumacryst electronic` — validated in `validation/electronic.py` on real VASP runs |
| 2 Dec 2026 | **A04** volumetric files (CHGCAR, CHG, PARCHG, AECCAR, LOCPOT, ELFCAR, cube, XSF) with units and electron counting · **F01** isosurfaces (viewport and path tracer; level, ± lobes, opacity, colours; isosurface panel; `lumacryst render --iso-*`) · **F04** spin (magnetization) density · **F09** ELF display — validated in `validation/volumetric.py` |
| 2 Dec 2026 | **G03** path tracer (Mitsuba 3; CUDA → LLVM → scalar; same framing as the viewport, perspective and orthographic) · **G10** guided denoising (OIDN with albedo and normal) · **G12** (part: glossy, matte and metallic materials; studio, soft and dramatic lighting; glass, translucency and HDRI still to do) · Path Trace dialog with progress, stop and save; `lumacryst render --pathtrace` |
| 5 Dec 2026 | **P3, part one: boundaries, interfaces and stacks (B18, B17, B24).** Build → Grain Boundary lists the coincidence-site lattices for a rotation axis as Σ values with their boundary planes sorted into twist, symmetric tilt, normal tilt and mixed, and builds any of them; the angle is never typed, because only a discrete set gives a coincidence lattice and a rounded one gives none. Build → Interface finds lattice matches between two surfaces and ranks them by the **strain** they cost the film rather than by cell size. Build → vdW Stack stacks layers AA, AB, AC or AB′, or by any offset, straining the upper layers onto the first and saying so; a pair 22% apart is refused and pointed at the moiré builder. |
| 5 Dec 2026 | **P3, part two: cells, deformation and velocities (B34, B29, B36).** Build → Tidy Cell reduces, unskews or reboxes without changing the crystal, and shows the tilt factor LAMMPS would refuse. Build → Roll/Bend turns a sheet into a tube or bends it to a radius, and Build → Twist twists about an axis slice by slice; both report the strain at the surfaces and say when the result wants relaxing. Dynamics → Velocities draws momenta from a Maxwell–Boltzmann distribution, with the drift (and a cluster's spin) removable and the seed kept in the step so a reopened project has the velocities it was saved with. |
| 5 Dec 2026 | **P3, part three: simulated experiments (H06, H09, H08).** Analyze → XRD Pattern gives powder X-ray and neutron patterns as a **broadened profile** with the strongest reflections named and the whole list exportable; X-rays and neutrons rank NaCl's reflections differently, which is the point of having both. The same window's Electron tab gives SAED spots down any beam direction at the relativistic electron wavelength. Analyze → STM Image projects a partial charge density in the Tersoff–Hamann approximation, at constant height or constant current, with tip heights measured from the topmost atom. |
| 5 Dec 2026 | **P3, part four: export (I05, G17).** Electronic → Other Codes writes the geometry files of fifteen codes with the preparation each needs — the cell reduced so LAMMPS will accept the box, masses written, placeholder pseudopotentials for Quantum ESPRESSO — and each entry says what the file does *not* contain. Home → 3D Model writes OBJ (with its .mtl), binary STL for a printer, glTF/GLB for the web and AR, and a POV-Ray scene, tessellating the impostor spheres and bonds into real meshes grouped one per colour, with the triangle count shown before anything is written. |
| 5 Dec 2026 | **P3, part five: the Dynamics tab (M07, M08, M12, E15).** Dynamics → Clean Up unwraps the periodic jumps, holds the centre of mass still, smooths and time-averages, in the order that is correct rather than the order asked. Dynamics → Distributions gives a histogram, a scatter plot with Pearson's r, a spatial profile (including number density, which is how a slab's edge is read off) and a time series of any per-atom property. Dynamics → Run Log plots energy, temperature and pressure against time from a VASP OSZICAR, a LAMMPS log or the trajectory's own frames. Dynamics → Trails draws each atom's path, unwrapped. |
| 5 Dec 2026 | **P3, part six: optical, d-band, k-paths, shapes and paths (L01, D15, C07, D14, B21, B26, J11, B16, A11).** Electronic → Optical derives the refractive index, absorption, reflectivity, loss and conductivity from a LOPTICS run's dielectric function, per direction as well as averaged. Surface → d-Band Centre gives the first moment, width and filling of a projected band, with the window stated and the fraction of the band it caught — below 90% the number is marked untrustworthy. Latimer–Munro joins the k-path conventions. Surface → Wulff Shape shows the equilibrium habit from surface energies in 3D with each facet's share of the area, and carves either the nanocrystal (Build → Nanocrystal, any crystal, not just fcc/bcc/sc metals) or a Voronoi polycrystal (Build → Polycrystal, periodic across the box faces). Potential Alignment gains deformation potentials. Electronic → Interpolate a Path builds NEB images by linear or IDPP interpolation — on a rotating water molecule linear squashes the O–H bond to 0.395 Å while IDPP holds it at 0.969 Å — previewable as a trajectory and writable as 00/POSCAR folders; matching atoms between two listings (A11) lives with it, because interpolation needs it. |
| 5 Dec 2026 | **Fifteen rows ticked after checking them against a live window** rather than the catalog: A03, C08, G03, G05, G10, I01, I02, I03, J01, J02, J03, J04, L03, M04, M06 were all built and reachable but never marked. The same check found three features built earlier the same day still carrying a stale "coming in a future version" placeholder beside the working tool (M08, M12, I05); the duplicates are gone. |
| 5 Dec 2026 | **The interface builder is held to a pymatgen it works on (B17, B24).** pymatgen-core 2026.12.3 cannot build a coherent interface — it does not produce even the first one in five minutes, where the release before it takes under a second — so the dependency is pinned below it until that is fixed upstream, and a test says so in case anyone raises the pin. Interface stacking also no longer asks pymatgen for every registry it can enumerate (it was thousands for some lattice matches, each one a built slab) but only for the one that was asked for. CI jobs now have time budgets and unbuffered output, so a hang says where it stopped instead of being killed silently after six hours. |
| 5 Dec 2026 | **A trajectory is read as what it is, and shows before it is counted (A05, A01).** A `dump.xyz` was being read as a LAMMPS text dump because of its name, so a perfectly good 2.6 GB file came back as "check the file, or split it first"; the format now comes from the file's own first lines, and a LAMMPS dump named `.xyz` is read correctly too. Opening a trajectory in the window no longer waits for the whole file to be indexed: the first frame is drawn as soon as it can be read, the rest are found on a thread, and the timeline and status bar fill in as they arrive, so a multi-gigabyte run off a cluster is on screen at once and the app stays usable while it finishes. |
| 5 Dec 2026 | **Adlayer patterns, chemical orderings and oxide surfaces (D09, D10, D11, D13).** Surface → Coverage Patterns fills a slab at a coverage you choose, keeping the adsorbates a set distance apart, as many different arrangements as you ask for. Surface → Unique Configurations gives instead *every* arrangement the surface's symmetry keeps distinct, which is the set worth computing when the question is which is most stable. Surface → Chemical Ordering colours an alloy at random to a composition, or one element per layer, shell or symmetry orbit, which is where core-shell and skin-terminated particles come from. Each one applies as an undoable step or opens as its own tab. And a surface can now say which elements it is made of, so an oxide such as rutile TiO2(110) stops having its own bridging oxygens mistaken for adsorbates. |
| 5 Dec 2026 | **Alloy structures: SQS and every ordering (B09, B10).** Build → SQS anneals a supercell of the open lattice towards the correlations of a random alloy, at a composition you choose, and says how many of its orbits actually came out random rather than claiming the result is random. Build → Orderings lists every decoration of the lattice that symmetry keeps distinct, cell size by cell size, with an optional composition window. Both need icet, which is an optional install (`pip install lumacryst[alloys]`) and says so when it is missing. |
| 5 Dec 2026 | **Bader charges, wavefunctions, defect energies and piezoelectrics (F08, F10, J10, K08).** Electronic → Bader Charges partitions the density with your own copy of the `bader` program (LumaCryst does not ship it) and reports charges rather than populations when it is given the POTCAR to get ZVAL from. Electronic → Wavefunction Grid puts one state of a WAVECAR on the structure, as a partial charge or as signed lobes for bonding and antibonding. Electronic → Defect Energies turns calculated charge states into formation energies against the Fermi level and the charge-transition levels where they cross. Electronic → Piezoelectric reads e from a LEPSILON run — total, ionic and electronic apart — and converts it to d when an elastic tensor is given. |
| 5 Dec 2026 | **Relaxing and vibrating in the app (I08, K06).** Electronic → Quick Relax pushes a structure downhill with EMT or, if you have installed one, a machine-learned potential — for settling a rattled cell or a hand-placed adsorbate before you write inputs, with the cell held fixed unless you ask and the atoms you fixed staying fixed. Electronic → Vibrations computes frequencies by finite differences over the atoms that are free to move and feeds them into the same thermochemistry as D16, giving ZPE, entropy and free energies without queueing a job. Both say plainly what the potential is worth, and refuse elements it was never fitted to rather than returning numbers that look fine. |
| 5 Dec 2026 | **The rest of the visualization (F06, E13, E08, G18, G09).** An isosurface can be painted with a second field, so the potential on a charge-density surface is one picture. Analyze → Compare in the View draws another structure behind this one, over the top or beside it, faded so which is which is never in doubt. View → Thermal Ellipsoids draws the displacement ellipsoids a refined CIF carries, in place of the spheres, and says so plainly when the file has none. Home → Web Page writes one self-contained HTML file with the structure rotatable in any browser, with nothing loaded from the network — for supplementary information that still opens in ten years. And View → Layout gives one, two or four views of the same structure at once, the first keeping the view you already had and the rest looking down the lattice vectors. |
| 7 Dec 2026 | **The last ten from the 5 Dec list.** **E11** Home → Selection gains **Box Select** (B) and **Lasso Select** (L): drag over atoms; Shift adds, Ctrl removes, Alt keeps only atoms wholly inside; periodic images select their atom; per pane in split layouts. **G02** Export Image shows the view to **drag a crop** on, with Fit to Structure; crops apply to pictures and to SVG/PDF/EPS drawings. **Run MD** (Dynamics → Run MD, `lumacryst md`): NVE, Langevin, Nosé–Hoover chain, Berendsen NVT/NPT with the Quick Relax calculators, written frame by frame, Stop keeps the frames, the run opens as a tab; validated for units, NVE drift, equipartition, canonical temperature spread and NPT volume. **I07** Electronic → Job Script, `lumacryst job-script`: SLURM/PBS with live preview, checks, the VASP build chosen from the INCAR and KPOINTS. **M05** Dynamics → Atomic Strain: Green–Lagrange strain, von Mises shear, volumetric strain and D²min against a frame, the unedited structure or a file. **M09** Dynamics → Clusters: connected components across boundaries, sizes, formulas, centres, radii of gyration and percolating (infinite) clusters. **C04** Analyze → Symmetry Elements: rotation, screw and rotoinversion axes, mirror and glide planes and inversion centres drawn in the cell. **B19** Build → Dislocation: edge, screw or mixed dislocations in a cylinder with the isotropic or anisotropic (Stroh) field, presets for fcc and bcc. **K05/E17** Electronic → Phonons (phonopy, optional): bands, DOS, thermal properties, modes animated in a new tab, forces from the app or from DFT runs. **J06** Electronic → Fermi Surface from a uniform-mesh run. **J05** Electronic → Unfold Bands from a supercell WAVECAR. **B06** Build → Sketch: draw a molecule, see its SMILES, build it in 3D (RDKit) — validated in `validation/md_run.py`, `strain_clusters.py`, `dislocations.py` and `phonons_fermi.py` |
| 7 Dec 2026 | **Five more analyses for MD work (M11, M10, N10, E16, N09).** **M11** Dynamics → Vibrational DOS: the spectrum of an MD run from the velocities (stored ones when the file has them, differences of positions otherwise), per element, with the velocity autocorrelation beside it and the Nyquist limit stated. **M10** Dynamics → Structure Factor: S(q) on the cell's own reciprocal vectors with Ashcroft–Langreth partials and an optional neutron weighting, and the spatial correlation of any per-atom property. **N10** Analyze → Rings: primitive or King's rings through the periodic boundaries, from the drawn bonds or a cutoff; colour by rings per atom, select rings of a size. **E16** Analyze → Surface Mesh: an alpha-shape surface drawn over the structure, with its area, the solid volume, the empty fraction and each closed void. **N09** Analyze → Grains: a polycrystal split into grains from PTM orientations, with sizes, orientations, and colour by grain — validated in `validation/md_analysis.py` |
| 7 Dec 2026 | **Dislocation analysis (N08).** Analyze → Dislocations finds the dislocation lines in an fcc or bcc crystal: each line with its Burgers vector (in crystal axes and in space), family, length, character (edge, screw, mixed) and shape (open, closed loop, through the cell), the total length per family and the dislocation density; the lines are drawn in the view coloured by family, the atoms of the perfect crystal can be hidden to see them, and they export as CSV. Saved pictures now show what the view shows: hidden atoms stay hidden and the surface mesh and dislocation lines are in the picture (they were left out). It finds perfect dislocations: a dissociated one is reported as the single dislocation its partials add up to. Validated in `validation/dislocation_lines.py` against the five built dislocations of B19, a glide loop, the spacing of a 3° tilt boundary (Frank's formula) and crystals without dislocations. The same work fixed two faults in grain segmentation (N09) before it was merged: misorientations were compared in the wrong axes (one crystal could split in two), and the window failed past 3000 atoms; and a crash in the Scene panel (E07), which deleted a row from inside a click on it |
| 7 Dec 2026 | **Structure identification rebuilt after a real polycrystal (N02, N01–N07, B26).** An 82,699-atom Fe–Mn–P polycrystal took over ten minutes of template matching here and one second in OVITO. **The matching is new**: about 4 s for 72,000 atoms on two cores (50 µs an atom), with no slow path for the atoms of a grain boundary, and the RMSD is now the paper's own, so a cutoff of 0.1 means what it means elsewhere. Trying another cutoff on the same structure is instant. **Identify Structure is a side panel**, not a dialog: method, cutoff, a table of structure types with a tick box (which to look for), a colour swatch to click, count and share; Update, Select, Remove; the legend in the view names the kinds. Colours are the usual ones (fcc green, hcp red, bcc blue, other grey), changeable and remembered. One progress count instead of one per template. Codes are stable (fcc 1, hcp 2, bcc 3 …) whichever templates are ticked. Found on the way: **polycrystals (B26) had a seam on every box face** (each grain's far side was on a lattice not shifted by the box), fixed; the identification step wrote into metadata it shared with other cached results |
| 7 Dec 2026 | **The small unfinished pieces (B04, B05, B11, B28, K01, N04, L04), and faster matching.** **B28** Build → Tidy Up → Swap axes: x↔y and the like (which are mirror images, and say so) or a cyclic change (a rotation). **B05** Tidy Up → Set the occupancy of the selected sites: type `Fe 0.6 Ni 0.4`; less than 1 in all leaves the rest vacant; Resolve Disorder then makes an ordered copy. **B11** VASP Inputs → Cell charge (and `--charge`): writes NELECT from the POTCARs' valence electrons, with the warning that the energy needs a finite-size correction. **K01** Elastic Constants can fit to **energies** instead of stresses (84 strained cells instead of 24), for codes whose stress is not to be trusted; `elastic-inputs --route energy`, `elastic --from-energies`. **N04** CHILL+ in Identify Structure: hexagonal ice, cubic ice, interfacial ice, clathrate hydrate, liquid, from the oxygens. **L04** Electronic → Anisotropy: magnetic anisotropy energy from spin–orbit runs along different spin axes, per cell, per magnetic atom and per area of film, with a uniaxial constant. **B04** Niggli reduction was already in Tidy Cell and is ticked. Template matching (N02) is faster again: the commonest structure is matched first and atoms it settles skip the rest (4.2 s → 2.5 s on the 72k polycrystal, same answers) — validated in `validation/small_pieces.py`. Not done: translating the app's text (O11), exchange constants (L04, waits on pymatgen), HDRI lighting (with the rendering batch) |
| 7 Dec 2026 | **DFT post-processing (D18, K03, J07, J08, K07, H10, D12).** Seven windows, each with a figure to save and a summary to copy. **D18** Surface → Reaction Diagram: type states and energies (`label energy [ts] [1e]`), several pathways separated by `---`; it draws the steps, gives each barrier, the hardest step and the energy span, and with electrons the limiting potential and how the diagram moves with the electrode potential. **K03** Electronic → Elastic Anisotropy: Young's modulus, linear compressibility, the largest and smallest shear modulus and Poisson's ratio in every direction, as 3D surfaces, from a typed 6×6 matrix or the last fit of the Elastic window; names the stiffest and softest directions and says when the crystal is auxetic. **J07** Electronic → Band Surfaces: bands of a 2D material over the whole zone from a uniform-mesh calculation (unfolded from the irreducible points with the crystal's symmetry). **J08** Electronic → COHP: reads COHPCAR, COOPCAR or COBICAR from LOBSTER; curves per bond with the usual −COHP axis, integrated values at the Fermi level, the antibonding share of what is filled, export as CSV. **K07** Electronic → Phase Diagram: formation energies, energy above the hull and what each unstable phase decomposes into, for two to four elements, from typed formulas and energies; Pourbaix diagrams from typed free energies or (on request, with your key) the Materials Project. **H10** Analyze → LEED: the kinematic spot pattern of the open slab at any energy, with every rotated and mirrored domain, fractional-order spots marked, and the Wood notation; the superstructure is read off the atoms or typed as a matrix. **D12** Surface → Genetic Search: finds the lowest-energy arrangement of the elements over the sites of the open structure (nanoalloys, alloy slabs) with a built-in calculator, and adds it as a step. Validation `validation/dft_post.py`, 33 checks: the hydrogen-electrode arithmetic; cubic, isotropic and hexagonal closed forms; a graphene tight-binding model (exact at all 625 mesh points, Dirac point at K); Gaussian COHP areas; a hull worked by hand; the Zn–water boundaries against the Nernst equation; LEED beams counted directly and (√3×√3)R30°, c(2×2), p(2×1); the true minimum of Cu7Au6 found in 10 of 10 runs. Not checked against a real LOBSTER run or a live Materials Project query. |
| 7 Dec 2026 | **Publication and rendering (F07, G06, G11, G12).** **F07** Isosurfaces panel → Show as a cloud: the whole field at once, denser and brighter where it is larger (direct volume rendering), with a colour map, a density and a contrast control; signed fields (spin density, differences) get a diverging map with zero transparent. The top of the range is the 99.5th percentile, so the nuclei do not hide everything else. Drawn in the viewport and in saved images (`lumacryst render --cloud`); the path tracer, vector and 3D-model exports leave it out. **G12** Path Trace → Environment: light the structure with its surroundings — four built in (clear sky, sunset, softboxes, overcast; computed, no files or downloads) or any .hdr/.exr file — turned and scaled as wanted, and optionally shown behind the structure. **G06** Render → Cover Art (in the Path Trace dialog): depth of field with the focus on the centre or the selected atoms; a floor that catches the structure's soft shadow on any background, or a glossy one that also reflects it; the view's gradient background; and a Cover Art Preset that sets them together. On a transparent picture the shadow is saved as transparency. Also `lumacryst render --pathtrace --environment … --ground … --dof …`. **G11** Render → Live Path Trace: the view is path traced a few samples at a time and laid over the canvas, sharpening while the view is still; moving the view or changing the structure shows the ordinary view at once and starts again. Validation `validation/publication.py`, 21 checks: the Beer–Lambert law in the transfer function and in what the ray caster draws (to 0.002); solid angles and normalisation of the environments; a furnace test of the floor; the shadow of a sphere against its view factor R³/(x²+R²)^1.5 (to 0.002); the thin-lens blur circle (to 5 %); the gradient. The renderer checks run in the test job (they need Mitsuba or a graphics adapter). Not done: the cloud in the path tracer; a floor shadow in the live view unless the environment is shown. |
| 7 Dec 2026 | **LOBSTER files open like any other file (J08).** Opening or dropping a COHPCAR.lobster, COOPCAR.lobster or COBICAR.lobster used to fail with "Could not read COHPCAR.lobster: lobster", because File → Open only knew structures; it now opens the file in Electronic → COHP. Another LOBSTER output is answered with what LumaCryst does read. The reader was checked on the owner's real NaCl file (50 bonds, 800 orbital pairs): every curve and every integrated value equals a direct parse of the file. Still open: the orbital-resolved pairs are not shown, and equivalent bonds are listed one by one. |
| 7 Dec 2026 | **A note is not a message box (E01, E05).** With the Polyhedral style chosen once, it is remembered between sessions, and every file opened without coordination polyhedra (a metal, a POSCAR of an alloy, a CHGCAR) put up "No coordination polyhedra here: showing bonds instead" in a box to dismiss. One-line notes about the picture now go to the status bar only; a box is kept for a warning that carries a fix to copy (isosurfaces that cannot be drawn because scikit-image does not match NumPy). |

## Decision log

| Date | Decision |
|---|---|
| 2 Dec 2026 | **Name changed to LumaCryst** ("luma", light + crystal). PyPI name `lumacryst` free; no existing software or trademark with this name found. GitHub organization and repo: `lumacryst/lumacryst` (fallback `lumacryst-dev` if taken). Python package, CLI command and project-file extension all use `lumacryst`. |
| 2 Dec 2026 | Working name **Brillia** proposed; superseded by LumaCryst (see above). |
| 2 Dec 2026 | Project license **BSD-3-Clause**. |
| 2 Dec 2026 | ACAT used as a direct dependency (LGPLv3); VASPKIT features clean-room reimplemented. |
| 2 Dec 2026 | v0.3: added Atomsk features (A10–A13, B26–B36, chainable CLI in O05), rendering upgrades (G10–G19; G03 switched from OSPRay to Mitsuba 3 because OSPRay has no PyPI package), simulated experiments (H08–H11), workflow extras (O07–O12) and section Q (bug reporting and support). |
| 2 Dec 2026 | Added B18–B25, F12–F13, J10–J11, K08, L04 (grain boundaries, dislocations, nanowires, nanocrystals, nanoribbons, moiré, vdW stacking, passivation, wavefunction/potential analysis, semiconductor defects, band offsets, piezoelectric, magnetic analysis). |
| 7 Dec 2026 | B19, J05 and J06 are written here rather than taken from matscipy (LGPL), easyunfold and IFermi: the Stroh field, Popescu–Zunger weights and a masked marching-cubes Fermi surface are each a few hundred lines on top of NumPy, spglib, pymatgen and scikit-image, and keep the install small. phonopy (BSD-3) is the one new dependency, as the optional extra `lumacryst[phonons]`. |
| 7 Dec 2026 | In-app MD is for short runs that set up or check a structure (thousands of steps, up to 20,000 atoms), on ASE's integrators and the Quick Relax calculators; production MD stays with LAMMPS and friends, for which the inputs are written. |

## Additions (yours)

| ID | Feature | Where you've seen it / paper | Pri |
|---|---|---|---|
| X01 | | | |
