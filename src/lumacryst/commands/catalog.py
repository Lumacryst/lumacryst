"""The standard command catalogue: every tool in the ribbon and menus.

Tools not built yet carry their feature ID from ``docs/design/feature-inventory.md``
(``planned="D04"``). They behave like normal buttons, including the context rules,
but clicking one only reports that it is coming in a future version.

``size="large"`` tools get a big icon; ``"small"`` tools are stacked three per column,
as in word-processor ribbons.
"""

from __future__ import annotations

from lumacryst.commands.registry import (
    Command,
    CommandRegistry,
    at_most_atoms,
    needs_cell,
    needs_disorder,
    needs_electronic,
    needs_kind,
    needs_magnetism,
    needs_selection,
    needs_structure,
    needs_trajectory,
    needs_volumetric,
)
from lumacryst.core.unit_cell import SYMMETRY_LIMIT
from lumacryst.visual.scene import LABEL_LIMIT

S = (needs_structure,)
CELL = (needs_cell,)
SLAB = (needs_kind("slab"),)
SLAB_OR_CLUSTER = (needs_kind("slab", "cluster"),)
BULK = (needs_kind("bulk"),)
SEL = (needs_selection(1),)
TRAJ = (needs_trajectory,)
DISORDER = (needs_structure, needs_disorder)
VOL = (needs_volumetric,)
ELEC = (needs_electronic,)
MAG = (needs_magnetism,)


def _symmetry(what: str):
    """For tools that start from a symmetry search, whose time grows with the square of the
    atoms: seconds at the limit, minutes in a polycrystal, which has no symmetry to find."""
    return at_most_atoms(SYMMETRY_LIMIT, what)


# fmt: off
def C(cid, title, tab, group, icon, tooltip, requires=(), *, shortcut=None, size="large",
      checkable=False, exclusive=None, planned=None) -> Command:
    return Command(cid, title, tab, group, icon, shortcut, tooltip, tuple(requires),
                   checkable=checkable, exclusive=exclusive, planned=planned, size=size)


def P(cid, title, tab, group, icon, tooltip, feature, requires=(), *, size="small",
      shortcut=None) -> Command:
    """A planned tool: a placeholder until its feature is built."""
    return C(cid, title, tab, group, icon, tooltip, requires, shortcut=shortcut, size=size,
             planned=feature)


def standard_commands() -> list[Command]:
    return [
        # ================================================================ Home
        C("file.open", "Open", "Home", "File", "folder-open",
          "Open a structure file (CIF, POSCAR, XYZ, ...)", shortcut="Ctrl+O"),
        P("file.save", "Save", "Home", "File", "save", "Save the session as a project file",
          "A07", S, size="large", shortcut="Ctrl+S"),
        P("file.save_as", "Save As", "Home", "File", "save-all", "Save under a new name",
          "A07", S, shortcut="Ctrl+Shift+S"),
        C("file.close", "Close Tab", "Home", "File", "x", "Close the current tab", S,
          shortcut="Ctrl+W", size="small"),
        C("file.recent", "Recent Files", "Home", "File", "folder-clock",
          "The files opened lately; choose one to open it again (A08)", size="small"),
        C("file.export_python", "Python Script", "Home", "File", "file-code",
          "The steps so far as a script you can run (O03)", S, size="small"),
        C("file.import_db", "From Database", "Home", "File", "database",
          "Find a structure in the Materials Project, OPTIMADE, or a local ASE "
          "database (P01, P02, P03)"),
        P("file.export_structure", "Export Structure", "Home", "File", "file-output",
          "Save as CIF, POSCAR, XYZ, ...", "A06", S),
        C("file.batch_convert", "Batch Convert", "Home", "File", "folder-sync",
          "Convert many structure files to one format (A06)"),
        C("edit.undo", "Undo", "Home", "Edit", "undo-2", "Undo the last change", S,
          shortcut="Ctrl+Z", size="small"),
        C("edit.redo", "Redo", "Home", "Edit", "redo-2", "Redo", S,
          shortcut="Ctrl+Shift+Z", size="small"),
        C("edit.delete", "Delete", "Home", "Edit", "trash-2", "Delete the selected atoms", SEL,
          shortcut="Del", size="small"),
        C("select.all", "Select All", "Home", "Selection", "square-dashed-mouse-pointer",
          "Select every atom", S, shortcut="Ctrl+A", size="small"),
        C("select.box", "Box Select", "Home", "Selection", "square-dashed",
          "Drag a rectangle over the atoms to select; Shift adds, Ctrl removes, Alt keeps "
          "only atoms wholly inside", S, size="small", shortcut="B", checkable=True),
        C("select.lasso", "Lasso Select", "Home", "Selection", "lasso",
          "Draw round the atoms to select; Shift adds, Ctrl removes, Alt keeps only "
          "atoms wholly inside", S, size="small", shortcut="L", checkable=True),
        C("select.invert", "Invert", "Home", "Selection", "flip-horizontal-2",
          "Invert the selection", S, shortcut="Ctrl+I", size="small"),
        C("select.clear", "Clear", "Home", "Selection", "circle-x", "Deselect everything", S,
          shortcut="Esc", size="small"),
        C("select.same_element", "Same Element", "Home", "Selection", "atom",
          "Select all atoms of the selected elements", SEL, size="small"),
        C("select.expression", "By Expression", "Home", "Selection", "filter",
          "Select with an expression, e.g. z > 12 and element == 'O'", S, size="small"),
        C("select.layer", "By Layer", "Home", "Selection", "layers-3",
          "Select atomic layers of a slab, counted from the top", SLAB, size="small"),
        C("select.hide", "Hide Selected", "Home", "Selection", "eye-off",
          "Hide the selected atoms (display only)", SEL, size="small", shortcut="H"),
        C("select.show_all", "Show All", "Home", "Selection", "eye",
          "Show hidden atoms again", S, size="small", shortcut="Shift+H"),
        C("file.export_image", "Export Image", "Home", "Export", "image-down",
          "Export a high-resolution image", S, shortcut="Ctrl+E"),
        C("file.copy_image", "Copy Picture", "Home", "Export", "clipboard-copy",
          "Put a picture of the view on the clipboard, to paste into slides, a document "
          "or an e-mail", S, shortcut="Ctrl+Shift+C", size="small"),
        C("export.3d", "3D Model", "Home", "Export", "box",
          "glTF, OBJ, STL or a POV-Ray scene — for the web, AR, 3D printing or Blender (G17)",
          S),
        C("export.html", "Web Page", "Home", "Export", "globe",
          "One self-contained page with the structure, rotatable in any browser, "
          "for supplementary information (G18)",
          S),
        P("export.cite", "Cite What I Used", "Home", "Export", "quote",
          "BibTeX and a Methods paragraph for this session", "O08"),
        C("view.reset", "Reset View", "Home", "View", "scan", "Fit the structure in view", S,
          shortcut="R"),
        C("help.welcome", "Welcome Page", "Home", "Help", "sparkles",
          "Recent files, examples and what is new, shown when no structure is open",
          size="small"),
        C("help.guide", "User Guide", "Home", "Help", "book-open",
          "How to use LumaCryst: the guide, shown inside the app and searchable",
          shortcut="F1"),
        C("help.report_bug", "Report a Bug", "Home", "Help", "bug",
          "Open a pre-filled bug report (you review it before anything is sent)"),
        P("help.feedback", "Feedback", "Home", "Help", "message-square-heart",
          "Suggest a feature", "Q05"),
        C("help.tutorials", "Examples", "Home", "Help", "graduation-cap",
          "Structures to open and short walks through the app (O10)"),
        C("help.updates", "Check for Updates", "Home", "Help", "cloud",
          "Ask GitHub whether there is a newer release. Nothing is sent until you "
          "press the button, and nothing is ever installed (O12)", size="small"),
        C("help.crash_reporting", "Crash Reporting", "Home", "Help", "shield",
          "Send crashes to the developers, or do not: off unless you turn it on (Q06)",
          checkable=True),
        C("help.plugins", "Plugins", "Home", "Help", "puzzle",
          "What plugins are loaded, what they add, and why one did not load (O04)",
          size="small"),
        C("help.addons", "Add-ons", "Home", "Help", "package-plus",
          "Install optional packages into LumaCryst: machine-learned potentials (MACE, "
          "CHGNet), icet, RDKit and others. Nothing is downloaded until you confirm",
          size="small"),
        C("help.restore_defaults", "Restore Defaults", "Home", "Help", "history",
          "Put the remembered settings back as they were when LumaCryst was installed"),
        C("help.about", "About LumaCryst", "Home", "Help", "info",
          "The version, the licence and where the project lives", size="small"),
        C("help.palette", "Find Tool", "Home", "Help", "search",
          "Search every tool by name", shortcut="Ctrl+K", size="small"),
        # ================================================================ View
        C("view.style.ball-and-stick", "Ball && Stick", "View", "Style", "atom",
          "Ball-and-stick model", S, checkable=True, exclusive="style"),
        C("view.style.space-filling", "Space Filling", "View", "Style", "circle",
          "Van der Waals spheres", S, checkable=True, exclusive="style"),
        C("view.style.stick", "Stick", "View", "Style", "git-commit-horizontal",
          "Bonds only", S, checkable=True, exclusive="style"),
        C("view.style.wireframe", "Wireframe", "View", "Style", "network",
          "Bonds as lines: the cheapest view of a large cell", S,
          checkable=True, exclusive="style"),
        C("view.style.polyhedral", "Polyhedral", "View", "Style", "hexagon",
          "Coordination polyhedra, atoms shrunk back", S,
          checkable=True, exclusive="style"),
        C("view.cell", "Unit Cell", "View", "Show", "box", "Show the unit cell", CELL,
          checkable=True, size="small"),
        C("view.bond_rules", "Bond Rules", "View", "Show", "spline",
          "How bonds are found: covalent radii, element pairs, hydrogen bonds", S,
          size="small"),
        C("view.bonds", "Bonds", "View", "Show", "link", "Show bonds", S, checkable=True,
          size="small"),
        C("view.polyhedra", "Polyhedra", "View", "Show", "pentagon",
          "Coordination polyhedra around the cations (Display Options to choose)", S,
          checkable=True, size="small"),
        C("view.labels", "Labels", "View", "Show", "tag", "Element and number labels",
          (*S, at_most_atoms(LABEL_LIMIT, "Labels")),
          checkable=True, size="small"),
        C("view.axes", "Axes", "View", "Show", "move-3d", "Axis triad in the corner", S,
          checkable=True, size="small"),
        C("view.planes", "Lattice Planes", "View", "Show", "square-stack",
          "Draw (hkl) planes", CELL, size="small"),
        C("view.display_options", "Display Options", "View", "Show", "sliders-horizontal",
          "Polyhedra centres, lattice planes, labels", S, size="small"),
        P("view.vectors", "Vectors", "View", "Show", "arrow-up-from-dot",
          "Forces, magnetic moments, displacements", "E07", S),
        C("view.color_property", "Colour", "View", "Colour", "palette",
          "Colour atoms by element or by a property, and check the colours", S,
          size="large"),
        C("view.properties", "Atom Properties", "View", "Colour", "table-properties",
          "Per-atom properties: what the file brought, import and edit them", S),
        P("view.background", "Background", "View", "Colour", "paint-bucket",
          "Background colour or gradient", "G12", S),
        C("view.ortho", "Orthographic", "View", "Camera", "square-square",
          "Orthographic projection (no perspective)", S, shortcut="O", checkable=True),
        C("view.along_a", "Along a", "View", "Camera", "move-right", "Look along the a axis",
          CELL, size="small"),
        C("view.along_b", "Along b", "View", "Camera", "move-up-right", "Look along the b axis",
          CELL, size="small"),
        C("view.along_c", "Along c", "View", "Camera", "move-down",
          "Look down the c axis (top view of a slab)", CELL, size="small"),
        C("view.centre_selection", "Centre on Selection", "View", "Camera", "focus",
          "Turn the view about the selected atoms (double-click an atom does the same; "
          "Reset View goes back)", SEL, size="small"),
        C("view.smooth_camera", "Smooth Camera Moves", "View", "Camera", "rotate-3d",
          "View commands glide to the new view instead of jumping to it",
          checkable=True, size="small"),
        C("view.along_uvw", "Along [uvw]", "View", "Camera", "compass",
          "Look along any lattice direction (G08)", CELL),
        C("view.normal_hkl", "Normal to (hkl)", "View", "Camera", "crosshair",
          "Look perpendicular to a lattice plane (G08)", CELL),
        C("view.boundary", "Boundary Atoms", "View", "Cell", "frame",
          "Also draw atoms on cell faces, edges and corners on the opposite side", CELL,
          checkable=True, size="small"),
        C("view.complete", "Bonded Neighbours", "View", "Cell", "link-2",
          "Draw images bonded across the cell boundary so molecules and adsorbates appear "
          "whole (automatic: on for slabs and molecules, off for bulk)", CELL,
          checkable=True, size="small"),
        C("view.repeat", "Repeat Images", "View", "Cell", "grid-3x3",
          "Show several cells along a, b and c (display only)", CELL, size="small"),
        P("view.range", "Drawing Range", "View", "Cell", "scan-line",
          "Fractional drawing range per axis", "E03", CELL),
        C("view.slice", "Slice", "View", "Cell", "slice",
          "Cut away part of the view to look inside (the structure is unchanged)", S),
        C("view.viewports.single", "One View", "View", "Layout", "square",
          "A single view (G09)", checkable=True),
        C("view.viewports.two", "Two Views", "View", "Layout", "columns-2",
          "Two views side by side, the second down c (G09)", checkable=True),
        C("view.viewports.four", "Four Views", "View", "Layout", "grid-2x2",
          "Four views: the one you have, and the three lattice directions (G09)",
          checkable=True),
        C("view.pipeline", "Pipeline", "View", "Window", "list-ordered",
          "The steps behind this structure: switch off, reorder, edit or remove them, "
          "and walk the history (O02)", checkable=True, shortcut="Ctrl+Shift+P"),
        C("view.scene", "Scene", "View", "Window", "list-checks",
          "What is in the view, with a tick box each: the cell, the bonds and every "
          "element. Untick to hide; double-click an element to select it (E18)",
          checkable=True),
        C("view.console", "Python Console", "View", "Window", "terminal",
          "Work on the open structure with ASE, pymatgen and NumPy (O01)",
          checkable=True, shortcut="Ctrl+`"),
        C("view.dark_canvas", "Dark Canvas", "View", "Colour", "moon",
          "Draw on a dark background (View → Colour has more)", checkable=True, size="small"),
        C("view.legend", "Legend", "View", "Show", "tags",
          "Which element is which colour, in a corner of the view (E10)",
          S, checkable=True, size="small"),
        C("view.scale_bar", "Scale Bar", "View", "Show", "ruler",
          "A bar of a round length, so the size of the structure can be read (E10)",
          S, checkable=True, size="small"),
        C("view.tool_labels", "Tool Labels", "View", "Window", "type",
          "Show tool names beside the icons, or icons only to keep the window narrow"),
        C("view.language", "Language", "View", "Window", "globe",
          "The language of the window: menus, dialogs and the way numbers are "
          "written (O11)"),
        C("view.theme", "Dark Theme", "View", "Window", "sun-moon",
          "Dark window chrome: menus, panels and dialogs (the canvas has its own "
          "switch under Colour)", checkable=True),
        # ================================================================ Build
        P("build.bulk", "Bulk Crystal", "Build", "Crystals", "box",
          "Crystal from a prototype (fcc, bcc, rocksalt, perovskite, ...)", "B01", size="large"),
        C("build.spacegroup", "From Space Group", "Build", "Crystals", "shapes",
          "Crystal from a space group, lattice parameters and Wyckoff positions", size="small"),
        C("build.supercell", "Supercell", "Build", "Crystals", "grid-3x3",
          "Repeat the cell along a, b and c", CELL, size="small"),
        C("build.primitive", "Primitive / Conventional", "Build", "Crystals", "repeat",
          "Convert between primitive and conventional cells",
          (*CELL, _symmetry("Symmetry")), size="small"),
        C("build.orient", "Orient Crystal", "Build", "Crystals", "axis-3d",
          "Cut a new cell along chosen lattice directions; find an orthogonal one", CELL),
        C("build.molecule", "Molecule", "Build", "Molecules", "hexagon",
          "Molecule from the library or from SMILES (B06)", size="large"),
        C("build.sketch", "Sketch", "Build", "Molecules", "pen-tool",
          "Draw a molecule in 2D and build it in 3D; hydrogens filled in, SMILES shown; "
          "From Canvas draws on the open molecule (B06)", size="large"),
        C("build.nanoparticle", "Nanoparticle", "Build", "Nano", "circle-dot",
          "Icosahedra, decahedra, (truncated) octahedra, Wulff shapes and spheres"),
        C("build.nanocrystal", "Nanocrystal", "Build", "Nano", "gem",
          "Carve a faceted nanocrystal out of any crystal, by Wulff's construction (B21)",
          CELL),
        P("build.nanowire", "Nanowire", "Build", "Nano", "cylinder",
          "Cut a nanowire along [uvw]", "B20", BULK),
        P("build.nanotube", "Nanotube", "Build", "Nano", "circle-dashed", "Nanotubes", "B08"),
        P("build.ribbon", "Nanoribbon", "Build", "Nano", "align-justify",
          "Nanoribbons of any 2D material", "B22"),
        C("build.moire", "Moiré Bilayer", "Build", "2D && Interfaces", "layers",
          "Twisted bilayers at the angles that fit (B23)", size="large"),
        C("build.interface", "Interface", "Build", "2D && Interfaces", "layers-2",
          "Lattice-matched heterostructures, ranked by the strain they cost (B17)",
          CELL, size="large"),
        C("build.vdw_stack", "vdW Stack", "Build", "2D && Interfaces", "layers-3",
          "Stack 2D layers: AA, AB, AC or a shift of your own (B24)", size="large"),
        # ------------------------------------------------------------ Build / Deform
        C("build.bicrystal", "Bicrystal", "Build", "2D && Interfaces", "columns-2",
          "Two grains of the open crystal with flat boundaries, turned against each other "
          "by any angle about x, y or z: tilt or twist (B26). For a boundary that is "
          "periodic along itself, use Grain Boundary", CELL),
        C("build.roll", "Roll / Bend", "Build", "Deform", "iteration-ccw",
          "Roll a sheet into a tube, or bend it to a radius (B29)", CELL, size="large"),
        C("build.twist", "Twist", "Build", "Deform", "tornado",
          "Twist about an axis, slice by slice (B29)", S, size="small"),
        C("build.defect", "Point Defects", "Build", "Defects", "circle-off",
          "Vacancies, substitutions and interstitials, in a supercell",
          (*CELL, _symmetry("Point defects by symmetry (in a larger structure, select atoms "
                             "and use Delete or Replace Element)")), size="large"),
        C("build.interstitial", "Interstitials", "Build", "Defects", "crosshair",
          "Place interstitials with a live preview: step through the sites, fill a "
          "type, or type coordinates (B11)",
          (*CELL, at_most_atoms(5000, "Interstitial sites")), size="large"),
        C("build.grain_boundary", "Grain Boundary", "Build", "Defects", "split",
          "CSL tilt and twist boundaries, by Σ (B18)",
          (*CELL, _symmetry("Grain boundaries from a unit cell")), size="large"),
        C("build.dislocation", "Dislocation", "Build", "Defects", "spline",
          "A straight edge, screw or mixed dislocation in a cylinder of the crystal, with "
          "the isotropic or anisotropic elastic field (B19)", BULK),
        C("build.polycrystal", "Polycrystal", "Build", "Defects", "component",
          "Fill a box with randomly oriented grains, by Voronoi tessellation (B26)", CELL),
        C("build.crack", "Crack", "Build", "Defects", "zap",
          "The displacement field of a mode I, II or III crack tip at a chosen stress "
          "intensity (B32)", CELL, size="small"),
        C("build.stacking_fault", "Stacking Fault", "Build", "Defects",
          "between-horizontal-start",
          "Put a stacking fault into the crystal by changing its stacking, no dislocation "
          "needed: intrinsic, extrinsic, a twin boundary or planes of hcp stacking in fcc; "
          "I1, I2 or E in hcp (R54)", CELL, size="small"),
        C("build.sqs", "SQS", "Build", "Alloys", "shuffle",
          "A special quasirandom structure on this lattice, annealed towards the "
          "random correlations (B09)",
          CELL),
        C("build.orderings", "Orderings", "Build", "Alloys", "list-ordered",
          "Every ordering of this lattice the symmetry keeps distinct, cell by cell (B10)",
          CELL),
        C("build.add_atom", "Add Atom", "Build", "Edit", "circle-plus",
          "Insert an atom, e.g. at the centre of the selected atoms", S, size="small"),
        C("build.replace", "Replace Element", "Build", "Edit", "replace",
          "Change the element of the selected atoms", SEL, size="small"),
        P("build.fix", "Fix Selected", "Build", "Edit", "lock",
          "Fix the selected atoms (selective dynamics)", "B13", SEL),
        C("build.transform", "Move / Rotate / Mirror", "Build", "Edit", "rotate-3d",
          "Move, rotate or mirror the selected atoms", SEL, size="small"),
        C("build.cell", "Edit Cell", "Build", "Edit", "scaling",
          "Set the cell's lengths and angles, with the atoms carried along or left "
          "where they are (B12)", S),
        C("build.strain", "Strain", "Build", "Edit", "move-diagonal",
          "Stretch, compress or shear the cell", CELL, size="small"),
        C("build.stress", "Apply Stress", "Build", "Edit", "gauge",
          "Strain the cell by what a stress or pressure causes, through the elastic "
          "constants (B33)", CELL, size="small"),
        C("build.core_shell", "Core–Shell", "Build", "Edit", "disc",
          "Shells for a shell-model potential: add them to chosen elements, remove "
          "them, or pair them with their cores again (B35)", S, size="small"),
        C("build.merge", "Merge", "Build", "Edit", "combine",
          "Stack another structure on this one, or merge it in", S, size="small"),
        C("build.constrain", "Constraints", "Build", "Edit", "cable",
          "Hold the selected atoms to a line or a plane, or tie two together with a "
          "spring; shown as guides in the view (B13)", S, size="small"),
        C("build.fill", "Fill a Region", "Build", "Edit", "droplets",
          "Fill the cell, the vacuum above a slab, or a range with atoms or molecules "
          "at a number or a density, e.g. water (B37)", CELL, size="small"),
        C("build.rattle", "Rattle", "Build", "Edit", "waves",
          "Displace atoms at random, or push apart atoms that are too close", S,
          size="small"),
        C("build.resolve_disorder", "Resolve Disorder", "Build", "Edit", "dices",
          "Turn partly occupied or mixed sites into ordinary atoms", DISORDER,
          size="small"),
        C("build.clean", "Tidy Up", "Build", "Edit", "eraser",
          "Sort the atoms, remove duplicates, rename an element", S, size="small"),
        P("build.passivate", "Passivate", "Build", "Edit", "droplet",
          "Cap dangling bonds with H", "B25", S),
        C("build.tidy_cell", "Tidy Cell", "Build", "Edit", "square-dashed",
          "Reduce, unskew or rebox the cell without changing the crystal (B34)",
          S, size="small"),
        C("build.wrap", "Wrap Atoms", "Build", "Edit", "minimize-2",
          "Move all atoms back into the unit cell", CELL, size="small"),
        C("build.center", "Centre", "Build", "Edit", "align-center",
          "Centre the atoms in the cell, on the origin, or in a box of vacuum (B14)",
          S, size="small"),
        # ================================================================ Surface
        P("surface.cleave", "Cleave Slab", "Surface", "Slab", "scissors",
          "Cut a slab with Miller indices (hkl)", "D01",
          (*BULK, _symmetry("Slabs from a unit cell")), size="large"),
        P("surface.standard", "Standard Surface", "Surface", "Slab", "grid-2x2",
          "fcc(111), fcc(211), bcc(110), hcp(0001), ...", "D02"),
        P("surface.fix_layers", "Fix Layers", "Surface", "Slab", "lock",
          "Fix bottom layers (selective dynamics)", "B13", SLAB),
        P("surface.vacuum", "Vacuum", "Surface", "Slab", "move-vertical",
          "Set the vacuum thickness", "B14", SLAB),
        C("surface.rectangular", "Rectangular Cell", "Surface", "Slab", "rectangle-horizontal",
          "Change a hexagonal or oblique surface cell into the smallest rectangular one, "
          "keeping the slab (R35)", CELL, size="small"),
        P("surface.polarity", "Polarity Check", "Surface", "Slab", "magnet",
          "Polar and symmetric slab checks", "D03", SLAB),
        P("surface.sites", "Adsorption Sites", "Surface", "Adsorption", "target",
          "Show top, bridge, fcc, hcp and 4-fold sites", "D04", SLAB_OR_CLUSTER, size="large"),
        P("surface.place", "Place Adsorbate", "Surface", "Adsorption", "map-pin",
          "Click a site to place a molecule", "D07", SLAB_OR_CLUSTER, size="large"),
        C("surface.coverage", "Coverage Patterns", "Surface", "Adsorption", "grid-2x2-check",
          "Random adlayers at a coverage, keeping the adsorbates apart (D09)",
          SLAB_OR_CLUSTER),
        C("surface.enumerate", "Unique Configurations", "Surface", "Adsorption", "list-tree",
          "Every arrangement the surface's symmetry keeps distinct (D10)",
          SLAB_OR_CLUSTER),
        C("surface.identify", "Identify Coverage", "Surface", "Adsorption", "scan-search",
          "Find which sites a relaxed structure's adsorbates occupy", SLAB_OR_CLUSTER,
          size="small"),
        C("surface.adlayer_search", "Adlayer Search", "Surface", "Adsorption", "dices",
          "Search for the lowest-energy arrangement of a number of adsorbates over the "
          "surface's sites, with the in-app calculators (D12)", SLAB_OR_CLUSTER,
          size="small"),
        C("surface.ordering", "Chemical Ordering", "Surface", "Alloys", "shuffle",
          "Random and symmetric alloy orderings, layer by layer or shell by shell (D11)",
          SLAB_OR_CLUSTER),
        C("surface.ga", "Genetic Algorithm", "Surface", "Alloys", "dna",
          "Search for the lowest-energy arrangement of the elements in an alloy particle "
          "or slab, with the in-app calculators (D12)", S, size="small"),
        C("surface.near_surface", "Near-Surface Alloy", "Surface", "Alloys", "layers-2",
          "A solute in chosen layers below the surface, the surface layer kept as it is "
          "(R23)", SLAB, size="small"),
        C("surface.wulff", "Wulff Shape", "Surface", "Shape", "gem",
          "The equilibrium habit from surface energies, and the atoms it implies (D14)",
          CELL, size="large"),
        C("surface.dband", "d-Band Centre", "Surface", "Catalysis", "chart-column",
          "d-band centre, width and filling from the projected DOS (D15)", ELEC),
        P("surface.free_energy", "Free-Energy Corrections", "Surface", "Catalysis",
          "thermometer", "ZPE, ∫C dT and TS from vibrational frequencies, adsorbates and gases",
          "D16"),
        C("surface.reaction", "Reaction Diagram", "Surface", "Catalysis", "chart-line",
          "Free-energy diagrams from typed energies: steps, barriers, the limiting "
          "step, and the limiting potential of electrochemical steps (D18)", size="small"),
        # ================================================================ Analyze
        C("surface.surface_energy", "Surface Energy", "Surface", "Energetics", "land-plot",
          "Surface energy from slab and bulk energies, converged against thickness (D19)",
          size="large"),
        C("surface.boundary_energy", "Grain-Boundary Energy", "Surface", "Energetics",
          "fold-horizontal",
          "Grain-boundary energy from the energies of bicrystal cells and the bulk, for "
          "one boundary or a scan of rigid shifts (D19)"),
        C("surface.adsorption_energy", "Adsorption Energy", "Surface", "Energetics", "anchor",
          "Adsorption energy per adsorbate against coverage, average and differential (D20)"),
        C("surface.phase_diagram", "Surface Phase Diagram", "Surface", "Energetics",
          "thermometer-sun",
          "Which coverage is stable at a temperature and gas pressure: ab initio "
          "thermodynamics (D21)"),
        C("surface.cleavage", "Cleavage and Adhesion", "Surface", "Energetics",
          "separator-horizontal",
          "Open a stack along a plane: work of separation, Griffith toughness and the "
          "binding-energy curve (R24)", CELL, size="small"),
        C("surface.boundary_search", "Boundary Search", "Surface", "Energetics", "waypoints",
          "Find the lowest-energy structure of a grain boundary: sideways shifts and atomic "
          "densities, relaxed and ranked by energy (R49)", CELL, size="small"),
        C("surface.segregation", "Segregation", "Surface", "Energetics", "crosshair",
          "A solute on every distinct site of a grain boundary and of the surface it opens "
          "into: inputs, segregation energies, whether it embrittles, and its coverage with "
          "temperature (R61)", CELL, size="small"),
        C("surface.stacking_fault", "Stacking Faults", "Surface", "Energetics", "blinds",
          "Generalised stacking-fault energies of a slip plane: inputs, a quick estimate, "
          "and the gamma line or surface from finished runs (R33)", CELL, size="small"),
        C("surface.stepped", "Stepped Surface", "Surface", "Steps", "trending-up",
          "A vicinal surface by its terraces and steps, such as 4(111)×(100) (D22)",
          size="large"),
        C("surface.kinked", "Kinked Surface", "Surface", "Steps", "corner-right-up",
          "A kinked, chiral surface from its (111), (100) and (110) microfacets (D23)"),
        C("surface.step_paths", "Step-Edge Paths", "Surface", "Steps", "footprints",
          "Adatom paths over a step edge for the Ehrlich–Schwoebel barrier: a terrace hop "
          "and two ways down, as band inputs, a quick estimate, or from finished runs (R25)",
          SLAB, size="small"),
        C("surface.reconstruct", "Reconstruction", "Surface", "Steps", "rows-3",
          "Missing-row or dimer-row reconstruction of the open slab's top layer (D24)",
          SLAB),
        C("surface.hydrogen_electrode", "Hydrogen Electrode", "Surface", "Electrochemistry", "zap",
          "Adsorbate free energies against potential; the oxygen steps and overpotentials; "
          "hydrogen adsorption (D25)", size="large"),
        C("surface.pourbaix", "Surface Pourbaix", "Surface", "Electrochemistry", "droplets",
          "Which surface coverage is stable against potential and pH (D26)"),
        C("surface.volcano", "Volcano Plot", "Surface", "Electrochemistry", "tent",
          "Activity against a descriptor for oxygen reduction, oxygen evolution or "
          "hydrogen evolution, with your catalysts on it (D27)"),
        C("surface.constant_potential", "Constant Potential", "Surface", "Electrochemistry",
          "plug-zap", "Slabs in an implicit electrolyte at several electron counts (VASPsol or "
          "Environ), and the electrode potential, surface charge and capacitance read from "
          "the runs (R26)", SLAB, size="small"),
        C("surface.double_layer", "Double Layer", "Surface", "Electrochemistry",
          "battery-charging", "Water density and orientation, charge and potential drop at an "
          "electrode-water interface over a run, and the differential capacitance (R27)", S,
          size="small"),
        C("surface.potentiostat", "Potentiostat", "Surface", "Electrochemistry", "gauge",
          "A metal in water or a melt held at a set voltage during ab initio MD: a charged "
          "Ne counter electrode (Surendralal et al. 2018), the VASP run folder and its "
          "control loop, and the voltage, charge, current and species read back (R44)",
          size="small"),
        C("analyze.measure", "Measure", "Analyze", "Geometry", "ruler",
          "Click atoms to measure distances, angles and dihedrals", S, checkable=True,
          shortcut="M"),
        C("analyze.info", "Atom Info", "Analyze", "Geometry", "info",
          "Element, index and coordinates of the selected atoms", SEL, size="small"),
        C("analyze.coordination", "Coordination", "Analyze", "Geometry", "network",
          "Coordination numbers from the bonds that are drawn", S),
        C("analyze.polyhedra", "Polyhedron Metrics", "Analyze", "Geometry", "pentagon",
          "Volume, distortion index, quadratic elongation, angle variance (H03)", S),
        C("analyze.bond_valence", "Bond Valence", "Analyze", "Geometry", "scale",
          "Bond-valence sums and a charge-balanced oxidation state guess (H04)",
          (*S, at_most_atoms(1000, "Bond valence"))),
        C("analyze.symmetry", "Symmetry", "Analyze", "Crystallography", "shapes",
          "Space group, Wyckoff positions, or the point group of a molecule",
          (*S, _symmetry("Symmetry"))),
        C("analyze.symmetrize", "Symmetrize", "Analyze", "Crystallography", "sparkle",
          "Make a slightly distorted crystal exactly symmetric",
          (*CELL, _symmetry("Symmetry")), size="small"),
        C("analyze.setting", "Setting", "Analyze", "Crystallography", "replace",
          "Describe the crystal in another setting of its space group (unique axis, "
          "axis order, origin choice, hexagonal or rhombohedral axes), or on any axes "
          "typed as in International Tables (C06)",
          (*CELL, _symmetry("Symmetry")), size="small"),
        C("analyze.symmetry_elements", "Symmetry Elements", "Analyze", "Crystallography",
          "rotate-ccw", "Draw rotation and screw axes, mirror and glide planes and inversion "
          "centres in the cell (C04)",
          (*CELL, _symmetry("Symmetry"))),
        C("analyze.compare", "Compare Structures", "Analyze", "Crystallography", "git-compare",
          "Are two structures the same? Displacements after the best match", S, size="small"),
        C("analyze.overlay", "Compare in the View", "Analyze", "Crystallography",
          "layers-2",
          "Draw another structure behind this one, over the top or beside it (E13)",
          S),
        C("view.snapshots", "Snapshots", "View", "History", "bookmark",
          "Name a state of this structure, come back to it, and see what changed "
          "since (O09)",
          S),
        C("view.ellipsoids", "Thermal Ellipsoids", "View", "Show", "ellipsis",
          "Draw the displacement ellipsoids a refined CIF carries, in place of the "
          "spheres (E08)",
          S, checkable=True),
        C("analyze.xrd", "XRD Pattern", "Analyze", "Experiments", "chart-spline",
          "Simulated powder X-ray and neutron diffraction, with a broadened profile (H06)",
          (*CELL, at_most_atoms(1500, "Powder patterns")), size="large"),
        C("analyze.saed", "Electron Diffraction", "Analyze", "Experiments",
          "aperture", "Single-crystal SAED patterns down any beam direction (H09)",
          (*CELL, at_most_atoms(2000, "Diffraction patterns"))),
        C("analyze.leed", "LEED Pattern", "Analyze", "Experiments", "circle-dot",
          "Where the LEED spots of a slab are at a beam energy: substrate and "
          "superstructure spots, with Wood's notation (H10)", SLAB, size="small"),
        C("analyze.stm", "STM Image", "Analyze", "Experiments", "scan-line",
          "Tersoff-Hamann STM images from a partial charge density (H08)", VOL),
        C("analyze.structure_id", "Identify", "Analyze", "Structure ID", "fingerprint",
          "Name the local crystal structure of every atom in a side panel: "
          "polyhedral template matching, common neighbour analysis, Ackland-Jones, "
          "diamond, centrosymmetry, Steinhardt q6, Voronoi volume or Wigner-Seitz "
          "defects, with a colour per structure (N01-N07)",
          S),
        C("analyze.cna", "Common Neighbour", "Analyze", "Structure ID", "boxes",
          "Adaptive common neighbour analysis: fcc, hcp, bcc or icosahedral per "
          "atom, with the cutoff chosen for each one (N01)",
          S),
        C("analyze.voronoi", "Voronoi", "Analyze", "Structure ID", "hexagon",
          "Voronoi cell volume and coordination per atom: the free volume that "
          "shows porosity and local density (N06)",
          S),
        C("analyze.centrosymmetry", "Centrosymmetry", "Analyze", "Structure ID", "focus",
          "How far each atom's surroundings depart from a centre of symmetry: "
          "near zero in the bulk, large at a defect or a surface (N03)",
          S),
        C("analyze.rings", "Rings", "Analyze", "Structure ID", "circle-dot-dashed",
          "Ring statistics of a bonded network: primitive or King's rings, through the "
          "periodic boundaries (N10)", S, size="small"),
        C("analyze.grains", "Grains", "Analyze", "Structure ID", "puzzle",
          "Split a polycrystal into grains by lattice orientation; sizes, orientations "
          "and colour by grain (N09)", S, size="small"),
        C("analyze.dislocations", "Dislocations", "Analyze", "Structure ID", "spline",
          "Find the dislocation lines in an fcc, bcc, hcp or diamond crystal, with "
          "their Burgers vectors, their partials, lengths and the dislocation density "
          "(N08)", S, size="small"),
        C("analyze.surface_mesh", "Surface Mesh", "Analyze", "Geometry", "mountain",
          "The surface as a mesh: area, solid volume, empty fraction and closed voids "
          "(E16)", S, size="small"),
        C("analyze.set_geometry", "Set Distance / Angle", "Analyze", "Geometry",
          "ruler-dimension-line",
          "Set the distance, angle or dihedral of two, three or four atoms picked in "
          "order to a typed value; the last atom moves, alone or with what is bonded to "
          "it (R29)", (needs_selection(2),), size="small"),
        # ================================================================ Electronic
        C("analyze.sro", "Short-Range Order", "Analyze", "Local Order", "blend",
          "Warren-Cowley parameters of an alloy: which elements seek or avoid each other, "
          "shell by shell (N11)", S, size="large"),
        C("analyze.similarity", "Environment Similarity", "Analyze", "Local Order", "copy-check",
          "Find the atoms whose surroundings are like those of the selected atom (N12)", S),
        C("analyze.angular_order", "Angular Order", "Analyze", "Local Order", "triangle-right",
          "Tetrahedral order and planar bond-orientational order of every atom (N13)", S),
        C("analyze.pores", "Pore Size", "Analyze", "Pores", "torus",
          "The largest cavity and the largest sphere that can pass through (N14)", CELL,
          size="large"),
        C("analyze.pore_volume", "Accessible Volume", "Analyze", "Pores", "bubbles",
          "Where a probe molecule fits, the surface it can touch and closed pockets (N15)",
          CELL),
        C("analyze.channels", "Channels", "Analyze", "Pores", "route",
          "The directions a probe can travel through the structure, against its size (N16)",
          CELL),
        C("analyze.pdf", "Pair Distribution", "Analyze", "Spectra", "activity",
          "G(r) as total scattering measures it, X-ray or neutron weighted, to lay over a "
          "measured one (H12)", CELL, size="large"),
        C("analyze.exafs", "EXAFS Shells", "Analyze", "Spectra", "radar",
          "Neighbours, distances and spreads round an absorbing element, and the FEFF "
          "input for it (H13)", S),
        C("analyze.infrared", "Infrared Spectrum", "Analyze", "Spectra", "audio-waveform",
          "Infrared intensities of the modes of a VASP run with Born effective charges (H14)"),
        P("elec.vasp_inputs", "VASP Inputs", "Electronic", "Setup", "file-cog",
          "INCAR, KPOINTS and POTCAR wizard", "I01", S, size="large"),
        C("elec.qe_inputs", "QE Inputs", "Electronic", "Setup", "file-terminal",
          "Quantum ESPRESSO inputs as VASP Inputs writes VASP's: pw.x by task, with the "
          "bands, DOS and PDOS steps, pseudopotentials from your folder (SSSP, PseudoDojo) "
          "and a run script (R50)", S, size="large"),
        P("elec.kpoints", "k-Points", "Electronic", "Setup", "grid-3x3",
          "k-point meshes and paths", "I02", CELL),
        P("elec.magmom", "MAGMOM / +U", "Electronic", "Setup", "magnet",
          "Magnetic moments and DFT+U", "I04", S),
        C("elec.spin_spiral", "Spin Spiral", "Electronic", "Setup", "rotate-3d",
          "A spin cycloid or helix from a propagation vector: the supercell that carries "
          "it, the moments drawn as arrows, and non-collinear VASP inputs (L05)", CELL,
          size="small"),
        C("elec.neb", "Interpolate a Path", "Electronic", "Setup", "git-commit-horizontal",
          "NEB images between two structures, linear or IDPP, with a preview (B16)",
          CELL, size="large"),
        C("elec.other_codes", "Other Codes", "Electronic", "Setup", "file-code",
          "Quantum ESPRESSO, LAMMPS, CASTEP, ABINIT, FHI-aims and more, with the "
          "preparation each needs (I05)", S),
        C("elec.job_script", "Job Script", "Electronic", "Setup", "server",
          "A SLURM or PBS script for running the inputs on a cluster; the VASP build is "
          "chosen from the INCAR and KPOINTS (I07)", size="small"),
        C("elec.quick_relax", "Quick Relax", "Electronic", "Setup", "zap",
          "Push the structure downhill with EMT or an ML potential, before you "
          "write inputs (I08)",
          S),
        C("elec.vibrations", "Vibrations", "Electronic", "Setup", "audio-lines",
          "Frequencies by finite differences, and the thermochemistry from them (K06)",
          S),
        P("elec.bands", "Band Structure", "Electronic", "Bands", "chart-line",
          "Band structure plot", "J01", ELEC, size="large"),
        P("elec.dos", "DOS", "Electronic", "Bands", "chart-area",
          "Total and projected density of states", "J02", ELEC, size="large"),
        P("elec.gap", "Band Gap", "Electronic", "Bands", "between-horizontal-start",
          "Gap, VBM and CBM", "J03", ELEC),
        P("elec.effective_mass", "Effective Mass", "Electronic", "Bands", "weight",
          "Carrier effective masses", "J04", ELEC),
        C("elec.unfold", "Unfold Bands", "Electronic", "Bands", "unfold-horizontal",
          "The primitive-cell band structure of a supercell, from its WAVECAR "
          "(Popescu-Zunger weights); writes the K-points to run (J05)",
          (*CELL, _symmetry("Band unfolding")), size="small"),
        C("elec.bands3d", "3D Bands", "Electronic", "Bands", "mountain-snow",
          "Bands as surfaces over a plane of the Brillouin zone, for 2D materials, from "
          "a run on a uniform k-mesh (J07)", ELEC, size="small"),
        C("elec.cohp", "COHP", "Electronic", "Bands", "link",
          "Bonding analysis from LOBSTER: COHP, COOP or COBI per bond against energy, "
          "and its integral to the Fermi level (J08)", size="small"),
        C("elec.fermi", "Fermi Surface", "Electronic", "Bands", "orbit",
          "Fermi-surface sheets in the Brillouin zone from a run on a uniform k-mesh (J06)",
          ELEC, size="small"),
        P("elec.bz", "Brillouin Zone", "Electronic", "Bands", "hexagon",
          "Brillouin zone and k-path", "C08",
          (*CELL, _symmetry("Brillouin zones"))),
        P("elec.charge", "Isosurfaces", "Electronic", "Volumetric", "cloud",
          "Charge density, ELF, spin density", "F01", VOL, size="large"),
        P("elec.slices", "Slices", "Electronic", "Volumetric", "layers-2",
          "2D sections with colour maps and contours", "F02", VOL),
        P("elec.difference", "Density Difference", "Electronic", "Volumetric", "diff",
          "A − B − C charge-density difference", "F03", VOL),
        C("elec.bader", "Bader Charges", "Electronic", "Volumetric", "chart-pie",
          "Charges from the basins of the density, through your own bader program (F08)",
          VOL),
        C("elec.parchg", "Wavefunction Grid", "Electronic", "Volumetric", "atom",
          "One state of a WAVECAR in real space, as density or signed lobes (F10)",
          CELL),
        C("elec.convert_grid", "Convert Grid", "Electronic", "Volumetric", "file-symlink",
          "Save this grid as CHGCAR, cube or XSF (F11)", VOL),
        C("elec.wavefunction", "Wavefunctions", "Electronic", "Volumetric", "waves",
          "State character, localisation (IPR) and PARCHG settings (F12)", ELEC),
        P("elec.work_function", "Work Function", "Electronic", "Potential",
          "align-vertical-space-between",
          "Planar and macroscopic averages; work function of slabs", "D17", VOL, size="large"),
        C("elec.alignment", "Potential Alignment", "Electronic", "Potential", "align-center",
          "Defect alignment qΔV and band offsets (F13)", VOL),
        P("elec.elastic", "Elastic Constants", "Electronic", "Properties", "stretch-horizontal",
          "Cij from strained runs, moduli, Born stability; and the strained inputs (K01, K02)",
          "K01", CELL),
        C("elec.elastic_surface", "Elastic Anisotropy", "Electronic", "Properties", "globe",
          "Young's modulus, linear compressibility, shear modulus and Poisson's ratio "
          "in every direction, as 3D surfaces, from Cij (K03)", size="small"),
        C("elec.phase", "Phase Diagram", "Electronic", "Properties", "triangle",
          "Convex-hull phase diagrams from your energies, and Pourbaix diagrams from "
          "formation free energies or the Materials Project (K07)", size="small"),
        P("elec.eos", "Equation of State", "Electronic", "Properties", "chart-scatter",
          "E(V) fits (Birch–Murnaghan, Vinet, ...) and the strained inputs for them", "K04"),
        C("elec.optical", "Optical", "Electronic", "Properties", "sun",
          "Absorption, refractive index, reflectivity and loss from the dielectric "
          "function (L01)", ELEC),
        C("elec.phonons", "Phonons", "Electronic", "Properties", "audio-waveform",
          "Phonon bands, DOS, thermal properties and animated modes by finite "
          "displacements with phonopy, from a potential in the app or your DFT runs "
          "(K05, E17)", CELL),
        C("elec.thermal", "Thermal Expansion", "Electronic", "Properties", "thermometer",
          "Volume, thermal expansion, bulk modulus and heat capacity against temperature, from "
          "phonons at several volumes: a potential in the app or your DFT runs (R51)", CELL,
          size="small"),
        C("elec.soft_modes", "Soft Modes", "Electronic", "Properties", "trending-down",
          "Follow an imaginary phonon into the structure it leads to: the double-well "
          "energy curve, the distorted structure and its space group (R19)", CELL,
          size="small"),
        C("elec.tc", "Superconducting Tc", "Electronic", "Properties", "thermometer-snowflake",
          "Tc from the electron-phonon coupling: McMillan and Allen-Dynes, with μ*, "
          "from typed numbers or an α²F table (R09)", (), size="small"),  # noqa: RUF001
        C("elec.piezo", "Piezoelectric", "Electronic", "Properties", "activity",
          "e and d tensors from a LEPSILON run, with the ionic and electronic parts "
          "apart (K08)",
          CELL),
        P("elec.magnetism", "Magnetism", "Electronic", "Properties", "compass",
          "Site moments, order and whether the run kept its starting order", "L04", MAG),
        C("elec.berry", "Berry Curvature", "Electronic", "Bands", "tornado",
          "Berry curvature, Chern number and anomalous Hall conductivity from a "
          "Wannier90 tight-binding model (J09)"),
        C("elec.spin_texture", "Spin Texture", "Electronic", "Bands", "wind",
          "The spin of a band over the zone, from the PROCAR of a spin-orbit run or a "
          "Wannier90 model with spinors (J09)"),
        C("elec.anisotropy", "Anisotropy", "Electronic", "Properties", "navigation",
          "Magnetic anisotropy energy from spin-orbit runs along different spin "
          "directions: easy and hard axes, per cell, per atom and per area (L04)"),
        C("elec.exchange", "Exchange Constants", "Electronic", "Properties", "git-compare",
          "Heisenberg exchange constants from the energies of several magnetic "
          "arrangements of one crystal (L04)"),
        C("elec.defect_energy", "Defect Energies", "Electronic", "Properties", "circle-off",
          "Formation energies against the Fermi level, and the charge-transition "
          "levels where they cross (J10)",
          CELL),
        # ================================================================ Dynamics
        C("dyn.velocities", "Velocities", "Dynamics", "Setup", "wind",
          "Initial velocities from a Maxwell-Boltzmann distribution (B36)", S, size="large"),
        C("dyn.run_md", "Run MD", "Dynamics", "Setup", "flame",
          "Molecular dynamics in the app with EMT or a machine-learned potential (NVE, "
          "NVT, NPT); the run opens as a new tab", S, size="large"),
        C("dyn.lammps_inputs", "LAMMPS Inputs", "Dynamics", "Setup", "terminal",
          "A LAMMPS run of this structure, written to a folder: minimisation with or "
          "without the cell, NVT, NPT or NVE dynamics, or a tensile or shear test at a "
          "constant strain rate, with EAM, MEAM, Tersoff, SW, MACE, NEP or your own "
          "lines, and a job script (R56)", S, size="large"),
        C("dyn.play", "Play", "Dynamics", "Playback", "play", "Play the trajectory", TRAJ,
          checkable=True),
        C("dyn.process", "Clean Up", "Dynamics", "Playback", "unfold-vertical",
          "Unwrap periodic jumps, hold the centre of mass still, smooth, time-average (M07)",
          TRAJ),
        C("dyn.trails", "Trails", "Dynamics", "Playback", "route",
          "Draw the path each atom took (E15)", TRAJ, checkable=True),
        C("dyn.salt", "Salt Interface", "Dynamics", "Analysis", "flask-conical",
          "For a molten salt on an alloy: assign ionic charges, plot each element "
          "across the interface, find alloy atoms that dissolved, and follow the "
          "coordination of a cation over the run (M13, M14, B38)", S),
        C("dyn.hydrogen", "Hydrogen Diffusion", "Dynamics", "Analysis", "footprints",
          "Hydrogen in a metal or alloy: MD runs at several temperatures, and from them the "
          "diffusion coefficient and the activation energy with their uncertainties (R59)",
          size="small"),
        C("dyn.rdf", "RDF", "Dynamics", "Analysis", "activity",
          "Radial distribution function and coordination numbers", CELL),
        C("dyn.msd", "MSD", "Dynamics", "Analysis", "trending-up",
          "Mean squared displacement and diffusion coefficients", TRAJ),
        P("dyn.displacement", "Displacements", "Dynamics", "Analysis", "move",
          "Displacement vectors", "M04", TRAJ),
        P("dyn.bond_dist", "Bond Distributions", "Dynamics", "Analysis",
          "chart-no-axes-column", "Bond-length and bond-angle distributions", "M06", S),
        C("dyn.clusters", "Clusters", "Dynamics", "Analysis", "group",
          "Atoms joined within a cutoff, across periodic boundaries: sizes, compositions, "
          "centres, and which clusters are infinite (M09)", S, size="small"),
        C("dyn.vdos", "Vibrational DOS", "Dynamics", "Analysis", "audio-lines",
          "Vibrational density of states of an MD run, from the velocity autocorrelation "
          "(M11)", TRAJ, size="small"),
        C("dyn.structure_factor", "Structure Factor", "Dynamics", "Analysis", "radar",
          "S(q) with partials, and the spatial correlation of any per-atom property (M10)",
          CELL, size="small"),
        C("dyn.atomic_strain", "Atomic Strain", "Dynamics", "Analysis", "move-diagonal",
          "Local shear and volumetric strain and D²min against a reference frame or "
          "structure (M05)", S, size="small"),
        C("dyn.recoil", "Recoil Atom", "Dynamics", "Radiation", "rocket",
          "A primary knock-on atom: one atom given a recoil energy and a direction, over "
          "the thermal velocities, to start a displacement cascade (R37)", S, size="large"),
        C("dyn.cascade_inputs", "Cascade Inputs", "Dynamics", "Radiation", "file-terminal",
          "LAMMPS inputs for the cascade a recoil starts: variable time step, optional ZBL "
          "core, electronic stopping, a thermostatted border, frames at fixed times (R41)",
          S, size="small"),
        C("dyn.cascade", "Cascade Damage", "Dynamics", "Radiation", "radiation",
          "Frenkel pairs through a cascade, the sizes of the vacancy and interstitial "
          "clusters, and displacements per atom by NRT and arc-dpa (R38, R39, R40)",
          size="large"),
        C("dyn.ml_set", "Training Set", "Dynamics", "Machine Learning", "database",
          "Structures to train a machine-learned potential on, built from the open crystal "
          "(strained, rattled, vacancies, surfaces), with DFT inputs for each and the "
          "finished runs collected (R01)", CELL, size="large"),
        C("dyn.ml_files", "Training Files", "Dynamics", "Machine Learning", "graduation-cap",
          "Training files and batch scripts for MACE, GPUMD's NEP and DeePMD-kit, and the "
          "files that run a trained model in LAMMPS or GPUMD (R02, R58)", size="small"),
        C("dyn.ml_errors", "Model Errors", "Dynamics", "Machine Learning", "target",
          "How a trained potential reproduces its reference: energy, force and stress "
          "parity, errors per structure type, and the learning curve (R03)", size="small"),
        C("dyn.ml_new", "New Structures", "Dynamics", "Machine Learning", "package-plus",
          "New training structures from runs where several models disagree about the forces, "
          "sent to the DFT inputs (R58)", size="small"),
        C("dyn.learn", "Learn from Data", "Dynamics", "Machine Learning", "network",
          "Random forests, gradient boosting, Gaussian processes and neural networks on a "
          "table of your own data: compositions turned into features, models compared by "
          "cross-validation, what they rely on, and predictions with uncertainty (R45)",
          size="small"),
        C("dyn.runlog", "Run Log", "Dynamics", "Plots", "chart-line",
          "Energy, temperature and pressure against time, from an OSZICAR or a LAMMPS "
          "log (M12)", size="large"),
        C("dyn.plots", "Distributions", "Dynamics", "Plots", "chart-column",
          "Histogram, scatter, spatial profile and time series of any property (M08)",
          S, size="large"),
        P("dyn.movie", "Movie", "Dynamics", "Export", "clapperboard",
          "MP4 or GIF of the trajectory", "G05", TRAJ, size="large"),
        # ================================================================ Render
        P("render.pathtrace", "Path Trace", "Render", "Publication", "sparkles",
          "Photorealistic render for publication", "G03", S, size="large"),
        C("render.composer", "Figure Composer", "Render", "Publication", "layout-panel-left",
          "Multi-panel figures at journal column widths (G15)", S, size="large"),
        C("render.recipe", "Presets and Recipes", "Render", "Publication", "book-marked",
          "Figure presets, and recipes that reproduce a look exactly", S),
        C("render.batch", "Batch Render", "Render", "Publication", "images",
          "Render many structure files with one style (G19)"),
        P("render.materials", "Materials", "Render", "Look", "palette",
          "Matte, glossy and metallic looks for path tracing", "G12", S, size="large"),
        P("render.lighting", "Lighting", "Render", "Look", "sun",
          "Studio, soft and dramatic lighting for path tracing", "G12", S),
        C("render.outline", "Line Art", "Render", "Look", "pen-line",
          "Flat shading with outlines, for printing in one colour", S, checkable=True),
        C("render.dof", "Cover Art", "Render", "Look", "aperture",
          "Depth of field, a floor with soft shadows, gradient backgrounds and "
          "environment lighting for path-traced pictures (G06, G12)", S),
        C("render.live", "Live Path Trace", "Render", "Publication", "monitor-play",
          "Path trace the view as you work: the picture sharpens while the view is "
          "still (G11)", S, checkable=True),
        P("render.ao", "Occlusion && Shadows", "Render", "Look", "contrast",
          "Ambient occlusion and soft shadows in the viewport", "G01", S),
        C("render.showcase", "Showcase When Idle", "Render", "Showcase", "orbit",
          "When the window is left alone for 20 s, the structure turns slowly and "
          "captions name what is in it, its notable atoms highlighted; the mouse or a "
          "key stops it and puts the view back", checkable=True),
        C("render.showcase_now", "Showcase Now", "Render", "Showcase", "clapperboard",
          "Start the showcase at once, for a talk or a stand; move the mouse to stop", S),
    ]
# fmt: on


def build_registry() -> CommandRegistry:
    """The standard catalogue, plus whatever plugins added (O04).

    A plugin's tool is registered here rather than bolted on afterwards, so it is in
    the ribbon, the menus and the command palette on the same terms as the rest. One
    that cannot be registered — a duplicate id, an unknown tab — is logged and
    skipped: a bad plugin must not stop the window from opening.
    """
    import logging

    from lumacryst.commands.registry import PLUGIN_COMMANDS

    log = logging.getLogger(__name__)
    reg = CommandRegistry()
    for cmd in standard_commands():
        reg.register(cmd)
    for cmd, _handler in PLUGIN_COMMANDS:
        try:
            reg.register(cmd)
        except Exception as error:
            log.warning("could not add the plugin tool %r: %s", getattr(cmd, "id", cmd), error)
    return reg
