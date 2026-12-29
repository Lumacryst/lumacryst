"""The example gallery and the tutorials (O10).

Nothing here ships a structure file. Every example is **built** when it is opened,
from the app's own builders, which has three advantages over a folder of CIFs: the
examples cannot drift out of step with the builders, they carry no licensing
question, and the installer stays small. It also means an example demonstrates the
builder as well as the structure.

A tutorial is a short list of steps, each naming a real tool by its command id. The
GUI turns each step into a line the user can click to run that tool, and a test
checks that every id a tutorial names actually exists — a tutorial that tells someone
to click a button that was renamed is worse than no tutorial.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Example:
    """One structure to open, with what it is good for."""

    key: str
    name: str
    group: str
    description: str
    #: What this example is useful for trying.
    teaches: tuple[str, ...] = ()
    #: Builds it: returns ``ase.Atoms``, a ``Structure`` or a ``DataCollection``.
    make: Callable[[], object] | None = None
    #: A pipeline step the window applies after opening it, so it stays editable.
    step: object | None = None

    def build(self):
        """The example's data, as a :class:`~lumacryst.core.data.DataCollection`."""
        from lumacryst.analysis.bonding import detect_bonds, too_many_for_bonds
        from lumacryst.core.data import DataCollection, Structure

        if self.make is None:  # pragma: no cover - every example has one
            raise ValueError(f"{self.key} cannot be built")
        made = self.make()
        if isinstance(made, DataCollection):
            data = made
        else:
            atoms = made.to_ase() if hasattr(made, "to_ase") else made
            data = DataCollection(structure=Structure.from_ase(atoms))
        if data.bonds is None and not too_many_for_bonds(data.structure):
            data = data.replace(bonds=detect_bonds(data.structure))
        return data


@dataclass(frozen=True)
class Step:
    """One line of a tutorial: what to do, and the tool that does it."""

    text: str
    #: Command id of the tool, so the GUI can offer to run it. Empty for a step that
    #: is about looking rather than clicking.
    command: str = ""


@dataclass(frozen=True)
class Tutorial:
    """A short walk through one workflow."""

    key: str
    title: str
    about: str
    #: The example to start from.
    example: str
    steps: tuple[Step, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------- the examples
def _nacl():
    from ase.build import bulk

    return bulk("NaCl", "rocksalt", a=5.64, cubic=True)


def _silicon():
    from ase.build import bulk

    return bulk("Si", "diamond", a=5.431)


def _perovskite():
    from ase import Atoms

    a = 3.905
    return Atoms(
        "SrTiO3",
        cell=[a, a, a],
        pbc=True,
        scaled_positions=[
            (0.5, 0.5, 0.5),  # Sr
            (0.0, 0.0, 0.0),  # Ti
            (0.5, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5),
        ],
    )


def _rutile():
    from ase import Atoms

    a, c, u = 4.594, 2.959, 0.3053
    return Atoms(
        "Ti2O4",
        cell=[a, a, c],
        pbc=True,
        scaled_positions=[
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (u, u, 0.0),
            (1 - u, 1 - u, 0.0),
            (0.5 + u, 0.5 - u, 0.5),
            (0.5 - u, 0.5 + u, 0.5),
        ],
    )


def _cesii():
    """CeSiI, P-3m1, from neutron powder diffraction at 19.4 K.

    R. Okuma, C. Ritter, G. J. Nilsen and Y. Okada, Phys. Rev. Materials 5, L121401
    (2021), Supplementary Table 1: Ce on 2c, I and Si on 2d.
    """
    from ase.spacegroup import crystal

    return crystal(
        ["Ce", "I", "Si"],
        basis=[(0.0, 0.0, 0.1751), (1 / 3, 2 / 3, 0.3548), (1 / 3, 2 / 3, 0.9924)],
        spacegroup=164,
        cellpar=[4.1697, 4.1697, 11.6581, 90, 90, 120],
    )


def _cesii_cycloid_step():
    """The co-rotating cycloid of CeSiI refined from neutron data (L05).

    Okuma et al. (2021), Supplementary Table 5: k = (0.27806, 0, 0.1936); 1.024 μB
    along c and 0.71 μB along a*, a quarter turn apart, in the a*c plane, the same for
    both Ce of a bilayer. In a cell of at most 8 repeats k becomes (2/7, 0, 1/5).
    """
    from lumacryst.pipeline.steps import SpinSpiral

    return SpinSpiral((0.27806, 0.0, 0.1936), "cycloid", (0, 0, 1), 1.024, 0.71)


def _platinum_slab():
    from ase.build import fcc111

    slab = fcc111("Pt", size=(3, 3, 4), vacuum=12.0)
    slab.pbc = True
    return slab


def _co_on_platinum():
    from ase.build import add_adsorbate, fcc111, molecule

    slab = fcc111("Pt", size=(3, 3, 4), vacuum=12.0)
    slab.pbc = True
    co = molecule("CO")
    add_adsorbate(slab, co, height=1.9, position=(slab[18].position[0], slab[18].position[1]))
    return slab


def _stepped_surface():
    from ase.build import fcc211

    slab = fcc211("Cu", size=(9, 3, 4), vacuum=12.0)
    slab.pbc = True
    return slab


def _graphene_ribbon():
    from ase.build import graphene_nanoribbon

    ribbon = graphene_nanoribbon(3, 4, type="armchair", saturated=True, vacuum=8.0)
    ribbon.pbc = True
    return ribbon


def _nanotube():
    from ase.build import nanotube

    tube = nanotube(6, 0, length=4, bond=1.42)
    tube.center(vacuum=8.0, axis=(0, 1))
    tube.pbc = True
    return tube


def _coaxial_tube():
    """Carbon in boron nitride in MoS2 (R52): walls of three materials, chosen 3.3 Å
    apart, on a repeat of at most 15 Å along the axis."""
    from lumacryst.builders.lowdim import choose_mixed_walls, mixed_walls

    walls = choose_mixed_walls(5, 5, ["C", "BN", "MoS2"], 3.3)
    atoms, _report = mixed_walls(walls, max_length=15.0, vacuum=8.0)
    return atoms


def _nanoparticle():
    from ase.cluster import Icosahedron

    cluster = Icosahedron("Au", noshells=3)
    cluster = cluster[:]  # a plain Atoms: ASE's Cluster does not slice
    cluster.center(vacuum=8.0)
    cluster.pbc = True
    return cluster


def _water_box():
    from ase.build import molecule

    water = molecule("H2O")
    water.center(vacuum=5.0)
    water.pbc = True
    return water


def _vacancy():
    from ase.build import bulk

    atoms = bulk("Si", "diamond", a=5.431, cubic=True) * (2, 2, 2)
    del atoms[0]
    return atoms


def _wobbling_run():
    """A short trajectory, so the Dynamics tools have something to play."""
    import numpy as np
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure

    base = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(7)
    frames = []
    for k in range(24):
        atoms = base.copy()
        atoms.positions += 0.06 * np.sin(k / 3.0) * rng.standard_normal(atoms.positions.shape)
        frames.append(atoms)
    data = DataCollection(structure=Structure.from_ase(frames[0]))
    return data.replace(
        trajectory=_FrameList(frames),
        metadata={"frame": 0, "frames": len(frames), "example": "wobbling copper"},
    )


class _FrameList:
    """The smallest thing the app will accept as a trajectory: a list of frames."""

    def __init__(self, frames):
        self._frames = list(frames)

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, index: int):
        return self._frames[int(index)].copy()

    def close(self) -> None:  # the app closes a trajectory when the tab goes
        self._frames = []


EXAMPLES: tuple[Example, ...] = (
    Example(
        "nacl",
        "Rock salt (NaCl)",
        "Crystals",
        "The textbook ionic crystal, as a cubic conventional cell.",
        ("Styles and colour schemes", "Coordination polyhedra", "Supercells"),
        _nacl,
    ),
    Example(
        "silicon",
        "Silicon",
        "Crystals",
        "Diamond-structure silicon in its two-atom primitive cell.",
        ("Primitive and conventional cells", "Symmetry and Wyckoff positions"),
        _silicon,
    ),
    Example(
        "perovskite",
        "Perovskite (SrTiO₃)",
        "Crystals",
        "A cubic perovskite: the TiO₆ octahedra are what you came to see.",
        ("Polyhedra", "Bond valence", "Lattice planes"),
        _perovskite,
    ),
    Example(
        "rutile",
        "Rutile (TiO₂)",
        "Crystals",
        "Tetragonal rutile, with its edge-sharing octahedral chains.",
        ("Polyhedra", "Polyhedron metrics", "Bond angles"),
        _rutile,
    ),
    Example(
        "cesii",
        "CeSiI (van der Waals heavy fermion)",
        "Crystals",
        "Ce bilayers on both sides of a flat Si honeycomb, between iodine layers held "
        "together by van der Waals forces. Neutron structure at 19 K (Okuma et al., "
        "Phys. Rev. Materials 5, L121401, 2021).",
        ("Layered crystals", "Cleaving a single layer", "Symmetry and Wyckoff positions"),
        _cesii,
    ),
    Example(
        "vacancy",
        "Silicon with a vacancy",
        "Crystals",
        "A 2×2×2 silicon supercell with one atom missing.",
        ("Point defects", "Coordination numbers", "Selection by expression"),
        _vacancy,
    ),
    Example(
        "pt111",
        "Pt(111) slab",
        "Surfaces",
        "Four layers of close-packed platinum with vacuum above and below.",
        ("Adsorption sites", "Fixing layers", "Work function"),
        _platinum_slab,
    ),
    Example(
        "co_pt",
        "CO on Pt(111)",
        "Surfaces",
        "The same slab with a CO molecule standing on a top site.",
        ("Coverage", "Measuring distances and angles", "Free-energy corrections"),
        _co_on_platinum,
    ),
    Example(
        "cu211",
        "Stepped Cu(211)",
        "Surfaces",
        "A stepped copper surface: step and terrace sites are told apart.",
        ("Adsorption sites on steps", "Coordination numbers"),
        _stepped_surface,
    ),
    Example(
        "ribbon",
        "Graphene nanoribbon",
        "Nanostructures",
        "An armchair ribbon with hydrogen-terminated edges.",
        ("Low-dimensional builders", "Passivation", "Drawing range"),
        _graphene_ribbon,
    ),
    Example(
        "nanotube",
        "Carbon nanotube (6,0)",
        "Nanostructures",
        "A zigzag tube, four cells long.",
        ("Nanotube builder", "Views along an axis"),
        _nanotube,
    ),
    Example(
        "coaxial_tube",
        "Carbon in boron nitride in MoS₂",
        "Nanostructures",
        "A tube of three walls of three materials: a (5,5) carbon tube, a (10,10) BN tube "
        "and a (13,13) MoS₂ tube, unrelaxed.",
        ("Walls of several materials", "Views along an axis", "Selection by element"),
        _coaxial_tube,
    ),
    Example(
        "cluster",
        "Gold icosahedron",
        "Nanostructures",
        "A 55-atom Mackay icosahedron in vacuum.",
        ("Sites on particles", "Wulff shapes", "Path tracing"),
        _nanoparticle,
    ),
    Example(
        "water",
        "Water molecule",
        "Molecules",
        "One molecule in a box, for the tools that want a molecule.",
        ("Point groups", "Measuring angles", "Vibrational thermochemistry"),
        _water_box,
    ),
    Example(
        "run",
        "Wobbling copper (24 frames)",
        "Trajectories",
        "A short made-up run: the atoms jitter about their sites.",
        ("Timeline playback", "RDF", "Mean squared displacement", "Movies"),
        _wobbling_run,
    ),
    Example(
        "cesii_cycloid",
        "CeSiI spin cycloid",
        "Magnetism",
        "The cycloid refined from neutron data (Okuma et al., 2021): Ce moments of "
        "1.02 μB along c and 0.71 μB in the plane, turning in the a*c plane. The measured "
        "k = (0.278, 0, 0.194) is drawn as (2/7, 0, 1/5) in a 7×1×5 cell.",
        ("Spin spirals", "Moments as arrows", "Non-collinear VASP inputs"),
        _cesii,
        _cesii_cycloid_step(),
    ),
)

TUTORIALS: tuple[Tutorial, ...] = (
    Tutorial(
        "first-look",
        "A first look at a crystal",
        "Open a structure, change how it is drawn, and read what the app knows about it.",
        "nacl",
        (
            Step("Open the rock-salt example (this button does it).", ""),
            Step("Switch to space-filling to see the ions touch.", "view.style.space-filling"),
            Step("Turn the unit cell on and off.", "view.cell"),
            Step("Draw more cells: a 2×2×2 block.", "build.supercell"),
            Step("Ask what the space group is.", "analyze.symmetry"),
            Step(
                "Colour the atoms by a property, or pick the VESTA scheme.",
                "view.color_property",
            ),
        ),
    ),
    Tutorial(
        "polyhedra",
        "Coordination polyhedra",
        "The view a crystallographer wants: octahedra and tetrahedra rather than balls.",
        "perovskite",
        (
            Step("Open the perovskite example.", ""),
            Step("Switch the style to Polyhedral.", "view.style.polyhedral"),
            Step("Open Polyhedra to choose which element sits at the centre.", "view.polyhedra"),
            Step("Measure the distortion of each polyhedron.", "analyze.polyhedra"),
            Step("Add a legend so the figure explains itself.", "view.legend"),
        ),
    ),
    Tutorial(
        "adsorption",
        "Putting a molecule on a surface",
        "From a bare slab to an adsorbate on a site you chose.",
        "pt111",
        (
            Step("Open the Pt(111) example.", ""),
            Step("Show the adsorption sites as coloured markers.", "surface.sites"),
            Step("Click a site and place a molecule on it.", "surface.place"),
            Step(
                "Fix the bottom two layers, as you would before a relaxation.", "surface.fix_layers"
            ),
            Step("Write the VASP inputs for the result.", "elec.vasp_inputs"),
        ),
    ),
    Tutorial(
        "trajectory",
        "Looking at a run",
        "Play a trajectory and measure something over it.",
        "run",
        (
            Step("Open the wobbling-copper example.", ""),
            Step("Play it with the timeline under the view.", ""),
            Step("Plot the radial distribution function over the run.", "dyn.rdf"),
            Step("Plot the mean squared displacement.", "dyn.msd"),
            Step("Save it as a movie.", "dyn.movie"),
        ),
    ),
    Tutorial(
        "figure",
        "Making a figure for a paper",
        "The route from a structure on screen to a file a journal will take.",
        "rutile",
        (
            Step("Open the rutile example.", ""),
            Step("Choose the look: line art and outlines print in one colour.", "render.outline"),
            Step("Add a scale bar.", "view.scale_bar"),
            Step("Render it with the path tracer.", "render.pathtrace"),
            Step("Or lay several panels out as one figure.", "render.composer"),
            Step(
                "Save the look as a recipe, to make the next figure the same way.", "render.recipe"
            ),
        ),
    ),
)


def groups() -> tuple[str, ...]:
    """The example groups, in the order they should be shown."""
    seen: list[str] = []
    for example in EXAMPLES:
        if example.group not in seen:
            seen.append(example.group)
    return tuple(seen)


def by_key(key: str) -> Example:
    for example in EXAMPLES:
        if example.key == key:
            return example
    raise KeyError(f"no example called {key!r}")


def tutorial(key: str) -> Tutorial:
    for item in TUTORIALS:
        if item.key == key:
            return item
    raise KeyError(f"no tutorial called {key!r}")


def commands_used() -> set[str]:
    """Every command id the tutorials name, for the test that keeps them honest."""
    return {step.command for item in TUTORIALS for step in item.steps if step.command}
