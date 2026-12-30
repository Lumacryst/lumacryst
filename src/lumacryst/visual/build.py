"""Build a RenderScene from data and a style (E01, E03, E09)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from lumacryst.analysis.dimensionality import classify
from lumacryst.core.data import DataCollection
from lumacryst.io.occupancy import sites_from
from lumacryst.visual import cut as cut_plane
from lumacryst.visual import materials as material_library
from lumacryst.visual.colormaps import DEFAULT_MAP
from lumacryst.visual.elements import DEFAULT_SCHEME, covalent_radius, element_colors, vdw_radius
from lumacryst.visual.isosurface import IsoSettings, IsosurfaceUnavailable, cached_isosurfaces
from lumacryst.visual.periodic import periodic_display
from lumacryst.visual.scene import (
    LABEL_LIMIT,
    CameraSpec,
    CylinderBatch,
    Legend,
    LineSegments,
    MeshBatch,
    RenderScene,
    ScaleBar,
    Shading,
    SphereBatch,
)
from lumacryst.visual.vectors import VectorField
from lumacryst.visual.vectors import arrows as vector_arrows

#: The five representations E01 asks for. "wireframe" draws bonds as screen-width
#: lines with the atoms as small vertices — the cheapest way to see a large cell —
#: and "polyhedral" is VESTA's view: coordination polyhedra with the atoms shrunk
#: back so the shapes read clearly.
STYLES = ("ball-and-stick", "space-filling", "stick", "wireframe", "polyhedral")

#: The ``atom_scale`` the radii above are quoted at.
DEFAULT_ATOM_SCALE = 0.45
#: Atom radius in wireframe mode: big enough to see a vertex, small enough that the
#: lines are what the eye follows.
WIREFRAME_ATOM = 0.09
#: How much of its covalent radius an atom keeps in polyhedral mode.
POLYHEDRAL_ATOM = 0.3
#: Width of a wireframe bond, in screen pixels.
WIREFRAME_WIDTH = 2.0

#: Selected atoms are tinted towards this colour and drawn slightly larger.
SELECTION_COLOR = np.array([1.0, 0.62, 0.05], dtype=np.float32)
SELECTION_MIX = 0.55
SELECTION_SCALE = 1.08
#: The showcase's spotlight: the atoms a caption is about drawn larger and in their
#: own colours, the rest dimmed towards black (gui.showcase).
SPOTLIGHT_SCALE = 1.3
SPOTLIGHT_DIM = 0.28
log = logging.getLogger(__name__)

#: Canvas backgrounds to choose from (E09): the name the user sees and the colour.
BACKGROUNDS: dict[str, tuple[float, float, float, float]] = {
    "white": (1.0, 1.0, 1.0, 1.0),
    "light": (0.93, 0.94, 0.96, 1.0),
    "grey": (0.45, 0.46, 0.48, 1.0),
    "dark": (0.14, 0.15, 0.17, 1.0),
    "black": (0.0, 0.0, 0.0, 1.0),
}
BACKGROUND_LABELS = {"white": "White", "light": "Light grey", "grey": "Mid grey",
                     "dark": "Dark", "black": "Black", "theme": "Follow the app theme",
                     "custom": "Custom…"}  # fmt: skip
#: Hydrogen bonds (E04) are drawn as dashed light-blue lines, as in VESTA.
HYDROGEN_BOND_COLOR = (0.35, 0.60, 0.95, 1.0)
#: Fixed atoms (selective dynamics) are drawn muted towards this grey.
FIXED_COLOR = np.array([0.42, 0.44, 0.48], dtype=np.float32)
FIXED_MIX = 0.45


@dataclass(frozen=True)
class Style:
    mode: str = "ball-and-stick"
    color_scheme: str = DEFAULT_SCHEME
    atom_scale: float = 0.45  # ball radius = atom_scale × covalent radius + 0.12 Å
    bond_radius: float = 0.14  # Å
    show_bonds: bool = True
    show_cell: bool = True
    show_fixed: bool = True  # draw fixed atoms muted
    #: E08: draw the displacement ellipsoids a refined CIF carries, instead of
    #: plain spheres, at this probability.
    show_ellipsoids: bool = False
    ellipsoid_probability: float = 0.5
    #: None = a colour that shows up against the background.
    cell_color: tuple[float, float, float, float] | None = None
    background: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    #: Which background ``background`` came from: one of BACKGROUNDS, "theme" (follow
    #: the app's light or dark theme) or "custom" (whatever ``background`` holds).
    background_mode: str = "white"
    projection: str = "perspective"
    #: Periodic display (E03): draw atoms on cell faces/edges/corners on both sides.
    boundary: bool = True
    #: Cells to show along a, b, c (display only; the structure is unchanged).
    repeat: tuple[int, int, int] = (1, 1, 1)
    #: Drawing range (E03) in fractional coordinates, as VESTA's boundary: the box to
    #: draw, which may be fractional and may start before the origin. None on both
    #: means the whole cells of ``repeat``, which is what a structure starts with.
    range_lo: tuple[float, float, float] | None = None
    range_hi: tuple[float, float, float] | None = None
    #: Draw images bonded across the boundary: True, False, or None = automatic
    #: (on for slabs, wires, clusters and molecules; off for bulk).
    complete_bonds: bool | None = None
    #: Isosurfaces of volumetric data (F01), drawn when the data has a grid.
    show_iso: bool = True
    iso: IsoSettings = field(default_factory=IsoSettings)
    #: Use the full grid for isosurfaces (path tracing) instead of a sampled one.
    iso_full_resolution: bool = False
    #: F07: draw a field as a cloud (direct volume rendering); the settings are a
    #: visual.volume_cloud.CloudSettings as plain values, so they save like the rest.
    show_cloud: bool = False
    cloud_channel: str | None = None
    cloud_map: str = ""
    cloud_density: float = 4.0
    cloud_gamma: float = 1.5
    cloud_high: float | None = None
    #: A slicing plane to show (F02): analysis.slices.SlicePlane, with its 2D repeats.
    slice_plane: object = None
    slice_repeat: tuple[int, int] = (1, 1)
    #: Magnetic-moment arrows (E07): from the run's final moments, else the structure's
    #: initial moments. Scale in Å per μB (None: the largest arrow pokes 0.7 Å out of
    #: its atom); moments below the threshold (μB) get no arrow.
    show_moments: bool = True
    moment_scale: float | None = None
    moment_threshold: float = 0.1
    #: Which vectors to draw on the atoms (E07): "auto" (the moments above, as
    #: before), "none", or the name of a field the data carries — forces, velocities,
    #: momenta, displacements (M04), any three-component array of an extended-XYZ
    #: file. Scale in Å per unit of the field (None: the longest arrow is 2.5 Å).
    vector_source: str = "auto"
    vector_scale: float | None = None
    vector_threshold: float = 0.0
    vector_color: tuple[float, float, float, float] | None = None
    #: Vectors worked out elsewhere and handed to the scene, by name: the window puts
    #: the displacements from a reference frame here (M04).
    vector_extra: object = None
    #: What each surface is made of (G12): (surface, material) pairs, or a single
    #: name for everything. See :mod:`lumacryst.visual.materials`.
    materials: tuple[tuple[str, str], ...] = ()
    #: Lighting preset shared by the viewport and the path tracer (G12).
    lighting: str = "studio"
    #: A gradient canvas (G12): the colour at the top, with ``background`` at the
    #: bottom. None, or the same colour, is a flat canvas.
    background_top_mode: str = "none"
    background_top_custom: tuple[float, float, float, float] = (0.55, 0.62, 0.72, 1.0)
    #: Ambient occlusion in the viewport (G01): how dark a crevice gets, 0 to 1,
    #: and how far from a point a neighbour may be and still shade it, in Å.
    ambient_occlusion: float = 0.0
    ao_radius: float = 2.5
    #: Element key and scale bar in a corner of the view (E10).
    show_legend: bool = False
    legend_corner: str = "top-right"
    show_scale_bar: bool = False
    scale_bar_corner: str = "bottom-right"
    #: Soft shadows in the viewport (G01): how dark a shadow gets, 0 to 1, and how
    #: far a blocker may stand from a point and still shade it, in Å.
    shadows: float = 0.0
    shadow_reach: float = 6.0
    #: Coordination polyhedra (E05) around these elements; empty = automatic (cations
    #: bonded only to more electronegative neighbours).
    show_polyhedra: bool = False
    polyhedra_centers: tuple[str, ...] = ()
    polyhedra_opacity: float = 0.55
    polyhedra_edges: bool = True
    #: Lattice planes (E06): (h, k, l, distance in units of d_hkl) each.
    planes: tuple[tuple[int, int, int, float], ...] = ()
    #: Symmetry elements to draw (C04): groups from
    #: :data:`lumacryst.analysis.symmetry_elements.KINDS` ("2", "mirror", ...), and
    #: the tolerance (Å) they are found with.
    symmetry_kinds: tuple[str, ...] = ()
    symmetry_tol: float = 1e-3
    #: Atom labels (E10): "element+number", "element" or "number"; size in Å.
    show_labels: bool = False
    label_mode: str = "element+number"
    label_size: float = 0.45
    #: Axis triad in the corner of the view (E10; not in exported images).
    show_axes: bool = True
    #: Cut away part of the view (E12): the plane's normal as Miller indices (with a
    #: cell) or a direction in Å, how far along it the plane sits, how thick a slab to
    #: keep (0 = everything on one side), and which side to keep.
    cut_normal: tuple[float, float, float] | None = None
    cut_offset: float = 0.0
    cut_thickness: float = 0.0
    cut_flip: bool = False
    cut_show_plane: bool = True
    #: How the atoms are lit (G13): "shaded" (smooth, the default), "line-art" (flat
    #: steps and a silhouette rim, for printing in one colour) or "flat" (no shading).
    render_mode: str = "shaded"
    #: Draw partly occupied and mixed sites as pie spheres (E14).
    show_occupancy: bool = True
    #: Colour atoms by a per-atom property (E09) instead of by element; None = element.
    #: ``color_range`` fixes the ends of the colour map (None = the values' own range).
    color_by: str | None = None
    color_map: str = DEFAULT_MAP
    color_range: tuple[float, float] | None = None
    #: Colours chosen for named structure types, as (label, "#rrggbb") pairs; a
    #: label not listed keeps its default (fcc green, hcp red, bcc blue, ...).
    label_colors: tuple[tuple[str, str], ...] = ()
    #: Colour rules drawn over the colours above, later ones over earlier ones:
    #: (selection expression, "#rrggbb", legend label) each, as OVITO's expression
    #: selection followed by Assign Color. Kept from structure to structure, so the
    #: same picture can be made of the next file.
    colour_rules: tuple[tuple[str, str, str], ...] = ()
    #: The atoms drawn faded, as a selection expression ("" for none), and how much of
    #: them is left: the host of an alloy or a grain boundary, so that the solutes
    #: inside show (E19). Kept from structure to structure like the colour rules.
    fade: str = ""
    fade_opacity: float = 0.35

    def __post_init__(self):
        if self.mode not in STYLES:
            raise ValueError(f"unknown style {self.mode!r}; choose from {STYLES}")


#: Style fields that describe what is open now rather than how to draw it.
TRANSIENT_FIELDS = ("slice_plane", "slice_repeat", "iso_full_resolution", "vector_extra")

#: Settings that describe one particular structure or data set (its isosurface,
#: slice, lattice planes, chosen polyhedron centres, repeat count …). A new
#: structure starts with these at their defaults; preferences such as the drawing
#: mode, colours and labels carry over.
STRUCTURE_FIELDS = ("repeat", "range_lo", "range_hi", "complete_bonds", "show_iso", "iso",
                    "iso_full_resolution", "show_cloud", "cloud_channel", "cloud_high",
                    "slice_plane", "slice_repeat", "moment_scale", "polyhedra_centers",
                    "vector_source", "vector_scale", "vector_threshold", "vector_extra",
                    "planes", "color_by", "color_range", "cut_normal", "cut_offset",
                    "cut_thickness", "cut_flip", "symmetry_kinds")  # fmt: skip


#: Settings remembered between sessions (O11): how the user likes the canvas to look.
REMEMBERED_FIELDS = ("background_mode", "background", "background_top_mode",
                     "background_top_custom", "mode", "color_scheme", "show_axes",
                     "render_mode", "projection", "atom_scale", "bond_radius",
                     "ambient_occlusion", "ao_radius", "shadows", "shadow_reach",
                     "show_legend", "legend_corner", "show_scale_bar", "label_colors",
                     "scale_bar_corner")  # fmt: skip


def remembered(style: Style) -> dict:
    """The settings worth saving between sessions, as plain JSON values."""
    whole = style_to_dict(style)
    return {k: v for k, v in whole.items() if k in REMEMBERED_FIELDS}


def first_style() -> Style:
    """The look of the program before the user has chosen one: a dark canvas, to go
    with the dark theme it starts in. Pictures made without the window (scripts, the
    command line) keep the white of ``Style()``."""
    return Style(background_mode="dark", background=BACKGROUNDS["dark"])


def style_from_settings(style: Style | None = None) -> Style:
    """``style`` (or the defaults) with the user's remembered canvas settings."""
    from lumacryst.core import settings

    saved = settings.get("style", {})
    base = style if style is not None else Style()
    if not isinstance(saved, dict) or not saved:
        return base
    return style_from_dict({k: v for k, v in saved.items() if k in REMEMBERED_FIELDS}, base)


def cloud_settings(style: Style):
    """The cloud settings held on the style (F07)."""
    from lumacryst.visual.volume_cloud import CloudSettings

    return CloudSettings(channel=style.cloud_channel, colormap=style.cloud_map,
                         high=style.cloud_high, density=style.cloud_density,
                         gamma=style.cloud_gamma)  # fmt: skip


def style_for_new_structure(style: Style) -> Style:
    """``style`` with the per-structure settings back at their defaults."""
    fresh = Style()
    return replace(style, **{f: getattr(fresh, f) for f in STRUCTURE_FIELDS})


def style_to_dict(style: Style) -> dict:
    """The style as plain JSON values (project files, A07)."""
    from dataclasses import asdict, fields

    out = {}
    for f in fields(style):
        if f.name in TRANSIENT_FIELDS:
            continue
        v = getattr(style, f.name)
        out[f.name] = asdict(v) if f.name == "iso" else v
    return json_ready(out)


def style_from_dict(d: dict, base: Style | None = None) -> Style:
    """Inverse of :func:`style_to_dict`; unknown or invalid entries are ignored, so a
    project from another version still opens. ``base`` supplies anything the
    dictionary does not mention (a recipe need not describe every setting)."""
    from dataclasses import fields

    def deep_tuple(v):
        return tuple(deep_tuple(x) for x in v) if isinstance(v, list | tuple) else v

    def coerce(default, value):
        if isinstance(default, tuple) and isinstance(value, list | tuple):
            return deep_tuple(value)
        if isinstance(default, bool) and not isinstance(value, bool):
            raise TypeError
        if isinstance(default, int | float) and not isinstance(default, bool):
            return type(default)(value)
        return value

    style = base if base is not None else Style()
    kwargs = {}
    for f in fields(Style):
        if f.name not in d or f.name in TRANSIENT_FIELDS:
            continue
        try:
            if f.name == "iso":
                base = IsoSettings()
                iso = {g.name: coerce(getattr(base, g.name), d["iso"][g.name])
                       for g in fields(IsoSettings) if g.name in d["iso"]
                       and d["iso"][g.name] is not None}  # fmt: skip
                kwargs["iso"] = replace(base, **iso)
            elif d[f.name] is None or getattr(style, f.name) is None:
                kwargs[f.name] = d[f.name]
            else:
                kwargs[f.name] = coerce(getattr(style, f.name), d[f.name])
        except (TypeError, ValueError, KeyError):
            continue
    try:
        return replace(style, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("mode", None)
        return replace(style, **kwargs)


def json_ready(v):
    if isinstance(v, dict):
        return {k: json_ready(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [json_ready(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def resolve_background(
    mode: str, dark_theme: bool = False, custom=(1.0, 1.0, 1.0, 1.0)
) -> tuple[float, float, float, float]:
    """The canvas colour a background mode stands for."""
    if mode == "theme":
        return BACKGROUNDS["dark"] if dark_theme else BACKGROUNDS["white"]
    if mode in BACKGROUNDS:
        return BACKGROUNDS[mode]
    return tuple(float(x) for x in custom)


def is_dark(rgba) -> bool:
    """True when text and lines on this background should be light."""
    r, g, b = (float(x) for x in tuple(rgba)[:3])
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.5


def foreground_for(background) -> tuple[float, float, float, float]:
    """A colour for the cell edges and labels that shows up on ``background``."""
    return (0.92, 0.93, 0.95, 1.0) if is_dark(background) else (0.12, 0.12, 0.14, 1.0)


#: The lighting of each drawing mode (G13).
RENDER_MODES = {
    "shaded": "Smooth shading, as on screen",
    "line-art": "Flat steps and a dark outline, for printing in one colour",
    "flat": "One flat colour per atom, no shading",
}


def shading_for(style: Style) -> Shading:
    """The lighting a style asks for, with outlines that show up on its canvas.

    The render mode decides the kind of shading (shaded, line art, flat); within the
    shaded one, the atoms' material (G12) decides how the highlight sits.
    """
    from lumacryst.visual import materials as material_library

    outline_color = foreground_for(style.background)[:3]
    if style.render_mode == "line-art":
        return Shading(ambient=0.62, diffuse=0.38, specular=0.0, edge_darkening=0.0,
                       bands=3, outline=0.33, outline_color=outline_color)  # fmt: skip
    if style.render_mode == "flat":
        return Shading(ambient=1.0, diffuse=0.0, specular=0.0, edge_darkening=0.0,
                       bands=1, outline=0.22, outline_color=outline_color)  # fmt: skip
    atoms = material_library.chosen(style.materials, "atoms")
    return material_library.shading_for(atoms, Shading())


def solid_shading(base: Shading) -> Shading:
    """The lighting of a solid drawn as touching spheres (a polycrystal, a bicrystal,
    any space-filling crystal): matte, lit from almost beside the camera, dark only at
    the rim. Each atom is then one even disc of its colour with a crisp edge, and what
    is read is the arrangement and the elements (owner, 29 Dec). A highlight, even a
    faint one, is repeated on every atom and competes with both."""
    return replace(base, ambient=0.16, diffuse=0.74, specular=0.0, shininess=24.0,
                   edge_darkening=0.62, frontal=1.0)  # fmt: skip


def _occupancy_meshes(data, style, disp, radii, colors):
    """Pie spheres for disordered sites (E14), in the colours the atoms would have."""
    if not style.show_occupancy or style.mode == "wireframe":
        return []
    sites = sites_from(data.metadata)
    if not sites:
        return []
    from ase.data import atomic_numbers

    from lumacryst.visual.elements import element_colors
    from lumacryst.visual.occupancy import site_meshes

    scheme = style.color_scheme
    numbers = np.asarray(data.structure.numbers)
    drawn = {i: site for i, site in enumerate(_per_instance(disp.atom, sites))
             if site is not None}  # fmt: skip

    def colour_of(symbol: str):
        z = atomic_numbers.get(symbol)
        if z is None:
            return (0.6, 0.6, 0.62, 1.0)
        if scheme == "colorblind":  # keep a structure's own safe colours
            table = element_colors(np.append(numbers, z), scheme)
            return table[-1]
        return element_colors(np.array([z]), scheme)[0]

    return site_meshes(disp.positions, radii[disp.atom], drawn, colour_of)


def _per_instance(atom_index: np.ndarray, sites):
    """The site of every drawn atom, or None when it is an ordinary one."""
    return [sites.get(int(i)) for i in atom_index]


def atom_colors(data: DataCollection, style: Style) -> np.ndarray:
    """(N, 4) colours of the atoms: by element, or by a property when one is chosen
    (E09), then the colour rules over them. A property the data does not have falls
    back to the element colours."""
    colours = np.array(_base_colors(data, style), float, copy=True)
    for (_expr, colour, _label), mask, _error in rule_masks(data, style):
        if mask is not None:
            colours[mask, :3] = _hex_rgb(colour)
    return colours


def _coloured_by_data(data: DataCollection, style: Style) -> np.ndarray:
    """Which atoms have a colour that says something about them: all of them when
    atoms are coloured by a property or the identified structure, else those a
    colour rule took."""
    n = len(data.structure)
    if style.color_by:
        from lumacryst.analysis.properties import values_of

        values = values_of(data, style.color_by)
        if values is not None and len(values) == n:
            return np.ones(n, bool)
    taken = np.zeros(n, bool)
    for _rule, mask, _error in rule_masks(data, style):
        if mask is not None:
            taken |= np.asarray(mask, bool)
    return taken


def _hex_rgb(text: str) -> tuple[float, float, float]:
    text = text.lstrip("#")
    return tuple(int(text[k : k + 2], 16) / 255.0 for k in (0, 2, 4))


def rule_masks(data: DataCollection, style: Style):
    """The atoms each colour rule colours (see :func:`analysis.selection.colour_rules`)."""
    if not style.colour_rules or data.structure is None:
        return []
    from lumacryst.analysis.selection import colour_rules, data_names

    return colour_rules(style.colour_rules, data.structure, data_names(data))


def faded_atoms(data: DataCollection, style: Style):
    """(mask of the atoms ``style.fade`` names, or None; what is wrong with it)."""
    if not style.fade.strip() or data.structure is None:
        return None, ""
    from lumacryst.analysis.selection import SelectionError, data_names, evaluate

    try:
        mask = evaluate(style.fade, data.structure, data_names(data))
    except SelectionError as e:
        return None, str(e)
    return (mask, "") if mask.any() else (None, "")


def _split_faded(batch):
    """The solid and the faded part of a batch of spheres or cylinders."""
    if isinstance(batch, SphereBatch):
        faded = batch.colors[:, 3] < 1.0
        if not faded.any():
            return [batch]
        return [SphereBatch(batch.centers[m], batch.radii[m], batch.colors[m], batch.ids[m],
                            batch.role, faded=f)
                for m, f in ((~faded, False), (faded, True)) if m.any() or not f]  # fmt: skip
    alpha = np.minimum(batch.colors0[:, 3], batch.colors1[:, 3])
    faded = alpha < 1.0
    if not faded.any():
        return [batch]
    batch.colors0[:, 3] = batch.colors1[:, 3] = alpha  # one opacity for each piece
    return [CylinderBatch(batch.p0[m], batch.p1[m], batch.radii[m], batch.colors0[m],
                          batch.colors1[m], faded=f)
            for m, f in ((~faded, False), (faded, True)) if m.any()]  # fmt: skip


def _base_colors(data: DataCollection, style: Style) -> np.ndarray:
    numbers = np.asarray(data.structure.numbers)
    if style.color_by:
        from lumacryst.analysis.properties import values_of
        from lumacryst.visual.colormaps import colors_for

        values = values_of(data, style.color_by)
        if values is not None and len(values) == len(numbers):
            labels = structure_labels(data, style)
            if labels:
                from lumacryst.visual.structure_colors import colours_for

                return colours_for(values, labels, style.label_colors)
            return colors_for(values, style.color_map, style.color_range)
    return element_colors(numbers, style.color_scheme)


def structure_labels(data: DataCollection, style: Style) -> tuple[str, ...]:
    """The names of the kinds the atoms are coloured by, when the colouring is a
    structure identification drawn with the ``labels`` map; otherwise empty."""
    if not style.color_by or style.color_map != "labels":
        return ()
    named = (data.metadata or {}).get("structure_id", {}).get(style.color_by)
    return tuple(named.get("labels", ())) if named else ()


#: From this many atoms a structure that is not periodic is treated as a solid too
#: (a nanoparticle, a cut-out grain) and not as a molecule; see ``atom_radii``. The
#: window opens a structure space-filling from the same number, so that atoms behind
#: hide the background. It was 10,000 until a 5,000-atom bicrystal drawn as balls and
#: sticks could be seen through (owner, 21 Dec), then 2,000 until a 973-atom screw
#: dislocation showed the background through it (owner, 21 Dec evening, against
#: OVITO's picture of the same file): past a few hundred atoms the inside of a
#: ball-and-stick picture is a lattice of gaps, not something to read. The same
#: number stops starting magnetic moments being drawn as arrows on every atom.
SOLID_FROM_ATOMS = 500
#: How many atoms, around the middle of the structure, the neighbour distances are
#: measured on.
_TOUCH_SAMPLE = 4000
#: Which neighbour distance sets the size, in percent of the atoms sampled. In a
#: crystal all are equal. The *nearest* of an atom's neighbours is the shortest of
#: eight or twelve, so in a relaxed or thermal structure most of these distances are
#: shorter than the lattice's own; taking a high percentile brings the size back to
#: it, and the atoms inside the grains touch as they do in OVITO, while those in a
#: boundary overlap a little. (At 20, used until 14 Dec 2026, no two atoms of a
#: polycrystal touched.)
_TOUCH_PERCENTILE = 80.0


def touching_scale(structure) -> float | None:
    """The factor on the covalent radii at which nearest neighbours just touch.

    Van der Waals radii describe atoms that are *not* bonded. Between bonded
    neighbours they overlap by a third or more (tungsten: 2.1 A drawn, 1.37 A to the
    midpoint of a bond), so a metal drawn with them is a lump in which the atoms run
    into each other and a grain boundary cannot be read. Returns None when there is
    nothing to measure (fewer than two atoms)."""
    from scipy.spatial import cKDTree

    positions = np.asarray(structure.positions, dtype=float)
    numbers = np.asarray(structure.numbers)
    n = len(positions)
    if n == 0 or (n == 1 and not np.any(structure.pbc)):
        return None
    covalent = covalent_radius(numbers).astype(float)
    if n > _TOUCH_SAMPLE:
        # a ball of atoms round the middle; only its inner half is asked, so every
        # atom asked has all its neighbours in the ball
        from_middle = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
        ball = np.argpartition(from_middle, _TOUCH_SAMPLE)[:_TOUCH_SAMPLE]
        ball = ball[np.argsort(from_middle[ball])]
        points, kinds, ask = positions[ball], covalent[ball], _TOUCH_SAMPLE // 2
    else:
        # a small cell: the neighbours may be in the next cell
        cell = np.asarray(structure.cell, dtype=float).reshape(3, 3)
        pbc = np.asarray(structure.pbc, dtype=bool).reshape(3)
        shifts = np.array(
            [(i, j, k)
             for i in ((-1, 0, 1) if pbc[0] else (0,))
             for j in ((-1, 0, 1) if pbc[1] else (0,))
             for k in ((-1, 0, 1) if pbc[2] else (0,))], dtype=float,
        )  # fmt: skip
        shifts = shifts[np.argsort(np.abs(shifts).sum(axis=1), kind="stable")]  # (0,0,0) first
        points = (positions[None, :, :] + (shifts @ cell)[:, None, :]).reshape(-1, 3)
        kinds, ask = np.tile(covalent, len(shifts)), n
    if len(points) < 2:
        return None
    distance, index = cKDTree(points).query(points[:ask], k=2)
    apart, other = distance[:, 1], index[:, 1]
    reach = kinds[:ask] + kinds[other]
    fine = (apart > 1e-3) & (reach > 0)
    if not fine.any():
        return None
    return float(np.percentile(apart[fine] / reach[fine], _TOUCH_PERCENTILE))


#: He, Ne, Ar, Kr, Xe, Rn.
NOBLE_GASES = (2, 10, 18, 36, 54, 86)


def is_solid(structure) -> bool:
    """Whether space-filling means "atoms that touch" for this structure: a periodic
    one (a crystal, a slab, a wire) or a large one. A small structure without a
    repeating cell is a molecule or a cluster and keeps van der Waals radii."""
    if structure is None:
        return False
    return bool(np.any(structure.pbc)) or len(structure) >= SOLID_FROM_ATOMS


def atom_radii(numbers: np.ndarray, style: Style, structure=None) -> np.ndarray:
    """The radius each atom is drawn with.

    ``structure`` is the whole structure the atoms belong to (``numbers`` may be a
    few of them). Space-filling a solid needs it: see :func:`touching_scale`."""
    if style.mode == "space-filling":
        full = vdw_radius(numbers)
        scale = touching_scale(structure) if is_solid(structure) else None
        if scale is None:
            return full
        touching = np.minimum(full, scale * covalent_radius(numbers)).astype(np.float32)
        # Noble gases bond to nothing: their covalent radius (Ne 0.58 Å) is not their
        # size, so a Ne layer drawn from it looked full of holes. Their van der Waals
        # radius is the size at which they touch (solid Ne: 3.16 Å apart, 1.54 Å).
        noble = np.isin(np.asarray(numbers), NOBLE_GASES)
        touching[noble] = full[noble]
        return touching
    if style.mode == "stick":
        return np.full(len(numbers), style.bond_radius, dtype=np.float32)
    relative = style.atom_scale / DEFAULT_ATOM_SCALE  # the slider still has an effect
    if style.mode == "wireframe":  # vertices, not balls
        return np.full(len(numbers), WIREFRAME_ATOM * relative, dtype=np.float32)
    if style.mode == "polyhedral":  # out of the way of the polyhedra
        return POLYHEDRAL_ATOM * relative * covalent_radius(numbers)
    return style.atom_scale * covalent_radius(numbers) + 0.12


def preview_radii(numbers: np.ndarray, style: Style) -> np.ndarray:
    """Radii of atoms shown before they are placed (an adsorbate, an interstitial):
    ball-and-stick size whatever the style. Space-filling would draw the C and O of a
    CO as one lump on a site (owner, 21 Dec); a preview is to show where atoms go."""
    if style.mode in ("ball-and-stick", "polyhedral"):
        return atom_radii(numbers, style)
    return atom_radii(numbers, replace(style, mode="ball-and-stick",
                                       atom_scale=DEFAULT_ATOM_SCALE))  # fmt: skip


def cell_edges(cell: np.ndarray) -> np.ndarray:
    """(24, 3) endpoints of the 12 unit-cell edges."""
    a, b, c = cell
    corners = {(i, j, k): i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    segs = []
    for (i, j, k), p in corners.items():
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            q = (i + d[0], j + d[1], k + d[2])
            if q in corners:
                segs += [p, corners[q]]
    return np.array(segs, dtype=np.float32)


def _vector_field(data, style) -> tuple[VectorField, float | None, float] | None:
    """The vectors to draw on the atoms, with their scale and threshold (E07).

    "auto" keeps what the viewer always did — the magnetic moments, with their own
    scale and threshold — so a saved look still means what it meant.
    """
    from lumacryst.visual import vectors as vector_fields

    source = style.vector_source
    if source == "none":
        return None
    extra = style.vector_extra if isinstance(style.vector_extra, dict) else None
    if source == "auto":
        if not style.show_moments:
            return None
        s = data.structure
        if getattr(data, "magnetism", None) is None and s is not None and len(s) >= (
            SOLID_FROM_ATOMS
        ):  # fmt: skip
            # starting moments (ASE gives Fe, Co, Ni some) are not worth an arrow on
            # every atom of a large model; a run's moments still are, and View →
            # Vectors → Magnetic moments draws them anyway
            return None
        field = vector_fields.by_key(data, "moments")
        return (field, style.moment_scale, style.moment_threshold) if field is not None else None
    field = vector_fields.by_key(data, source, extra)
    if field is None:
        return None
    threshold = style.vector_threshold
    if field.centred and threshold <= 0:
        threshold = style.moment_threshold  # a moment of zero has no direction to draw
    return field, style.vector_scale, threshold


def background_top(style) -> tuple[float, float, float, float] | None:
    """The colour at the top of a gradient canvas, or None for a flat one (G12)."""
    mode = getattr(style, "background_top_mode", "none")
    if mode in ("none", ""):
        return None
    if mode == "custom":
        return tuple(float(x) for x in style.background_top_custom)
    if mode in BACKGROUNDS:
        return BACKGROUNDS[mode]
    return None


def _apply_materials(scene, style) -> None:
    """Dim the meshes a see-through material covers (G12).

    Only the alpha is touched here: the shape, the colour and the user's own opacity
    are theirs, and the path tracer does the real work of glass. A polyhedron made
    of glass is drawn in the viewport as the translucent thing it approximately is.
    """
    for mesh in scene.meshes:
        alpha = material_library.opacity_for(style.materials, mesh.role, mesh.color[3])
        if alpha != mesh.color[3]:
            mesh.color = (*mesh.color[:3], alpha)


def build_scene(
    data: DataCollection, style: Style | None = None, selection=None, markers=None,
    hidden=None, reference=None, picked=None, spotlight=None,
) -> RenderScene:  # fmt: skip
    """Build the scene.

    ``spotlight``: atom indices to make stand out, the others dimmed (the showcase).

    ``picked``: for selected atoms, {atom: [positions]} of the periodic images that
    are to carry the highlight (the others are drawn plain).

    ``selection``: atom indices to highlight. ``markers``: an extra SphereBatch
    (role "site") such as adsorption-site markers, drawn with the atoms. ``hidden``:
    atom indices not to draw (E11), with their bonds, labels and polyhedra.
    ``reference``: ``(structure, mode, align)`` to draw a second structure behind
    this one for comparison (E13) -- it is passed in rather than kept on the style,
    because a whole structure does not belong in something a recipe serialises.
    """
    style = style or Style()
    s = data.structure
    shading = shading_for(style)
    if (
        style.mode == "space-filling"
        and style.render_mode == "shaded"
        and s is not None
        and is_solid(s)
        and shading == shading_for(replace(style, materials=Style().materials))
    ):
        shading = solid_shading(shading)  # only while the atoms' material is the default
    scene = RenderScene(background=style.background, shading=shading,
                        materials=material_library.as_pairs(style.materials),
                        background_top=background_top(style))  # fmt: skip
    s = data.structure
    if s is None or len(s) == 0:
        return scene

    numbers = np.asarray(s.numbers)
    colors = atom_colors(data, style)
    radii = atom_radii(numbers, style, s)
    fixed = s.fixed
    if style.show_fixed and fixed.any():
        # fixed atoms are muted only in element colours: a colour that carries data
        # (a property, the identified structure, a colour rule) is shown as chosen
        muted = fixed & ~_coloured_by_data(data, style)
        colors[muted, :3] = (1 - FIXED_MIX) * colors[muted, :3] + FIXED_MIX * FIXED_COLOR
    if spotlight:
        lit = np.zeros(len(s), bool)
        lit[np.fromiter((i for i in spotlight if 0 <= i < len(s)), dtype=np.int64)] = True
        colors = colors.copy()
        colors[~lit, :3] *= SPOTLIGHT_DIM
        radii = radii.copy()
        radii[lit] *= SPOTLIGHT_SCALE
    faded, wrong = faded_atoms(data, style)
    if wrong:
        scene.warnings.append(f"Nothing is faded: {wrong}")
    if faded is not None:
        colors = colors.copy()
        colors[faded, 3] = float(np.clip(style.fade_opacity, 0.02, 1.0))
    bond_colors = colors
    plain_colors, plain_radii = colors, radii
    if selection:
        sel = np.fromiter((i for i in selection if 0 <= i < len(s)), dtype=np.int64)
        colors = colors.copy()
        colors[sel, :3] = (1 - SELECTION_MIX) * colors[sel, :3] + SELECTION_MIX * SELECTION_COLOR
        colors[sel, 3] = 1.0  # a selected atom is always seen
        radii = radii.copy()
        radii[sel] *= SELECTION_SCALE

    complete = style.complete_bonds
    if complete is None:
        complete = classify(s)[0] != "bulk"
    #: space-filling hides bonds inside the spheres; polyhedral replaces them with faces
    hides_bonds = style.mode == "space-filling" or (
        style.mode == "polyhedral" and _has_polyhedra(data, style)
    )
    draw_bonds = style.show_bonds and not hides_bonds and data.bonds is not None
    if style.mode == "polyhedral" and not hides_bonds:
        scene.warnings.append(
            "No coordination polyhedra here: showing bonds instead. "
            "Pick the central element under Polyhedra if the guess was wrong."
        )
    disp, dbonds = periodic_display(
        s,
        data.bonds if draw_bonds else None,
        boundary=style.boundary,
        repeat=style.repeat,
        complete_bonds=complete,
        range_lo=style.range_lo,
        range_hi=style.range_hi,
    )
    keep = np.ones(len(disp.atom), bool)
    if hidden:
        keep &= ~np.isin(disp.atom, np.fromiter(hidden, dtype=np.int64))
    cut = cut_plane.from_style(style)
    if cut is not None:
        keep &= cut_plane.keep(disp.positions, s.cell if s.has_cell else None, cut)
    if not keep.all():
        disp, dbonds = _without(disp, dbonds, keep)
    a = disp.atom
    drawn_colors, drawn_radii = colors[a], radii[a]
    if picked and selection:
        # An atom selected by a click is highlighted where it was clicked, not at
        # every periodic image of it (a corner atom is drawn at up to eight corners).
        for atom, points in picked.items():
            mine = np.flatnonzero(a == int(atom))
            if not len(mine) or not points:
                continue
            gaps = disp.positions[mine][:, None, :] - np.asarray(points, float)[None, :, :]
            away = np.min(np.linalg.norm(gaps, axis=2), axis=1)
            if away.min() > 0.05:
                continue  # the atom has moved since the click: light all of it
            other = mine[away > 0.05]
            drawn_colors[other] = plain_colors[int(atom)]
            drawn_radii[other] = plain_radii[int(atom)]
    pies = _occupancy_meshes(data, style, disp, radii, colors)
    if pies:
        scene.meshes.extend(pies)
        shown = ~np.isin(a, np.fromiter(sites_from(data.metadata), dtype=np.int64))
        scene.spheres.extend(_split_faded(
            SphereBatch(disp.positions[shown], drawn_radii[shown], drawn_colors[shown], a[shown])
        ))  # fmt: skip
    else:
        scene.spheres.extend(
            _split_faded(SphereBatch(disp.positions, drawn_radii, drawn_colors, a))
        )
    if markers is not None and len(markers):
        scene.spheres.append(markers)

    if draw_bonds and (len(dbonds.full) or len(dbonds.half)):
        if style.mode == "wireframe":
            scene.lines.extend(_wireframe_bonds(disp, dbonds, bond_colors, style))
        else:
            cylinders, hbonds = _bond_geometry(disp, dbonds, bond_colors, style)
            if cylinders is not None:
                scene.cylinders.extend(_split_faded(cylinders))
            if hbonds is not None:
                scene.lines.append(hbonds)

    chosen = _vector_field(data, style)
    if chosen is not None:
        field, scale, threshold = chosen
        shafts, heads = vector_arrows(disp.positions, a, field, radii,
                                      scale, threshold, style.vector_color)  # fmt: skip
        if shafts is not None:
            scene.cylinders.append(shafts)
            scene.meshes.extend(heads)

    if style.show_cell and s.has_cell:
        cell_color = style.cell_color or foreground_for(style.background)
        scene.lines.append(LineSegments(cell_edges(s.cell), color=cell_color))

    _decorations(scene, data, style, disp, atom_colors(data, style))

    if style.show_iso and data.volumetric is not None:
        scene.meshes.extend(_iso_meshes(data, style, scene.warnings))
    if style.show_cloud and data.volumetric is not None:
        from lumacryst.visual import volume_cloud

        try:
            scene.volumes.append(volume_cloud.cloud_of(data.volumetric, cloud_settings(style),
                                                       style.repeat))  # fmt: skip
        except volume_cloud.CloudError as e:
            scene.warnings.append(str(e))
    _add_ellipsoids(scene, data, style)
    _add_reference(scene, reference, style)
    _apply_materials(scene, style)

    if cut is not None and style.cut_show_plane and s.has_cell:
        scene.meshes.extend(_cut_plane_meshes(s.cell, style, cut))

    if style.slice_plane is not None and s.has_cell:
        scene.meshes.append(_plane_mesh(s.cell, style.slice_plane, style.slice_repeat))

    lo, hi = scene.extent()
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    scene.camera = CameraSpec(
        center=tuple(float(x) for x in center), radius=radius, projection=style.projection
    )
    if style.show_scale_bar:  # its length comes from the camera, so it waits for one
        scene.scale_bar = _scale_bar(scene.camera, style)
    return scene


def _without(disp, dbonds, keep: np.ndarray):
    """The displayed atoms ``keep`` selects, and the bonds between them (E11, E12)."""
    from lumacryst.visual.periodic import DisplayAtoms, DisplayBonds

    new_index = np.full(len(keep), -1)
    new_index[keep] = np.arange(int(keep.sum()))
    full, full_kind = dbonds.full, dbonds.kinds("full")
    if len(full):
        ok = keep[full[:, 0]] & keep[full[:, 1]]
        full, full_kind = new_index[full[ok]], full_kind[ok]
    half, half_end, half_kind = dbonds.half, dbonds.half_end, dbonds.kinds("half")
    if len(half):
        ok = keep[half]
        half, half_end, half_kind = new_index[half[ok]], half_end[ok], half_kind[ok]
    atoms = DisplayAtoms(disp.atom[keep], disp.offset[keep], disp.positions[keep],
                         disp.kind[keep])  # fmt: skip
    return atoms, DisplayBonds(full.reshape(-1, 2), half, half_end.reshape(-1, 3),
                               full_kind, half_kind)  # fmt: skip


def _legend(data: DataCollection, style: Style) -> Legend | None:
    """One row per element, in the colours the atoms are actually drawn in (E10).

    Colouring by a property paints atoms from a colour map instead of by element, and
    then an element key would be a lie, so none is made: the colour bar of the Colour
    dialog is what explains that view.
    """
    from lumacryst.visual.scene import Legend

    base = _base_legend(data, style)
    rules = rule_masks(data, style)
    if not rules:
        return base
    covered = np.zeros(len(data.structure), bool)
    entries = []
    for (expr, colour, label), mask, _error in rules:
        if mask is not None:
            covered |= mask
            entries.append((label or expr, mask, colour))
    rows = []
    # rows of the colouring underneath count only the atoms no rule took
    if base is not None:
        rows += _recount(base, data, style, ~covered)
    painted = np.zeros(len(data.structure), bool)
    later = []
    for label, mask, colour in reversed(entries):  # a later rule wins
        n = int((mask & ~painted).sum())
        painted |= mask
        if n:
            later.append((f"{label} ({n})", (*_hex_rgb(colour), 1.0)))
    rows += list(reversed(later))
    if not rows:
        return None
    return Legend(entries=tuple(rows), corner=style.legend_corner,
                  color=foreground_for(style.background))  # fmt: skip


def _recount(base, data: DataCollection, style: Style, left: np.ndarray) -> list:
    """The rows of the underlying legend, counting only the atoms in ``left``."""
    labels = structure_labels(data, style)
    rows = []
    if labels:
        from lumacryst.analysis.properties import values_of

        values = values_of(data, style.color_by)
        codes = np.nan_to_num(values).astype(int).clip(0)[left]
        counts = np.bincount(codes, minlength=len(labels))
        for (_text, colour), name in zip(base.entries, _row_names(base), strict=True):
            k = labels.index(name) if name in labels else None
            if k is not None and counts[k]:
                rows.append((f"{name} ({int(counts[k])})", colour))
        return rows
    if style.color_by:
        return rows
    from ase.data import chemical_symbols

    numbers = np.asarray(data.structure.numbers)[left]
    for (_text, colour), symbol in zip(base.entries, _row_names(base), strict=True):
        n = int((numbers == chemical_symbols.index(symbol)).sum())
        if n:
            rows.append((f"{symbol} ({n})", colour))
    return rows


def _row_names(base) -> list[str]:
    return [text.rsplit(" (", 1)[0] for text, _c in base.entries]


def _base_legend(data: DataCollection, style: Style):
    from lumacryst.visual.scene import Legend

    labels = structure_labels(data, style)
    if labels:
        # a structure identification: one row per kind that is present
        from lumacryst.analysis.properties import values_of
        from lumacryst.visual.structure_colors import colour_of

        values = values_of(data, style.color_by)
        if values is None:
            return None
        counts = np.bincount(np.nan_to_num(values).astype(int).clip(0), minlength=len(labels))
        entries = tuple(
            (f"{name} ({int(counts[k])})", colour_of(name, style.label_colors, k))
            for k, name in enumerate(labels) if counts[k]
        )  # fmt: skip
        return Legend(entries=entries, corner=style.legend_corner,
                      color=foreground_for(style.background))  # fmt: skip
    if style.color_by:
        return None
    s = data.structure
    if s is None or not len(s):
        return None
    numbers = np.asarray(s.numbers)
    present = sorted({int(z) for z in numbers})
    colors = element_colors(np.array(present), style.color_scheme)
    counts = {int(z): int((numbers == z).sum()) for z in present}
    from ase.data import chemical_symbols

    entries = tuple(
        (f"{chemical_symbols[z]} ({counts[z]})", tuple(float(c) for c in rgba))
        for z, rgba in zip(present, colors, strict=True)
    )
    return Legend(entries=entries, corner=style.legend_corner,
                  color=foreground_for(style.background))  # fmt: skip


#: Lengths a scale bar is allowed to be, in Å: a round number, as on a map.
BAR_STEPS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
#: The bar aims to be about this fraction of the width of the view.
BAR_SHARE = 0.25


def _scale_bar(camera, style: Style) -> ScaleBar | None:
    """A bar of a round length, about a quarter of the view wide (E10).

    The camera decides what a given length looks like on screen, so the length is
    chosen from the camera rather than fixed: the bar stays a sensible size as the
    user zooms, and always reads as a round number.
    """
    from lumacryst.visual.scene import ScaleBar

    if camera is None:
        return None
    across = 2.0 * float(getattr(camera, "radius", 0.0) or 0.0)
    if across <= 0:
        return None
    wanted = across * BAR_SHARE
    length = min(BAR_STEPS, key=lambda step: abs(np.log(step / wanted)))
    label = f"{length:g} Å" if length < 10 else f"{length / 10:g} nm"
    return ScaleBar(length=float(length), label=label, corner=style.scale_bar_corner,
                    color=foreground_for(style.background))  # fmt: skip


def _decorations(scene: RenderScene, data: DataCollection, style: Style, disp, colors) -> None:
    """Polyhedra, lattice planes, labels and the axis triad (E05, E06, E10)."""
    from lumacryst.visual.decorations import (
        LatticePlane,
        atom_labels,
        plane_meshes,
        polyhedra,
    )
    from lumacryst.visual.scene import LabelBatch

    s = data.structure
    wants_polyhedra = style.show_polyhedra or style.mode == "polyhedral"
    if wants_polyhedra and data.bonds is not None:
        meshes, edges = polyhedra(s, data.bonds, disp.atom, disp.positions, colors,
                                  style.polyhedra_centers, style.polyhedra_opacity,
                                  style.polyhedra_edges)  # fmt: skip
        scene.meshes.extend(meshes)
        if edges is not None:
            scene.lines.append(edges)
    if style.planes and s.has_cell:
        planes = [LatticePlane(tuple(int(x) for x in p[:3]), float(p[3])) for p in style.planes
                  if any(int(x) for x in p[:3])]  # fmt: skip
        meshes, outline = plane_meshes(s.cell, planes, style.repeat)
        scene.meshes.extend(meshes)
        if outline is not None:
            scene.lines.append(outline)
    if style.symmetry_kinds and s.has_cell:
        from lumacryst.visual.symmetry import symmetry_scene

        lines, meshes, spheres, why = symmetry_scene(s, style.symmetry_kinds, style.symmetry_tol)
        scene.lines.extend(lines)
        scene.meshes.extend(meshes)
        scene.spheres.extend(spheres)
        if why:
            scene.warnings.append(why)
    if style.show_labels:
        idx, texts = atom_labels(s, disp.atom, disp.kind, style.label_mode)
        if len(idx) > LABEL_LIMIT:
            scene.warnings.append(f"Labels are drawn for up to {LABEL_LIMIT:,} atoms at a time; "
                                  f"{len(idx):,} are shown here.")  # fmt: skip
        elif len(idx):
            scene.labels.append(LabelBatch(disp.positions[idx], texts,
                                           color=foreground_for(style.background),
                                           size=style.label_size))  # fmt: skip
    if style.show_legend:
        scene.legend = _legend(data, style)
    if style.show_axes:
        if s.has_cell and np.linalg.matrix_rank(s.cell) == 3:
            scene.axes = (np.asarray(s.cell, float), ("a", "b", "c"))
        else:
            scene.axes = (np.eye(3), ("x", "y", "z"))


def _has_polyhedra(data: DataCollection, style: Style) -> bool:
    """Whether polyhedral mode has anything to draw (E01).

    Three neighbours are the least that bounds a volume, so a molecule or a layer with
    fewer has no polyhedron and the mode would show an empty canvas. Asked before the
    bonds are built, so the view can fall back to them.
    """
    if data.bonds is None or len(data.bonds) == 0:
        return False
    from lumacryst.visual.decorations import auto_centers

    centres = tuple(style.polyhedra_centers) or auto_centers(data.structure, data.bonds)
    if not centres:
        return False
    symbols = np.asarray(data.structure.symbols)
    counts = np.zeros(len(symbols), dtype=np.int32)
    for a, b in data.bonds.pairs:
        counts[a] += 1
        counts[b] += 1
    return bool((np.isin(symbols, centres) & (counts >= 3)).any())


def _wireframe_bonds(disp, dbonds, colors, style) -> list[LineSegments]:
    """Bonds as screen-width lines, each half in its own atom's colour (E01).

    A line batch carries one colour, so the segments are grouped by colour: elements
    are few, so this is a handful of batches however large the cell is. Lines cost
    almost nothing to draw, which is the point of the mode — a cell with too many
    atoms for cylinders is still readable as a wireframe. Hydrogen bonds stay dashed,
    as they are in the other styles.
    """
    pos, atom = disp.positions, disp.atom
    full, half = dbonds.full, dbonds.half
    full_kind, half_kind = dbonds.kinds("full"), dbonds.kinds("half")
    batches: list[LineSegments] = []
    width = WIREFRAME_WIDTH * max(style.bond_radius / 0.12, 0.6)

    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    tints: list[np.ndarray] = []
    if len(full):
        covalent = full_kind == 0
        i, j = full[covalent, 0], full[covalent, 1]
        middle = 0.5 * (pos[i] + pos[j])
        starts += [pos[i], pos[j]]
        ends += [middle, middle]
        tints += [colors[atom[i]], colors[atom[j]]]
    if len(half):
        covalent = half_kind == 0
        k = half[covalent]
        starts.append(pos[k])
        ends.append(dbonds.half_end[covalent])
        tints.append(colors[atom[k]])
    if starts:
        batches += _lines_by_color(np.concatenate(starts), np.concatenate(ends),
                                   np.concatenate(tints), width)  # fmt: skip

    if len(full):  # hydrogen bonds: dashed, in one colour, as elsewhere (E04)
        bridge = full_kind == 1
        if bridge.any():
            i, j = full[bridge, 0], full[bridge, 1]
            points = np.empty((int(bridge.sum()) * 2, 3), dtype=np.float32)
            points[0::2], points[1::2] = pos[i], pos[j]
            batches.append(LineSegments(points, color=HYDROGEN_BOND_COLOR, width=1.2, dashed=True))
    return batches


def _lines_by_color(a: np.ndarray, b: np.ndarray, colour: np.ndarray,
                    width: float) -> list[LineSegments]:  # fmt: skip
    """Segments a→b grouped into one batch per distinct colour."""
    batches: list[LineSegments] = []
    keys = np.round(np.asarray(colour)[:, :4] * 255.0).astype(np.int16)
    for key in np.unique(keys, axis=0):
        same = np.all(keys == key, axis=1)
        points = np.empty((int(same.sum()) * 2, 3), dtype=np.float32)
        points[0::2], points[1::2] = a[same], b[same]
        tint = tuple(float(c) / 255.0 for c in key)
        batches.append(LineSegments(points, color=tint, width=width))
    return batches


def _bond_geometry(disp, dbonds, colors, style):
    """Two-colour cylinders for covalent bonds and dashed lines for hydrogen bonds
    (E04); half-bonds towards images that are not drawn (only when boundary atoms are
    off, as in VESTA)."""
    pos, atom = disp.positions, disp.atom
    full_kind, half_kind = dbonds.kinds("full"), dbonds.kinds("half")
    i, j = dbonds.full[:, 0], dbonds.full[:, 1]
    cov = full_kind == 0
    p0, p1 = [pos[i[cov]]], [pos[j[cov]]]
    c0, c1 = [colors[atom[i[cov]]]], [colors[atom[j[cov]]]]
    hydrogen = [np.stack([pos[i[~cov]], pos[j[~cov]]], axis=1).reshape(-1, 3)]
    if not style.boundary and len(dbonds.half):
        h, hc = dbonds.half, half_kind == 0
        p0.append(pos[h[hc]])
        p1.append(dbonds.half_end[hc])
        c0.append(colors[atom[h[hc]]])
        c1.append(colors[atom[h[hc]]])
        hydrogen.append(np.stack([pos[h[~hc]], dbonds.half_end[~hc]], axis=1).reshape(-1, 3))
    p0a, p1a = np.concatenate(p0), np.concatenate(p1)
    cylinders = None
    if len(p0a):
        r = np.full(len(p0a), style.bond_radius, dtype=np.float32)
        cylinders = CylinderBatch(p0a, p1a, r, np.concatenate(c0), np.concatenate(c1))
    segments = np.concatenate(hydrogen)
    lines = None
    if len(segments):
        lines = LineSegments(segments.astype(np.float32), color=HYDROGEN_BOND_COLOR,
                             width=2.0, dashed=True)  # fmt: skip
    return cylinders, lines


def _iso_meshes(data: DataCollection, style: Style,
                warnings: list[str] | None = None) -> list[MeshBatch]:  # fmt: skip
    """Isosurfaces in the home cell, copied to every repeated cell. When scikit-image
    cannot run in this installation the surfaces are skipped and the reason is added to
    ``warnings``: the structure and the grid themselves are fine."""
    grid = data.volumetric
    try:
        surfaces = cached_isosurfaces(grid, style.iso, style.iso_full_resolution)
    except IsosurfaceUnavailable as e:
        log.warning("%s", str(e).splitlines()[0])
        if warnings is not None:
            warnings.append(str(e))
        return []
    shifts = [np.zeros(3)]
    if grid.periodic:
        ra, rb, rc = (max(1, int(r)) for r in style.repeat)
        shifts = [np.array([i, j, k], float) @ grid.cell
                  for i in range(ra) for j in range(rb) for k in range(rc)]  # fmt: skip
    painted = getattr(style.iso, "color_by", None)
    out = []
    for mesh, rgba in surfaces:
        verts = np.concatenate([mesh.vertices + sh for sh in shifts])
        n = len(mesh.vertices)
        faces = np.concatenate([mesh.faces + n * i for i in range(len(shifts))])
        normals = np.tile(mesh.normals, (len(shifts), 1))
        colors = None
        if painted and painted in grid.channels:
            # F06: the surface of one field, painted with the value of another.
            # Sampled on the home-cell vertices and tiled, so a repeated cell costs
            # nothing extra and every copy is coloured identically.
            from lumacryst.visual.isosurface import paint

            home, _range = paint(
                mesh, grid, painted,
                colormap=getattr(style.iso, "color_map", "viridis"),
                low=getattr(style.iso, "color_low", None),
                high=getattr(style.iso, "color_high", None),
                opacity=float(rgba[3]),
            )  # fmt: skip
            colors = np.tile(home, (len(shifts), 1))
        out.append(MeshBatch(verts, faces, normals, rgba, vertex_colors=colors))
    return out


PLANE_COLOR = (0.42, 0.5, 0.68, 0.38)
CUT_PLANE_COLOR = (0.75, 0.55, 0.2, 0.25)


def _cut_plane_meshes(cell, style, cut) -> list[MeshBatch]:
    """The cutting plane (and the far face of a slab) drawn translucently."""
    from lumacryst.visual.decorations import LatticePlane, plane_meshes

    offsets = [cut.offset] + ([cut.offset + cut.thickness] if cut.thickness > 0 else [])
    planes = [LatticePlane(tuple(cut.normal), d) for d in offsets]
    meshes, _outline = plane_meshes(cell, planes, style.repeat)
    return [MeshBatch(m.vertices, m.faces, m.normals, CUT_PLANE_COLOR, role="cut-plane")
            for m in meshes]  # fmt: skip


def _plane_mesh(cell, plane, repeat) -> MeshBatch:
    """The slicing plane over its 2D cell(s), as two triangles."""
    from lumacryst.analysis.slices import plane_frame, plane_quad

    corners = plane_quad(cell, plane, repeat)
    normal = plane_frame(cell, plane)[3]
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return MeshBatch(corners, faces, np.tile(normal, (4, 1)), PLANE_COLOR, role="plane")


def _add_reference(scene: RenderScene, reference, style: Style) -> None:
    """Draw a second structure behind this one, for comparison (E13).

    Faded and shrunken, and never pickable: it is there to be looked at, not worked
    on, and a click should always land on the structure that is actually open.
    """
    if reference is None:
        return
    from lumacryst.visual.overlay import OverlayError, place, reference_batch

    other, mode, align = reference
    if other is None or scene.spheres is None:
        return
    try:
        positions, _report = place(_ReferenceHost(scene), other, mode=mode, align=align)
    except OverlayError as e:
        scene.warnings.append(str(e))
        return
    scene.spheres.append(reference_batch(other, positions, style.color_scheme, style.atom_scale))


class _ReferenceHost:
    """The positions already in the scene, as something :func:`place` can measure."""

    def __init__(self, scene: RenderScene):
        import numpy as _np

        batches = [b.centers for b in scene.spheres if getattr(b, "role", "atom") == "atom"]
        self.positions = _np.concatenate(batches) if batches else _np.zeros((0, 3))


def _add_ellipsoids(scene: RenderScene, data: DataCollection, style: Style) -> None:
    """Displacement ellipsoids from a refined CIF (E08), in place of the spheres.

    In place of, not as well as: a sphere inside its own ellipsoid is just a muddle.
    The atoms are left out of the scene only when there are ellipsoids to replace
    them, so a file without displacement parameters is unaffected.
    """
    if not style.show_ellipsoids:
        return
    raw = (data.metadata or {}).get("adps")
    if not raw or data.structure is None:
        return
    import numpy as _np

    from lumacryst.analysis.adp import Adps
    from lumacryst.visual.ellipsoids import meshes as ellipsoid_meshes

    adps = Adps(
        tensors=_np.asarray(raw.get("tensors", []), float),
        anisotropic=_np.asarray(raw.get("anisotropic", []), bool),
        labels=tuple(raw.get("labels", ())),
    )
    if len(adps) == 0:
        return
    try:
        built = ellipsoid_meshes(
            data.structure, adps, probability=style.ellipsoid_probability,
            scheme=style.color_scheme,
        )  # fmt: skip
    except Exception as e:
        scene.warnings.append(f"the displacement ellipsoids could not be drawn: {e}")
        return
    if not built:
        return
    scene.spheres[:] = [b for b in scene.spheres if getattr(b, "role", "atom") != "atom"]
    scene.meshes.extend(built)
