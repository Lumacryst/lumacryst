"""Vectors drawn on atoms (E07): forces, velocities, displacements, moments.

A vector field is a per-atom (N, 3) array with a name and a unit. Fields come from
what the file brought with it — the forces of a relaxation step, the velocities or
momenta of an MD frame, any other three-component array an extended-XYZ file carries —
from the magnetic moments of a run, or from a calculation such as the displacement
from a reference frame (M04).

Each arrow is a cylinder shaft and a cone head. A moment is drawn *through* its atom,
as VESTA draws it; a force or a displacement starts at the atom and points away, which
is what makes a relaxation or a vibration readable. Lengths are proportional, and the
default scale makes the longest arrow a fixed size on screen, so a field in eV/Å and
one in Å both arrive looking sensible.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as _field

import numpy as np

from lumacryst.visual.scene import CylinderBatch, MeshBatch

#: Radius of an arrow's shaft and the base of its head (Å).
SHAFT = 0.07
HEAD = 0.18
#: How far the longest moment arrow reaches beyond its atom, on each side (Å).
OUTSIDE = 0.7
#: How long the longest arrow is when it starts at its atom (Å).
REACH = 2.5

NEUTRAL = np.array([0.45, 0.45, 0.45, 1.0], dtype=np.float32)
#: Okabe–Ito vermillion: a colour that reads against both canvases.
DEFAULT_COLOR = (0.84, 0.37, 0.0, 1.0)

#: Per-atom arrays worth offering as vectors: name → (label, unit, through the atom).
KNOWN: dict[str, tuple[str, str, bool]] = {
    "forces": ("Forces", "eV/Å", False),
    "velocities": ("Velocities", "Å/fs", False),
    "momenta": ("Momenta", "u·Å/fs", False),
    "displacements": ("Displacements", "Å", False),
    "initial_magmoms": ("Initial moments", "μB", True),
    "magmoms": ("Moments", "μB", True),
}
#: Arrays that are per-atom vectors in shape only, and are never offered.
NOT_VECTORS = ("positions", "scaled_positions")


@dataclass(frozen=True)
class VectorField:
    """One per-atom vector field, ready to draw."""

    key: str
    label: str
    vectors: np.ndarray
    unit: str = ""
    #: True to draw the arrow through its atom (a moment), False to start at it.
    centred: bool = False
    #: "fixed" (one colour), "updown" (moments: along or against +z).
    coloring: str = "fixed"
    meta: dict = _field(default_factory=dict)

    @property
    def sizes(self) -> np.ndarray:
        return np.linalg.norm(self.vectors, axis=1)

    def describe(self) -> str:
        """e.g. "Forces (eV/Å), largest 1.84"."""
        largest = float(self.sizes.max(initial=0.0))
        unit = f" {self.unit}" if self.unit else ""
        return f"{self.label}{f' ({self.unit})' if self.unit else ''}, largest {largest:.4g}{unit}"


#: Names whose per-atom numbers are moments along the collinear axis (+z), not
#: three-component vectors: VASP's collinear moments arrive as one number per atom.
COLLINEAR = ("initial_magmoms", "magmoms", "magmom", "moments")


def _vector_array(values, name: str = "") -> np.ndarray | None:
    """``values`` as an (N, 3) float array, or None if they are not vectors.

    A structure can carry per-atom text — pymatgen's slabs label every site with its
    Wyckoff letter — so this has to survive being handed anything.
    """
    try:
        array = np.asarray(values, dtype=float)
    except (ValueError, TypeError):
        return None
    if array.ndim == 1 and name in COLLINEAR:  # a collinear moment points along +z
        array = np.column_stack([np.zeros_like(array), np.zeros_like(array), array])
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        return None
    return array


def fields(data, extra: dict[str, np.ndarray] | None = None) -> list[VectorField]:
    """Every vector field this data offers, in the order to show them.

    ``extra`` adds fields worked out elsewhere (the displacements of M04), which win
    over an array of the same name.
    """
    structure = data.structure if hasattr(data, "structure") else data
    found: list[VectorField] = []
    seen: set[str] = set()

    for key, values in (extra or {}).items():
        array = _vector_array(values, key)
        if array is None or len(array) != len(structure):
            continue
        label, unit, centred = KNOWN.get(key, (key.replace("_", " ").capitalize(), "", False))
        found.append(VectorField(key, label, array, unit, centred))
        seen.add(key)

    moments = _moment_field(data) if hasattr(data, "structure") else None
    if moments is not None and moments.key not in seen:
        found.append(moments)
        seen.add(moments.key)

    names = list(structure.property_names)
    ordered = [n for n in KNOWN if n in names] + [n for n in names if n not in KNOWN]
    for name in ordered:
        if name in seen or name in NOT_VECTORS:
            continue
        array = _vector_array(structure.get_property(name), name)
        if array is None or len(array) != len(structure):
            continue
        label, unit, centred = KNOWN.get(name, (name.replace("_", " ").capitalize(), "", False))
        coloring = "updown" if name in COLLINEAR else "fixed"
        found.append(VectorField(name, label, array, unit, centred, coloring,
                                 {"collinear": True} if coloring == "updown" else {}))  # fmt: skip
        seen.add(name)

    velocities = _velocity_field(structure, seen)
    if velocities is not None:
        found.append(velocities)
    return found


def _moment_field(data) -> VectorField | None:
    """Magnetic moments of a run, or the structure's initial moments. Needs the whole
    data collection, because a run's moments are read from its output, not its atoms."""
    from lumacryst.visual.moments import display_moments

    shown = display_moments(data)
    if shown is None:
        return None
    vectors, collinear = shown
    array = _vector_array(vectors, "moments")
    if array is None:
        return None
    return VectorField("moments", "Magnetic moments", array, "μB", centred=True,
                       coloring="updown", meta={"collinear": bool(collinear)})  # fmt: skip


def _velocity_field(structure, seen: set[str]) -> VectorField | None:
    """Velocities from the momenta a frame carries, when it has no velocities of
    its own: an MD file usually stores one or the other."""
    if "velocities" in seen or "momenta" not in seen:
        return None
    momenta = _vector_array(structure.get_property("momenta"))
    if momenta is None:
        return None
    masses = structure.to_ase().get_masses()
    if not np.all(masses > 0):
        return None
    label, unit, _c = KNOWN["velocities"]
    return VectorField("velocities", label, momenta / masses[:, None], unit)


def by_key(data, key: str, extra: dict[str, np.ndarray] | None = None) -> VectorField | None:
    """One field by name, or None when this data does not have it."""
    if key == "moments" and not (extra and "moments" in extra):
        return _moment_field(data) if hasattr(data, "structure") else None
    for found in fields(data, extra):
        if found.key == key:
            return found
    return None


def auto_scale(sizes: np.ndarray, radii: np.ndarray, threshold: float, centred: bool) -> float:
    """A scale that makes the longest arrow a readable size, in units per Å.

    A moment reaches :data:`OUTSIDE` beyond its atom on each side, as before; an
    arrow that starts at its atom is :data:`REACH` long.
    """
    if len(sizes) == 0 or sizes.max(initial=0.0) < max(threshold, 1e-12):
        return 0.0
    k = int(np.argmax(sizes))
    if centred:
        return (2 * (radii[k] + OUTSIDE)) / sizes[k]
    return REACH / sizes[k]


def arrows(positions: np.ndarray, atom: np.ndarray, field: VectorField, radii: np.ndarray,
           scale: float | None = None, threshold: float = 0.0,
           color: tuple[float, float, float, float] | None = None,
           ) -> tuple[CylinderBatch | None, list[MeshBatch]]:  # fmt: skip
    """Shafts and heads for the displayed atoms.

    ``atom`` is the index of each drawn instance into the field, so a repeated cell
    gets the same arrows as the home cell.
    """
    sizes = field.sizes
    if scale is None:
        scale = auto_scale(sizes, radii, threshold, field.centred)
    vectors = field.vectors[atom]
    size = np.linalg.norm(vectors, axis=1)
    keep = size > max(threshold, 1e-12)
    if not keep.any() or scale <= 0:
        return None, []
    pos, vectors, size = positions[keep], vectors[keep], size[keep]
    direction = vectors / size[:, None]
    length = scale * size
    head = np.clip(0.3 * length, 0.12, 0.5)
    if field.centred:
        tail = pos - direction * (length / 2)[:, None]
        tip = pos + direction * (length / 2)[:, None]
    else:
        tail = pos
        tip = pos + direction * length[:, None]
    base = tip - direction * head[:, None]
    colors = _colors(direction, field, color)
    shafts = CylinderBatch(tail, base, np.full(len(pos), SHAFT), colors, colors)
    meshes = []
    for rgba in np.unique(colors, axis=0):
        chosen = np.all(colors == rgba, axis=1)
        verts, faces, normals = cones(base[chosen], direction[chosen], head[chosen], HEAD)
        meshes.append(MeshBatch(verts, faces, normals, tuple(float(x) for x in rgba),
                                role="arrow"))  # fmt: skip
    return shafts, meshes


def _colors(direction: np.ndarray, field: VectorField, color) -> np.ndarray:
    if field.coloring == "updown":
        from lumacryst.visual.moments import moment_colors

        return moment_colors(direction, bool(field.meta.get("collinear", True)))
    rgba = np.asarray(color if color is not None else DEFAULT_COLOR, dtype=np.float32)
    return np.repeat(rgba[None, :], len(direction), axis=0)


def cones(base: np.ndarray, axis: np.ndarray, height: np.ndarray, radius: float, n: int = 18):
    """Closed cones (side + base disc) standing on ``base`` along unit ``axis``."""
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(axis, u)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radial = (np.cos(phi)[None, :, None] * u[:, None, :]
              + np.sin(phi)[None, :, None] * v[:, None, :])  # (C, n, 3)  # fmt: skip
    ring = base[:, None, :] + radius * radial
    apex = base + axis * height[:, None]
    # side normals: perpendicular to the slant, pointing out
    side_n = height[:, None, None] * radial + radius * axis[:, None, :]
    side_n /= np.linalg.norm(side_n, axis=2, keepdims=True)
    # Every cone has the same layout of 3n + 1 vertices -- the ring, one apex per
    # segment (carrying that segment's normal), the ring again and the disc's centre
    # -- so all of them are built at once. A loop over the cones cost seconds for
    # the moments of a hundred thousand atoms.
    count = len(base)
    nxt = (np.arange(n) + 1) % n
    mid_n = side_n + side_n[:, nxt, :]
    mid_n /= np.linalg.norm(mid_n, axis=2, keepdims=True)
    verts = np.concatenate(
        [ring, np.repeat(apex[:, None, :], n, axis=1), ring, base[:, None, :]], axis=1
    )
    normals = np.concatenate([side_n, mid_n, np.repeat(-axis[:, None, :], n + 1, axis=1)], axis=1)
    f_side = np.column_stack([np.arange(n), nxt, n + np.arange(n)])
    f_base = np.column_stack([np.full(n, n), nxt, np.arange(n)]) + 2 * n  # faces -axis
    one = np.vstack([f_side, f_base])
    faces = one[None, :, :] + (np.arange(count) * (3 * n + 1))[:, None, None]
    return verts.reshape(-1, 3), faces.reshape(-1, 3), normals.reshape(-1, 3)
