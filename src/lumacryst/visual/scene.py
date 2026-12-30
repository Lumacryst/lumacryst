"""Backend-neutral scene description (architecture §6.1).

Every render backend (real-time, path tracer, exporters) consumes the same
RenderScene, so a figure framed in the viewport is identical everywhere.
Colours are sRGB in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


def _f32(a, shape_tail: tuple[int, ...]) -> np.ndarray:
    arr = np.ascontiguousarray(a, dtype=np.float32)
    if arr.shape[1:] != shape_tail:
        raise ValueError(f"expected shape (N, {shape_tail}), got {arr.shape}")
    return arr


#: Most atom labels drawn at once: each is a text object of its own, turned to face
#: the camera on every frame. 33,696 of them held the window up for minutes.
LABEL_LIMIT = 1000


@dataclass
class SphereBatch:
    centers: np.ndarray  # (N, 3)
    radii: np.ndarray  # (N,)
    colors: np.ndarray  # (N, 4) sRGBA
    ids: np.ndarray  # (N,) index reported when picked (atom index, site index, ...)
    role: str = "atom"  # what the spheres represent: "atom" or "site"
    #: Drawn as a veil over what is behind them, with the opacity in ``colors`` (E19).
    faded: bool = False

    def __post_init__(self):
        self.centers = _f32(self.centers, (3,))
        self.radii = np.ascontiguousarray(self.radii, dtype=np.float32).reshape(-1)
        self.colors = _f32(self.colors, (4,))
        self.ids = np.ascontiguousarray(self.ids, dtype=np.int64).reshape(-1)
        n = len(self.centers)
        if not (len(self.radii) == len(self.colors) == len(self.ids) == n):
            raise ValueError("SphereBatch arrays must have the same length")

    def __len__(self) -> int:
        return len(self.centers)


@dataclass
class CylinderBatch:
    """Cylinders from ``p0`` to ``p1``; first half coloured ``colors0``, second ``colors1``."""

    p0: np.ndarray  # (M, 3)
    p1: np.ndarray  # (M, 3)
    radii: np.ndarray  # (M,)
    colors0: np.ndarray  # (M, 4)
    colors1: np.ndarray  # (M, 4)
    faded: bool = False  # see SphereBatch.faded

    def __post_init__(self):
        self.p0 = _f32(self.p0, (3,))
        self.p1 = _f32(self.p1, (3,))
        self.radii = np.ascontiguousarray(self.radii, dtype=np.float32).reshape(-1)
        self.colors0 = _f32(self.colors0, (4,))
        self.colors1 = _f32(self.colors1, (4,))
        m = len(self.p0)
        if not (len(self.p1) == len(self.radii) == len(self.colors0) == len(self.colors1) == m):
            raise ValueError("CylinderBatch arrays must have the same length")

    def __len__(self) -> int:
        return len(self.p0)


@dataclass
class LineSegments:
    points: np.ndarray  # (2K, 3): consecutive pairs are segments
    color: tuple[float, float, float, float] = (0.15, 0.15, 0.15, 1.0)
    width: float = 1.5  # screen pixels
    dashed: bool = False
    #: Drawn over everything (measurements); the path tracer leaves such overlays out.
    on_top: bool = False

    def __post_init__(self):
        self.points = _f32(self.points, (3,))


@dataclass
class LabelBatch:
    """Text at points (atom labels). Drawn facing the viewer and over everything in the
    real-time view and image export; the path tracer leaves labels out."""

    positions: np.ndarray  # (N, 3)
    texts: list[str]
    color: tuple[float, float, float, float] = (0.1, 0.1, 0.12, 1.0)
    size: float = 0.5  # Å (labels scale with zoom, as the atoms do)

    def __post_init__(self):
        self.positions = _f32(self.positions, (3,))
        if len(self.texts) != len(self.positions):
            raise ValueError("one text per label position")

    def __len__(self) -> int:
        return len(self.texts)


@dataclass
class MeshBatch:
    """A triangle mesh (isosurfaces, later polyhedra and Wulff shapes)."""

    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3) int
    normals: np.ndarray  # (N, 3) unit
    color: tuple[float, float, float, float]  # sRGB + opacity
    role: str = "isosurface"
    #: Optional (N, 4) sRGBA, one per vertex: an isosurface painted with a second
    #: field (F06). When it is None the flat ``color`` is used, which is every
    #: other mesh. A backend that cannot do per-vertex colour falls back to the
    #: flat one rather than refusing to draw.
    vertex_colors: np.ndarray | None = None

    def __post_init__(self):
        self.vertices = _f32(self.vertices, (3,))
        self.normals = _f32(self.normals, (3,))
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)
        if len(self.normals) != len(self.vertices):
            raise ValueError("MeshBatch needs one normal per vertex")
        if self.vertex_colors is not None:
            self.vertex_colors = _f32(self.vertex_colors, (4,))
            if len(self.vertex_colors) != len(self.vertices):
                raise ValueError("MeshBatch needs one colour per vertex, or none")

    def __len__(self) -> int:
        return len(self.faces)


@dataclass
class VolumeCloud:
    """A field drawn as a cloud (F07): direct volume rendering.

    ``values`` are the field scaled to 0…1 on a grid that includes both faces of the
    box that ``cell`` spans from ``origin``. ``table`` is the transfer function, 256
    sRGBA rows: the colour of a value and its opacity over one voxel's length.
    ``shifts`` are where the copies of the box go (the repeated cells).
    """

    values: np.ndarray  # (nx, ny, nz) in 0…1
    cell: np.ndarray  # (3, 3): rows span the box
    origin: np.ndarray  # (3,)
    table: np.ndarray  # (256, 4)
    shifts: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))

    def __post_init__(self):
        self.values = np.ascontiguousarray(self.values, dtype=np.float32)
        if self.values.ndim != 3 or min(self.values.shape) < 2:
            raise ValueError("a cloud needs a 3D grid with at least two points each way")
        self.cell = np.asarray(self.cell, float).reshape(3, 3)
        self.origin = np.asarray(self.origin, float).reshape(3)
        self.table = _f32(self.table, (4,))
        self.shifts = np.asarray(self.shifts, float).reshape(-1, 3)


@dataclass
class CameraSpec:
    """Where to look from. ``view_dir`` points from the camera towards the scene."""

    center: tuple[float, float, float]
    radius: float  # radius of a sphere containing everything worth seeing
    view_dir: tuple[float, float, float] = (-0.35, 0.85, -0.4)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    projection: str = "perspective"  # or "orthographic"
    fov: float = 30.0  # degrees, perspective only


@dataclass(frozen=True)
class ViewCamera:
    """A concrete camera (where it is, where it looks), shared by all backends.

    Exactly one of ``fov_y`` (perspective, degrees, vertical) or ``ortho_height``
    (orthographic, visible height in Å) is set.
    """

    eye: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_y: float | None = None
    ortho_height: float | None = None

    @property
    def orthographic(self) -> bool:
        return self.fov_y is None


@dataclass(frozen=True)
class Shading:
    """How the atoms and bonds are lit (G13).

    ``bands`` greater than zero steps the shading into that many flat levels and
    ``outline`` draws a dark rim at each silhouette, which together give the line-art
    look that prints well in one colour. ``frontal`` swings the key light from the
    upper left (0) to nearly beside the camera (1): an even face on every atom.
    """

    ambient: float = 0.28
    diffuse: float = 0.78
    specular: float = 0.35
    shininess: float = 48.0
    edge_darkening: float = 0.35
    bands: int = 0
    outline: float = 0.0  # 0 = none; otherwise how wide the rim is (0-1)
    outline_color: tuple[float, float, float] = (0.1, 0.1, 0.12)
    frontal: float = 0.0


@dataclass
class Legend:
    """Which element is which colour (E10), drawn in a corner of the view.

    ``entries`` are (label, sRGBA) in the order they should be listed. The visual
    layer decides the order and the wording; a backend only draws them.
    """

    entries: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()
    #: Which corner: "top-left", "top-right", "bottom-left", "bottom-right".
    corner: str = "top-right"
    #: Text height in screen pixels.
    size: float = 13.0
    color: tuple[float, float, float, float] = (0.1, 0.1, 0.1, 1.0)

    def __len__(self) -> int:
        return len(self.entries)


@dataclass
class ScaleBar:
    """How long something is on screen (E10): a bar of ``length`` Å, with its label.

    The length is chosen by the visual layer from the camera, so it is a round number
    of ångströms (or nanometres for a large cell) rather than whatever the width of
    the window happens to be.
    """

    length: float = 10.0
    label: str = "10 Å"
    corner: str = "bottom-right"
    size: float = 13.0
    color: tuple[float, float, float, float] = (0.1, 0.1, 0.1, 1.0)
    #: Thickness of the bar in screen pixels.
    thickness: float = 3.0


@dataclass
class RenderScene:
    spheres: list[SphereBatch] = field(default_factory=list)
    cylinders: list[CylinderBatch] = field(default_factory=list)
    lines: list[LineSegments] = field(default_factory=list)
    meshes: list[MeshBatch] = field(default_factory=list)
    labels: list[LabelBatch] = field(default_factory=list)
    #: Fields drawn as clouds (F07). The real-time view and image export draw them;
    #: the path tracer and the vector and 3D-model exports leave them out.
    volumes: list[VolumeCloud] = field(default_factory=list)
    background: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    #: The colour at the top of the canvas when the background is a gradient (G12);
    #: None for a flat one. ``background`` is then the colour at the bottom.
    background_top: tuple[float, float, float, float] | None = None
    shading: Shading = field(default_factory=Shading)
    #: Material of each surface (G12), as (surface, material) pairs; see
    #: :mod:`lumacryst.visual.materials`.
    materials: tuple[tuple[str, str], ...] = ()
    camera: CameraSpec | None = None
    #: Direction of the axis triad drawn in a corner of the view (E10): rows a, b, c
    #: (or x, y, z), with their names; None = no triad.
    axes: tuple[np.ndarray, tuple[str, str, str]] | None = None
    #: Element key drawn in a corner (E10); None = none.
    legend: Legend | None = None
    #: Scale bar drawn in a corner (E10); None = none.
    scale_bar: ScaleBar | None = None
    #: Things the viewer should be told about this scene, such as a part that could
    #: not be drawn. The structure itself is always complete.
    warnings: list[str] = field(default_factory=list)

    @property
    def n_spheres(self) -> int:
        return sum(len(b) for b in self.spheres)

    @property
    def n_cylinders(self) -> int:
        return sum(len(b) for b in self.cylinders)

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        pts = [b.centers - b.radii[:, None] for b in self.spheres]
        pts += [b.centers + b.radii[:, None] for b in self.spheres]
        pts += [ls.points for ls in self.lines]
        pts += [b.p0 for b in self.cylinders] + [b.p1 for b in self.cylinders]
        pts += [m.vertices for m in self.meshes]
        for cloud in self.volumes:  # the corners of every copy of a cloud's box
            corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
            box = cloud.origin + corners @ cloud.cell
            pts += [box + shift for shift in cloud.shifts]
        pts = [p for p in pts if len(p)]
        if not pts:
            return None
        allp = np.concatenate(pts)
        return allp.min(axis=0), allp.max(axis=0)

    def extent(self) -> tuple[np.ndarray, np.ndarray]:
        """The bounds, or a small box at the origin when nothing is drawn (every
        atom hidden with the cell and bonds off): a view still needs a camera."""
        return self.bounds() or (np.full(3, -1.0), np.full(3, 1.0))


def unveil(scene: RenderScene) -> tuple[float, RenderScene, RenderScene] | None:
    """(opacity, the scene without its faded atoms, the scene with them solid), or None
    when nothing is faded (E19).

    ``opacity`` × the last picture + (1 − ``opacity``) × the one before it is the veil
    the window draws: one layer, whatever is behind it. That is how a renderer without a
    depth pass (the path tracer, SVG) gets the same picture."""
    left = [float(b.colors[:, 3].min()) for b in scene.spheres if b.faded and len(b)]
    left += [float(b.colors0[:, 3].min()) for b in scene.cylinders if b.faded and len(b)]
    if not left:
        return None

    def solid(colors):
        return np.column_stack([colors[:, :3], np.ones(len(colors))])

    bare = replace(scene, spheres=[b for b in scene.spheres if not b.faded],
                   cylinders=[b for b in scene.cylinders if not b.faded])  # fmt: skip
    whole = replace(
        scene,
        spheres=[replace(b, colors=solid(b.colors), faded=False) if b.faded else b
                 for b in scene.spheres],
        cylinders=[replace(b, colors0=solid(b.colors0), colors1=solid(b.colors1), faded=False)
                   if b.faded else b for b in scene.cylinders],
    )  # fmt: skip
    return min(left), bare, whole
