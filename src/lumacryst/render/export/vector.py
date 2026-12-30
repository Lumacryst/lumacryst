"""The view as real vector art: SVG, PDF and EPS (G04).

A journal asks for vector figures, and a PNG at 600 dpi is not one. What this writes
is not a raster in a wrapper: every atom is a circle, every bond a pair of
quadrilaterals, every polyhedron face a polygon, every cell edge a line. The file can
be opened in Illustrator or Inkscape, recoloured, relabelled, and scaled to any size
without a soft edge anywhere.

**How it is drawn.** The scene is projected to the page with the same camera the
viewport and the path tracer use, then the primitives are drawn back to front — the
painter's algorithm. Shading is what the impostor shader does, reduced to what a
vector format can express: a radial gradient per atom with its light from
``KEY_LIGHT``, and a flat tint per bond or face from the angle between its normal and
that light.

**What it cannot do**, said plainly because the alternative is a figure that is
subtly wrong and nobody notices:

* Back-to-front ordering is per primitive, not per pixel. Two atoms that genuinely
  intersect, or a bond passing exactly through a sphere, can be drawn in the wrong
  order. For the structures this is used on — atoms that touch at most tangentially —
  it is right; for a space-filling view of a dense cell, check it.
* Isosurfaces become flat-shaded triangles, which for a smooth surface means a great
  many of them. Above :data:`MAX_TRIANGLES` they are left out with a warning rather
  than producing a 60 MB file that no editor will open.
* Transparency is drawn as transparency, which editors honour, but overlapping
  translucent faces composite in the order they were drawn rather than by depth.

For anything where those matter, the path tracer's PNG is the honest choice, and the
figure composer will place it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lumacryst.visual.scene import unveil

log = logging.getLogger(__name__)

#: The light, in view space, as the impostor shader has it (see
#: :data:`lumacryst.render.realtime.shadows.KEY_LIGHT`): upper left, towards the
#: viewer. One copy of this vector, so a vector figure is lit like the window.
KEY_LIGHT = (-0.45, 0.6, 0.66)
#: Mesh triangles above which isosurfaces and polyhedra are left out.
MAX_TRIANGLES = 60_000
#: Formats this module writes.
FORMATS = (".svg", ".pdf", ".eps")
#: Ambient and diffuse terms for the flat shading of bonds and faces.
AMBIENT = 0.45
DIFFUSE = 0.55


class VectorExportError(Exception):
    """Raised when a scene cannot be written as vector art."""


@dataclass
class Page:
    """The primitives to draw, in the order they should be drawn (back to front)."""

    width: float
    height: float
    background: tuple[float, float, float, float] = (1, 1, 1, 1)
    transparent: bool = False
    circles: list = field(default_factory=list)  # (x, y, r, rgba, depth)
    polygons: list = field(default_factory=list)  # (points, rgba, depth)
    polylines: list = field(default_factory=list)  # (points, rgba, width, dashed, depth)
    warnings: list[str] = field(default_factory=list)
    #: With faded atoms (E19): how much of them is left, the page with them solid, and
    #: the page of them alone. This page then holds everything else.
    left: float = 1.0
    whole: Page | None = None
    faded: Page | None = None

    def ordered(self) -> list[tuple]:
        """Everything as ("kind", payload), sorted far to near."""
        items = [("circle", c, c[4]) for c in self.circles]
        items += [("polygon", p, p[2]) for p in self.polygons]
        items += [("polyline", line, line[4]) for line in self.polylines]
        items.sort(key=lambda entry: -entry[2])  # larger depth = further away
        return [(kind, payload) for kind, payload, _ in items]


# --------------------------------------------------------------------- the camera
@dataclass(frozen=True)
class Projector:
    """Turns world points into page points, and keeps the depth of each.

    ``scale`` is pixels per unit at the focal distance; a perspective projection
    divides by the depth, an orthographic one does not.
    """

    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    width: float
    height: float
    scale: float
    perspective: bool

    def to_view(self, points: np.ndarray) -> np.ndarray:
        """World → view space (x right, y up, z towards the viewer)."""
        offset = np.asarray(points, float).reshape(-1, 3) - self.eye
        return np.stack([offset @ self.right, offset @ self.up, -(offset @ self.forward)], axis=1)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(page points, depth). Page y runs down, as every 2D format expects."""
        view = self.to_view(points)
        depth = -view[:, 2]  # distance in front of the camera
        if self.perspective:
            safe = np.maximum(depth, 1e-6)
            x = view[:, 0] / safe * self.scale
            y = view[:, 1] / safe * self.scale
        else:
            x = view[:, 0] * self.scale
            y = view[:, 1] * self.scale
        return np.stack([self.width / 2 + x, self.height / 2 - y], axis=1), depth

    def radius_at(self, depth: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """A sphere's radius on the page."""
        if self.perspective:
            return radius * self.scale / np.maximum(depth, 1e-6)
        return radius * self.scale * np.ones_like(depth)


def projector(camera, size: tuple[int, int]) -> Projector:
    """Build a projector from a :class:`~lumacryst.visual.scene.CameraSpec`."""
    width, height = (float(size[0]), float(size[1]))
    center = np.asarray(camera.center, float)
    radius = float(camera.radius) or 1.0
    forward = np.asarray(camera.view_dir, float)
    forward = forward / (np.linalg.norm(forward) or 1.0)
    up_hint = np.asarray(camera.up, float)
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) < 1e-8:  # looking straight along the up vector
        right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right) or 1.0
    up = np.cross(right, forward)
    up /= np.linalg.norm(up) or 1.0

    perspective = str(camera.projection) != "orthographic"
    if perspective:
        fov = float(camera.fov or 30.0)
        distance = radius / max(np.sin(np.radians(fov) / 2.0), 1e-6)
        eye = center - forward * distance
        scale = (height / 2.0) / np.tan(np.radians(fov) / 2.0)
    else:
        eye = center - forward * (radius * 4.0)
        scale = (height / 2.0) / radius
    return Projector(eye, right, up, forward, width, height, scale, perspective)


# --------------------------------------------------------------------- shading
def _tint(rgba, shade: float) -> tuple[float, float, float, float]:
    """A colour multiplied by a shading factor, alpha untouched."""
    r, g, b, a = (float(c) for c in rgba)
    return (min(1.0, r * shade), min(1.0, g * shade), min(1.0, b * shade), a)


def _flat_shade(normals: np.ndarray) -> np.ndarray:
    """Ambient plus diffuse for each normal, in view space."""
    light = np.asarray(KEY_LIGHT, float)
    light /= np.linalg.norm(light)
    facing = np.abs(np.asarray(normals, float).reshape(-1, 3) @ light)
    return AMBIENT + DIFFUSE * facing


# --------------------------------------------------------------------- building
def build_page(scene, size: tuple[int, int] = (1200, 900), transparent: bool = False,
               max_triangles: int = MAX_TRIANGLES) -> Page:  # fmt: skip
    """Project a :class:`~lumacryst.visual.scene.RenderScene` onto a page."""
    if scene.camera is None:
        raise VectorExportError("the scene has no camera")
    parts = unveil(scene)
    if parts is not None:
        left, bare, whole = parts
        page = build_page(bare, size, transparent, max_triangles)
        page.left = left
        page.whole = build_page(whole, size, transparent, max_triangles)
        veil = replace(scene, spheres=[replace(b, faded=False) for b in scene.spheres if b.faded],
                       cylinders=[replace(b, faded=False) for b in scene.cylinders if b.faded],
                       lines=[], meshes=[])  # fmt: skip
        page.faded = build_page(veil, size, transparent)
        return page
    view = projector(scene.camera, size)
    page = Page(float(size[0]), float(size[1]), scene.background, transparent)

    for batch in scene.spheres:
        if not len(batch.centers):
            continue
        points, depth = view.project(batch.centers)
        radii = view.radius_at(depth, np.asarray(batch.radii, float))
        for (x, y), r, rgba, d in zip(points, radii, batch.colors, depth, strict=True):
            if r < 0.05 or d <= 0:  # behind the camera or too small to see
                continue
            page.circles.append((float(x), float(y), float(r), tuple(float(c) for c in rgba),
                                 float(d)))  # fmt: skip

    for batch in scene.cylinders:
        page.polygons.extend(_bond_quads(batch, view))

    for batch in scene.lines:
        points, depth = view.project(batch.points)
        for k in range(0, len(points) - 1, 2):
            if depth[k] <= 0 or depth[k + 1] <= 0:
                continue
            page.polylines.append((
                [tuple(float(v) for v in points[k]), tuple(float(v) for v in points[k + 1])],
                tuple(float(c) for c in batch.color), float(batch.width),
                bool(batch.dashed), float((depth[k] + depth[k + 1]) / 2),
            ))  # fmt: skip

    triangles = sum(len(m.faces) for m in scene.meshes)
    if triangles > max_triangles:
        page.warnings.append(
            f"{triangles} triangles is too many for a vector file, so the surfaces "
            f"(isosurfaces, polyhedra) were left out. The limit is {max_triangles}; "
            "a path-traced PNG is the better choice for a smooth surface."
        )
    else:
        for mesh in scene.meshes:
            page.polygons.extend(_mesh_polygons(mesh, view))
    return page


def _bond_quads(batch, view: Projector) -> list[tuple]:
    """A two-coloured bond as two quadrilaterals, each shaded by its own direction."""
    out: list[tuple] = []
    p0 = np.asarray(batch.p0, float).reshape(-1, 3)
    p1 = np.asarray(batch.p1, float).reshape(-1, 3)
    if not len(p0):
        return out
    middle = (p0 + p1) / 2.0
    radii = np.asarray(batch.radii, float)
    for end, colors in ((p0, batch.colors0), (p1, batch.colors1)):
        starts, d_start = view.project(end)
        stops, d_stop = view.project(middle)
        # the bond's direction on the page gives the perpendicular to offset by
        along = stops - starts
        length = np.linalg.norm(along, axis=1, keepdims=True)
        unit = np.divide(along, np.maximum(length, 1e-9))
        perp = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
        width = view.radius_at((d_start + d_stop) / 2, radii).reshape(-1, 1)
        shade = _flat_shade(view.to_view(end + 0.0) - view.to_view(middle))
        for k in range(len(starts)):
            if d_start[k] <= 0 or d_stop[k] <= 0 or length[k, 0] < 0.2:
                continue
            offset = perp[k] * width[k]
            quad = [starts[k] - offset, stops[k] - offset, stops[k] + offset, starts[k] + offset]
            out.append(
                (
                    [tuple(float(v) for v in point) for point in quad],
                    _tint(colors[k], float(shade[k])),
                    float((d_start[k] + d_stop[k]) / 2),
                )
            )
    return out


def _mesh_polygons(mesh, view: Projector) -> list[tuple]:
    """Each triangle as a flat-shaded polygon."""
    out: list[tuple] = []
    vertices = np.asarray(mesh.vertices, float).reshape(-1, 3)
    faces = np.asarray(mesh.faces, int).reshape(-1, 3)
    if not len(faces):
        return out
    points, depth = view.project(vertices)
    normals = np.asarray(mesh.normals, float).reshape(-1, 3)
    rgba = tuple(float(c) for c in mesh.color)
    for triangle in faces:
        if (depth[triangle] <= 0).any():
            continue
        normal = normals[triangle].mean(axis=0)
        in_view = view.to_view(vertices[triangle].mean(axis=0) + normal) - view.to_view(
            vertices[triangle].mean(axis=0)
        )
        shade = float(_flat_shade(in_view)[0])
        out.append((
            [tuple(float(v) for v in points[i]) for i in triangle],
            _tint(rgba, shade),
            float(depth[triangle].mean()),
        ))  # fmt: skip
    return out


# --------------------------------------------------------------------- writing
def _hex(rgba) -> str:
    r, g, b = (round(max(0.0, min(1.0, float(c))) * 255) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def write_svg(page: Page, path) -> Path:
    """Write the page as SVG, by hand: no dependency, and a readable file."""
    path = Path(path)
    header = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page.width:.0f}" '
        f'height="{page.height:.0f}" viewBox="0 0 {page.width:.0f} {page.height:.0f}">',
        "<desc>Drawn by LumaCryst (G04): every atom is a circle, every bond a "
        "polygon. Depth order is per primitive.</desc>",
    ]
    # one gradient per distinct atom colour, not per atom: a cell of 2000 atoms of
    # three elements needs three definitions
    gradients: dict[str, str] = {}
    defs: list[str] = []
    for circle in [*page.circles, *(page.whole.circles if page.whole else ())]:
        key = _hex(circle[3])
        if key in gradients:
            continue
        name = f"atom{len(gradients)}"
        gradients[key] = name
        defs.append(
            f'<radialGradient id="{name}" cx="32%" cy="28%" r="72%">'
            f'<stop offset="0%" stop-color="{_hex(_tint(circle[3], 1.25))}"/>'
            f'<stop offset="55%" stop-color="{key}"/>'
            f'<stop offset="100%" stop-color="{_hex(_tint(circle[3], 0.45))}"/>'
            "</radialGradient>"
        )
    out = header + (["<defs>", *defs, "</defs>"] if defs else [])
    if not page.transparent:
        out.append(f'<rect width="100%" height="100%" fill="{_hex(page.background)}"/>')
    items = page.ordered()
    if page.whole is not None:
        # the same picture with the faded atoms solid, laid over as one see-through
        # layer: where the two agree nothing changes, elsewhere the atoms are a veil
        items += [("open", page.left), *page.whole.ordered(), ("close", None)]
    for kind, payload in items:
        if kind == "open":
            out.append(f'<g opacity="{payload:.3f}">')
        elif kind == "close":
            out.append("</g>")
        elif kind == "circle":
            x, y, r, rgba, _d = payload
            fill = f"url(#{gradients[_hex(rgba)]})"
            alpha = f' fill-opacity="{float(rgba[3]):.3f}"' if float(rgba[3]) < 1 else ""
            out.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}"{alpha} '
                f'stroke="{_hex(_tint(rgba, 0.35))}" stroke-width="{max(0.4, r * 0.04):.2f}"/>'
            )
        elif kind == "polygon":
            points, rgba, _d = payload
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            alpha = f' fill-opacity="{float(rgba[3]):.3f}"' if float(rgba[3]) < 1 else ""
            out.append(f'<polygon points="{coords}" fill="{_hex(rgba)}"{alpha}/>')
        else:
            points, rgba, width, dashed, _d = payload
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            dash = ' stroke-dasharray="6 4"' if dashed else ""
            out.append(
                f'<polyline points="{coords}" fill="none" stroke="{_hex(rgba)}" '
                f'stroke-width="{max(0.3, float(width)):.2f}"{dash}/>'
            )
    out.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def write_matplotlib(page: Page, path) -> Path:
    """Write the page as PDF or EPS, through Matplotlib's own vector backends.

    Matplotlib is already a dependency and its PDF and EPS output is sound, so the
    same primitives are drawn into an axes rather than a PDF writer being written
    here. A radial gradient is the one thing it will not do, so an atom becomes a
    flat disc with a rim — which is what a line-art figure wants anyway.
    """
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon

    path = Path(path)
    dpi = 100.0
    figure = Figure(figsize=(page.width / dpi, page.height / dpi), dpi=dpi)
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, page.width)
    axes.set_ylim(page.height, 0)  # y down, as the page has it
    axes.axis("off")
    if page.transparent:
        figure.patch.set_alpha(0.0)
        axes.patch.set_alpha(0.0)
    else:
        figure.patch.set_facecolor(tuple(float(c) for c in page.background[:3]))
        axes.patch.set_facecolor(tuple(float(c) for c in page.background[:3]))

    items = page.ordered()
    if page.faded is not None:
        # EPS has no transparency, and in PDF every layer would count: the faded atoms
        # are drawn first, in the pale colour they have over the background
        paper = np.array([1.0, 1.0, 1.0] if page.transparent else page.background[:3], float)

        def pale(rgba):
            return (*(page.left * np.asarray(rgba[:3], float) + (1 - page.left) * paper), 1.0)

        items = [(kind, (*p[:-2], pale(p[-2]), p[-1])) for kind, p in page.faded.ordered()] + items
    for order, (kind, payload) in enumerate(items):
        if kind == "circle":
            x, y, r, rgba, _d = payload
            patch = Circle(
                (x, y),
                r,
                facecolor=rgba[:3],
                alpha=float(rgba[3]),
                edgecolor=_tint(rgba, 0.35)[:3],
                linewidth=max(0.2, r * 0.04),
            )
            patch.set_zorder(order)
            axes.add_patch(patch)
        elif kind == "polygon":
            points, rgba, _d = payload
            patch = Polygon(
                points,
                closed=True,
                facecolor=rgba[:3],
                alpha=float(rgba[3]),
                edgecolor="none",
            )
            patch.set_zorder(order)
            axes.add_patch(patch)
        else:
            points, rgba, width, dashed, _d = payload
            line = LineCollection(
                [points], colors=[rgba[:3]], linewidths=[max(0.3, float(width))],
                linestyles="dashed" if dashed else "solid", zorder=order,
            )  # fmt: skip
            axes.add_collection(line)
    _ = PatchCollection  # imported for the type it documents; patches are added singly
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format=path.suffix.lstrip("."), transparent=page.transparent)
    return path


def crop_page(page: Page, box) -> Page:
    """The part of a page inside a crop box given in fractions (left, top, right,
    bottom). Everything is moved, not clipped: a shape across the edge is kept
    whole, and the page's own size cuts it, which is what an editor expects."""
    from lumacryst.visual.region import is_full, normalise_crop

    if is_full(box):
        return page
    x0, y0, x1, y1 = normalise_crop(box)
    dx, dy = x0 * page.width, y0 * page.height
    out = Page((x1 - x0) * page.width, (y1 - y0) * page.height, page.background,
               page.transparent, warnings=list(page.warnings))  # fmt: skip
    out.circles = [(x - dx, y - dy, r, rgba, d) for x, y, r, rgba, d in page.circles]
    out.polygons = [([(x - dx, y - dy) for x, y in pts], rgba, d)
                    for pts, rgba, d in page.polygons]  # fmt: skip
    out.polylines = [([(x - dx, y - dy) for x, y in pts], rgba, w, dashed, d)
                     for pts, rgba, w, dashed, d in page.polylines]  # fmt: skip
    out.left = page.left
    out.whole = page.whole and crop_page(page.whole, box)
    out.faded = page.faded and crop_page(page.faded, box)
    return out


def write(scene, path, size: tuple[int, int] = (1200, 900), transparent: bool = False,
          max_triangles: int = MAX_TRIANGLES, crop=None) -> tuple[Path, list[str]]:  # fmt: skip
    """Write a scene as vector art. Returns the path and anything worth saying.

    ``crop``: keep only this part of the page, as fractions (left, top, right, bottom).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise VectorExportError(
            f"{suffix or path.name} is not a vector format ({', '.join(FORMATS)})"
        )
    page = build_page(scene, size=size, transparent=transparent, max_triangles=max_triangles)
    page = crop_page(page, crop)
    if suffix == ".svg":
        write_svg(page, path)
    else:
        write_matplotlib(page, path)
    log.info(
        "%s: %d atoms, %d polygons, %d lines",
        path.name, len(page.circles), len(page.polygons), len(page.polylines),
    )  # fmt: skip
    return path, list(page.warnings)
