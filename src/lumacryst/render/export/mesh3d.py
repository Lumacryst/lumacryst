"""3D export: OBJ, STL, glTF/GLB and POV-Ray (G17).

A screenshot is a picture of a structure; these formats are the structure itself as
geometry, which is what a 3D printer, a web page, an AR viewer or Blender needs. The
scene the renderer draws is made of impostor spheres and cylinders — shapes the GPU
fakes from a camera-facing quad and a shader — so none of it exists as triangles until
something makes them. That is what this module does: it tessellates each atom into an
icosphere and each bond into a tube, welds the result into one mesh per colour, and
writes it out.

Four formats, because they are wanted for four different things:

* **OBJ** — the lingua franca. Text, widely readable, carries materials in a sidecar
  ``.mtl`` file, which is how colour survives into Blender.
* **STL** — what a 3D printer takes. Binary, triangles only, no colour at all; so the
  printable model is one solid object and the report says the colour was dropped
  rather than letting someone discover it on the printer.
* **glTF 2.0 / GLB** — the format for the web and for AR. A single ``.glb`` carries
  geometry, colours and materials in one binary file that a phone can open.
* **POV-Ray** — a scene description rather than a mesh, so spheres stay perfect
  spheres: the right thing for a ray-traced figure, and far smaller than a mesh.

Everything is written by hand from the specifications: no mesh library is needed for
these four formats, and the project's install stays as light as it was.

Tessellation is the one real cost. An icosphere subdivided three times is 1280
triangles, so a thousand-atom structure is 1.3 million triangles before bonds — enough
to make a web page crawl and a slicer complain. The detail is therefore chosen for the
structure's size, and the report says what was used, so a figure can be made finer and
a print coarser on purpose rather than by accident.
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: The formats this module writes.
FORMATS = (".obj", ".stl", ".gltf", ".glb", ".pov")
#: Subdivision levels, and the triangles per sphere each gives.
DETAIL = {0: 20, 1: 80, 2: 320, 3: 1280}
#: Above this many triangles a viewer starts to struggle, so detail is reduced.
TRIANGLE_BUDGET = 1_500_000
#: Sides on a bond tube at each detail level.
TUBE_SIDES = {0: 6, 1: 8, 2: 12, 3: 20}


class MeshError(Exception):
    """Raised when a 3D file cannot be written, with the reason in words."""


@dataclass
class MeshReport:
    """What was written: the size of the model and anything dropped on the way."""

    path: Path | None = None
    format: str = ""
    vertices: int = 0
    triangles: int = 0
    parts: int = 0
    detail: int = 2
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        name = self.path.name if self.path else "?"
        text = (
            f"{name}: {self.triangles:,} triangles, {self.vertices:,} vertices, "
            f"{self.parts} part(s) at detail {self.detail}"
        )
        return text


# --------------------------------------------------------------- tessellation
def icosphere(detail: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A unit sphere as vertices and triangles, from a subdivided icosahedron.

    Subdivision keeps the triangles near-equilateral, which both looks better and
    slices better than the long thin triangles a latitude-longitude sphere gives at
    its poles.
    """
    phi = (1.0 + 5.0**0.5) / 2.0
    vertices = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        float,
    )  # fmt: skip
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        int,
    )  # fmt: skip
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    for _ in range(int(np.clip(detail, 0, 4))):
        vertices, faces = _subdivide(vertices, faces)
    return vertices, faces


def _subdivide(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split every triangle into four, with the new points pushed out to the sphere."""
    points = list(vertices)
    middles: dict[tuple[int, int], int] = {}

    def midpoint(first: int, second: int) -> int:
        key = (min(first, second), max(first, second))
        if key not in middles:
            point = vertices[first] + vertices[second]
            points.append(point / np.linalg.norm(point))
            middles[key] = len(points) - 1
        return middles[key]

    out = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        out += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.asarray(points, float), np.asarray(out, int)


def tube(start, end, radius: float, sides: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """A closed cylinder from ``start`` to ``end`` as vertices and triangles."""
    start = np.asarray(start, float)
    end = np.asarray(end, float)
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    direction = axis / length
    # any vector not parallel to the axis gives a usable first perpendicular
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, direction))) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    first = np.cross(direction, helper)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    angles = np.linspace(0.0, 2.0 * np.pi, int(sides), endpoint=False)
    ring = np.outer(np.cos(angles), first) + np.outer(np.sin(angles), second)
    vertices = np.vstack([start + radius * ring, end + radius * ring, start, end])
    faces = []
    for index in range(int(sides)):
        nxt = (index + 1) % int(sides)
        faces += [
            [index, nxt, sides + index],
            [nxt, sides + nxt, sides + index],
            [2 * sides, nxt, index],  # the cap at the start
            [2 * sides + 1, sides + index, sides + nxt],  # and at the end
        ]
    return vertices, np.asarray(faces, int)


# ------------------------------------------------------------------- the model
@dataclass
class Part:
    """One single-coloured piece of the model."""

    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    color: tuple[float, float, float, float]
    name: str = "part"


def build_parts(scene, detail: int = 2) -> list[Part]:
    """Turn a render scene into one mesh per distinct colour.

    Grouping by colour rather than by atom keeps the file small and gives a sane
    object list in Blender: one object per element, not one per atom.
    """
    groups: dict[tuple, list[tuple[np.ndarray, np.ndarray]]] = {}
    sphere_vertices, sphere_faces = icosphere(detail)
    sides = TUBE_SIDES.get(int(np.clip(detail, 0, 3)), 12)

    for batch in getattr(scene, "spheres", []):
        if getattr(batch, "role", "atom") != "atom":
            continue
        for centre, radius, colour in zip(batch.centers, batch.radii, batch.colors, strict=True):
            key = tuple(np.round(colour, 4))
            groups.setdefault(key, []).append(
                (sphere_vertices * float(radius) + np.asarray(centre, float), sphere_faces)
            )
    for batch in getattr(scene, "cylinders", []):
        for start, end, radius, first, second in zip(
            batch.p0, batch.p1, batch.radii, batch.colors0, batch.colors1, strict=True
        ):
            middle = 0.5 * (np.asarray(start, float) + np.asarray(end, float))
            for ends, colour in (((start, middle), first), ((middle, end), second)):
                vertices, faces = tube(ends[0], ends[1], float(radius), sides)
                if len(vertices):
                    groups.setdefault(tuple(np.round(colour, 4)), []).append((vertices, faces))
    for batch in getattr(scene, "meshes", []):
        key = tuple(np.round(batch.color, 4))
        groups.setdefault(key, []).append(
            (np.asarray(batch.vertices, float), np.asarray(batch.faces, int))
        )

    parts = []
    for index, (colour, pieces) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        vertices, faces = _weld(pieces)
        parts.append(
            Part(
                vertices=vertices,
                faces=faces,
                normals=_normals(vertices, faces),
                color=tuple(float(v) for v in colour),
                name=f"part{index:02d}",
            )
        )
    return parts


def _weld(pieces) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate meshes, shifting each piece's face indices."""
    vertices = []
    faces = []
    offset = 0
    for piece_vertices, piece_faces in pieces:
        vertices.append(piece_vertices)
        faces.append(np.asarray(piece_faces, int) + offset)
        offset += len(piece_vertices)
    if not vertices:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(vertices), np.vstack(faces)


def _normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Smooth vertex normals: the area-weighted mean of the touching faces."""
    normals = np.zeros_like(vertices)
    if not len(faces):
        return normals
    corners = vertices[faces]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for column in range(3):
        np.add.at(normals, faces[:, column], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    return normals / lengths[:, None]


def _detail_for(scene, detail: int | None) -> tuple[int, list[str]]:
    """The subdivision to use, reduced if the model would be unmanageable."""
    atoms = sum(len(b) for b in getattr(scene, "spheres", []) if getattr(b, "role", "") == "atom")
    bonds = sum(len(b) for b in getattr(scene, "cylinders", []))
    notes: list[str] = []
    if any(getattr(b, "faded", False) for b in getattr(scene, "spheres", [])):
        notes.append("Faded atoms are solid in a 3D model: hide them first to see inside.")
    wanted = 2 if detail is None else int(np.clip(detail, 0, 3))
    chosen = wanted
    while chosen > 0:
        triangles = atoms * DETAIL[chosen] + bonds * 2 * TUBE_SIDES[chosen] * 4
        if triangles <= TRIANGLE_BUDGET:
            break
        chosen -= 1
    if chosen < wanted:
        notes.append(
            f"{atoms} atoms and {bonds} bonds at detail {wanted} would be more than "
            f"{TRIANGLE_BUDGET:,} triangles, so detail {chosen} was used instead."
        )
    return chosen, notes


# ----------------------------------------------------------------- the writers
def write(scene, path, detail: int | None = None, scale: float = 1.0) -> MeshReport:
    """Write a 3D model of ``scene``. The suffix chooses the format."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise MeshError(
            f"{suffix or path.name} is not a 3D format; use one of {', '.join(FORMATS)}"
        )
    if scale <= 0:
        raise MeshError("the scale must be positive")
    chosen, notes = _detail_for(scene, detail)
    if suffix == ".pov":
        report = _write_pov(scene, path, scale)
        report.warnings.extend(notes[:0])  # POV-Ray keeps real spheres: no tessellation
        report.detail = chosen
        return report
    parts = build_parts(scene, chosen)
    if not parts:
        raise MeshError("there is nothing in the scene to export")
    if scale != 1.0:
        for part in parts:
            part.vertices = part.vertices * float(scale)
    writers = {".obj": _write_obj, ".stl": _write_stl,
               ".gltf": _write_gltf, ".glb": _write_gltf}  # fmt: skip
    report = writers[suffix](parts, path)
    report.detail = chosen
    report.warnings.extend(notes)
    return report


def _totals(parts, path, name) -> MeshReport:
    return MeshReport(
        path=path,
        format=name,
        vertices=sum(len(p.vertices) for p in parts),
        triangles=sum(len(p.faces) for p in parts),
        parts=len(parts),
    )


def _write_obj(parts, path: Path) -> MeshReport:
    """OBJ with a matching .mtl, so the colours survive into other programs."""
    materials = path.with_suffix(".mtl")
    lines = [
        "# LumaCryst 3D export",
        f"mtllib {materials.name}",
    ]
    offset = 1  # OBJ indices start at one
    for part in parts:
        lines.append(f"o {part.name}")
        lines.append(f"usemtl {part.name}")
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in part.vertices]
        lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in part.normals]
        for a, b, c in part.faces + offset:
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        offset += len(part.vertices)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    material_lines = ["# LumaCryst materials"]
    for part in parts:
        red, green, blue, alpha = part.color
        material_lines += [
            f"newmtl {part.name}",
            f"Kd {red:.4f} {green:.4f} {blue:.4f}",
            f"Ka {0.1 * red:.4f} {0.1 * green:.4f} {0.1 * blue:.4f}",
            "Ks 0.3 0.3 0.3",
            "Ns 40",
            f"d {alpha:.4f}",
            "",
        ]
    materials.write_text("\n".join(material_lines), encoding="utf-8")
    report = _totals(parts, path, "OBJ")
    report.warnings.append(f"Colours are in {materials.name}; keep it beside the .obj.")
    return report


def _write_stl(parts, path: Path) -> MeshReport:
    """Binary STL: one solid, no colour — which is what a printer wants."""
    triangles = []
    for part in parts:
        corners = part.vertices[part.faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths == 0] = 1.0
        triangles.append((corners, normals / lengths[:, None]))
    count = sum(len(c) for c, _n in triangles)
    with path.open("wb") as handle:
        handle.write(b"LumaCryst 3D export".ljust(80, b"\0"))
        handle.write(struct.pack("<I", count))
        for corners, normals in triangles:
            for face, normal in zip(corners, normals, strict=True):
                handle.write(struct.pack("<3f", *normal))
                for corner in face:
                    handle.write(struct.pack("<3f", *corner))
                handle.write(struct.pack("<H", 0))
    report = _totals(parts, path, "STL")
    report.warnings.append(
        "STL carries no colour, so the model is one uncoloured solid. For a coloured "
        "print, export OBJ or glTF instead."
    )
    return report


def _write_gltf(parts, path: Path) -> MeshReport:
    """glTF 2.0, as .gltf with a .bin or as a self-contained .glb."""
    buffers = bytearray()
    accessors: list[dict] = []
    views: list[dict] = []
    meshes: list[dict] = []
    materials: list[dict] = []
    nodes: list[dict] = []

    def add(array: np.ndarray, target: int, kind: str, component: int) -> int:
        nonlocal buffers
        data = np.ascontiguousarray(array)
        while len(buffers) % 4:  # every view starts on a four-byte boundary
            buffers.append(0)
        offset = len(buffers)
        buffers.extend(data.tobytes())
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": data.nbytes,
                      "target": target})  # fmt: skip
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(data),
            "type": kind,
        }
        if kind == "VEC3":
            accessor["min"] = [float(v) for v in data.min(axis=0)]
            accessor["max"] = [float(v) for v in data.max(axis=0)]
        accessors.append(accessor)
        return len(accessors) - 1

    for index, part in enumerate(parts):
        position = add(part.vertices.astype(np.float32), 34962, "VEC3", 5126)
        normal = add(part.normals.astype(np.float32), 34962, "VEC3", 5126)
        indices = add(part.faces.astype(np.uint32).reshape(-1), 34963, "SCALAR", 5125)
        red, green, blue, alpha = part.color
        materials.append(
            {
                "name": part.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [float(red), float(green), float(blue), float(alpha)],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.45,
                },
                "alphaMode": "BLEND" if alpha < 1.0 else "OPAQUE",
                "doubleSided": True,
            }
        )
        meshes.append(
            {
                "name": part.name,
                "primitives": [
                    {
                        "attributes": {"POSITION": position, "NORMAL": normal},
                        "indices": indices,
                        "material": index,
                    }
                ],
            }
        )
        nodes.append({"mesh": index, "name": part.name})

    document = {
        "asset": {"version": "2.0", "generator": "LumaCryst"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
    }
    report = _totals(parts, path, "glTF")
    if path.suffix.lower() == ".glb":
        _write_glb(document, bytes(buffers), path)
        report.warnings.append("A .glb is self-contained: geometry and colours in one file.")
    else:
        binary = path.with_suffix(".bin")
        binary.write_bytes(bytes(buffers))
        document["buffers"] = [{"uri": binary.name, "byteLength": len(buffers)}]
        path.write_text(json.dumps(document, indent=1), encoding="utf-8")
        report.warnings.append(f"Geometry is in {binary.name}; keep it beside the .gltf.")
    return report


def _write_glb(document: dict, buffers: bytes, path: Path) -> None:
    """The binary glTF container: a header and two padded chunks."""
    document = dict(document)
    document["buffers"] = [{"byteLength": len(buffers)}]
    text = json.dumps(document).encode("utf-8")
    text += b" " * ((4 - len(text) % 4) % 4)  # JSON pads with spaces
    body = buffers + b"\0" * ((4 - len(buffers) % 4) % 4)  # and binary with zeros
    total = 12 + 8 + len(text) + 8 + len(body)
    with path.open("wb") as handle:
        handle.write(b"glTF")
        handle.write(struct.pack("<II", 2, total))
        handle.write(struct.pack("<I", len(text)))
        handle.write(b"JSON")
        handle.write(text)
        handle.write(struct.pack("<I", len(body)))
        handle.write(b"BIN\0")
        handle.write(body)


def _write_pov(scene, path: Path, scale: float) -> MeshReport:
    """A POV-Ray scene: spheres stay spheres, so the file is small and the render exact."""
    lines = [
        "// LumaCryst POV-Ray scene",
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 }",
        '#include "colors.inc"',
        "",
    ]
    camera = getattr(scene, "camera", None)
    if camera is not None:
        centre = np.asarray(camera.center, float) * scale
        direction = np.asarray(camera.view_dir, float)
        distance = float(getattr(camera, "distance", 0.0) or 0.0) or 40.0
        position = centre - direction * distance * scale
        up = np.asarray(camera.up, float)
        lines += [
            "camera {",
            f"  location <{position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}>",
            f"  look_at  <{centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f}>",
            f"  sky      <{up[0]:.4f}, {up[1]:.4f}, {up[2]:.4f}>",
            f"  angle {float(getattr(camera, 'fov', 45.0) or 45.0):.2f}",
            "}",
            "",
        ]
    background = getattr(scene, "background", (1.0, 1.0, 1.0, 1.0))
    lines += [
        f"background {{ rgb <{background[0]:.4f}, {background[1]:.4f}, {background[2]:.4f}> }}",
        "light_source { <40, 60, 80> color rgb <1,1,1> }",
        "light_source { <-50, -20, 30> color rgb <0.35,0.35,0.35> shadowless }",
        "",
        "#macro Atom(P, R, C)",
        "  sphere { P, R pigment { rgbf <C.red, C.green, C.blue, 0> }",
        "           finish { ambient 0.15 diffuse 0.75 specular 0.3 roughness 0.02 } }",
        "#end",
        "",
    ]
    spheres = 0
    for batch in getattr(scene, "spheres", []):
        if getattr(batch, "role", "atom") != "atom":
            continue
        for centre, radius, colour in zip(batch.centers, batch.radii, batch.colors, strict=True):
            point = np.asarray(centre, float) * scale
            lines.append(
                f"Atom(<{point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}>, "
                f"{float(radius) * scale:.4f}, "
                f"rgb <{colour[0]:.4f}, {colour[1]:.4f}, {colour[2]:.4f}>)"
            )
            spheres += 1
    cylinders = 0
    for batch in getattr(scene, "cylinders", []):
        for start, end, radius, first, second in zip(
            batch.p0, batch.p1, batch.radii, batch.colors0, batch.colors1, strict=True
        ):
            middle = 0.5 * (np.asarray(start, float) + np.asarray(end, float))
            for (one, two), colour in (((start, middle), first), ((middle, end), second)):
                a = np.asarray(one, float) * scale
                b = np.asarray(two, float) * scale
                if float(np.linalg.norm(b - a)) < 1e-9:
                    continue
                lines.append(
                    f"cylinder {{ <{a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}>, "
                    f"<{b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}>, {float(radius) * scale:.4f} "
                    f"pigment {{ rgb <{colour[0]:.4f}, {colour[1]:.4f}, {colour[2]:.4f}> }} "
                    "finish { ambient 0.15 diffuse 0.75 specular 0.25 } }"
                )
                cylinders += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = MeshReport(path=path, format="POV-Ray", vertices=0, triangles=0,
                        parts=spheres + cylinders)  # fmt: skip
    report.warnings.append(
        "A POV-Ray scene keeps spheres and cylinders as shapes rather than triangles, "
        "so it renders exactly and stays small — but it needs POV-Ray to open."
    )
    return report
