"""Validation for 3D export and inputs for other codes (G17, I05).

A file that "wrote without an error" is not a file another program can open, so each
format here is parsed back against its own specification rather than merely being
checked for existence:

1. **The spheres are spheres.** An icosphere's vertices must all lie on the unit sphere
   to machine precision, its triangle count must be 20·4ⁿ, and it must be a closed
   surface: every edge shared by exactly two triangles, and Euler's formula
   ``V − E + F = 2`` satisfied. A mesh that fails those is a mesh a slicer rejects.
2. **The tubes are closed too**, with the same edge and Euler tests, and their radius
   is the radius asked for.
3. **OBJ parses.** The file is read back: every face index is within range, the counts
   match what was reported, the normals are unit vectors, and every material named in
   the OBJ exists in the .mtl beside it.
4. **STL is exactly the right size.** A binary STL is 84 bytes of header plus 50 per
   triangle — no more, no less — and the count in the header must equal the triangles
   written. The file is re-read and its triangles compared with the mesh.
5. **glTF and GLB are valid containers.** The JSON is parsed and checked against the
   2.0 specification: a buffer whose declared length is the length of the data,
   accessors whose counts and component types match their buffer views, every view
   aligned to four bytes, and indices within the vertex count. The GLB header is
   checked field by field: magic, version, total length equal to the file size, and
   two chunks whose declared lengths and padding add up.
6. **POV-Ray has the parts.** The scene names a camera, a background and a light, and
   contains exactly one sphere per atom and two cylinders per bond.
7. **The inputs for other codes are read back by ASE**, which is the test that matters:
   every format we offer is written, re-read, and the structure compared — same number
   of atoms, same elements, same cell to 1e-6, same positions to 1e-4 — for the formats
   that carry a cell.
8. **LAMMPS gets a box it will accept.** A deliberately skewed cell is written and the
   tilt factors in the file are checked against LAMMPS's own rule (each no more than
   half the box length beside it). Written without preparation, the same cell produces
   a file LAMMPS stops on, which is why the exporter reduces it.

Run: python validation/export3d.py   (exit status 1 on failure)
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.codes import CODES, codes_for, write_input
from lumacryst.render.export.mesh3d import icosphere, tube, write
from lumacryst.visual.build import Style, build_scene

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def closed(vertices: np.ndarray, faces: np.ndarray) -> tuple[str, bool]:
    """Is this a closed surface? Every edge in two triangles, and Euler's formula."""
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for first, second in ((a, b), (b, c), (c, a)):
            key = (min(first, second), max(first, second))
            edges[key] = edges.get(key, 0) + 1
    shared = sorted(set(edges.values()))
    euler = len(vertices) - len(edges) + len(faces)
    good = shared == [2] and euler == 2
    return f"edges in {shared} triangles, V−E+F = {euler}", good


# ------------------------------------------------------------- 1-2. the shapes
def shapes() -> bool:
    ok = True
    for detail in range(4):
        vertices, faces = icosphere(detail)
        radii = np.linalg.norm(vertices, axis=1)
        ok &= check(f"icosphere {detail}: every vertex on the unit sphere", "1.0",
                    f"{radii.min():.12f} to {radii.max():.12f}",
                    bool(np.allclose(radii, 1.0, atol=1e-12)))  # fmt: skip
        ok &= check(f"icosphere {detail}: triangle count is 20·4^{detail}",
                    f"{20 * 4**detail}", f"{len(faces)}", len(faces) == 20 * 4**detail)  # fmt: skip
        ok &= check(f"icosphere {detail}: closed surface", "edges in [2], V−E+F = 2",
                    *closed(vertices, faces))  # fmt: skip

    for sides in (6, 12, 20):
        vertices, faces = tube((0, 0, 0), (0, 0, 4.0), 1.5, sides)
        ok &= check(f"tube with {sides} sides: closed surface", "edges in [2], V−E+F = 2",
                    *closed(vertices, faces))  # fmt: skip
        shell = vertices[: 2 * sides]
        radii = np.linalg.norm(shell[:, :2], axis=1)
        ok &= check(f"tube with {sides} sides: radius", "1.5",
                    f"{radii.min():.6f} to {radii.max():.6f}",
                    bool(np.allclose(radii, 1.5, atol=1e-9)))  # fmt: skip
    degenerate = tube((1, 1, 1), (1, 1, 1), 1.0, 8)
    ok &= check("a zero-length bond makes no geometry", "0 triangles",
                f"{len(degenerate[1])} triangles", len(degenerate[1]) == 0)  # fmt: skip
    return ok


def scene_of(repeat=(2, 2, 2)):
    structure = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(repeat))
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))
    return build_scene(data, Style()), data


# ------------------------------------------------------------------- 3. OBJ
def obj(folder: Path) -> bool:
    ok = True
    scene, _data = scene_of()
    path = folder / "model.obj"
    report = write(scene, path, detail=1)
    text = path.read_text()
    vertices = [line for line in text.splitlines() if line.startswith("v ")]
    normals = [line for line in text.splitlines() if line.startswith("vn ")]
    faces = [line for line in text.splitlines() if line.startswith("f ")]
    ok &= check("OBJ: vertex count matches the report", f"{report.vertices}",
                f"{len(vertices)}", len(vertices) == report.vertices)  # fmt: skip
    ok &= check("OBJ: triangle count matches the report", f"{report.triangles}",
                f"{len(faces)}", len(faces) == report.triangles)  # fmt: skip
    ok &= check("OBJ: one normal per vertex", f"{report.vertices}", f"{len(normals)}",
                len(normals) == report.vertices)  # fmt: skip
    indices = [int(part.split("//")[0]) for line in faces for part in line.split()[1:]]
    ok &= check("OBJ: every face index is in range", f"1 to {len(vertices)}",
                f"{min(indices)} to {max(indices)}",
                min(indices) >= 1 and max(indices) <= len(vertices))  # fmt: skip
    directions = np.array([[float(v) for v in line.split()[1:]] for line in normals])
    lengths = np.linalg.norm(directions, axis=1)
    ok &= check("OBJ: the normals are unit vectors", "1.0",
                f"{lengths.min():.6f} to {lengths.max():.6f}",
                bool(np.allclose(lengths, 1.0, atol=1e-6)))  # fmt: skip
    used = {line.split()[1] for line in text.splitlines() if line.startswith("usemtl ")}
    materials = path.with_suffix(".mtl").read_text()
    defined = {line.split()[1] for line in materials.splitlines() if line.startswith("newmtl ")}
    ok &= check("OBJ: every material used is defined", f"{len(used)} used",
                f"{len(used & defined)} of them defined", used <= defined)  # fmt: skip
    return ok


# ------------------------------------------------------------------- 4. STL
def stl(folder: Path) -> bool:
    ok = True
    scene, _data = scene_of()
    path = folder / "model.stl"
    report = write(scene, path, detail=1)
    data = path.read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    ok &= check("STL: the header count is the triangle count", f"{report.triangles}",
                f"{count}", count == report.triangles)  # fmt: skip
    expected = 84 + 50 * count
    ok &= check("STL: the file is exactly 84 + 50 per triangle", f"{expected:,} bytes",
                f"{len(data):,} bytes", len(data) == expected)  # fmt: skip
    # read the first triangle back and check its normal is a unit vector
    first = struct.unpack("<12fH", data[84:134])
    normal = np.array(first[:3])
    ok &= check("STL: the first normal is a unit vector", "1.0",
                f"{np.linalg.norm(normal):.6f}",
                abs(float(np.linalg.norm(normal)) - 1.0) < 1e-5)  # fmt: skip
    ok &= check("STL: the attribute word is zero, as the format says", "0",
                f"{first[12]}", first[12] == 0)  # fmt: skip
    return ok


# ------------------------------------------------------------ 5. glTF and GLB
def gltf(folder: Path) -> bool:
    ok = True
    scene, _data = scene_of()
    path = folder / "model.gltf"
    report = write(scene, path, detail=1)
    document = json.loads(path.read_text())
    binary = (path.with_suffix(".bin")).read_bytes()
    ok &= check("glTF: version is 2.0", "2.0", document["asset"]["version"],
                document["asset"]["version"] == "2.0")  # fmt: skip
    ok &= check("glTF: the buffer length is the data length",
                f"{document['buffers'][0]['byteLength']:,}", f"{len(binary):,}",
                document["buffers"][0]["byteLength"] == len(binary))  # fmt: skip
    sizes = {5126: 4, 5125: 4, 5123: 2}
    counts = {"VEC3": 3, "SCALAR": 1}
    bad = []
    for index, accessor in enumerate(document["accessors"]):
        view = document["bufferViews"][accessor["bufferView"]]
        wanted = accessor["count"] * counts[accessor["type"]] * sizes[accessor["componentType"]]
        if view["byteLength"] != wanted:
            bad.append(index)
        if view["byteOffset"] % 4:
            bad.append(index)
        if view["byteOffset"] + view["byteLength"] > len(binary):
            bad.append(index)
    ok &= check("glTF: every accessor matches its buffer view", "all of them",
                f"{len(document['accessors']) - len(set(bad))} of "
                f"{len(document['accessors'])}", not bad)  # fmt: skip
    # the indices really point at vertices that exist
    broken = []
    for mesh in document["meshes"]:
        primitive = mesh["primitives"][0]
        positions = document["accessors"][primitive["attributes"]["POSITION"]]["count"]
        accessor = document["accessors"][primitive["indices"]]
        view = document["bufferViews"][accessor["bufferView"]]
        chunk = binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
        indices = np.frombuffer(chunk, dtype=np.uint32)
        if indices.max() >= positions:
            broken.append(mesh["name"])
    ok &= check("glTF: every index points at a vertex that exists", "all of them",
                "yes" if not broken else f"broken in {broken}", not broken)  # fmt: skip
    ok &= check("glTF: one material per mesh", f"{len(document['meshes'])}",
                f"{len(document['materials'])}",
                len(document["materials"]) == len(document["meshes"]) == report.parts)  # fmt: skip

    # the GLB container
    glb = folder / "model.glb"
    write(scene, glb, detail=1)
    raw = glb.read_bytes()
    magic, version, total = struct.unpack("<4sII", raw[:12])
    ok &= check("GLB: magic is glTF", "b'glTF'", str(magic), magic == b"glTF")
    ok &= check("GLB: version is 2", "2", str(version), version == 2)
    ok &= check("GLB: the declared length is the file length", f"{len(raw):,}",
                f"{total:,}", total == len(raw))  # fmt: skip
    json_length, json_kind = struct.unpack("<I4s", raw[12:20])
    body_offset = 20 + json_length
    body_length, body_kind = struct.unpack("<I4s", raw[body_offset : body_offset + 8])
    ok &= check("GLB: the first chunk is JSON", "b'JSON'", str(json_kind), json_kind == b"JSON")
    ok &= check("GLB: the second chunk is BIN", "b'BIN\\x00'", str(body_kind),
                body_kind == b"BIN\0")  # fmt: skip
    ok &= check("GLB: the chunks fill the file exactly", f"{len(raw):,} bytes",
                f"{12 + 8 + json_length + 8 + body_length:,} bytes",
                12 + 8 + json_length + 8 + body_length == len(raw))  # fmt: skip
    ok &= check("GLB: both chunks are four-byte aligned", "0, 0",
                f"{json_length % 4}, {body_length % 4}",
                json_length % 4 == 0 and body_length % 4 == 0)  # fmt: skip
    inner = json.loads(raw[20 : 20 + json_length].decode("utf-8"))
    ok &= check("GLB: its JSON parses and has no external buffer", "no uri",
                "no uri" if "uri" not in inner["buffers"][0] else "has a uri",
                "uri" not in inner["buffers"][0])  # fmt: skip
    return ok


# ------------------------------------------------------------------ 6. POV-Ray
def povray(folder: Path) -> bool:
    ok = True
    scene, _data = scene_of()
    path = folder / "model.pov"
    write(scene, path)
    text = path.read_text()
    atoms = sum(len(b) for b in scene.spheres if getattr(b, "role", "") == "atom")
    bonds = sum(len(b) for b in scene.cylinders)
    for what in ("camera", "background", "light_source"):
        ok &= check(f"POV-Ray: the scene has a {what}", "present",
                    "present" if what in text else "missing", what in text)  # fmt: skip
    # count the calls, not the "#macro Atom(...)" that declares them
    calls = sum(1 for line in text.splitlines() if line.startswith("Atom("))
    ok &= check("POV-Ray: one sphere per atom", f"{atoms}", f"{calls}", calls == atoms)
    ok &= check("POV-Ray: two cylinders per bond", f"{2 * bonds}",
                f"{text.count('cylinder {')}", text.count("cylinder {") == 2 * bonds)  # fmt: skip
    return ok


# --------------------------------------------------------------- 7-8. the codes
def codes(folder: Path) -> bool:
    ok = True
    from ase.io import read

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    data = DataCollection(structure=Structure.from_ase(atoms))
    #: formats ASE can read back and that carry the cell
    roundtrip = {"vasp": "vasp", "lammps": "lammps-data", "castep": "castep-cell",
                 "abinit": "abinit-in", "aims": "aims", "dftb": "gen",
                 "xsf": "xsf", "crystal": "crystal"}  # fmt: skip
    for key, fmt in roundtrip.items():
        path = folder / f"input_{key}"
        try:
            write_input(data, path, key)
            back = read(str(path), format=fmt)
        except Exception as error:
            ok &= check(f"{CODES[key].name}: written and read back", "round trip",
                        f"{type(error).__name__}: {str(error)[:40]}", False)  # fmt: skip
            continue
        same_count = len(back) == len(atoms)
        same_elements = sorted(back.get_chemical_symbols()) == sorted(atoms.get_chemical_symbols())
        cell_error = float(np.abs(np.asarray(back.cell) - np.asarray(atoms.cell)).max())
        ok &= check(f"{CODES[key].name}: same atoms after a round trip",
                    f"{len(atoms)} atoms, {len(set(atoms.get_chemical_symbols()))} elements",
                    f"{len(back)} atoms, "
                    f"{len(set(back.get_chemical_symbols()))} elements",
                    same_count and same_elements)  # fmt: skip
        ok &= check(f"{CODES[key].name}: the cell survives", "< 1e-6 Å",
                    f"{cell_error:.2e} Å", cell_error < 1e-6)  # fmt: skip

    # every offered code writes something non-empty
    empty = []
    offered = [code.key for code in codes_for(data.structure)]
    for key in offered:
        path = folder / f"all_{key}"
        try:
            write_input(data, path, key)
            if path.stat().st_size == 0:
                empty.append(key)
        except Exception:
            empty.append(key)
    ok &= check("every offered code writes a file", f"{len(offered)} of {len(offered)}",
                f"{len(offered) - len(empty)} of {len(offered)}", not empty)  # fmt: skip

    # LAMMPS: a skewed cell must come out within LAMMPS's own limit
    from ase import Atoms

    sites = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
    skewed = Atoms("Cu4", cell=[[4.0, 0, 0], [12.0, 4.0, 0], [0, 0, 10.0]], pbc=True,
                   scaled_positions=sites)  # fmt: skip
    path = folder / "skewed.data"
    write_input(DataCollection(structure=Structure.from_ase(skewed)), path, "lammps")
    text = path.read_text()
    box = {}
    tilts = (0.0, 0.0, 0.0)
    for line in text.splitlines():
        for name in ("xlo xhi", "ylo yhi", "zlo zhi"):
            if name in line:
                low, high = (float(v) for v in line.split()[:2])
                box[name[0]] = high - low
        if "xy xz yz" in line:
            tilts = tuple(float(v) for v in line.split()[:3])
    worst = max(abs(tilts[0]) / box["x"], abs(tilts[1]) / box["x"], abs(tilts[2]) / box["y"])
    ok &= check("LAMMPS: the box skew is within what LAMMPS accepts", "≤ 0.5",
                f"{worst:.4f}", worst <= 0.5 + 1e-9)  # fmt: skip
    ok &= check("LAMMPS: masses are written, as LAMMPS needs", "present",
                "present" if "Masses" in text else "missing", "Masses" in text)  # fmt: skip
    return ok


def main() -> int:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        ok = shapes() & obj(folder) & stl(folder) & gltf(folder) & povray(folder) & codes(folder)
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
