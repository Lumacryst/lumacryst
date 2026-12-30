"""Path-traced pictures of what LumaCryst builds, for the README and the website.

    python tools/figures.py                 # every picture
    python tools/figures.py nanotube loop   # only the ones named

Writes JPEG files into ``src/lumacryst/help/images/gallery`` and a turning GIF into
``docs/gallery``.
Each structure is built here by the program itself; nothing is retouched. Run by hand
before a release; the pictures are committed. ``tools/gallery.py`` takes the pictures
of the window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "lumacryst" / "help" / "images" / "gallery"
#: Only the README shows it: too large to ship inside the program.
TURNING = Path(__file__).resolve().parents[1] / "docs" / "gallery" / "turning.gif"
SIZE = (900, 675)


def _nanotube():
    """Carbon in boron nitride in MoS2 (B08, R52), seen into the open end."""
    from lumacryst.builders.lowdim import choose_mixed_walls, mixed_walls

    walls = choose_mixed_walls(6, 6, ["C", "BN", "MoS2"], 3.4)
    atoms, _report = mixed_walls(walls, length=1)
    atoms = atoms.repeat((1, 1, max(1, round(26 / atoms.cell.lengths()[2]))))
    atoms.pbc = False
    return atoms, {"show_cell": False}, (0.26, 0.17, -1.0), (0, 1, 0)


def _cycloid():
    """The spin cycloid of CeSiI (L05), the cerium alone: two bilayers seen along b."""
    from lumacryst.builders.spin_spiral import build_spiral
    from lumacryst.core.data import Structure
    from lumacryst.support.gallery import by_key

    crystal = Structure.from_ase(by_key("cesii").build().structure.to_ase())
    built = build_spiral(crystal, (0.27806, 0.0, 0.1936), "cycloid", (0, 0, 1), 1.024, 0.71)
    atoms = built.structure.to_ase()
    atoms = atoms[(atoms.numbers == 58) & (atoms.positions[:, 2] < 23.0)]
    style = {"show_cell": False, "moment_scale": 3.4, "boundary": False, "atom_scale": 0.3,
             "show_bonds": False}  # fmt: skip
    return atoms, style, (0.06, 1.0, -0.16), (0, 0, 1)


def _phases():
    """Ferrite and austenite sharing a polycrystal (R55), coloured by phase."""
    from ase.build import bulk

    from lumacryst.builders.polycrystal import phase_polycrystal

    atoms, _report = phase_polycrystal(
        bulk("Fe", "bcc", a=2.87, cubic=True), [(("Fe", "fcc", 3.59), 0.45)], size=62.0, grains=12,
        seed=5, relationship="KS")  # fmt: skip
    style = {"mode": "space-filling", "show_cell": False, "boundary": False,
             "colour_rules": (("phase == 0", "#3b6fd4", "ferrite"),
                              ("phase == 1", "#e2a336", "austenite"))}  # fmt: skip
    return atoms, style, (-0.75, 1.0, -0.62), (0, 0, 1)


BUILD = {"nanotube": _nanotube, "cycloid": _cycloid, "phases": _phases}


def camera(rs, towards, up, size, width: float | None = None):
    """An orthographic camera that just holds every drawn atom, or shows ``width`` Å."""
    from lumacryst.visual.scene import ViewCamera

    f = np.asarray(towards, float) / np.linalg.norm(towards)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    points = np.concatenate([b.centers for b in rs.spheres if len(b)])
    x, y, z = points @ r, points @ u, points @ f
    middle = [(v.min() + v.max()) / 2 for v in (x, y, z)]
    height = max(np.ptp(y), np.ptp(x) * size[1] / size[0]) + 5.0
    if width:
        height = width * size[1] / size[0]
    eye = middle[0] * r + middle[1] * u + middle[2] * f - f * (np.ptp(z) + 60.0)
    return ViewCamera(tuple(eye), tuple(f), tuple(u), ortho_height=float(height))


def trace(atoms, style: dict, towards, up, size=SIZE, spp: int = 96, width=None):
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.render.pathtrace import mitsuba_backend as mb
    from lumacryst.visual.build import Style, build_scene

    structure = Structure.from_ase(atoms)
    bonds = None if style.get("mode") == "space-filling" else detect_bonds(structure)
    data = DataCollection(structure=structure, bonds=bonds, source="figure")
    rs = build_scene(data, Style(projection="orthographic", **style))
    settings = mb.PathTraceSettings(size=size, spp=spp, lighting="studio")
    return mb.render(
        rs, camera(rs, towards, up, size, width), settings, mb.metal_mask_for(atoms.numbers)
    )


def turning(frames: int = 48, size=(480, 480)) -> None:
    """The polycrystal of two phases turning once, as an animated GIF."""
    from PIL import Image

    atoms, style, towards, up = _phases()
    pictures = []
    for k in range(frames):
        t = 2 * np.pi * k / frames
        x, y, z = towards
        view = (x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t), z)
        image = trace(atoms, style, view, up, size, spp=24, width=104.0)
        pictures.append(Image.fromarray(image).convert("RGB"))
    palette = pictures[0].quantize(96)
    flat = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    path = TURNING
    flat[0].save(path, save_all=True, append_images=flat[1:], duration=90, loop=0, optimize=True)
    print(f"wrote {path.name} ({path.stat().st_size // 1024} kB)", flush=True)


def main(names: list[str]) -> int:
    from PIL import Image

    for name, build in BUILD.items():
        if names and name not in names:
            continue
        image = trace(*build())
        path = OUT / f"{name}_pathtraced.jpg"
        Image.fromarray(image).convert("RGB").save(path, quality=88)
        print(f"wrote {path.name} ({path.stat().st_size // 1024} kB)", flush=True)
    if not names or "turning" in names:
        turning()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
