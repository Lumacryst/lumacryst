"""Are the subsurface sites the voids below the surface? (R46)

Checked against the crystal's own voids and their known geometry:

* **fcc(111)** (Pt, both faces): one octahedral and two tetrahedral voids per surface
  atom between the first two layers, the octahedral void straight under the fcc
  hollow, one tetrahedral void under the hcp hollow and one under each top atom;
  the octahedral void halfway between the layers, the tetrahedral voids a quarter of
  the layer spacing from the layer holding three of their four atoms;
* **distances against the bulk**: six atoms at a/2 round an octahedral void and four
  at a√3/4 round a tetrahedral one, the same as the interstitial finder (B11) gives
  for bulk platinum, to 1e-6 Å;
* **fcc(100)**: an octahedral void under each top atom (in the second layer's
  plane) and two tetrahedral voids per surface atom between the layers;
* **bcc(110)** (Fe): tetrahedral voids with four atoms at a√5/4 and distorted
  octahedral voids, two atoms at a/2 and four at a/√2, as in bulk iron (B11);
* **hcp(0001)** (Ru): the fcc(111) pattern, octahedral under the fcc hollow;
* **the bottom face** has the same voids as the top, with normals pointing out;
* **placing** an atom in a void puts it exactly at the void's centre.

Run: python validation/subsurface_sites.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
from ase.build import bcc110, bulk, fcc100, fcc111, hcp0001
from ase.geometry import get_distances

from lumacryst.builders.adsorption import find_sites
from lumacryst.builders.defects import interstitial_sites
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import AddAdsorbate

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<62} {got:>22}  (want {want})")


def shells(slab, sites, count):
    _, d = get_distances([s.position for s in sites], slab.positions, cell=slab.cell,
                         pbc=slab.pbc)  # fmt: skip
    return np.sort(d, axis=1)[:, :count]


def bulk_void(crystal, kind):
    found = [s for s in interstitial_sites(Structure.from_ase(crystal)) if s.kind.startswith(kind)]
    return found[0].distance


def _lateral(slab, p, q):
    """In-plane distance from the points p to q, by the minimum image."""
    cell2 = slab.cell.array[:2, :2]
    f = np.linalg.solve(cell2.T, (p - q).T).T
    return np.linalg.norm((f - np.round(f)) @ cell2, axis=-1)


def fcc111_case() -> None:
    a = 3.92
    slab = fcc111("Pt", (3, 3, 4), a=a, vacuum=10.0)
    st = Structure.from_ase(slab)
    heights = np.sort(slab.positions[:, 2])
    z = [heights[0]]
    for value in heights[1:]:  # the layers' exact heights, not rounded ones
        if value - z[-1] > 0.4:
            z.append(value)
    z = np.asarray(z)
    spacing = float(np.mean(np.diff(z)))
    oct_bulk = bulk_void(bulk("Pt", "fcc", a=a, cubic=True), "octahedral")
    tet_bulk = bulk_void(bulk("Pt", "fcc", a=a, cubic=True), "tetrahedral")
    for face in ("top", "bottom"):
        print(f"Pt(111), {face} face")
        print("-" * 104)
        sites = find_sites(st, face=face, depth="subsurface")
        counts = Counter((s.kind, s.morphology) for s in sites)
        want = {("octahedral", "under an fcc hollow"): 9, ("tetrahedral", "under an hcp hollow"): 9,
                ("tetrahedral", "under a top atom"): 9}  # fmt: skip
        check("1 octahedral + 2 tetrahedral voids per surface atom",
              ", ".join(f"{v}" for v in counts.values()), "9, 9, 9", counts == want)  # fmt: skip
        sign = 1 if face == "top" else -1
        layer1 = z[-1] if face == "top" else z[0]
        surface = find_sites(st, face=face)
        fcc_hollows = np.array([s.position[:2] for s in surface if s.kind == "fcc"])
        octa = [s for s in sites if s.kind == "octahedral"]
        tet_h = [s for s in sites if s.morphology == "under an hcp hollow"]
        tet_t = [s for s in sites if s.morphology == "under a top atom"]
        under = max(_lateral(slab, fcc_hollows, np.array(s.position[:2])).min() for s in octa)
        check("octahedral voids straight under fcc hollows", f"{under:.1e} Å", "< 1e-6",
              under < 1e-6)  # fmt: skip
        depth_o = np.array([sign * (layer1 - s.position[2]) for s in octa])
        depth_h = np.array([sign * (layer1 - s.position[2]) for s in tet_h])
        depth_t = np.array([sign * (layer1 - s.position[2]) for s in tet_t])
        check("octahedral: halfway between the layers", f"{depth_o.mean() / spacing:.6f}",
              "0.5", np.allclose(depth_o / spacing, 0.5, atol=1e-6))  # fmt: skip
        check("tetrahedral under hcp: a quarter below layer 1", f"{depth_h.mean() / spacing:.6f}",
              "0.25", np.allclose(depth_h / spacing, 0.25, atol=1e-6))  # fmt: skip
        check("tetrahedral under top: a quarter above layer 2", f"{depth_t.mean() / spacing:.6f}",
              "0.75", np.allclose(depth_t / spacing, 0.75, atol=1e-6))  # fmt: skip
        d_o, d_t = shells(slab, octa, 6), shells(slab, tet_h + tet_t, 4)
        check("six atoms round an octahedral void = bulk (B11)", f"{d_o.max():.6f} Å",
              f"{oct_bulk:.6f}", np.allclose(d_o, oct_bulk, atol=1e-6))  # fmt: skip
        check("four atoms round a tetrahedral void = bulk (B11)", f"{d_t.max():.6f} Å",
              f"{tet_bulk:.6f}", np.allclose(d_t, tet_bulk, atol=1e-6))  # fmt: skip
        normals = np.array([s.normal for s in sites])
        check("normals point out of the face", f"{normals[:, 2].mean():+.1f}", f"{sign:+.1f}",
              np.allclose(normals, [0, 0, sign]))  # fmt: skip
        if face == "top":
            data = DataCollection(structure=st)
            out = AddAdsorbate("H", octa[0].position, octa[0].normal, 0.0, site="octahedral")
            atoms = out.apply(data).structure.to_ase()
            h = atoms.positions[atoms.get_chemical_symbols().index("H")]
            off = float(np.linalg.norm(h - octa[0].position))
            check("an H placed in a void sits at its centre", f"{off:.1e} Å", "0", off < 1e-9)
        print()


def other_faces() -> None:
    print("fcc(100), bcc(110) and hcp(0001)")
    print("-" * 104)
    pt100 = fcc100("Pt", (3, 3, 4), a=3.92, vacuum=10.0)
    sites = find_sites(Structure.from_ase(pt100), depth="subsurface")
    counts = Counter((s.kind, s.morphology) for s in sites)
    want = {("octahedral", "under a top atom"): 9, ("tetrahedral", "under a bridge site"): 18}
    check("Pt(100): octahedral under each top atom, 2 tetrahedral each",
          ", ".join(str(v) for v in counts.values()), "9, 18", counts == want)  # fmt: skip
    octa = [s for s in sites if s.kind == "octahedral"]
    d = shells(pt100, octa, 6)
    check("Pt(100): six atoms at a/2 round the octahedral void", f"{d.max():.6f} Å", "1.960000",
          np.allclose(d, 1.96, atol=1e-6))  # fmt: skip

    a = 2.866
    fe = bcc110("Fe", (3, 3, 5), a=a, vacuum=10.0)
    sites = find_sites(Structure.from_ase(fe), depth="subsurface")
    tet = [s for s in sites if s.kind == "tetrahedral"]
    octa = [s for s in sites if s.kind == "octahedral"]
    tet_bulk = bulk_void(bulk("Fe", "bcc", a=a, cubic=True), "tetrahedral")
    d_t = shells(fe, tet, 4)
    ok = np.allclose(d_t, tet_bulk, atol=1e-6) and abs(tet_bulk - a * np.sqrt(5) / 4) < 1e-6
    check("Fe(110): tetrahedral, four atoms at a√5/4 = bulk (B11)", f"{d_t.max():.6f} Å",
          f"{tet_bulk:.6f}", ok)  # fmt: skip
    d_o = shells(fe, octa, 6)
    want_o = [a / 2] * 2 + [a / np.sqrt(2)] * 4
    check("Fe(110): octahedral, 2 atoms at a/2 and 4 at a/√2", f"{len(octa)} voids", "all",
          len(octa) > 0 and np.allclose(d_o, want_o, atol=1e-6))  # fmt: skip

    ru = hcp0001("Ru", (3, 3, 4), a=2.706, c=4.282, vacuum=10.0)
    counts = Counter((s.kind, s.morphology)
                     for s in find_sites(Structure.from_ase(ru), depth="subsurface"))  # fmt: skip
    want = {("octahedral", "under an fcc hollow"): 9, ("tetrahedral", "under an hcp hollow"): 9,
            ("tetrahedral", "under a top atom"): 9}  # fmt: skip
    check("Ru(0001): octahedral under the fcc hollow, as fcc(111)",
          ", ".join(str(v) for v in counts.values()), "9, 9, 9", counts == want)  # fmt: skip
    print()


if __name__ == "__main__":
    fcc111_case()
    other_faces()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
