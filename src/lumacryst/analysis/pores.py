"""Pores and voids of a periodic structure (N14, N15, N16).

Atoms are hard spheres. On a grid over the cell, the *clearance* of a point is its
distance to the surface of the nearest atom,

    d(x) = min_i ( |x − r_i| − R_i ),

taken over every periodic image. Everything here is read off that one field:

* the **largest included sphere** is where d is greatest (twice that is its diameter,
  D_i): the biggest cavity;
* the **largest free sphere** is the largest sphere that can travel through the
  structure for ever: the largest r for which the region d ≥ r connects to its own
  periodic image. Its diameter D_f is the pore-limiting diameter, the size of the
  narrowest window on the widest path;
* the **accessible volume** for a probe of radius r_p is where d ≥ r_p (where the
  probe's centre can be); of that, the part on paths that run through the structure
  is reachable from outside and the rest is closed pockets;
* the **channels** are along the lattice directions in which that region repeats:
  none (cages), one (tubes), two (layers) or three.
* the **accessible surface** is the area traced by the probe's centre rolling over the
  atoms (Shrake & Rupley 1973): points on each atom's sphere of radius R_i + r_p that
  are not inside another's.

Whether a region reaches its own image is decided exactly rather than by looking at
a few copies of the cell: the grid points are labelled inside one cell, labels that
touch across a face are joined with the lattice step that takes one to the other,
and a region percolates when going round a loop of joins adds up to a lattice
vector that is not zero.

Cavities and windows are found on the grid and then refined: the cavity by climbing
to the true maximum, the window by taking the widest point of the plane through the
atoms round it. A window that is not a ring of atoms in one plane keeps its grid
value, which is low by up to the grid spacing. Zeo++ does this job with a Voronoi network and is the
tool for a paper; this is the quick answer inside the app, written from the
definitions above.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.cancel import tracked

RADII = ("vdw", "covalent")
AVOGADRO = 6.02214076e23


class PoreError(ValueError):
    pass


def radii_of(atoms, kind: str = "vdw", scale: float = 1.0) -> np.ndarray:
    from ase.data import covalent_radii, vdw_radii

    if kind not in RADII:
        raise PoreError(f"unknown kind of radius {kind!r}; choose from {RADII}")
    table = vdw_radii if kind == "vdw" else covalent_radii
    r = np.array([table[z] for z in atoms.numbers], float)
    missing = ~np.isfinite(r)
    if missing.any():  # no van der Waals radius tabulated: a generous covalent one
        r[missing] = np.array([covalent_radii[z] for z in atoms.numbers[missing]]) + 0.8
    if scale <= 0:
        raise PoreError("the radii cannot be scaled by zero or less")
    return r * scale


def _images(atoms, reach: float):
    """Positions and atom indices of every image within ``reach`` of the cell."""
    cell = atoms.cell.array
    heights = atoms.cell.volume / np.array(
        [
            np.linalg.norm(np.cross(cell[1], cell[2])),
            np.linalg.norm(np.cross(cell[2], cell[0])),
            np.linalg.norm(np.cross(cell[0], cell[1])),
        ]
    )
    n = np.ceil(reach / heights).astype(int)
    shifts = np.array(
        [
            (i, j, k)
            for i in range(-n[0], n[0] + 1)
            for j in range(-n[1], n[1] + 1)
            for k in range(-n[2], n[2] + 1)
        ],
        float,
    )
    frac = atoms.get_scaled_positions() % 1.0
    every = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    index = np.tile(np.arange(len(atoms)), len(shifts))
    margin = reach / heights
    keep = np.all((every > -margin) & (every < 1 + margin), axis=1)
    return every[keep] @ cell, index[keep]


#: Grid points looked up at once, between two looks at the Stop button.
BLOCK = 100_000


class _Clearance:
    """d(x) for any points, with a tree per distinct radius."""

    def __init__(self, atoms, radii, reach: float):
        from scipy.spatial import cKDTree

        positions, index = _images(atoms, reach)
        self.trees = [(float(r), cKDTree(positions[radii[index] == r])) for r in np.unique(radii)]

    def rim(self, point, slack: float = 0.05) -> np.ndarray:
        """Centres of the atoms round ``point``: the three nearest by clearance, and
        any others within ``slack`` of the third. At a window these are its rim."""
        found = []
        for r, tree in self.trees:
            distance, index = tree.query(point, k=min(8, tree.n))
            for dist, k in zip(np.atleast_1d(distance), np.atleast_1d(index), strict=True):
                found.append((dist - r, tuple(tree.data[k])))
        found.sort(key=lambda f: f[0])
        if len(found) < 3:
            return np.array([f[1] for f in found])
        return np.array([centre for gap, centre in found if gap <= found[2][0] + slack])

    def __call__(self, points) -> np.ndarray:
        points = np.atleast_2d(points)
        best = np.full(len(points), np.inf)
        if len(points) < BLOCK:  # a point or a few, asked for thousands of times
            for r, tree in self.trees:
                best = np.minimum(best, tree.query(points)[0] - r)
            return best
        for start in tracked(range(0, len(points), BLOCK), lambda _k: "grid points"):
            part = slice(start, start + BLOCK)
            for r, tree in self.trees:
                best[part] = np.minimum(best[part], tree.query(points[part])[0] - r)
        return best


@dataclass
class PoreResult:
    largest_included: float  # Å, diameter D_i
    largest_free: float  # Å, diameter D_f (0 when nothing passes through)
    centre: np.ndarray  # where the largest included sphere is
    probe: float  # Å, radius
    void_fraction: float  # of the cell not inside any atom
    accessible_fraction: float  # where the probe's centre fits, on through paths
    pocket_fraction: float  # where it fits but cannot be reached
    dimensionality: int  # of the channels the probe can travel
    directions: list[tuple[int, int, int]]  # lattice vectors along the channels
    surface_area: float  # Å², accessible, per cell
    volume: float  # Å³, of the cell
    mass: float  # amu, of the cell
    spacing: float  # Å, of the grid
    lining: np.ndarray  # atoms that touch the largest sphere
    notes: list[str] = field(default_factory=list)

    @property
    def area_per_volume(self) -> float:
        """m² per cm³."""
        return self.surface_area / self.volume * 1e4

    @property
    def area_per_mass(self) -> float:
        """m² per gram."""
        return self.surface_area * 1e-20 * AVOGADRO / self.mass if self.mass else 0.0

    @property
    def density(self) -> float:
        """g/cm³."""
        return self.mass / AVOGADRO / (self.volume * 1e-24)

    def summary(self) -> str:
        kinds = {
            0: "no channels: the space is closed cages, or none",
            1: "channels along one direction (tubes)",
            2: "channels in two directions (layers)",
            3: "channels in all three directions",
        }
        lines = [
            f"Largest cavity: a sphere of diameter {self.largest_included:.2f} Å fits.",
            f"Largest sphere that can pass through: {self.largest_free:.2f} Å "
            "(the pore-limiting diameter).",
            f"For a probe of radius {self.probe:.2f} Å: {kinds[self.dimensionality]}"
            + (
                " " + ", ".join(f"[{a} {b} {c}]" for a, b, c in self.directions)
                if self.directions
                else ""
            )
            + ".",
            f"Empty space {100 * self.void_fraction:.1f} % of the cell; the probe's centre "
            f"can reach {100 * self.accessible_fraction:.1f} %"
            + (
                f", and {100 * self.pocket_fraction:.1f} % more is closed pockets"
                if self.pocket_fraction > 5e-4
                else ""
            )
            + ".",
            f"Accessible surface {self.surface_area:.1f} Å² per cell = "
            f"{self.area_per_volume:.0f} m²/cm³ = {self.area_per_mass:.0f} m²/g "
            f"(density {self.density:.3f} g/cm³).",
            f"Found on a grid of {self.spacing:.2f} Å and refined.",
        ]
        return "\n".join(lines + self.notes)


def _grid(atoms, spacing: float, limit: int = 4_000_000):
    lengths = atoms.cell.lengths()
    n = np.maximum(4, np.ceil(lengths / spacing).astype(int))
    if int(np.prod(n)) > limit:
        factor = (np.prod(n) / limit) ** (1 / 3)
        n = np.maximum(4, np.floor(n / factor).astype(int))
    axes = [(np.arange(k) + 0.5) / k for k in n]
    frac = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return n, frac, float(np.mean(lengths / n))


def percolation(mask: np.ndarray):
    """Which lattice directions a periodic region runs through.

    ``mask`` is the region on the grid of one cell. Returns (labels, vectors): the
    labelled pieces, and for each piece that reaches its own image a list of integer
    lattice vectors it repeats along."""
    from scipy.ndimage import label

    labels, count = label(mask)  # 6-neighbour pieces inside the cell
    if count == 0:
        return labels, {}
    # joins across the three pairs of faces: (label on the far face, label on the near
    # face, the lattice step from one to the other)
    edges: dict[int, list[tuple[int, tuple[int, int, int]]]] = {k: [] for k in range(1, count + 1)}
    for axis in range(3):
        far = np.take(labels, -1, axis=axis).ravel()
        near = np.take(labels, 0, axis=axis).ravel()
        both = (far > 0) & (near > 0)
        step = tuple(int(axis == k) for k in range(3))
        back = tuple(-s for s in step)
        for a, b in set(zip(far[both].tolist(), near[both].tolist(), strict=True)):
            edges[a].append((b, step))
            edges[b].append((a, back))
    vectors: dict[int, list[tuple[int, int, int]]] = {}
    seen: dict[int, tuple[int, np.ndarray]] = {}
    for start in range(1, count + 1):
        if start in seen:
            continue
        # walk the pieces joined to this one, carrying which cell each was reached in;
        # arriving at a piece again in another cell is a loop round the lattice
        seen[start] = (start, np.zeros(3, int))
        found: set[tuple[int, int, int]] = set()
        stack = [start]
        while stack:
            here = stack.pop()
            offset = seen[here][1]
            for there, step in edges[here]:
                arrived = offset + np.array(step)
                if there not in seen:
                    seen[there] = (start, arrived)
                    stack.append(there)
                else:
                    loop = arrived - seen[there][1]
                    if loop.any():
                        found.add(tuple(int(x) for x in loop))
        if found:
            vectors[start] = sorted(found)
    # every piece of a group shares its group's vectors
    grouped = {}
    for piece, (root, _offset) in seen.items():
        if root in vectors:
            grouped[piece] = vectors[root]
    return labels, grouped


def _polish_window(clearance, d, points, lo: float, hi: float, slack: float) -> float:
    """The clearance at the narrowest window, better than the grid gives it.

    The grid points that are in the region at ``lo`` and gone at ``hi`` sit in that
    window. The window is the gap between the atoms round it, and a sphere passing
    through goes through the plane of their centres where it is widest: the largest
    clearance in that plane is the true value, a little above the grid's."""
    from scipy.optimize import minimize

    flat = d.ravel()
    bridge = np.nonzero((flat >= lo - 1e-9) & (flat < hi + 1e-9))[0]
    if len(bridge) == 0:
        return lo
    bridge = bridge[np.argsort(flat[bridge])][:12]
    values = []
    for k in bridge:
        start = points[k]
        rim = clearance.rim(start)
        if len(rim) < 3:
            continue
        centred = rim - rim.mean(axis=0)
        _u, s, vt = np.linalg.svd(centred)
        if s[1] < 1e-6 or (len(s) > 2 and s[2] > 0.25 * s[1]):
            continue  # the atoms do not lie in one plane: not a simple window
        origin = rim.mean(axis=0)
        e1, e2 = vt[0], vt[1]
        best = minimize(
            lambda uv, o=origin, a=e1, b=e2: -clearance(o + uv[0] * a + uv[1] * b)[0],
            [(start - origin) @ e1, (start - origin) @ e2],
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 300},
        )
        values.append(float(-best.fun))
    # the grid's value is a lower bound and cannot be low by more than about one
    # spacing; a plane that is not the window's gives a larger number, which is refused
    usable = [v for v in values if lo - 1e-6 <= v <= lo + slack]
    return min(usable) if usable else lo


def _rank(vectors) -> tuple[int, list[tuple[int, int, int]]]:
    """How many independent directions, and a short basis for them."""
    if not vectors:
        return 0, []
    m = np.array(sorted(set(vectors), key=lambda v: (sum(abs(x) for x in v), v)))
    basis: list[np.ndarray] = []
    for v in m:
        trial = np.array([*basis, v])
        if np.linalg.matrix_rank(trial) > len(basis):
            basis.append(v)
    out = []
    for v in basis:
        if v[np.nonzero(v)[0][0]] < 0:
            v = -v
        out.append(tuple(int(x) for x in v))
    return len(basis), out


def _sphere_points(count: int) -> np.ndarray:
    """Points spread evenly over the unit sphere (a golden-angle spiral)."""
    k = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * k / count)
    turn = np.pi * (1 + 5**0.5) * k
    return np.stack(
        [np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1
    )


def accessible_surface(atoms, radii, probe: float, points: int = 400) -> tuple[float, np.ndarray]:
    """Area of the surface the probe's centre traces, and each atom's share of it."""
    from scipy.spatial import cKDTree

    reach = radii + probe
    if len(atoms) == 0:
        return 0.0, np.zeros(0)
    positions, index = _images(atoms, 2 * float(reach.max()))
    tree = cKDTree(positions)
    unit = _sphere_points(points)
    home = atoms.get_scaled_positions() % 1.0 @ atoms.cell.array
    area = np.zeros(len(atoms))
    for a in tracked(range(len(atoms)), lambda _a: "surface of the atoms"):
        dots = home[a] + reach[a] * unit
        near = tree.query_ball_point(home[a], reach[a] + float(reach.max()))
        near = [k for k in near if not (index[k] == a and np.allclose(positions[k], home[a]))]
        exposed = np.ones(points, bool)
        if near:
            gap = np.linalg.norm(dots[:, None, :] - positions[near][None, :, :], axis=2)
            exposed = np.all(gap >= reach[index[near]][None, :] - 1e-9, axis=1)
        area[a] = 4 * np.pi * reach[a] ** 2 * exposed.mean()
    return float(area.sum()), area


def analyse(
    atoms,
    probe: float = 1.2,
    radii: str = "vdw",
    scale: float = 1.0,
    spacing: float = 0.15,
    surface_points: int = 400,
    custom=None,
) -> PoreResult:
    """Cavities, windows, channels, accessible volume and surface of a periodic cell.
    ``custom`` maps element symbols to radii in Å, overriding the table."""
    from scipy.optimize import minimize

    if len(atoms) == 0:
        raise PoreError("there are no atoms")
    if atoms.cell.rank < 3 or not all(atoms.pbc):
        raise PoreError(
            "pores are measured in a periodic cell: this structure is not "
            "periodic in all three directions"
        )
    if probe < 0 or spacing <= 0:
        raise PoreError("the probe cannot be negative and the grid spacing must be positive")
    r = radii_of(atoms, radii, scale)
    if custom:
        symbols = atoms.get_chemical_symbols()
        for k, s in enumerate(symbols):
            if s in custom:
                r[k] = float(custom[s])
    shape, frac, used = _grid(atoms, spacing)
    reach = float(0.5 * atoms.cell.lengths().max() + r.max() + 2.0)
    clearance = _Clearance(atoms, r, min(reach, 14.0 + r.max()))
    d = clearance(frac @ atoms.cell.array).reshape(shape)

    # the largest cavity: polish the best few grid points
    best, centre = -np.inf, None
    flat = np.argsort(d.ravel())[::-1][:6]
    for k in flat:
        start = frac[k] @ atoms.cell.array
        polished = minimize(
            lambda x: -clearance(x)[0],
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400},
        )
        if -polished.fun > best:
            best, centre = float(-polished.fun), polished.x
    largest_included = max(0.0, 2 * best)

    # the largest free sphere: the highest clearance at which the region still percolates
    def passes(radius: float) -> bool:
        return bool(percolation(d >= radius)[1])

    lo, hi = 0.0, max(best, 0.0)
    if hi <= 0 or not passes(0.0):
        free = 0.0
    else:
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if passes(mid) else (lo, mid)
        free = _polish_window(clearance, d, frac @ atoms.cell.array, lo, hi, 1.5 * used)
    largest_free = min(2 * free, largest_included)

    fits = d >= probe
    labels, through = percolation(fits)
    on_paths = np.isin(labels, list(through)) if through else np.zeros_like(fits)
    rank, directions = _rank([v for vs in through.values() for v in vs])
    area, _per_atom = accessible_surface(atoms, r, probe, surface_points)
    notes = []
    if largest_included <= 0:
        notes.append(
            "The atoms' spheres fill the cell: there is no empty space at these "
            "radii. Covalent radii, or a smaller scale, leave more."
        )
    if 2 * probe > largest_included > 0:
        notes.append("The probe is larger than the largest cavity: nothing is accessible to it.")
    elif rank == 0 and fits.any():
        notes.append(
            "The probe fits in cavities but cannot move between them: the windows "
            f"are narrower than {2 * probe:.2f} Å."
        )
    from ase.geometry import find_mic

    apart = find_mic(atoms.positions - centre, atoms.cell, atoms.pbc)[1]
    lining = np.nonzero(apart - r <= best + 0.3)[0] if best > 0 else np.zeros(0, int)
    return PoreResult(
        largest_included,
        largest_free,
        np.asarray(centre),
        float(probe),
        float((d >= 0).mean()),
        float(on_paths.mean()),
        float((fits & ~on_paths).mean()),
        rank,
        directions,
        area,
        float(atoms.cell.volume),
        float(atoms.get_masses().sum()),
        used,
        lining,
        notes,
    )


@dataclass
class ProbeScan:
    diameters: np.ndarray  # Å, of the probe
    accessible: np.ndarray  # share of the cell its centre can reach on through paths
    pockets: np.ndarray  # share it fits in but cannot reach
    dimensionality: np.ndarray  # of the channels at each size


def scan(
    atoms,
    radii: str = "vdw",
    scale: float = 1.0,
    spacing: float = 0.2,
    steps: int = 30,
    custom=None,
) -> ProbeScan:
    """How the accessible space and the channels shrink as the probe grows: the
    picture that says which molecules get in and where they stop moving."""
    if atoms.cell.rank < 3 or not all(atoms.pbc):
        raise PoreError("pores are measured in a periodic cell")
    r = radii_of(atoms, radii, scale)
    if custom:
        for k, s in enumerate(atoms.get_chemical_symbols()):
            if s in custom:
                r[k] = float(custom[s])
    shape, frac, _used = _grid(atoms, spacing)
    d = _Clearance(atoms, r, 14.0 + r.max())(frac @ atoms.cell.array).reshape(shape)
    top = max(float(d.max()), 0.0)
    sizes = np.linspace(0.0, top, steps)
    accessible, pockets, dimension = [], [], []
    for size in tracked(sizes, lambda _s: "probe sizes"):
        fits = d >= size
        labels, through = percolation(fits)
        on_paths = np.isin(labels, list(through)) if through else np.zeros_like(fits)
        accessible.append(on_paths.mean())
        pockets.append((fits & ~on_paths).mean())
        dimension.append(_rank([v for vs in through.values() for v in vs])[0])
    return ProbeScan(2 * sizes, np.array(accessible), np.array(pockets), np.array(dimension))
