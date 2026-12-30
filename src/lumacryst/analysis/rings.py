"""Ring statistics of a bonded network (N10).

A ring is a closed path of bonds. Which closed paths count is a matter of
definition, and the two in common use are both here:

* **King's** (S. V. King, Nature 213, 1112 (1967)): for an atom and two of its
  neighbours, the shortest path between those two neighbours that does not pass
  through the atom, closed through it. Every pair of neighbours of every atom gives
  the ring(s) of that shortest length.
* **primitive** rings (Yuan & Cormack, Comput. Mater. Sci. 24, 343 (2002); also
  "irreducible"): rings that cannot be split into two smaller ones, tested here by
  the shortest-path criterion -- a ring is primitive when, for every pair of its
  atoms, going round the ring the short way is as short as any path in the whole
  network. That removes the large rings King's rule admits around a small one.

Rings are counted once each, whatever atom or direction they were found from. The
network is periodic: a path is followed through the cell faces, and a path that
comes back to the same atom in a *different* image is not a ring but a line through
the crystal, so image offsets are carried along and must cancel. The search is
bounded by ``max_size``; a network whose rings are larger than that reports none
of them, and says so.

Checked against networks whose rings are known: diamond (only 6-rings, two per
atom, twelve through each atom), graphene (one hexagon per two atoms), and the
sodalite-like square-and-hexagon net.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.cancel import tracked


class RingError(ValueError):
    """The rings cannot be found as asked."""


@dataclass
class RingStatistics:
    rings: list[tuple[int, ...]]  # atom indices in order round each ring
    n_atoms: int  # atoms of the network (those with bonds)
    method: str
    max_size: int
    notes: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> np.ndarray:
        return np.array([len(r) for r in self.rings], int)

    def counts(self) -> dict[int, int]:
        sizes, n = np.unique(self.sizes, return_counts=True)
        return {int(s): int(c) for s, c in zip(sizes, n, strict=True)}

    def per_atom(self) -> dict[int, float]:
        """Rings of each size per network atom (R_C of the literature)."""
        return {s: c / max(self.n_atoms, 1) for s, c in self.counts().items()}

    def through_atom(self, total_atoms: int) -> np.ndarray:
        """Number of rings each atom takes part in."""
        out = np.zeros(total_atoms, int)
        for ring in self.rings:
            out[list(ring)] += 1
        return out

    def summary(self) -> str:
        lines = [f"{len(self.rings)} {self.method} ring(s) up to {self.max_size} atoms in a "
                 f"network of {self.n_atoms} atoms"]  # fmt: skip
        for size, count in self.counts().items():
            lines.append(f"  {size}-rings: {count}  ({count / max(self.n_atoms, 1):.3f} per atom)")
        return "\n".join(lines + self.notes)


def _adjacency(atoms, cutoff, elements, pairs):
    from ase.neighborlist import natural_cutoffs

    from lumacryst.core.neighbors import neighbor_list

    if pairs is not None:  # bonds given as (i, j, offset) rows
        i, j, shift = pairs
    else:
        cut = cutoff if cutoff else natural_cutoffs(atoms, mult=1.15)
        i, j, shift = neighbor_list("ijS", atoms, cut)
    i, j, shift = np.asarray(i, int), np.asarray(j, int), np.asarray(shift, int).reshape(-1, 3)
    if elements:
        symbols = np.array(atoms.get_chemical_symbols())
        ok = np.isin(symbols, list(elements))
        keep = ok[i] & ok[j]
        i, j, shift = i[keep], j[keep], shift[keep]
    adj: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(len(atoms))]
    seen = set()
    for a, b, s in zip(i.tolist(), j.tolist(), shift.tolist(), strict=True):
        s = tuple(s)
        if a == b and s == (0, 0, 0):
            continue
        if (a, b, s) not in seen:
            seen.add((a, b, s))
            adj[a].append((b, s))
        back = (b, a, (-s[0], -s[1], -s[2]))
        if back not in seen:
            seen.add(back)
            adj[b].append((a, back[2]))
    return adj


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _shortest_paths(adj, start, goal, banned, limit):
    """Every shortest path from node ``start`` to node ``goal`` (nodes are (atom,
    image)), not through ``banned``, of at most ``limit`` bonds."""
    if start == goal:
        return []
    dist = {start: 0}
    parents: dict = {start: []}
    queue = deque([start])
    found = None
    while queue:
        node = queue.popleft()
        d = dist[node]
        if found is not None and d >= found:
            break
        if d >= limit:
            continue
        atom, image = node
        for nxt, s in adj[atom]:
            other = (nxt, _add(image, s))
            if other == banned:
                continue
            if other not in dist:
                dist[other] = d + 1
                parents[other] = [node]
                queue.append(other)
                if other == goal:
                    found = d + 1
            elif dist[other] == d + 1:
                parents[other].append(node)
    if found is None:
        return []
    paths = []

    def walk(node, tail):
        if node == start:
            paths.append([start, *tail])
            return
        for p in parents[node]:
            walk(p, [node, *tail])

    walk(goal, [])
    return paths


def _canonical(nodes) -> tuple:
    """A ring as a tuple that is the same from any starting atom and direction."""
    atoms = [n[0] for n in nodes]
    k = len(atoms)
    best = None
    for seq in (atoms, atoms[::-1]):
        for r in range(k):
            cand = tuple(seq[r:] + seq[:r])
            if best is None or cand < best:
                best = cand
    return best


def _distance(adj, a, b, limit):
    """Bonds on the shortest path between two nodes (limit + 1 if longer)."""
    if a == b:
        return 0
    dist = {a: 0}
    queue = deque([a])
    while queue:
        node = queue.popleft()
        d = dist[node]
        if d >= limit:
            continue
        atom, image = node
        for nxt, s in adj[atom]:
            other = (nxt, _add(image, s))
            if other not in dist:
                if other == b:
                    return d + 1
                dist[other] = d + 1
                queue.append(other)
    return limit + 1


def _is_primitive(adj, nodes) -> bool:
    k = len(nodes)
    for x in range(k):
        for y in range(x + 2, k):
            along = min(y - x, k - (y - x))
            if along < 2:
                continue
            if _distance(adj, nodes[x], nodes[y], along) < along:
                return False
    return True


def ring_statistics(atoms, max_size: int = 10, method: str = "primitive", cutoff=None,
                    elements=(), bonds=None, progress=None) -> RingStatistics:  # fmt: skip
    """Rings of the network of ``atoms`` (an ASE Atoms or LumaCryst Structure).

    ``cutoff``: a bond length for every pair, or None for covalent radii x 1.15.
    ``elements``: only these atoms are part of the network. ``bonds``: (i, j,
    offsets) to use instead of a cutoff -- the bonds the viewer draws, say.
    """
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    if method not in ("primitive", "king"):
        raise RingError("the method is 'primitive' or 'king'")
    if not 3 <= max_size <= 40:
        raise RingError("the largest ring must be between 3 and 40 atoms")
    adj = _adjacency(atoms, cutoff, elements, bonds)
    network = [a for a in range(len(atoms)) if adj[a]]
    if not network:
        raise RingError("there are no bonds between these atoms: check the cutoff")
    zero = (0, 0, 0)
    found: dict[tuple, list] = {}
    for count, a in enumerate(tracked(network, lambda _a: "atoms")):
        centre = (a, zero)
        nbrs = [(b, s) for b, s in adj[a]]
        for x in range(len(nbrs)):
            for y in range(x + 1, len(nbrs)):
                start, goal = nbrs[x], nbrs[y]
                for path in _shortest_paths(adj, start, goal, centre, max_size - 2):
                    nodes = [centre, *path]
                    if len({n[0] for n in nodes}) != len(nodes):
                        continue  # the same atom twice: wraps the cell, not a ring
                    key = _canonical(nodes)
                    if key not in found:
                        found[key] = nodes
        if progress is not None and count % 200 == 0:
            progress(count, len(network))
    notes = []
    if method == "primitive":
        found = {
            k: found[k]
            for k in tracked(list(found), lambda _k: "rings")
            if _is_primitive(adj, found[k])
        }
    rings = sorted(found, key=lambda r: (len(r), r))
    if not rings:
        notes.append(f"no ring of {max_size} atoms or fewer: raise the largest size, or check "
                     "the bonds")  # fmt: skip
    return RingStatistics(rings, len(network), method, int(max_size), notes)
