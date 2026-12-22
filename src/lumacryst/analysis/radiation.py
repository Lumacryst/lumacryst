"""Radiation damage (R37-R40): the recoil that starts a cascade, the Frenkel pairs
through it, the clusters the defects form, and displacements per atom.

Written from the papers, not from any code:

* Damage energy: Lindhard's partition in Robinson's fit, as used by Norgett, Robinson
  and Torrens, Nucl. Eng. Des. 33 (1975) 50 (the NRT standard).
* arc-dpa: Nordlund et al., Nat. Commun. 9 (2018) 1084.
* Defects are counted by Wigner-Seitz occupancy of the sites of a reference crystal,
  the usual measure in cascade studies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class RadiationError(ValueError):
    """The quantity cannot be worked out as asked."""


# ====================================================================== R37: recoil
#: The primary knock-on atom should not move further than this in one MD step.
STEP_LENGTH = 0.02  # Å


@dataclass
class RecoilReport:
    atom: int
    symbol: str
    energy: float  # eV, the recoil's own kinetic energy
    direction: np.ndarray  # unit vector, Cartesian
    speed: float  # Å/fs
    timestep: float  # fs: the atom moves STEP_LENGTH in one step
    temperature_before: float  # K
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        d = self.direction
        lines = [
            f"{self.symbol} atom {self.atom + 1}: {format_energy(self.energy)} along "
            f"({d[0]:.3f} {d[1]:.3f} {d[2]:.3f})",
            f"speed {self.speed:.4g} Å/fs ({self.speed * 100:.4g} km/s)",
            f"first time step no longer than {self.timestep:.3g} fs (the atom then moves "
            f"{STEP_LENGTH} Å a step); use a variable time step in the run",
        ]
        return "\n".join(lines + self.notes)


def format_energy(energy: float) -> str:
    """An energy in eV, keV or MeV."""
    for size, unit in ((1e6, "MeV"), (1e3, "keV")):
        if abs(energy) >= size:
            return f"{energy / size:g} {unit}"
    return f"{energy:g} eV"


def recoil_speed(mass: float, energy: float) -> float:
    """Speed in Å/fs of a mass (amu) with a kinetic energy (eV)."""
    from ase import units

    if mass <= 0:
        raise RadiationError("the atom has no mass")
    if energy < 0:
        raise RadiationError("a recoil energy cannot be negative")
    return float(np.sqrt(2.0 * energy / mass) * units.fs)


def direction_vector(cell, direction, crystal: bool = False) -> np.ndarray:
    """A unit vector from Cartesian components, or from a crystal direction [u v w]."""
    d = np.asarray(direction, float).reshape(3)
    if crystal:
        d = d @ np.asarray(cell, float)
    length = float(np.linalg.norm(d))
    if length < 1e-12:
        raise RadiationError("the direction has no length")
    return d / length


def set_recoil(atoms, index: int, energy: float, direction, crystal: bool = False,
               keep_thermal: bool = True):  # fmt: skip
    """Give one atom of an ASE ``Atoms`` a recoil: ``energy`` (eV) along ``direction``.

    With ``keep_thermal`` the recoil velocity is added to the velocity the atom has
    (the others keep theirs either way); without it, it replaces it. Returns the new
    atoms and a :class:`RecoilReport`."""
    from ase import units

    n = len(atoms)
    if not 0 <= int(index) < n:
        raise RadiationError(f"there is no atom {int(index) + 1}: the structure has {n}")
    index = int(index)
    unit = direction_vector(atoms.cell.array, direction, crystal)
    speed = recoil_speed(float(atoms.get_masses()[index]), float(energy))
    out = atoms.copy()
    velocities = out.get_velocities()
    velocities = np.zeros((n, 3)) if velocities is None else np.array(velocities, float)
    before = float(out.get_temperature()) if n > 1 else 0.0
    kick = unit * speed / units.fs  # ASE's unit of velocity
    velocities[index] = (velocities[index] if keep_thermal else 0.0) + kick
    out.set_velocities(velocities)
    notes = []
    if before < 1e-9:
        notes.append("the other atoms are at rest: draw thermal velocities first "
                     "(Dynamics → Velocities) for a cascade at a temperature")  # fmt: skip
    if energy > 0 and n < 10 * energy:
        notes.append(f"{n} atoms is small for {format_energy(energy)}: with fewer than "
                     "about ten atoms per eV the cascade usually reaches the edge of a "
                     "periodic box")  # fmt: skip
    return out, RecoilReport(
        atom=index, symbol=out.get_chemical_symbols()[index], energy=float(energy),
        direction=unit, speed=speed,
        timestep=(STEP_LENGTH / speed) if speed > 0 else float("inf"),
        temperature_before=before, notes=notes,
    )  # fmt: skip


# ================================================================ R40: displacements
#: Average threshold displacement energy E_d (eV) and the arc-dpa constants (b, c).
#: b and c: Nordlund et al., Nat. Commun. 9 (2018) 1084. E_d as tabulated with them
#: in Lin et al., arXiv:2307.12867 (table 2). E_d can always be typed.
ARC_DPA: dict[str, tuple[float, float, float]] = {
    "Fe": (40.0, -0.568, 0.286),
    "Ni": (40.0, -1.01, 0.23),
    "Cu": (29.0, -0.68, 0.16),
    "Pd": (41.0, -0.88, 0.15),
    "W": (90.0, -0.56, 0.12),
    "Pt": (44.0, -1.12, 0.11),
}


def damage_energy(energy: float, z1: int, a1: float, z2: int | None = None,
                  a2: float | None = None) -> float:  # fmt: skip
    """The part of a recoil's energy (eV) that goes into atomic collisions, the rest
    being lost to electrons: Lindhard's partition in Robinson's fit.

    ``z1, a1`` are the recoil's atomic number and mass (amu), ``z2, a2`` the target's
    (the same when left out)."""
    z2 = z1 if z2 is None else z2
    a2 = a1 if a2 is None else a2
    if energy < 0:
        raise RadiationError("an energy cannot be negative")
    if min(z1, z2) < 1 or min(a1, a2) <= 0:
        raise RadiationError("atomic numbers and masses must be positive")
    if energy == 0:
        return 0.0
    both = z1 ** (2 / 3) + z2 ** (2 / 3)
    k = (0.0793 * z1 ** (2 / 3) * z2**0.5 * (a1 + a2) ** 1.5
         / (both**0.75 * a1**1.5 * a2**0.5))  # fmt: skip
    reduced = energy * a2 / ((a1 + a2) * 30.724 * z1 * z2 * both**0.5)
    g = 3.4008 * reduced ** (1 / 6) + 0.40244 * reduced**0.75 + reduced
    return float(energy / (1.0 + k * g))


def nrt(damage: float, threshold: float) -> float:
    """Displacements by the NRT model for a damage energy and a threshold (eV)."""
    if threshold <= 0:
        raise RadiationError("the threshold displacement energy must be positive")
    if damage < threshold:
        return 0.0
    if damage < 2.0 * threshold / 0.8:
        return 1.0
    return float(0.8 * damage / (2.0 * threshold))


def arc_efficiency(damage: float, threshold: float, b: float, c: float) -> float:
    """The arc-dpa survival fraction ξ: 1 at the onset of multiplication, c at high energy."""
    onset = 2.0 * threshold / 0.8
    if damage <= onset:
        return 1.0
    return float((1.0 - c) * (damage / onset) ** b + c)


def arc_dpa(damage: float, threshold: float, b: float, c: float) -> float:
    """Displacements by the arc-dpa model (athermal recombination corrected)."""
    return nrt(damage, threshold) * arc_efficiency(damage, threshold, b, c)


@dataclass
class DisplacementReport:
    symbol: str
    energy: float  # eV, the recoil
    damage: float  # eV
    threshold: float  # eV
    nrt: float
    arc: float | None  # None: no arc-dpa constants for this element
    efficiency: float | None

    def summary(self) -> str:
        lines = [
            f"{self.symbol}: recoil {format_energy(self.energy)}, damage energy "
            f"{format_energy(round(self.damage, 1))} "
            f"({100 * self.damage / self.energy if self.energy else 0:.0f} %)",
            f"E_d = {self.threshold:g} eV",
            f"NRT: {self.nrt:.1f} displacements",
        ]
        if self.arc is None:
            lines.append("arc-dpa: no constants for this element (give b and c)")
        else:
            lines.append(f"arc-dpa: {self.arc:.1f} displacements "
                         f"(survival {100 * self.efficiency:.0f} % of NRT)")  # fmt: skip
        return "\n".join(lines)


def displacements(energy: float, symbol: str, threshold: float | None = None,
                  b: float | None = None, c: float | None = None,
                  is_damage_energy: bool = False) -> DisplacementReport:  # fmt: skip
    """NRT and arc-dpa displacements of a self-recoil of ``energy`` (eV) in an element.

    ``is_damage_energy``: ``energy`` is already the damage energy (what an MD cascade
    without electronic stopping is started with)."""
    from ase.data import atomic_masses, atomic_numbers

    if symbol not in atomic_numbers:
        raise RadiationError(f"{symbol!r} is not an element")
    known = ARC_DPA.get(symbol)
    if threshold is None:
        if known is None:
            raise RadiationError(f"no threshold displacement energy is tabulated for {symbol}: "
                                 "give one")  # fmt: skip
        threshold = known[0]
    if b is None and c is None and known is not None:
        b, c = known[1], known[2]
    z = int(atomic_numbers[symbol])
    damage = float(energy) if is_damage_energy else damage_energy(
        float(energy), z, float(atomic_masses[z])
    )  # fmt: skip
    count = nrt(damage, threshold)
    have = b is not None and c is not None
    return DisplacementReport(
        symbol=symbol, energy=float(energy), damage=damage, threshold=float(threshold),
        nrt=count,
        arc=arc_dpa(damage, threshold, b, c) if have else None,
        efficiency=arc_efficiency(damage, threshold, b, c) if have else None,
    )  # fmt: skip


# ======================================================== R38: Frenkel pairs in time
class SiteLattice:
    """The sites of a reference crystal, ready to be asked which site each atom of a
    frame is nearest to (its Wigner-Seitz cell), across periodic boundaries. The
    search tree is built once and used for every frame."""

    def __init__(self, reference):
        from scipy.spatial import cKDTree

        ref = reference.to_ase() if hasattr(reference, "to_ase") else reference
        self.sites = np.asarray(ref.positions, float).reshape(-1, 3)
        self.cell = np.asarray(ref.cell.array, float).reshape(3, 3)
        self.pbc = np.asarray(ref.pbc, bool).reshape(3)
        if not len(self.sites):
            raise RadiationError("the reference has no sites")
        if self.pbc.any() and abs(np.linalg.det(self.cell)) < 1e-9:
            raise RadiationError("the reference has no cell")
        shifts = [np.zeros(3)]
        for axis in np.flatnonzero(self.pbc):
            shifts = [s + k * self.cell[axis] for s in shifts for k in (-1, 0, 1)]
        wrapped = self._wrap(self.sites)
        self._owner = np.tile(np.arange(len(self.sites)), len(shifts))
        self._tree = cKDTree(np.concatenate([wrapped + s for s in shifts]))

    def __len__(self) -> int:
        return len(self.sites)

    def _wrap(self, points) -> np.ndarray:
        if not self.pbc.any():
            return np.asarray(points, float)
        frac = np.asarray(points, float) @ np.linalg.inv(self.cell)
        frac[:, self.pbc] %= 1.0
        return frac @ self.cell

    def occupancy(self, positions) -> tuple[np.ndarray, np.ndarray]:
        """(atoms in each site's cell, the site of each atom)."""
        positions = np.asarray(positions, float).reshape(-1, 3)
        _, nearest = self._tree.query(self._wrap(positions))
        site_of_atom = self._owner[nearest]
        return np.bincount(site_of_atom, minlength=len(self.sites)), site_of_atom

    def defects(self, structure) -> DefectFrame:
        now = structure.to_ase() if hasattr(structure, "to_ase") else structure
        occupancy, site_of_atom = self.occupancy(now.positions)
        crowded = np.flatnonzero(occupancy > 1)
        return DefectFrame(np.flatnonzero(occupancy == 0), crowded, occupancy[crowded] - 1,
                           site_of_atom)  # fmt: skip


@dataclass
class DefectFrame:
    """The point defects of one frame against the reference crystal."""

    vacancies: np.ndarray  # indices of empty reference sites
    interstitial_sites: np.ndarray  # indices of sites holding more than one atom
    extra: np.ndarray  # atoms beyond the first, for each of those sites
    site_of_atom: np.ndarray

    @property
    def n_vacancies(self) -> int:
        return len(self.vacancies)

    @property
    def n_interstitials(self) -> int:
        return int(self.extra.sum())


def frame_defects(reference, structure) -> DefectFrame:
    """Vacancies and interstitials of ``structure`` against ``reference`` (both ASE
    Atoms or LumaCryst structures). For many frames, make one :class:`SiteLattice`."""
    lattice = reference if isinstance(reference, SiteLattice) else SiteLattice(reference)
    return lattice.defects(structure)


@dataclass
class FrenkelSeries:
    frames: np.ndarray
    vacancies: np.ndarray
    interstitials: np.ndarray
    timestep: float | None = None  # fs between consecutive trajectory frames

    @property
    def peak(self) -> int:
        return int(self.vacancies.max()) if len(self.vacancies) else 0

    @property
    def peak_frame(self) -> int:
        return int(self.frames[int(np.argmax(self.vacancies))]) if len(self.frames) else 0

    @property
    def surviving(self) -> int:
        return int(self.vacancies[-1]) if len(self.vacancies) else 0

    @property
    def times(self) -> np.ndarray | None:
        """Time of each frame in ps, when the time between frames is known."""
        if self.timestep is None:
            return None
        return self.frames * self.timestep / 1000.0

    def summary(self) -> str:
        if not len(self.frames):
            return "no frames"
        when = f"frame {self.peak_frame + 1}"
        if self.timestep is not None:
            when += f", {self.peak_frame * self.timestep / 1000.0:.3g} ps"
        lines = [
            f"{len(self.frames)} frames analysed",
            f"peak: {self.peak} Frenkel pairs ({when})",
            f"surviving at the end: {self.surviving} Frenkel pairs",
        ]
        if self.peak:
            lines.append(f"{100 * self.surviving / self.peak:.0f} % of the peak survives")
        if (self.vacancies != self.interstitials).any():
            lines.append(
                "vacancies and interstitials differ in number in some frames: "
                "the structure and the reference hold different numbers of atoms"
            )
        return "\n".join(lines)

    def table(self) -> str:
        times = self.times
        head = "frame" + (",time_ps" if times is not None else "") + ",vacancies,interstitials"
        rows = [head]
        for k, frame in enumerate(self.frames):
            when = f",{times[k]:.6g}" if times is not None else ""
            rows.append(f"{int(frame) + 1}{when},{int(self.vacancies[k])},"
                        f"{int(self.interstitials[k])}")  # fmt: skip
        return "\n".join(rows) + "\n"


def frenkel_pairs(reference, frames, indices=None, timestep: float | None = None,
                  progress=None) -> FrenkelSeries:  # fmt: skip
    """Frenkel pairs in each of ``frames`` (an iterable of structures) against
    ``reference``. ``indices``: the trajectory frame number of each, for the time
    axis. ``progress(done)`` may raise to stop."""
    vacancies, interstitials = [], []
    lattice = reference if isinstance(reference, SiteLattice) else SiteLattice(reference)
    for done, frame in enumerate(frames):
        found = lattice.defects(frame)
        vacancies.append(found.n_vacancies)
        interstitials.append(found.n_interstitials)
        if progress is not None:
            progress(done + 1)
    if not vacancies:
        raise RadiationError("there are no frames to analyse")
    numbers = np.arange(len(vacancies)) if indices is None else np.asarray(list(indices), int)
    return FrenkelSeries(numbers, np.asarray(vacancies, int), np.asarray(interstitials, int),
                         timestep)  # fmt: skip


# ============================================================ R39: defect clusters
@dataclass
class DefectClusters:
    cutoff: float
    vacancy_sizes: np.ndarray  # vacancies in each cluster, largest first
    interstitial_sizes: np.ndarray  # interstitial atoms in each cluster, largest first

    @staticmethod
    def _line(name: str, sizes: np.ndarray) -> str:
        total = int(sizes.sum())
        if not total:
            return f"{name}: none"
        clustered = int(sizes[sizes > 1].sum())
        return (f"{name}: {total} in {len(sizes)} groups; largest {int(sizes[0])}; "
                f"{100 * clustered / total:.0f} % in clusters of two or more")  # fmt: skip

    def summary(self) -> str:
        return "\n".join([
            f"defects joined within {self.cutoff:.2f} Å",
            self._line("vacancies", self.vacancy_sizes),
            self._line("interstitials", self.interstitial_sizes),
        ])  # fmt: skip

    def histogram(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """(cluster size, number of clusters of that size)."""
        sizes = self.vacancy_sizes if kind == "vacancies" else self.interstitial_sizes
        if not len(sizes):
            return np.array([], int), np.array([], int)
        return np.unique(sizes, return_counts=True)

    def table(self) -> str:
        rows = ["kind,cluster_size,clusters"]
        for kind in ("vacancies", "interstitials"):
            for size, count in zip(*self.histogram(kind), strict=True):
                rows.append(f"{kind},{int(size)},{int(count)}")
        return "\n".join(rows) + "\n"


def _joined(points, weights, cell, pbc, cutoff: float) -> np.ndarray:
    """Sum of ``weights`` in each group of ``points`` joined within ``cutoff``."""
    from ase import Atoms

    from lumacryst.analysis.clusters import find_clusters

    if not len(points):
        return np.array([], int)
    if len(points) == 1:
        return np.array([int(weights[0])])
    group = Atoms("H" * len(points), positions=points, cell=cell, pbc=pbc)
    found = find_clusters(group, cutoff)
    sizes = [int(np.asarray(weights)[c.atoms].sum()) for c in found.clusters]
    return np.array(sorted(sizes, reverse=True), int)


def defect_clusters(reference, defects: DefectFrame, cutoff: float) -> DefectClusters:
    """Group the vacancies, and the interstitials, that lie within ``cutoff`` (Å) of
    one another, by the reference sites they belong to."""
    if cutoff <= 0:
        raise RadiationError("the cutoff must be positive")
    lattice = reference if isinstance(reference, SiteLattice) else SiteLattice(reference)
    sites = lattice.sites
    return DefectClusters(
        float(cutoff),
        _joined(sites[defects.vacancies], np.ones(defects.n_vacancies, int),
                lattice.cell, lattice.pbc, cutoff),
        _joined(sites[defects.interstitial_sites], defects.extra, lattice.cell, lattice.pbc,
                cutoff),
    )  # fmt: skip


def suggested_cluster_cutoff(reference) -> float:
    """Half-way between the second and third neighbour shells of the reference: the
    usual choice (defects up to second neighbours count as one cluster)."""
    from lumacryst.core.neighbors import neighbor_list

    ref = reference.to_ase() if hasattr(reference, "to_ase") else reference
    if len(ref) < 2:
        return 3.0
    sample = ref[: min(len(ref), 400)] if not ref.pbc.any() else ref
    reach = 2.0
    for _ in range(6):
        i, d = neighbor_list("id", sample, reach)
        first = d[i == 0] if len(d) else d
        shells = np.unique(np.round(np.sort(first), 2))
        if len(shells) >= 3:
            return float((shells[1] + shells[2]) / 2)
        reach *= 1.5
    return float(reach / 1.5)
