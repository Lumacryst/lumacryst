"""Following a soft (imaginary) phonon mode into the structure it leads to (R19).

An imaginary frequency means the energy goes down, not up, when the atoms move
along that mode's eigenvector: the crystal is at a saddle point. Freezing the mode
in at a growing amplitude Q gives the energy curve E(Q) = E0 + a Q^2 + b Q^4 + ...;
with a < 0 and b > 0 it is a double well, its minimum at Q* = sqrt(-a / 2b) is the
distorted structure, and the well depth -a^2 / 4b is what the distortion gains.

* :func:`find` lists the imaginary modes at the q-points of the computed band path
  that a small supercell can hold (components with denominators up to 4), softest
  first, and notes any softer point that is not commensurate.
* :func:`pattern` is the real displacement pattern of a mode in that supercell, with
  Q the largest displacement of any atom in Å.
* :func:`energy_curve` freezes it in at several amplitudes with a built-in
  calculator; :func:`write_inputs` / :func:`read_runs` do the same through DFT runs.
* :func:`follow` puts the structure at the minimum, relaxes it if asked, and says
  how the space group changed.

The harmonic coefficient a is also known from the frequency, a = (1/2) omega^2
sum m |u|^2 per unit Q^2, and the summary compares the two: a mismatch means the
amplitudes are too large for the quartic fit, or the phonons were computed with
another calculator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from lumacryst.core.cancel import tracked

# 1/2 * m[amu] * (2 pi f[THz])^2 * u[Å]^2 in eV, per amu THz^2 Å^2
EV_PER_AMU_THZ2_A2 = 1.66053906660e-27 * (2 * np.pi * 1e12) ** 2 * 1e-20 / 1.602176634e-19
IMAGINARY = -0.05  # THz: softer than this counts as imaginary


class SoftModeError(ValueError):
    """The mode cannot be followed."""


@dataclass
class SoftMode:
    q: tuple[float, float, float]  # fractions of the primitive reciprocal vectors
    band: int
    frequency: float  # THz, negative for imaginary
    supercell: tuple[int, int, int]  # repeats of the primitive cell that hold q
    degenerate: list[int] = field(default_factory=list)  # other bands at the same frequency

    @property
    def label(self) -> str:
        q = " ".join(str(Fraction(x).limit_denominator(4)) for x in self.q)
        return f"q = ({q}), band {self.band + 1}: {self.frequency:.3f} THz"


def _commensurate(q, largest: int = 4) -> tuple[int, int, int] | None:
    reps = []
    for x in q:
        frac = Fraction(float(x)).limit_denominator(largest)
        if abs(float(frac) - x) > 1e-4:
            return None
        reps.append(frac.denominator)
    return tuple(reps)


def _mode_at(ph, q, band: int, frequencies) -> SoftMode | None:
    reps = _commensurate(q)
    if reps is None:
        return None
    f = float(frequencies[band])
    same = [k for k, g in enumerate(frequencies) if k != band and abs(g - f) < 0.02]
    q = tuple(float(Fraction(float(x)).limit_denominator(4)) for x in q)
    return SoftMode(q, band, f, reps, same)


def find(result, extra_q=(), threshold: float = IMAGINARY) -> tuple[list[SoftMode], list[str]]:
    """The imaginary modes at commensurate q-points of the band path (and at any q
    in ``extra_q``), softest first; and notes."""
    ph = result.phonopy
    points = [np.zeros(3)]
    band_structure = getattr(ph, "band_structure", None)
    if band_structure is not None:
        for path in band_structure.qpoints:
            points.extend(np.asarray(path, float))
    points.extend(np.asarray(q, float) for q in extra_q)
    found: dict[tuple, SoftMode] = {}
    softest = (0.0, None)
    for q in points:
        q = np.where(np.abs(q) < 1e-9, 0.0, q)
        freqs = ph.get_frequencies(list(q))
        if freqs.min() < softest[0]:
            softest = (float(freqs.min()), q)
        for band in np.flatnonzero(freqs < threshold):
            mode = _mode_at(ph, q, int(band), freqs)
            if mode is None:
                continue
            key = (tuple(np.round(np.mod(mode.q, 1.0), 4)), mode.band)
            if key not in found:
                found[key] = mode
    modes = sorted(found.values(), key=lambda m: m.frequency)
    notes = []
    # acoustic modes at Γ (every atom moved alike) that came out slightly imaginary are
    # noise of the force constants, not instabilities
    acoustic = _acoustic_bands(ph)
    noise = [m for m in modes if not any(m.q) and m.band in acoustic]
    if noise:
        notes.append("slightly imaginary acoustic modes at Γ are numerical noise and are "
                     "left out")  # fmt: skip
        modes = [m for m in modes if m not in noise]
    if softest[1] is not None and (not modes or softest[0] < modes[0].frequency - 0.05):
        q = " ".join(f"{x:.3f}" for x in softest[1])
        notes.append(f"the softest point of the path is q = ({q}) at {softest[0]:.3f} THz, "
                     "which no supercell of up to 4 cells a side holds: the distortion "
                     "there is incommensurate")  # fmt: skip
    return modes, notes


def _acoustic_bands(ph) -> set[int]:
    """The three bands at Γ in which every atom moves the same way."""
    from lumacryst.analysis.phonons import _to_ase

    _freqs, vecs = ph.get_frequencies_with_eigenvectors([0, 0, 0])
    masses = _to_ase(ph.primitive).get_masses()
    n = len(masses)
    score = []
    for band in range(vecs.shape[1]):
        u = (vecs[:, band].reshape(n, 3) / np.sqrt(masses)[:, None]).real
        spread = np.linalg.norm(u - u.mean(axis=0), axis=1).sum()
        score.append(spread / (np.linalg.norm(u, axis=1).sum() or 1.0))
    return set(int(k) for k in np.argsort(score)[:3])


@dataclass
class Pattern:
    """A mode frozen into its supercell, at Q = 1 Å (the largest atomic move)."""

    reference: object  # ase.Atoms, the undistorted supercell
    displacements: np.ndarray  # (n, 3) Å, largest row norm 1
    mode: SoftMode
    harmonic: float  # eV / Å^2: a in E = a Q^2 from the frequency

    def at(self, amplitude: float):
        atoms = self.reference.copy()
        atoms.positions = atoms.positions + amplitude * self.displacements
        return atoms


def _real_pattern(ph, mode: SoftMode, band: int, unit, reps):
    """The real pattern of one band in the supercell, unnormalised, and the masses."""
    n = len(unit)
    _freqs, vecs = ph.get_frequencies_with_eigenvectors(list(mode.q))
    images = np.array([(i, j, k) for i in range(reps[0]) for j in range(reps[1])
                       for k in range(reps[2]) for _ in range(n)], float)  # fmt: skip
    which = np.tile(np.arange(n), int(np.prod(reps)))
    masses = unit.get_masses()[which]
    e = vecs[:, band].reshape(n, 3)[which]
    z = e / np.sqrt(masses)[:, None] * np.exp(2j * np.pi * images @ np.asarray(mode.q))[:, None]
    # the phase that makes Re(exp(i phi) z) largest: the top eigenvector of the 2x2 Gram
    re, im = z.real.ravel(), z.imag.ravel()
    gram = np.array([[re @ re, -re @ im], [-re @ im, im @ im]])
    c, s = np.linalg.eigh(gram)[1][:, -1]
    return (c * z.real - s * z.imag).reshape(-1, 3), masses


def pattern(result, mode: SoftMode, direction=None) -> Pattern:
    """The real displacement pattern of the mode in its supercell. The eigenvector's
    phase is chosen so that the real pattern is as large as it can be.

    A degenerate mode (two or three bands at one frequency) can move the atoms in any
    combination of its bands, and the one phonopy hands back is arbitrary. With
    ``direction`` (a Cartesian vector) the combination whose displacements lie most
    along it is taken: (1, 0, 0) for a polar shift along x, and so on."""
    from lumacryst.analysis.phonons import _to_ase

    ph = result.phonopy
    unit = _to_ase(ph.primitive)
    reps = mode.supercell
    big = unit.repeat(reps)
    u, masses = _real_pattern(ph, mode, mode.band, unit, reps)
    if direction is not None and mode.degenerate:
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        basis = [u] + [_real_pattern(ph, mode, b, unit, reps)[0] for b in mode.degenerate]
        flat = np.array([b.ravel() for b in basis])
        along = np.array([b @ d for b in basis])  # (k, n): each atom's move along d
        gram = flat @ flat.T
        target = along @ along.T
        from scipy.linalg import eigh

        _values, vectors = eigh(target, gram + 1e-12 * np.eye(len(basis)))
        u = np.tensordot(vectors[:, -1], np.array(basis), axes=1)
    peak = np.linalg.norm(u, axis=1).max()
    if peak < 1e-12:
        raise SoftModeError("the mode has no real displacement in this cell")
    u = u / peak
    if direction is not None and np.sum(u @ np.asarray(direction, float)) < 0:
        u = -u
    f = mode.frequency
    omega2 = -(f**2) if f < 0 else f**2
    harmonic = 0.5 * EV_PER_AMU_THZ2_A2 * omega2 * float(np.sum(masses[:, None] * u**2))
    return Pattern(big, u, mode, harmonic)


@dataclass
class Curve:
    amplitudes: np.ndarray  # Å
    energies: np.ndarray  # eV per supercell, relative to Q = 0
    harmonic: float  # eV / Å^2 from the frequency
    a: float = np.nan  # fitted
    b: float = np.nan
    c: float = 0.0
    cells: int = 1  # primitive cells in the supercell
    notes: list[str] = field(default_factory=list)

    @property
    def double_well(self) -> bool:
        return bool(self.a < 0 and (self.b > 0 or self.c > 0))

    @property
    def q_min(self) -> float | None:
        """Q at the bottom of the well, from the fit."""
        if not self.double_well:
            return None
        from scipy.optimize import minimize_scalar

        top = max(float(np.abs(self.amplitudes).max()) * 3, 1.0)
        found = minimize_scalar(lambda q: self.fitted(q), bounds=(0, top), method="bounded")
        return float(found.x)

    @property
    def depth(self) -> float | None:
        """Energy gained at the bottom of the well, eV per supercell (negative)."""
        q = self.q_min
        return None if q is None else float(self.fitted(q))

    def fitted(self, q):
        q = np.asarray(q, float)
        return self.a * q**2 + self.b * q**4 + self.c * q**6

    def summary(self) -> str:
        lines = [f"E(Q) = {self.a:+.4f} Q² {self.b:+.4f} Q⁴"
                 + (f" {self.c:+.4f} Q⁶" if self.c else "") + " eV (Q in Å)"]  # fmt: skip
        if np.isfinite(self.harmonic) and self.harmonic != 0:
            lines.append(f"the Q² term from the phonon frequency: {self.harmonic:+.4f} eV/Å² "
                         f"(fit {self.a / self.harmonic * 100:.0f} % of it)")  # fmt: skip
        if self.double_well:
            depth = self.depth
            lines.append(f"double well: minimum at Q* = {self.q_min:.3f} Å, "
                         f"{depth * 1000:.2f} meV per supercell "
                         f"({depth * 1000 / self.cells:.2f} meV per primitive cell)")  # fmt: skip
        elif self.a < 0:
            lines.append("the energy keeps falling over the amplitudes tried: try larger ones")
        else:
            lines.append("no double well: the energy rises along this mode with this "
                         "calculator")  # fmt: skip
        return "\n".join(lines + self.notes)


def fit(amplitudes, energies, harmonic: float = np.nan, cells: int = 1,
        sixth: bool | None = None) -> Curve:  # fmt: skip
    """E(Q) - E(0) fitted to a Q^2 + b Q^4 (+ c Q^6 when there are enough points and
    the quartic misses). The curve is symmetric in Q for most modes; points at -Q
    are used as they are."""
    q = np.asarray(amplitudes, float)
    e = np.asarray(energies, float)
    if q.size < 3:
        raise SoftModeError("give energies at three amplitudes or more")
    zero = np.flatnonzero(np.abs(q) < 1e-9)
    if zero.size:
        e = e - e[zero[0]]
    notes = []
    if not zero.size:
        notes.append("no point at Q = 0: E0 is fitted with the rest")

    def solve(columns):
        if not zero.size:
            columns = [np.ones_like(q), *columns]
        coef, *_ = np.linalg.lstsq(np.stack(columns, axis=1), e, rcond=None)
        return coef if zero.size else coef[1:]

    a, b = solve([q**2, q**4])
    c = 0.0
    residual = e - (a * q**2 + b * q**4) - (0 if zero.size else np.mean(e - a * q**2 - b * q**4))
    span = max(float(np.ptp(e)), 1e-9)
    if sixth or (sixth is None and q.size >= 6 and np.abs(residual).max() > 0.05 * span):
        a, b, c = solve([q**2, q**4, q**6])
        notes.append("a Q⁶ term was added: the quartic did not follow the points")
    if np.isfinite(harmonic) and harmonic < 0 and a < 0 and not 0.5 < a / harmonic < 2:
        notes.append("the fitted Q² term is far from the frequency's: use smaller "
                     "amplitudes, or the same calculator as the phonons")  # fmt: skip
    return Curve(q, e, harmonic, float(a), float(b), float(c), cells, notes)


def _calculator(calculator, atoms):
    if callable(calculator):
        return calculator(atoms)
    from lumacryst.analysis.calculators import make
    from lumacryst.core.data import Structure

    return make(calculator, Structure.from_ase(atoms))


def _energy(atoms, calculator) -> float:
    from lumacryst.analysis.calculators import plain_info

    atoms = atoms.copy()
    plain_info(atoms)
    atoms.calc = _calculator(calculator, atoms)
    return float(atoms.get_potential_energy())


def energy_curve(shape: Pattern, calculator="emt", amplitudes=None) -> Curve:
    """E(Q) along the mode with a built-in calculator (a key of
    ``analysis.calculators``, or a function of the atoms that returns a calculator)."""
    q = (np.linspace(-0.4, 0.4, 9) if amplitudes is None
         else np.asarray(amplitudes, float))  # fmt: skip
    if not np.any(np.abs(q) < 1e-9):
        q = np.sort(np.append(q, 0.0))
    energies = [_energy(shape.at(x), calculator) for x in q]
    return fit(q, energies, shape.harmonic, int(np.prod(shape.mode.supercell)))


def write_inputs(shape: Pattern, folder, amplitudes=None) -> list[Path]:
    """A folder per amplitude (``Q+0.100`` and so on) with a POSCAR, and
    ``amplitudes.csv``, for frozen-phonon runs with a DFT code."""
    from ase.io import write

    q = np.linspace(-0.4, 0.4, 9) if amplitudes is None else np.asarray(amplitudes, float)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, written = ["folder,Q_angstrom"], []
    for x in tracked(q, lambda x: f"Q{x:+.3f}"):
        name = f"Q{x:+.3f}"
        (folder / name).mkdir(exist_ok=True)
        write(folder / name / "POSCAR", shape.at(x), format="vasp", direct=True)
        rows.append(f"{name},{x:.6f}")
        written.append(folder / name)
    (folder / "amplitudes.csv").write_text("\n".join(rows) + "\n")
    return written


def read_runs(folder, harmonic: float = np.nan, cells: int = 1) -> Curve:
    """E(Q) from finished runs in the folders :func:`write_inputs` wrote."""
    from lumacryst.io.run_energy import read_folders

    folder = Path(folder)
    found, notes = read_folders(folder)
    q, e = [], []
    for name, run in found.items():
        if name.startswith("Q"):
            try:
                q.append(float(name[1:]))
            except ValueError:
                continue
            e.append(run.energy)
    if len(q) < 3:
        raise SoftModeError("fewer than three finished runs named Q±… in that folder")
    curve = fit(q, e, harmonic, cells)
    curve.notes.extend(notes)
    return curve


@dataclass
class Followed:
    structure: object  # ase.Atoms
    before: str
    after: str
    energy_gain: float  # eV per supercell, negative when the distortion pays
    q_used: float
    relaxed: bool
    notes: list[str] = field(default_factory=list)
    cells: int = 1

    def summary(self) -> str:
        lines = [
            f"frozen in at Q = {self.q_used:.3f} Å" + (", then relaxed" if self.relaxed else ""),
            f"space group {self.before} → {self.after}",
            f"energy {self.energy_gain * 1000:+.2f} meV per supercell "
            f"({self.energy_gain * 1000 / self.cells:+.2f} meV per primitive cell)",
        ]
        return "\n".join(lines + self.notes)


def _space_group(atoms) -> str:
    from lumacryst.analysis.symmetry import spacegroup_label
    from lumacryst.core.data import Structure

    try:
        return spacegroup_label(Structure.from_ase(atoms), symprec=1e-3)
    except Exception:  # spglib could not tell
        return "?"


def follow(shape: Pattern, calculator="emt", amplitude: float | None = None,
           curve: Curve | None = None, relax: bool = True, fmax: float = 0.01,
           steps: int = 500, cell: bool = False) -> Followed:  # fmt: skip
    """The distorted structure: frozen in at the curve's minimum (or ``amplitude``),
    then relaxed with the calculator (the cell too with ``cell``)."""
    from ase.optimize import FIRE

    from lumacryst.analysis.calculators import plain_info

    notes = []
    if amplitude is None:
        curve = curve or energy_curve(shape, calculator)
        amplitude = curve.q_min
        if amplitude is None:
            raise SoftModeError("the energy curve has no minimum to go to: " + curve.summary())
    start = shape.reference.copy()
    plain_info(start)
    start.calc = _calculator(calculator, start)
    e0 = float(start.get_potential_energy())
    atoms = shape.at(amplitude)
    plain_info(atoms)
    atoms.calc = _calculator(calculator, atoms)
    if relax:
        target = atoms
        if cell:
            from ase.filters import FrechetCellFilter

            target = FrechetCellFilter(atoms)
        if not FIRE(target, logfile=None).run(fmax=fmax, steps=steps):
            notes.append(f"the relaxation did not reach {fmax} eV/Å in {steps} steps")
    gain = float(atoms.get_potential_energy()) - e0
    if relax and gain > -1e-6:
        notes.append("the relaxation went back to the undistorted structure: the mode is "
                     "not unstable with this calculator")  # fmt: skip
    out = atoms.copy()
    out.calc = None
    return Followed(out, _space_group(shape.reference), _space_group(out), gain,
                    float(amplitude), relax, notes, int(np.prod(shape.mode.supercell)))  # fmt: skip
