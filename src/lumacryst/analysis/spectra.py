"""Signals to set beside a measurement: the pair distribution function (H12), the
shells an EXAFS fit reports (H13) and infrared intensities (H14).

**Pair distribution function (H12).** Total scattering gives the reduced PDF

    G(r) = 4·π·r·n0·[g(r) − 1]

with n0 the number density (atoms per Å³) and g(r) the sum of the partial pair functions, each
weighted by how strongly its two elements scatter (Faber & Ziman 1965):
w_ij = c_i·c_j·b_i·b_j / ⟨b⟩², with b the neutron scattering length, or the atomic
number for X-rays (the usual approximation when G(r) comes from a Fourier transform
over a finite range of Q, where form factors are divided out). Below the first
neighbour distance G(r) is the straight line −4·π·n0·r; a peak's area in
R(r) = 4·π·r²·n0·g(r) is a coordination number. Peaks are broadened by a Gaussian of
the width asked for, standing in for thermal motion in a static structure.

**EXAFS shells (H13).** An EXAFS fit returns, for the element that absorbs, shells of
neighbours: which element, how many (N), how far (R) and how spread (σ², the
mean-square spread of the distance). Those are read off the structure here, for one
frame or a run, so a model can be compared with a fit number by number. The spectrum
itself needs scattering amplitudes and phases that only a multiple-scattering code
has, so none is invented here: the input for FEFF is written instead (pymatgen's
writer), for the absorbing atom chosen.

**Infrared intensities (H14).** A mode absorbs light in proportion to the square of
the dipole it creates (Giannozzi & Baroni 1994),

    I_k = Σ_i | Σ_a Σ_j Z*_a,ij · u_k,aj |²   (i, j over x, y, z)

with Z* the Born effective charges and u_k = e_k / √m the displacement pattern of
mode k (e_k the unit eigenvector of the dynamical matrix). For two ions of charge ±Z
and reduced mass μ the optical mode has I = Z²/μ and the acoustic modes have none.
The charges and modes come from a VASP run with IBRION = 7 or 8 and LEPSILON
(vasprun.xml and OUTCAR, read by pymatgen). Raman intensities need the change of the
polarizability along each mode, which is a further set of calculations, and are not
done here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WEIGHTINGS = ("xray", "neutron", "number")


class SpectraError(ValueError):
    pass


# ------------------------------------------------------------------ H12
def scattering_weights(symbols, weighting: str = "xray") -> dict[str, float]:
    """How strongly each element scatters: Z for X-rays, the coherent scattering length
    for neutrons, 1 for a plain count."""
    from ase.data import atomic_numbers

    if weighting not in WEIGHTINGS:
        raise SpectraError(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")
    elements = sorted(set(symbols))
    if weighting == "number":
        return dict.fromkeys(elements, 1.0)
    if weighting == "xray":
        return {el: float(atomic_numbers[el]) for el in elements}
    from pymatgen.analysis.diffraction.neutron import ATOMIC_SCATTERING_LEN

    try:
        return {el: float(ATOMIC_SCATTERING_LEN[el]) for el in elements}
    except KeyError as e:
        raise SpectraError(f"no neutron scattering length for {e.args[0]}") from e


@dataclass
class PairDistribution:
    r: np.ndarray
    g: np.ndarray  # weighted total pair function
    reduced: np.ndarray  # G(r)
    radial: np.ndarray  # R(r)
    partials: dict[str, np.ndarray]  # each pair's weighted share of g − 1
    weights: dict[str, float]  # of each pair; they add up to 1
    density: float  # atoms per Å³
    weighting: str
    width: float
    n_frames: int
    notes: list[str] = field(default_factory=list)

    def coordination(self, lo: float, hi: float) -> float:
        """Area of R(r) between two distances: neighbours in that shell (for one
        element; a weighted average otherwise)."""
        inside = (self.r >= lo) & (self.r <= hi)
        return float(np.trapezoid(self.radial[inside], self.r[inside]))

    def peaks(self, count: int = 6) -> list[tuple[float, float]]:
        from scipy.signal import find_peaks

        found, _ = find_peaks(
            self.reduced, prominence=0.05 * max(float(np.ptp(self.reduced)), 1e-9)
        )
        return [(float(self.r[k]), float(self.reduced[k])) for k in found[:count]]

    def summary(self) -> str:
        kind = {"xray": "X-ray (weights ∝ Z)", "neutron": "neutron scattering lengths",
                "number": "every atom counted the same"}[self.weighting]  # fmt: skip
        lines = [f"G(r) with {kind}, peaks {self.width:.2f} Å wide, over {self.n_frames} "
                 f"frame(s); density {self.density:.4f} atoms/Å³."]  # fmt: skip
        lines.append("Peaks at " + ", ".join(f"{r:.3f}" for r, _g in self.peaks()) + " Å.")
        if len(self.weights) > 1:
            lines.append("Share of each pair: " + ", ".join(
                f"{k} {100 * w:.1f} %" for k, w in sorted(self.weights.items(),
                                                           key=lambda kv: -kv[1])))  # fmt: skip
        return "\n".join(lines + self.notes)


def pair_distribution(frames, rmax: float = 10.0, step: float = 0.02, width: float = 0.08,
                      weighting: str = "xray") -> PairDistribution:  # fmt: skip
    """G(r) of ASE Atoms ``frames`` (one is fine). ``width`` is the Gaussian broadening
    of each peak in Å (its standard deviation; 0 leaves the histogram as it is)."""
    from scipy.ndimage import gaussian_filter1d

    from lumacryst.analysis.md import rdf

    frames = list(frames)
    if not frames:
        raise SpectraError("there are no frames")
    if rmax <= 0 or step <= 0 or width < 0:
        raise SpectraError("the range and step must be positive and the width not negative")
    first = frames[0]
    symbols = first.get_chemical_symbols()
    try:
        raw = rdf(frames, rmax, max(2, round(rmax / step)))
    except ValueError as e:
        raise SpectraError(str(e)) from e
    b = scattering_weights(symbols, weighting)
    n = len(symbols)
    fraction = {el: symbols.count(el) / n for el in b}
    mean = sum(fraction[el] * b[el] for el in b)
    if abs(mean) < 1e-12:
        raise SpectraError("the mean scattering length is zero: this mixture is invisible "
                           "to neutrons on average, so G(r) cannot be normalised")  # fmt: skip
    g = np.zeros_like(raw.r)
    partials, weights = {}, {}
    for key, values in raw.g.items():
        if key == "total":
            continue
        a, c = key.split("-")
        w = fraction[a] * fraction[c] * b[a] * b[c] / mean**2 * (1 if a == c else 2)
        weights[key] = float(w)
        partials[key] = w * (values - 1.0)
        g += w * values
    spacing = float(raw.r[1] - raw.r[0])
    density = float(np.mean([len(f) / f.cell.volume for f in frames]))
    if width > 0:
        g = 1.0 + gaussian_filter1d(g - 1.0, width / spacing, mode="nearest")
        partials = {k: gaussian_filter1d(v, width / spacing, mode="nearest")
                    for k, v in partials.items()}  # fmt: skip
    notes = []
    shortest = min(np.linalg.norm(first.cell.array, axis=1))
    if rmax > shortest:
        notes.append(
            f"The range goes beyond the cell ({shortest:.1f} Å), so the far peaks include the "
            "cell's own repeat: right for a crystal, an artefact for a glass, a liquid or "
            "a defect model. Use a larger cell for those."
        )
    return PairDistribution(raw.r, g, 4 * np.pi * raw.r * density * (g - 1.0),
                            4 * np.pi * raw.r**2 * density * g, partials, weights, density,
                            weighting, float(width), len(frames), notes)  # fmt: skip


def read_curve(path) -> tuple[np.ndarray, np.ndarray]:
    """Two columns (r, G) from a text file, skipping headers and comments."""
    xs, ys = [], []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.replace(",", " ").split()
                if len(parts) < 2:
                    continue
                try:
                    xs.append(float(parts[0]))
                    ys.append(float(parts[1]))
                except ValueError:
                    continue
    except OSError as e:
        raise SpectraError(f"the file could not be read: {e}") from e
    if len(xs) < 5:
        raise SpectraError("no two columns of numbers were found in that file")
    order = np.argsort(xs)
    return np.array(xs)[order], np.array(ys)[order]


def compare(result: PairDistribution, r, measured) -> tuple[float, float]:
    """(scale, R_w): the factor that best lays the calculated G(r) on the measured one
    and the weighted residual, sqrt(Σ(obs − scale·calc)² / Σ obs²), over their overlap."""
    r, measured = np.asarray(r, float), np.asarray(measured, float)
    inside = (r >= result.r[0]) & (r <= result.r[-1])
    if inside.sum() < 5:
        raise SpectraError("the measured curve does not overlap the calculated range")
    calc = np.interp(r[inside], result.r, result.reduced)
    obs = measured[inside]
    scale = float(calc @ obs / max(calc @ calc, 1e-300))
    return scale, float(np.sqrt(((obs - scale * calc) ** 2).sum() / max((obs**2).sum(), 1e-300)))


# ------------------------------------------------------------------ H13
@dataclass
class Shell:
    element: str
    count: float  # N, per absorbing atom
    distance: float  # R, Å
    spread: float  # σ², Å²


@dataclass
class ExafsShells:
    absorber: str
    absorbers: int
    shells: list[Shell]
    reach: float
    n_frames: int

    def summary(self) -> str:
        lines = [f"Neighbours of {self.absorber} ({self.absorbers} atoms, {self.n_frames} "
                 f"frame(s)) within {self.reach:.1f} Å:",
                 "  neighbour      N      R (Å)    σ² (Å²)"]  # fmt: skip
        for s in self.shells:
            lines.append(f"  {s.element:<10} {s.count:6.2f}   {s.distance:7.4f}   {s.spread:8.5f}")
        lines.append("N, R and σ² are what an EXAFS fit reports. σ² here is the spread of the "
                     "distances in the structure: thermal only if it is an MD run.")  # fmt: skip
        return "\n".join(lines)


def exafs_shells(frames, absorber: str, reach: float = 6.0, gap: float = 0.25) -> ExafsShells:
    """Shells of neighbours round every atom of ``absorber``, averaged over them and
    over ``frames``. Distances closer together than ``gap`` Å are one shell."""
    from lumacryst.core.neighbors import neighbor_list

    frames = list(frames)
    if not frames:
        raise SpectraError("there are no frames")
    symbols = np.array(frames[0].get_chemical_symbols())
    centres = np.nonzero(symbols == absorber)[0]
    if len(centres) == 0:
        raise SpectraError(f"there is no {absorber} in this structure")
    if reach <= 0 or gap <= 0:
        raise SpectraError("the reach and the gap must be positive")
    by_element: dict[str, list[float]] = {}
    for atoms in frames:
        i, j, d = neighbor_list("ijd", atoms, reach)
        keep = np.isin(i, centres)
        for el in set(symbols[j[keep]]):
            by_element.setdefault(el, []).extend(d[keep][symbols[j[keep]] == el].tolist())
    shells = []
    norm = len(centres) * len(frames)
    for el, distances in by_element.items():
        d = np.sort(np.array(distances))
        breaks = np.nonzero(np.diff(d) > gap)[0]
        for group in np.split(d, breaks + 1):
            if len(group):
                shells.append(Shell(str(el), len(group) / norm, float(group.mean()),
                                    float(group.var())))  # fmt: skip
    shells.sort(key=lambda s: (s.distance, s.element))
    return ExafsShells(absorber, len(centres), shells, float(reach), len(frames))


def feff_input(atoms, absorber_index: int, radius: float = 6.0, edge: str = "K") -> str:
    """A feff.inp for EXAFS at one atom (pymatgen's MPEXAFSSet), as text."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.feff.sets import MPEXAFSSet

    if not 0 <= absorber_index < len(atoms):
        raise SpectraError("choose the atom that absorbs")
    if atoms.cell.rank < 3:
        raise SpectraError("FEFF input is written from a periodic structure: put a "
                           "molecule in a box first (Build → Centre)")  # fmt: skip
    periodic = atoms.copy()
    periodic.pbc = True
    try:
        structure = AseAtomsAdaptor.get_structure(periodic)
        made = MPEXAFSSet(int(absorber_index), structure, edge=edge, radius=float(radius))
        return "\n\n".join(str(made.all_input()[name]) for name in
                           ("HEADER", "PARAMETERS", "POTENTIALS", "ATOMS")) + "\n"  # fmt: skip
    except Exception as e:  # pymatgen raises several kinds for an edge an element lacks
        raise SpectraError(f"the FEFF input could not be written: {e}") from e


# ------------------------------------------------------------------ H14
@dataclass
class InfraredSpectrum:
    wavenumbers: np.ndarray  # cm⁻¹, one per mode
    intensities: np.ndarray  # (e/√amu)², one per mode
    notes: list[str] = field(default_factory=list)

    def active(self, threshold: float = 1e-3) -> np.ndarray:
        """Modes with at least ``threshold`` of the strongest one's intensity."""
        top = float(self.intensities.max()) if len(self.intensities) else 0.0
        return np.nonzero(self.intensities >= threshold * top)[0] if top > 0 else np.zeros(0, int)

    def curve(self, width: float = 10.0, points: int = 2000):
        """A Lorentzian of full width ``width`` cm⁻¹ on every mode."""
        if width <= 0:
            raise SpectraError("the line width must be positive")
        real = self.wavenumbers > 0
        top = float(self.wavenumbers[real].max()) if real.any() else 100.0
        x = np.linspace(0.0, 1.1 * top + 5 * width, points)
        half = width / 2
        y = np.zeros_like(x)
        for w, strength in zip(self.wavenumbers[real], self.intensities[real], strict=True):
            y += strength * (half / np.pi) / ((x - w) ** 2 + half**2)
        return x, y

    def summary(self) -> str:
        lines = [f"{len(self.wavenumbers)} modes, {len(self.active())} of them infrared active:"]
        order = np.argsort(-self.intensities)
        top = float(self.intensities.max()) if len(self.intensities) else 0.0
        for k in order[:12]:
            if top <= 0 or self.intensities[k] < 1e-3 * top:
                break
            lines.append(f"  {self.wavenumbers[k]:9.1f} cm⁻¹   {self.intensities[k]:9.4f} "
                         f"(e²/amu)   {100 * self.intensities[k] / top:5.1f} %")  # fmt: skip
        return "\n".join(lines + self.notes)


def infrared(born, eigenvectors, masses, wavenumbers) -> InfraredSpectrum:
    """Infrared intensity of every mode.

    ``born``: (atoms, 3, 3), Z*[a, i, j] = dP_i/du_aj in e. ``eigenvectors``:
    (modes, atoms, 3), eigenvectors of the dynamical matrix (the mass-weighted ones).
    ``masses`` in amu, ``wavenumbers`` in cm⁻¹ (negative for an imaginary mode)."""
    born = np.asarray(born, float)
    e = np.asarray(eigenvectors, float)
    m = np.asarray(masses, float)
    w = np.asarray(wavenumbers, float)
    if born.ndim != 3 or born.shape[1:] != (3, 3):
        raise SpectraError("the Born charges are one 3×3 tensor per atom")
    n = len(born)
    if e.ndim != 3 or e.shape[1:] != (n, 3) or m.shape != (n,) or w.shape != (len(e),):
        raise SpectraError("the modes, masses and charges do not describe the same atoms")
    if np.any(m <= 0):
        raise SpectraError("the masses must be positive")
    norm = np.linalg.norm(e.reshape(len(e), -1), axis=1)
    unit = e / np.where(norm > 0, norm, 1.0)[:, None, None]
    u = unit / np.sqrt(m)[None, :, None]
    dipole = np.einsum("aij,kaj->ki", born, u)
    notes = []
    neutrality = np.abs(born.sum(axis=0)).max()
    if neutrality > 0.05:
        notes.append(f"The Born charges do not add up to zero (off by {neutrality:.2f} e): "
                     "the acoustic modes will show a false intensity. VASP's are usually "
                     "within 0.01 e when the run is converged.")  # fmt: skip
    if np.any(w < 0):
        notes.append(f"{int((w < 0).sum())} imaginary mode(s) are left out of the curve.")
    return InfraredSpectrum(w, (dipole**2).sum(axis=1), notes)


VASP_TO_CM = 521.4709  # sqrt(eV/Å²/amu) as a wavenumber: 15.633302 THz x 33.35641


def vasp_wavenumbers(eigenvalues) -> np.ndarray:
    """Wavenumbers (cm⁻¹) from the eigenvalues in vasprun.xml. VASP stores those of the
    dynamical matrix with the sign reversed, in eV/Å²/amu: a negative one is a real
    mode, a positive one an imaginary mode (given here as a negative wavenumber)."""
    values = np.asarray(eigenvalues, float)
    return np.where(values <= 0, 1.0, -1.0) * np.sqrt(np.abs(values)) * VASP_TO_CM


def read_vasp_modes(folder):
    """(born, eigenvectors, masses, wavenumbers) from a VASP run with IBRION = 7 or 8 and
    LEPSILON = .TRUE.: the modes from vasprun.xml, the Born charges from the OUTCAR."""
    from pathlib import Path

    from pymatgen.io.vasp import Outcar, Vasprun

    folder = Path(folder)
    if folder.is_file():
        folder = folder.parent

    def find(name):
        for candidate in (folder / name, folder / f"{name}.gz"):
            if candidate.is_file():
                return candidate
        raise SpectraError(f"there is no {name} in {folder.name or folder}")

    try:
        run = Vasprun(str(find("vasprun.xml")), parse_dos=False, parse_eigen=False,
                      parse_potcar_file=False)  # fmt: skip
        outcar = Outcar(str(find("OUTCAR")))
        outcar.read_lepsilon()
    except SpectraError:
        raise
    except Exception as e:
        raise SpectraError(f"the run could not be read: {e}") from e
    vectors = getattr(run, "normalmode_eigenvecs", None)
    values = getattr(run, "normalmode_eigenvals", None)
    born = getattr(outcar, "born", None)
    if vectors is None or values is None or len(vectors) == 0:
        raise SpectraError("this run has no vibrational modes: it needs IBRION = 5 to 8")
    if born is None or len(born) == 0:
        raise SpectraError("this run has no Born effective charges: it needs "
                           "LEPSILON = .TRUE. (with IBRION = 7 or 8) or LCALCEPS")  # fmt: skip
    structure = run.final_structure
    masses = np.array([site.specie.atomic_mass for site in structure], float)
    wavenumbers = vasp_wavenumbers(values)
    return np.asarray(born, float), np.asarray(vectors, float), masses, wavenumbers
