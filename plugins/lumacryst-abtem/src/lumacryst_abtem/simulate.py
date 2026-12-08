"""TEM and STEM image simulation by the multislice method, with abTEM (H11).

abTEM does the physics; this module chooses sensible settings, turns a structure
into what abTEM wants (an orthogonal cell, repeated to a thickness and a field of
view), and hands back plain arrays with their scales.

Licensed GPL-3.0-or-later, as abTEM is. Not part of LumaCryst's core.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("hrtem", "diffraction", "stem")
MAX_ATOMS = 20_000


class TemError(ValueError):
    """The simulation cannot be run; the message says why."""


@dataclass(frozen=True)
class TemSettings:
    mode: str = "hrtem"
    energy: float = 200.0  # keV
    sampling: float = 0.06  # Å per pixel of the potential
    thickness: float = 50.0  # Å along the beam, reached by repeating the cell
    width: float = 20.0  # Å: smallest field of view, reached by repeating the cell
    slice_thickness: float = 1.0  # Å
    defocus: float = -400.0  # Å (HRTEM; negative is underfocus in abTEM's convention)
    cs: float = 1.0  # mm, spherical aberration
    aperture: float = 15.0  # mrad: objective aperture (HRTEM) or probe convergence (STEM)
    inner: float = 70.0  # mrad: annular detector (STEM)
    outer: float = 150.0
    max_angle: float = 40.0  # mrad (diffraction)
    scan_width: float = 0.0  # Å: STEM scan region; 0 means one cell


@dataclass
class TemResult:
    image: np.ndarray  # 2D
    extent: tuple[float, float]  # size of the image along x and y
    unit: str  # "Å" or "mrad"
    settings: TemSettings
    atoms: int
    thickness: float  # Å actually used
    cell: tuple[float, float]  # Å: lateral size of the simulated cell
    wavelength: float  # Å
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        s = self.settings
        what = {"hrtem": "HRTEM image", "diffraction": "Diffraction pattern",
                "stem": "STEM image (annular detector)"}[s.mode]  # fmt: skip
        lines = [f"{what} at {s.energy:g} kV (wavelength {self.wavelength:.5f} Å)",
                 f"  {self.atoms} atoms, {self.cell[0]:.2f} × {self.cell[1]:.2f} Å across, "
                 f"{self.thickness:.1f} Å thick",
                 f"  image {self.image.shape[0]} × {self.image.shape[1]} points, "
                 f"{self.extent[0]:.2f} × {self.extent[1]:.2f} {self.unit}"]  # fmt: skip
        if s.mode == "hrtem":
            lines.append(f"  defocus {s.defocus:g} Å, Cs {s.cs:g} mm, aperture {s.aperture:g} mrad")
            lines.append(f"  intensity from {self.image.min():.3f} to {self.image.max():.3f} "
                         "(1 = the incoming beam)")  # fmt: skip
        elif s.mode == "stem":
            lines.append(f"  probe {s.aperture:g} mrad, detector {s.inner:g} to {s.outer:g} mrad")
            lines.append(f"  signal from {self.image.min():.4f} to {self.image.max():.4f} "
                         "of the beam")  # fmt: skip
        else:
            lines.append(f"  out to {s.max_angle:g} mrad")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def wavelength(energy_kev: float) -> float:
    """Relativistic electron wavelength (Å)."""
    h, m, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    v = energy_kev * 1e3 * e
    return float(h / np.sqrt(2 * m * v * (1 + v / (2 * m * c**2))) * 1e10)


def prepare(atoms, settings: TemSettings):
    """An orthogonal cell with the beam along z, repeated to the asked thickness and
    width. Returns (atoms, notes)."""
    import abtem

    if atoms.cell.rank != 3:
        raise TemError("the structure needs a cell: put a box around it with Build → Tidy "
                       "Cell first")  # fmt: skip
    notes = []
    work = atoms.copy()
    work.pbc = True
    lengths = work.cell.cellpar()
    if not np.allclose(lengths[3:], 90.0, atol=1e-6) or abs(work.cell.array[2, 0]) > 1e-6:
        try:
            work = abtem.orthogonalize_cell(work, max_repetitions=6)
        except Exception as error:
            raise TemError("abTEM could not find an orthogonal cell for this structure; "
                           "use Build → Orient Crystal to make one") from error  # fmt: skip
        notes.append("the cell was replaced by an orthogonal one (the beam is along its c)")
    a, b, c = work.cell.lengths()
    repeat = (max(1, int(np.ceil(settings.width / a))), max(1, int(np.ceil(settings.width / b))),
              max(1, int(np.ceil(settings.thickness / c - 1e-9))))  # fmt: skip
    work = work * repeat
    work.info["unit_cell"] = (float(a), float(b))
    if len(work) > MAX_ATOMS:
        raise TemError(f"{len(work)} atoms after repeating the cell: more than {MAX_ATOMS}. "
                       "Use a thinner or narrower sample")  # fmt: skip
    return work, notes


def simulate(atoms, settings: TemSettings | None = None) -> TemResult:
    """Run one simulation. ``atoms`` is an ASE Atoms; the beam is along its c."""
    try:
        import abtem
    except ImportError as error:
        raise TemError("abTEM is not installed: pip install abtem") from error

    s = settings or TemSettings()
    if s.mode not in MODES:
        raise TemError(f"the mode is one of {', '.join(MODES)}")
    if not 20.0 <= s.energy <= 1500.0:
        raise TemError("the beam energy is in kV, from 20 to 1500")
    if not 0.01 <= s.sampling <= 0.3:
        raise TemError("the sampling is in Å per point, from 0.01 to 0.3")
    work, notes = prepare(atoms, s)
    lam = wavelength(s.energy)
    potential = abtem.Potential(work, sampling=s.sampling, slice_thickness=s.slice_thickness,
                                projection="infinite")  # fmt: skip
    limit = 1e3 * lam / (2 * s.sampling)  # mrad: the largest angle this grid holds
    a, b, c = work.cell.lengths()
    abtem.config.set({"dask.lazy": False})
    if s.mode == "stem":
        if s.outer > limit:
            raise TemError(
                f"the detector reaches {s.outer:g} mrad but this sampling holds only "
                f"{limit:.0f} mrad: use a finer sampling or a smaller outer angle"
            )
        if s.inner >= s.outer:
            raise TemError("the detector's inner angle must be below its outer angle")
        probe = abtem.Probe(energy=s.energy * 1e3, semiangle_cutoff=s.aperture)
        probe.grid.match(potential)
        one = work.info["unit_cell"]  # by default the scan covers one cell
        end = (min(s.scan_width or one[0], a), min(s.scan_width or one[1], b))
        scan = abtem.GridScan(start=(0.0, 0.0), end=end,
                              sampling=probe.aperture.nyquist_sampling)  # fmt: skip
        detector = abtem.AnnularDetector(inner=s.inner, outer=s.outer)
        measured = probe.scan(potential, scan=scan, detectors=detector)
        image = np.asarray(_computed(measured).array, float)
        return TemResult(image, end, "Å", s, len(work), c, (a, b), lam, notes)
    wave = abtem.PlaneWave(energy=s.energy * 1e3)
    exit_wave = wave.multislice(potential)
    if s.mode == "diffraction":
        angle = min(s.max_angle, limit)
        if angle < s.max_angle:
            notes.append(f"this sampling holds only {limit:.0f} mrad")
        pattern = _computed(exit_wave.diffraction_patterns(max_angle=angle))
        image = np.asarray(pattern.array, float)
        return TemResult(image, (2 * angle, 2 * angle), "mrad", s, len(work), c, (a, b), lam,
                         notes)  # fmt: skip
    measured = exit_wave.apply_ctf(defocus=s.defocus, Cs=s.cs * 1e7,
                                   semiangle_cutoff=s.aperture).intensity()  # fmt: skip
    image = np.asarray(_computed(measured).array, float)
    if s.aperture > limit:
        notes.append(f"the aperture is wider than the {limit:.0f} mrad this sampling holds")
    return TemResult(image, (a, b), "Å", s, len(work), c, (a, b), lam, notes)


def _computed(measurement):
    compute = getattr(measurement, "compute", None)
    return compute(progress_bar=False) if compute is not None else measurement
