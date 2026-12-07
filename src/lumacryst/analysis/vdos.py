"""Vibrational density of states from an MD run (M11).

The velocity autocorrelation function of the atoms,

    C(t) = < v_i(0) . v_i(t) >        (averaged over atoms and time origins),

has as its Fourier transform the vibrational density of states: for a harmonic
solid, the mass-weighted spectrum

    g(f) = (2 / kT) sum_i m_i |v_i(f)|^2 / (duration)

integrates to the number of degrees of freedom, 3N (Dickey & Paskin, Phys. Rev.
188, 1407 (1969)). It is computed here from the power spectrum of the velocities
directly (the Wiener-Khinchin theorem: the same thing as transforming C(t), without
ever forming it), with a Hann window to keep the finite run from ringing, and
normalised so that its integral over frequency is 1 per element group. The VACF
itself is returned too, from the inverse transform over all time origins.

Velocities come from the frames when the file carries them (velocities or
momenta), which is exact. Otherwise they are central differences of the unwrapped
positions, which is a low-pass filter: sin(pi f dt) / (pi f dt) in amplitude, so
the spectrum is trustworthy well below the Nyquist frequency 1 / (2 dt) and damped
towards it. The report says which was used and where Nyquist is. A run saved every
10 fs resolves up to 50 THz, a run saved every 100 fs only 5 THz: check that
against the highest frequency the material has before believing a missing peak.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: 1 / fs in THz.
PER_FS_TO_THZ = 1000.0
THZ_TO_CM = 33.35641
THZ_TO_MEV = 4.135668


class VdosError(ValueError):
    """The spectrum cannot be computed from these frames."""


@dataclass
class Vdos:
    frequencies: np.ndarray  # THz
    spectra: dict[str, np.ndarray]  # per group, normalised to integrate to 1 (1/THz)
    times: np.ndarray  # fs
    vacf: dict[str, np.ndarray]  # per group, normalised to 1 at t = 0
    dt_fs: float
    source: str  # "velocities" or "positions"
    n_frames: int
    notes: list[str] = field(default_factory=list)

    @property
    def nyquist(self) -> float:
        return PER_FS_TO_THZ / (2.0 * self.dt_fs)

    @property
    def resolution(self) -> float:
        return PER_FS_TO_THZ / (self.n_frames * self.dt_fs)

    def peak(self, group: str = "all") -> float:
        """Frequency of the highest point of a group's spectrum (THz), above zero."""
        g = self.spectra[group]
        k = int(np.argmax(g[1:])) + 1 if len(g) > 1 else 0
        return float(self.frequencies[k])

    def mean_frequency(self, group: str = "all") -> float:
        g = self.spectra[group]
        return float(np.trapezoid(g * self.frequencies, self.frequencies))

    def summary(self) -> str:
        how = ("velocities stored in the file" if self.source == "velocities"
               else "velocities from differences of the positions")  # fmt: skip
        lines = [
            f"{self.n_frames} frames every {self.dt_fs:g} fs ({how})",
            f"resolution {self.resolution:.3f} THz, Nyquist limit {self.nyquist:.1f} THz "
            f"({self.nyquist * THZ_TO_CM:.0f} cm-1)",
        ]
        for name in self.spectra:
            lines.append(f"{name}: peak {self.peak(name):.2f} THz, mean "
                         f"{self.mean_frequency(name):.2f} THz")  # fmt: skip
        return "\n".join(lines + self.notes)


def velocities_of(frames) -> np.ndarray | None:
    """(F, N, 3) velocities in Å/fs when every frame carries them, else None."""
    from ase import units

    out = []
    for atoms in frames:
        if "momenta" in atoms.arrays and np.any(atoms.arrays["momenta"]):
            v = atoms.get_velocities()  # Å per ASE time unit
            out.append(np.asarray(v, float) * units.fs)
        elif "velocities" in atoms.arrays:
            out.append(np.asarray(atoms.arrays["velocities"], float))  # as the file has them
        else:
            return None
    return np.asarray(out)


def vdos(frames, dt_fs: float, groups: dict[str, np.ndarray] | None = None,
         window: bool = True, max_frequency: float | None = None) -> Vdos:  # fmt: skip
    """Spectrum of ``frames`` (ASE Atoms, equally spaced ``dt_fs`` apart).

    ``groups`` maps a name to atom indices; by default every element and "all".
    """
    from lumacryst.analysis.md import unwrap

    frames = list(frames)
    if len(frames) < 8:
        raise VdosError("a spectrum needs at least 8 frames; a few hundred is better")
    if dt_fs <= 0:
        raise VdosError("the time between frames must be positive")
    n = len(frames[0])
    if any(len(a) != n for a in frames):
        raise VdosError("the number of atoms changes during the run")
    masses = np.asarray(frames[0].get_masses(), float)
    symbols = np.array(frames[0].get_chemical_symbols())
    if groups is None:
        groups = {"all": np.arange(n)}
        if len(set(symbols)) > 1:
            groups.update({el: np.flatnonzero(symbols == el) for el in sorted(set(symbols))})
    notes: list[str] = []
    v = velocities_of(frames)
    source = "velocities"
    if v is None:
        source = "positions"
        pos = np.array([a.positions for a in frames])
        cells = np.array([a.cell.array for a in frames])
        x = unwrap(pos, cells, frames[0].pbc)
        v = np.gradient(x, dt_fs, axis=0)
        notes.append("differences damp the spectrum towards the Nyquist limit: trust it "
                     "below about half of that")  # fmt: skip
    # no drift of the whole system: take out the centre-of-mass velocity
    v = v - (v * masses[None, :, None]).sum(axis=1, keepdims=True) / masses.sum()
    f_count = len(v)
    taper = np.hanning(f_count)[:, None, None] if window else 1.0
    spec = np.abs(np.fft.rfft(v * taper, axis=0)) ** 2  # (nf, N, 3)
    per_atom = spec.sum(axis=2) * masses[None, :]
    freqs = np.fft.rfftfreq(f_count, d=dt_fs) * PER_FS_TO_THZ
    # the autocorrelation over all time origins, from the unwindowed power spectrum
    padded = np.fft.rfft(v, n=2 * f_count, axis=0)
    acf = np.fft.irfft(np.abs(padded) ** 2, axis=0)[:f_count]
    acf = acf / (f_count - np.arange(f_count))[:, None, None]
    keep = slice(None)
    if max_frequency:
        keep = freqs <= max_frequency
    spectra, vacf = {}, {}
    for name, idx in groups.items():
        idx = np.asarray(idx, int)
        if not len(idx):
            continue
        g = per_atom[:, idx].sum(axis=1)
        area = np.trapezoid(g, freqs)
        spectra[name] = (g / area if area > 0 else g)[keep]
        c = (acf[:, idx] * masses[None, idx, None]).sum(axis=(1, 2))
        vacf[name] = c / c[0] if c[0] else c
    if not spectra:
        raise VdosError("no atoms in the groups asked for")
    half = max(2, f_count // 2)
    cut = {k: c[:half] for k, c in vacf.items()}
    times = np.arange(half) * dt_fs
    return Vdos(freqs[keep], spectra, times, cut, float(dt_fs), source, f_count, notes)
