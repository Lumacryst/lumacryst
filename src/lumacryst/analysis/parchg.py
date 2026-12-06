"""Real-space wavefunctions and partial charge from a WAVECAR (F10).

VASP's WAVECAR holds the plane-wave coefficients of every band at every k-point. One
inverse FFT turns a chosen band into a function on a real-space grid, which is the
same kind of grid as a CHGCAR, so it draws with the isosurface machinery already
there (F01) with nothing new in the renderer.

Two things this says that a bare wrapper would not. The first is **which** state you
are looking at -- a band index on its own is meaningless without its k-point, spin
and energy relative to the Fermi level, so :class:`StateReport` carries all of them.
The second is that the *phase* matters: ``|psi|^2`` is the partial charge and is
always positive, while the real part of ``psi`` has lobes of either sign, and it is
the signed one you want when the question is bonding or antibonding. Both are
offered, and the report says which it gave you.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: What can be put on the grid.
QUANTITIES = {
    "density": "|psi|^2 — the partial charge of this state, always positive",
    "real": "Re(psi) — signed lobes, for bonding and antibonding",
    "imaginary": "Im(psi) — the other component of the same phase",
}
#: Grid points past which the FFT is refused: a WAVECAR grid is already fine enough
#: for a picture, and the memory is the cube of this.
MAX_GRID = 256


class WavefunctionError(ValueError):
    """The state asked for cannot be put on a grid."""


@dataclass
class StateReport:
    """Which state was drawn, and what the numbers on the grid are."""

    band: int = 0
    kpoint: int = 0
    spin: int = 0
    quantity: str = "density"
    energy: float | None = None  # eV
    occupancy: float | None = None
    fermi: float | None = None
    grid: tuple[int, int, int] = (0, 0, 0)
    integral: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def relative_energy(self) -> float | None:
        """Energy with respect to the Fermi level, which is how a state is named."""
        if self.energy is None or self.fermi is None:
            return None
        return self.energy - self.fermi

    def text(self) -> str:
        where = f"band {self.band + 1}, k-point {self.kpoint + 1}, spin {self.spin + 1}"
        lines = [f"{where}: {QUANTITIES.get(self.quantity, self.quantity)}"]
        if self.energy is not None:
            relative = self.relative_energy
            at = f"{self.energy:+.3f} eV"
            if relative is not None:
                at += f" ({relative:+.3f} eV from E_F)"
            lines.append(f"  energy {at}")
        if self.occupancy is not None:
            lines.append(f"  occupancy {self.occupancy:.3f}")
        lines.append(f"  grid {'x'.join(str(n) for n in self.grid)}")
        if self.quantity == "density":
            lines.append(f"  integrates to {self.integral:.4f} electron(s)")
        lines.extend(self.notes)
        return "\n".join(lines)


def to_grid(values: np.ndarray, quantity: str, cell: np.ndarray):
    """The complex wavefunction on a grid, as the quantity asked for.

    Separated from the file reading so it can be tested without a WAVECAR, which is
    a large binary nobody should have to ship to check the arithmetic.

    A density is normalised to hold exactly one electron, because the amplitude a
    plane-wave coefficient comes back with has no useful scale on its own and a
    partial charge that integrates to an arbitrary number is not a partial charge.
    Returns ``(data, integral)``.
    """
    if quantity not in QUANTITIES:
        raise WavefunctionError(
            f"unknown quantity {quantity!r}; choose from {', '.join(QUANTITIES)}"
        )
    values = np.asarray(values)
    if quantity == "density":
        data = np.abs(values) ** 2
    elif quantity == "real":
        data = np.real(values)
    else:
        data = np.imag(values)
    data = np.asarray(data, float)
    volume = abs(float(np.linalg.det(np.asarray(cell, float))))
    if quantity == "density" and volume > 0:
        total = float(data.sum()) * volume / data.size
        if total > 0:
            data = data / total
    integral = float(data.sum()) * volume / data.size if volume > 0 else 0.0
    return data, integral


def _wavecar(path: Path):
    from pymatgen.io.vasp.outputs import Wavecar

    try:
        return Wavecar(str(path))
    except Exception as e:
        raise WavefunctionError(f"{path.name} could not be read as a WAVECAR ({e})") from e


def states(path: str | Path) -> dict:
    """What the file holds: how many spins, k-points and bands, and the energies."""
    path = Path(path)
    if not path.is_file():
        raise WavefunctionError(f"{path.name} is not a file")
    wavecar = _wavecar(path)
    bands = np.asarray(wavecar.band_energy)
    return {
        "spins": int(wavecar.spin),
        "kpoints": int(wavecar.nk),
        "bands": int(wavecar.nb),
        "energies": bands,
        "efermi": float(getattr(wavecar, "efermi", 0.0) or 0.0),
        "grid": tuple(int(n) for n in wavecar.ng),
    }


def real_space(
    path: str | Path,
    structure,
    band: int = 0,
    kpoint: int = 0,
    spin: int = 0,
    quantity: str = "density",
    scale: int = 2,
    fermi: float | None = None,
):
    """One state of a WAVECAR on a real-space grid (F10).

    ``band``, ``kpoint`` and ``spin`` count from zero. ``scale`` multiplies the FFT
    grid, because the coarse grid a WAVECAR stores makes a lumpy isosurface.

    Returns ``(VolumetricGrid, StateReport)``. The grid is in the same shape the
    isosurface and slice tools already take, so nothing downstream has to know this
    came from a wavefunction rather than from a CHGCAR.
    """
    from lumacryst.core.data import VolumetricGrid

    if quantity not in QUANTITIES:
        raise WavefunctionError(
            f"unknown quantity {quantity!r}; choose from {', '.join(QUANTITIES)}"
        )
    path = Path(path)
    if not path.is_file():
        raise WavefunctionError(f"{path.name} is not a file")
    wavecar = _wavecar(path)
    if not 0 <= spin < wavecar.spin:
        raise WavefunctionError(f"spin {spin + 1} of {wavecar.spin}")
    if not 0 <= kpoint < wavecar.nk:
        raise WavefunctionError(f"k-point {kpoint + 1} of {wavecar.nk}")
    if not 0 <= band < wavecar.nb:
        raise WavefunctionError(f"band {band + 1} of {wavecar.nb}")

    mesh = tuple(int(scale) * int(n) for n in wavecar.ng)
    if max(mesh) > MAX_GRID:
        raise WavefunctionError(
            f"a {'x'.join(str(n) for n in mesh)} grid is finer than this draws; "
            f"use a smaller scale (the file's own grid is "
            f"{'x'.join(str(n) for n in wavecar.ng)})"
        )
    try:
        psi = wavecar.fft_mesh(kpoint, band, spin=spin, shift=True)
        values = np.fft.ifftn(psi)
    except Exception as e:
        raise WavefunctionError(f"the wavefunction could not be transformed ({e})") from e

    cell = np.asarray(structure.cell, float)
    data, integral = to_grid(values, quantity, cell)

    energies = np.asarray(wavecar.band_energy)
    energy = occupancy = None
    try:
        row = energies[spin][kpoint][band]
        energy = float(np.real(row[0]))
        occupancy = float(np.real(row[-1]))
    except Exception:  # a WAVECAR without the energies laid out as expected
        log.debug("no band energy for spin %d k %d band %d", spin, kpoint, band)

    report = StateReport(
        band=band,
        kpoint=kpoint,
        spin=spin,
        quantity=quantity,
        energy=energy,
        occupancy=occupancy,
        fermi=fermi if fermi is not None else getattr(wavecar, "efermi", None),
        grid=tuple(int(n) for n in data.shape),
        integral=integral,
    )
    if quantity != "density":
        report.notes.append(
            "a signed component: its sign is the phase of this state, which is "
            "arbitrary overall but meaningful between lobes"
        )
    name = {"density": "partial charge", "real": "Re(psi)", "imaginary": "Im(psi)"}[quantity]
    grid = VolumetricGrid(
        channels={name: np.ascontiguousarray(data, float)},
        cell=cell,
        origin=np.zeros(3),
        kind="charge" if quantity == "density" else "wavefunction",
        units={name: "e/Å³" if quantity == "density" else "arb."},
        periodic=True,
    )
    return grid, report
