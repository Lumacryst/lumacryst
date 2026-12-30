"""Rolling, bending, twisting (B29) and initial velocities (B36).

**Roll and bend (B29).** A flat sheet is mapped onto a cylinder: the coordinate along
one in-plane direction becomes an arc, and the direction perpendicular to the sheet
becomes the radius. Roll it through a full turn and a sheet becomes a tube; roll it
through less and it becomes a curved sheet. The neutral plane — the one surface whose
length does not change — is the middle of the sheet, which is where it is in a real
bent plate, so the outer face is stretched and the inner face compressed by
``(distance from the middle) / radius``. That strain is reported, because for a thick
slab it is the number that decides whether the result is physically sensible.

Two things are worth saying about what rolling does to the bonds. The arc keeps its
*arc* length, but a bond becomes a chord across the arc, so every bond shortens by
roughly ``b³/24R²``: 0.5% for a 1.42 Å bond on a 4 Å radius. That is not an error — it
is the same construction ASE's nanotube builder uses, and the validation case checks
that rolling graphene reproduces ASE's ``nanotube`` atom for atom. A rolled structure
is unrelaxed by construction, and anything quantitative wants a relaxation afterwards.

**Torsion (B29).** Each slice perpendicular to an axis is rotated rigidly by an angle
proportional to its position along that axis. Distances within a slice are therefore
preserved exactly, and the deformation is a shear that grows with radius.

**Velocities (B36).** ASE draws momenta from a Maxwell–Boltzmann distribution at a
temperature. Two corrections are usually wanted and are offered here: removing the
net momentum of the cell, so the whole system does not drift, and for a finite cluster
removing the net angular momentum too, so it does not spin. Drawing at random gives a
kinetic temperature a few per cent off the one asked for, so an exact rescaling is
offered as well; it is off by default, because the spread is real physics for a small
system.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Which Cartesian direction is which, for the dialogs.
AXES = ("x", "y", "z")
#: Rolling further than this is a sign the parameters are wrong, not an intention.
MAX_TURNS = 10.0
#: Below this fraction of the original shortest distance, a deformation has crushed
#: the structure rather than deformed it, and the report says so.
CRUSHED = 0.85


class DeformError(Exception):
    """Raised when a deformation cannot be carried out, with the reason."""


@dataclass
class DeformReport:
    """What the deformation did, in numbers."""

    operation: str = ""
    radius: float = 0.0
    turn: float = 0.0
    #: Strain at the outermost and innermost surface, as fractions.
    outer_strain: float = 0.0
    inner_strain: float = 0.0
    #: Shortest interatomic distance afterwards, and what it was before.
    closest_before: float = 0.0
    closest_after: float = 0.0
    twist_rate: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = self.operation
        if self.radius:
            text += f": radius {self.radius:.3f} Å, {self.turn:.1f}°"
        if self.twist_rate:
            text += f": {self.twist_rate:.3f}°/Å"
        if self.outer_strain or self.inner_strain:
            text += (
                f", surface strain {100 * self.outer_strain:+.2f}% / "
                f"{100 * self.inner_strain:+.2f}%"
            )
        if self.closest_after:
            text += f", closest pair {self.closest_after:.3f} Å"
            if self.closest_before:
                change = self.closest_after / self.closest_before - 1.0
                text += f" (was {self.closest_before:.3f}, {100 * change:+.1f}%)"
        return text


def _axis_index(axis) -> int:
    if isinstance(axis, str):
        if axis.lower() not in AXES:
            raise DeformError(f"unknown axis {axis!r}; use x, y or z")
        return AXES.index(axis.lower())
    index = int(axis)
    if index not in (0, 1, 2):
        raise DeformError("an axis is 0, 1 or 2")
    return index


def _closest(atoms) -> float:
    if len(atoms) < 2:
        return 0.0
    if len(atoms) > 4000:  # the full matrix gets expensive
        from lumacryst.core.neighbors import closest_distance

        return closest_distance(atoms, 4.0)
    distances = atoms.get_all_distances(mic=bool(np.any(atoms.pbc)))
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def roll(atoms, along=0, normal=2, turn: float = 360.0, vacuum: float = 12.0,
         radius: float | None = None):  # fmt: skip
    """Roll a sheet about an axis. Returns ``(ase.Atoms, DeformReport)``.

    ``along`` is the in-plane direction that becomes the arc, ``normal`` the direction
    perpendicular to the sheet. ``turn`` is how far round to go: 360° closes the sheet
    into a tube. Give ``radius`` instead to bend to a particular radius, which then
    decides how far round the sheet reaches.
    """
    along_index, normal_index = _axis_index(along), _axis_index(normal)
    if along_index == normal_index:
        raise DeformError("the arc direction and the sheet normal must be different")
    axis_index = ({0, 1, 2} - {along_index, normal_index}).pop()
    out = atoms.copy()
    if not len(out):
        raise DeformError("there are no atoms to roll")
    cell = np.asarray(out.cell, float)
    length = float(np.linalg.norm(cell[along_index]))
    if length <= 0:
        # a finite sheet: use the span of the atoms instead of a lattice vector
        positions = out.get_positions()
        length = float(np.ptp(positions[:, along_index]))
    if length <= 0:
        raise DeformError("the sheet has no extent along the direction to roll")

    if radius is not None:
        if radius <= 0:
            raise DeformError("the radius must be positive")
        turn = float(np.degrees(length / float(radius)))
    if not 0 < turn <= 360.0 * MAX_TURNS:
        raise DeformError(f"roll between 0 and {360 * MAX_TURNS:g}°")
    sweep = float(np.radians(turn))
    bend_radius = length / sweep

    closest_before = _closest(out)
    positions = out.get_positions()
    arc = positions[:, along_index]
    height = positions[:, normal_index]
    middle = float(0.5 * (height.max() + height.min())) if len(height) else 0.0
    local = height - middle
    angle = sweep * (arc / length)
    radial = bend_radius + local
    rolled = np.zeros_like(positions)
    rolled[:, along_index] = radial * np.sin(angle)
    rolled[:, normal_index] = radial * np.cos(angle) - bend_radius
    rolled[:, axis_index] = positions[:, axis_index]
    out.set_positions(rolled)

    # the rolled direction is no longer periodic; the cylinder axis still is
    new_cell = np.zeros((3, 3))
    new_cell[axis_index] = cell[axis_index]
    if np.linalg.norm(new_cell[axis_index]) <= 0:
        new_cell[axis_index, axis_index] = float(np.ptp(positions[:, axis_index])) + vacuum
    width = 2.0 * (bend_radius + float(np.abs(local).max())) + vacuum
    new_cell[along_index, along_index] = width
    new_cell[normal_index, normal_index] = width
    pbc = [False, False, False]
    pbc[axis_index] = bool(atoms.pbc[axis_index]) or np.linalg.norm(cell[axis_index]) > 0
    out.set_cell(new_cell)
    out.set_pbc(pbc)
    out.center(axis=(along_index, normal_index))

    report = DeformReport(
        operation="Roll" if turn >= 359.999 else "Bend",
        radius=bend_radius,
        turn=float(turn),
        outer_strain=float(local.max() / bend_radius) if bend_radius else 0.0,
        inner_strain=float(local.min() / bend_radius) if bend_radius else 0.0,
        closest_before=closest_before,
        closest_after=_closest(out),
    )
    if 0 < report.closest_after < 0.3:
        raise DeformError(
            f"atoms would land on top of each other ({report.closest_after:.2f} Å apart): the "
            f"structure is {np.ptp(local):.0f} Å thick, too thick for a radius of "
            f"{bend_radius:.0f} Å. Roll a sheet or a thin slab, or bend to a larger radius"
        )
    _warn_if_crushed(report)
    return out, report


def twist(atoms, axis=2, turn: float = 360.0):
    """Twist about an axis: each slice is rotated by an angle set by its position.

    Returns ``(ase.Atoms, DeformReport)``. ``turn`` is the total rotation from one end
    of the structure to the other, in degrees.
    """
    index = _axis_index(axis)
    out = atoms.copy()
    if not len(out):
        raise DeformError("there are no atoms to twist")
    if abs(turn) > 360.0 * MAX_TURNS:
        raise DeformError(f"twist by at most {360 * MAX_TURNS:g}°")
    positions = out.get_positions()
    cell = np.asarray(out.cell, float)
    span = float(np.linalg.norm(cell[index]))
    if span <= 0:
        span = float(np.ptp(positions[:, index]))
    if span <= 0:
        raise DeformError("the structure has no extent along the twist axis")
    closest_before = _closest(out)

    others = [i for i in (0, 1, 2) if i != index]
    centre = positions[:, others].mean(axis=0)
    along = positions[:, index] - positions[:, index].min()
    angle = np.radians(turn) * (along / span)
    local = positions[:, others] - centre
    turned = np.empty_like(local)
    turned[:, 0] = local[:, 0] * np.cos(angle) - local[:, 1] * np.sin(angle)
    turned[:, 1] = local[:, 0] * np.sin(angle) + local[:, 1] * np.cos(angle)
    positions[:, others] = turned + centre
    out.set_positions(positions)
    # a twisted cell is only periodic along the twist axis if the twist is a whole turn
    if abs(turn % 360.0) > 1e-9:
        pbc = list(out.pbc)
        pbc[index] = False
        out.set_pbc(pbc)
    report = DeformReport(
        operation="Twist",
        twist_rate=float(turn / span),
        closest_before=closest_before,
        closest_after=_closest(out),
    )
    _warn_if_crushed(report)
    return out, report


def _warn_if_crushed(report: DeformReport) -> None:
    """Say so when a deformation has brought atoms far closer than they were.

    Bending and twisting are applied to the coordinates as given, with nothing to
    stop two atoms meeting: a tight radius or a hard twist can push a bond well
    below anything physical, and the result then needs relaxing or rethinking rather
    than using.
    """
    before, after = report.closest_before, report.closest_after
    if before > 0 and after > 0 and after < CRUSHED * before:
        report.warnings.append(
            f"The closest pair of atoms is now {after:.3f} Å, down from {before:.3f} Å. "
            "This deformation is applied to the coordinates as they stand, so the "
            "result wants relaxing — or a gentler radius or twist."
        )


# ----------------------------------------------------------------- velocities
@dataclass
class VelocityReport:
    """What the velocities came out as."""

    temperature_asked: float = 0.0
    temperature_got: float = 0.0
    #: Net momentum left in the cell, in ASE units (Å √(amu eV) / Å).
    drift: float = 0.0
    stationary: bool = True
    no_rotation: bool = False
    exact: bool = False

    def summary(self) -> str:
        text = (
            f"Velocities at {self.temperature_asked:g} K "
            f"(the draw came out at {self.temperature_got:.1f} K)"
        )
        if self.exact:
            text = f"Velocities rescaled to exactly {self.temperature_asked:g} K"
        if self.stationary:
            text += ", no net drift"
        if self.no_rotation:
            text += ", no net spin"
        return text


def maxwell_boltzmann(atoms, temperature: float = 300.0, stationary: bool = True,
                      no_rotation: bool = False, exact: bool = False,
                      seed: int | None = None):  # fmt: skip
    """Draw initial velocities from a Maxwell–Boltzmann distribution (B36)."""
    from ase.md.velocitydistribution import Stationary, ZeroRotation

    if temperature < 0:
        raise DeformError("a temperature cannot be negative")
    if not len(atoms):
        raise DeformError("there are no atoms to give velocities to")
    out = atoms.copy()
    generator = np.random.default_rng(seed) if seed is not None else None
    _thermalize(out, float(temperature), bool(exact), generator)
    if stationary:
        Stationary(out, preserve_temperature=not exact)
    if no_rotation:
        ZeroRotation(out, preserve_temperature=not exact)
    if exact:
        from ase.md.velocitydistribution import force_temperature

        force_temperature(out, float(temperature), unit="K")
    momenta = out.get_momenta()
    return out, VelocityReport(
        temperature_asked=float(temperature),
        temperature_got=float(out.get_temperature()) if len(out) > 1 else 0.0,
        drift=float(np.linalg.norm(momenta.sum(axis=0))),
        stationary=bool(stationary),
        no_rotation=bool(no_rotation),
        exact=bool(exact),
    )


def _thermalize(atoms, temperature: float, exact: bool, generator) -> None:
    """ASE renamed this; use whichever name this ASE has."""
    from ase.md import velocitydistribution as vd

    if hasattr(vd, "thermalize_momenta"):
        vd.thermalize_momenta(atoms, temperature_K=temperature,
                              exact_temperature=exact, rng=generator)  # fmt: skip
    else:  # ASE < 3.26
        vd.MaxwellBoltzmannDistribution(atoms, temperature_K=temperature,
                                        force_temp=exact, rng=generator)  # fmt: skip
