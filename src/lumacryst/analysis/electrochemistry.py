"""Electrochemistry at a surface with the computational hydrogen electrode (D25, D26,
D27).

**The hydrogen electrode (D25).** Nørskov et al. (J. Phys. Chem. B 108, 17886 (2004)):
at 0 V on the reversible hydrogen scale a proton and an electron together have the
free energy of half a hydrogen molecule, so no ion ever has to be computed. An
adsorbate made of x oxygens and y hydrogens is formed from water,

    x H2O + *  →  *OxHy + (2x − y) (H⁺ + e⁻)

with the free energy, at the potential U against the reversible hydrogen electrode,

    ΔG(U) = E(slab + OxHy) − E(slab) − x·G(H2O) + (x − y/2)·G(H2) + correction − (2x − y)·e·U

The correction is the adsorbate's ZPE − TS (Surface → Free-Energy Corrections). With
x = 0, y = 1 this is the hydrogen adsorption free energy ΔG_H of hydrogen evolution;
with *OH, *O and *OOH it gives the four steps of oxygen reduction and evolution,
whose sum is fixed at 4 × 1.23 = 4.92 eV, the limiting potential (the smallest step)
and the overpotential.

**Surface Pourbaix diagram (D26).** On the standard hydrogen scale the same free
energy is ΔG − n·e·U_SHE − n·k_B·T·ln10·pH with n = 2x − y, so each surface phase is
a line in U_RHE = U_SHE + 0.0592·pH (at 25 °C) and the one lowest is the stable one
(Hansen, Rossmeisl & Nørskov 2008). Every boundary therefore falls by 59 mV per pH:
that is a property of the method (only proton-coupled steps), not of the surface.

**Volcano (D27).** Adsorption energies of the intermediates scale with each other
(ΔG_OOH ≈ ΔG_OH + 3.2 eV, Man et al. 2011), so the activity is a function of one
descriptor. For oxygen reduction, against ΔG_OH: U_L = min(ΔG_OH, 4.92 − ΔG_OH − 3.2),
a volcano with its top at ΔG_OH = 0.86 eV and U_L = 0.86 V. For oxygen evolution,
against ΔG_O − ΔG_OH: η = max(d, 3.2 − d) − 1.23, best at d = 1.6 eV with η = 0.37 V.
For hydrogen evolution: U_L = −|ΔG_H|, best at ΔG_H = 0 (Nørskov et al. 2005).
Catalysts typed with all their intermediates are placed at their own limiting
potential, so how far each is from the scaling line can be seen.

Energies in eV, potentials in V.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.surface_energetics import KB, EnergeticsError, lower_envelope

EQUILIBRIUM = 1.23  # V, O2/H2O
WATER_SPLITTING = 4 * EQUILIBRIUM  # eV, for the four electrons
SCALING_OOH = 3.2  # eV: ΔG_OOH − ΔG_OH
LN10 = float(np.log(10.0))


class ElectrochemistryError(EnergeticsError):
    pass


def nernst_slope(temperature: float = 298.15) -> float:
    """Volts per pH unit: k_B·T·ln10 / e."""
    if temperature <= 0:
        raise ElectrochemistryError("the temperature must be positive")
    return KB * temperature * LN10


# ------------------------------------------------------------------ D25
@dataclass(frozen=True)
class Adsorbate:
    label: str
    energy: float  # eV, of the slab with it (zero when ``free_energy`` is given directly)
    oxygens: float
    hydrogens: float
    correction: float = 0.0  # ZPE − TS of the adsorbate, eV

    @property
    def electrons(self) -> float:
        """Proton–electron pairs released in forming it from water: 2x − y."""
        return 2 * self.oxygens - self.hydrogens


@dataclass
class FormationRow:
    adsorbate: Adsorbate
    at_zero: float  # ΔG at U = 0 V (RHE)
    at_potential: float

    @property
    def label(self) -> str:
        return self.adsorbate.label


@dataclass
class HydrogenElectrode:
    rows: list[FormationRow]
    potential: float
    slab: float
    water: float
    hydrogen: float
    oxygen: dict | None  # the four-step analysis, when *OH, *O and *OOH are all there
    notes: list[str] = field(default_factory=list)

    def value(self, label: str) -> float:
        for row in self.rows:
            if row.label == label:
                return row.at_zero
        raise KeyError(label)

    def summary(self) -> str:
        lines = [f"Formation from water, ΔG at U = 0 and at U = {self.potential:+.2f} V (RHE):"]
        for r in self.rows:
            a = r.adsorbate
            lines.append(
                f"  {r.label:<10} O{a.oxygens:g} H{a.hydrogens:g}  "
                f"{a.electrons:+g} e⁻   {r.at_zero:+.3f}   {r.at_potential:+.3f} eV"
            )
        if self.oxygen:
            o = self.oxygen
            lines.append("Oxygen steps at U = 0 (eV): " + "  ".join(
                f"{name} {value:.3f}" for name, value in zip(
                    ("→OH", "→O", "→OOH", "→O2"), o["steps"], strict=True)))  # fmt: skip
            lines.append(f"  Evolution (OER): limited by {o['oer_step']}, overpotential "
                         f"{o['oer_overpotential']:.3f} V.")  # fmt: skip
            lines.append(f"  Reduction (ORR): limiting potential {o['orr_limiting']:.3f} V, "
                         f"overpotential {o['orr_overpotential']:.3f} V (limited by "
                         f"{o['orr_step']}).")  # fmt: skip
        hydrogen = [r for r in self.rows if r.adsorbate.oxygens == 0
                    and r.adsorbate.hydrogens == 1]  # fmt: skip
        for r in hydrogen:
            lines.append(f"Hydrogen evolution: ΔG_H = {r.at_zero:+.3f} eV for {r.label}; zero "
                         "is the best a surface can do.")  # fmt: skip
        return "\n".join(lines + self.notes)


def oxygen_steps(oh: float, o: float, ooh: float) -> dict:
    """The four proton–electron steps between water and O2, and what limits each way."""
    steps = [oh, o - oh, ooh - o, WATER_SPLITTING - ooh]
    names = ["H2O → *OH", "*OH → *O", "*O → *OOH", "*OOH → O2"]
    worst, least = int(np.argmax(steps)), int(np.argmin(steps))
    return {
        "steps": steps,
        "oer_overpotential": max(steps) - EQUILIBRIUM,
        "oer_step": names[worst],
        "orr_limiting": min(steps),
        "orr_overpotential": EQUILIBRIUM - min(steps),
        "orr_step": names[least],
    }


def hydrogen_electrode(adsorbates, slab: float, water: float, hydrogen: float,
                       potential: float = 0.0) -> HydrogenElectrode:  # fmt: skip
    """Formation free energies of ``adsorbates`` (see the module's equation). ``water``
    and ``hydrogen`` are G of the molecules: their energies plus ZPE − TS (water at
    0.035 bar, where the vapour is in balance with the liquid)."""
    adsorbates = list(adsorbates)
    if not adsorbates:
        raise ElectrochemistryError("give at least one adsorbate")
    rows = []
    for a in adsorbates:
        if a.oxygens < 0 or a.hydrogens < 0 or a.oxygens + a.hydrogens == 0:
            raise ElectrochemistryError(f"{a.label}: say how many O and H the adsorbate has")
        zero = (a.energy - slab - a.oxygens * water + (a.oxygens - a.hydrogens / 2) * hydrogen
                + a.correction)  # fmt: skip
        rows.append(FormationRow(a, float(zero), float(zero - a.electrons * potential)))
    found = {}
    for r in rows:
        key = (r.adsorbate.oxygens, r.adsorbate.hydrogens)
        found.setdefault(key, r.at_zero)
    oxygen = None
    if all(k in found for k in ((1, 1), (1, 0), (2, 1))):
        oxygen = oxygen_steps(found[(1, 1)], found[(1, 0)], found[(2, 1)])
    notes = []
    if oxygen and min(oxygen["steps"]) < 0:
        notes.append("A step is downhill at 0 V in the evolution direction: check the "
                     "energies and corrections.")  # fmt: skip
    return HydrogenElectrode(rows, float(potential), float(slab), float(water),
                             float(hydrogen), oxygen, notes)  # fmt: skip


def parse_adsorbates(text: str) -> list[Adsorbate]:
    """Lines of ``label  energy  O  H  [correction]``."""
    out = []
    for count, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].replace(",", " ").split()
        if not line:
            continue
        if len(line) not in (4, 5):
            raise ElectrochemistryError(
                f"line {count}: expected a label, the energy, how many O, how many H, and "
                "optionally a correction"
            )
        try:
            values = [float(x) for x in line[1:]]
        except ValueError:
            raise ElectrochemistryError(f"line {count}: the values after the label are "
                                        "numbers") from None  # fmt: skip
        out.append(Adsorbate(line[0], values[0], values[1], values[2],
                             values[3] if len(values) > 3 else 0.0))  # fmt: skip
    if not out:
        raise ElectrochemistryError("nothing to read: each line is a label, an energy, O and H")
    return out


# ------------------------------------------------------------------ D26
@dataclass
class SurfacePourbaix:
    labels: list[str]  # the clean surface first
    electrons: np.ndarray  # n of each phase
    free: np.ndarray  # ΔG at U_RHE = 0, eV
    stable: list[tuple[float, float, int]]  # (from U_RHE, to U_RHE, phase)
    temperature: float

    @property
    def slope(self) -> float:
        return nernst_slope(self.temperature)

    def stable_at(self, potential_she, ph=0.0) -> np.ndarray:
        """Index of the stable phase at a potential on the standard hydrogen scale."""
        rhe = np.asarray(potential_she, float) + self.slope * np.asarray(ph, float)
        value = self.free[None, ...] - self.electrons[None, ...] * rhe[..., None]
        return np.argmin(value.reshape(*rhe.shape, -1), axis=-1)

    @property
    def transitions(self) -> list[tuple[float, int, int]]:
        return [(b[0], a[2], b[2]) for a, b in zip(self.stable, self.stable[1:], strict=False)]

    def summary(self) -> str:
        lines = ["Stable surface against the potential (V, reversible hydrogen scale):"]
        for lo, hi, k in self.stable:
            left = "−∞" if not np.isfinite(lo) else f"{lo:+.3f}"
            right = "+∞" if not np.isfinite(hi) else f"{hi:+.3f}"
            lines.append(f"  {left:>7} … {right:<7}  {self.labels[k]}")
        never = [name for k, name in enumerate(self.labels)
                 if k not in {s[2] for s in self.stable}]  # fmt: skip
        if never:
            lines.append("Never the most stable: " + ", ".join(never) + ".")
        lines.append(f"On the standard hydrogen scale every boundary falls by "
                     f"{1000 * self.slope:.1f} mV per pH unit.")  # fmt: skip
        return "\n".join(lines)


def surface_pourbaix(rows, temperature: float = 298.15) -> SurfacePourbaix:
    """``rows`` are (label, electrons released n, ΔG at U = 0 V RHE) for each covered
    surface in the same cell; the clean surface (n = 0, ΔG = 0) is added."""
    labels, electrons, free = ["clean"], [0.0], [0.0]
    for label, n, value in rows:
        labels.append(str(label))
        electrons.append(float(n))
        free.append(float(value))
    if len(labels) < 2:
        raise ElectrochemistryError("give at least one covered surface")
    electrons, free = np.array(electrons), np.array(free)
    # lowest ΔG − n·U: lines in U with slope −n, walked from U → −∞
    stable = lower_envelope(free, -electrons)
    nernst_slope(temperature)
    return SurfacePourbaix(labels, electrons, free, stable, float(temperature))


def pourbaix_rows(result: HydrogenElectrode, count: dict[str, float] | None = None):
    """The rows :func:`surface_pourbaix` takes, from a hydrogen-electrode result: each
    adsorbate as one phase, or ``count`` of it (a coverage) when given."""
    out = []
    for r in result.rows:
        k = (count or {}).get(r.label, 1.0)
        out.append((r.label, k * r.adsorbate.electrons, k * r.at_zero))
    return out


# ------------------------------------------------------------------ D27
REACTIONS = {
    "orr": ("Oxygen reduction", "ΔG of *OH (eV)", "Limiting potential (V)"),
    "oer": ("Oxygen evolution", "ΔG of *O − ΔG of *OH (eV)", "Overpotential (V)"),
    "her": ("Hydrogen evolution", "ΔG of *H (eV)", "Limiting potential (V)"),
}


def volcano_line(reaction: str, descriptor, scaling: float = SCALING_OOH) -> np.ndarray:
    """The activity the scaling relations give at each value of the descriptor: a
    limiting potential (higher is better) for reduction and hydrogen evolution, an
    overpotential (lower is better) for oxygen evolution."""
    d = np.asarray(descriptor, float)
    if reaction == "orr":
        return np.minimum(d, WATER_SPLITTING - d - scaling)
    if reaction == "oer":
        return np.maximum(d, scaling - d) - EQUILIBRIUM
    if reaction == "her":
        return -np.abs(d)
    raise ElectrochemistryError(f"unknown reaction {reaction!r}; choose from {list(REACTIONS)}")


def volcano_top(reaction: str, scaling: float = SCALING_OOH) -> tuple[float, float]:
    """(descriptor, activity) at the top of the volcano."""
    if reaction == "orr":
        d = (WATER_SPLITTING - scaling) / 2
    elif reaction == "oer":
        d = scaling / 2
    elif reaction == "her":
        d = 0.0
    else:
        raise ElectrochemistryError(f"unknown reaction {reaction!r}")
    return float(d), float(volcano_line(reaction, d, scaling))


@dataclass
class VolcanoPoint:
    label: str
    descriptor: float
    on_line: float  # what the scaling relations give
    own: float | None  # from its own intermediates, when all were given


@dataclass
class Volcano:
    reaction: str
    points: list[VolcanoPoint]
    scaling: float
    fitted: tuple[float, float, float] | None  # slope, intercept, rms of ΔG_OOH vs ΔG_OH
    top: tuple[float, float]

    def best(self) -> VolcanoPoint:
        value = [p.own if p.own is not None else p.on_line for p in self.points]
        k = int(np.argmin(value) if self.reaction == "oer" else np.argmax(value))
        return self.points[k]

    def summary(self) -> str:
        name, axis, measure = REACTIONS[self.reaction]
        lines = [f"{name}. Top of the volcano: {axis.split(' (')[0]} = {self.top[0]:.2f} eV, "
                 f"{measure.split(' (')[0].lower()} {self.top[1]:.2f} V."]  # fmt: skip
        for p in self.points:
            side = "binds too strongly" if p.descriptor < self.top[0] else "binds too weakly"
            if abs(p.descriptor - self.top[0]) < 0.05:
                side = "at the top"
            own = f"; own intermediates {p.own:+.3f} V" if p.own is not None else ""
            lines.append(f"  {p.label:<12} {p.descriptor:+.3f} eV → {p.on_line:+.3f} V "
                         f"({side}){own}")  # fmt: skip
        lines.append(f"Best of these: {self.best().label}.")
        if self.fitted:
            slope, intercept, rms = self.fitted
            lines.append(
                f"Scaling in your data: ΔG_OOH = {slope:.2f}·ΔG_OH + {intercept:.2f} eV "
                f"(misfit {rms:.2f} eV); the line drawn uses {self.scaling:.2f} eV."
            )
        return "\n".join(lines)


def volcano(reaction: str, catalysts, scaling: float = SCALING_OOH) -> Volcano:
    """``catalysts`` are (label, ΔG_H) for hydrogen evolution, and (label, ΔG_OH) or
    (label, ΔG_OH, ΔG_O, ΔG_OOH) for the oxygen reactions."""
    if reaction not in REACTIONS:
        raise ElectrochemistryError(f"unknown reaction {reaction!r}; choose from {list(REACTIONS)}")
    points, pairs = [], []
    for row in catalysts:
        label, values = str(row[0]), [float(v) for v in row[1:]]
        own = None
        if reaction == "her":
            if len(values) != 1:
                raise ElectrochemistryError(f"{label}: hydrogen evolution takes one value, ΔG_H")
            descriptor = values[0]
        elif len(values) == 3:
            steps = oxygen_steps(*values)
            descriptor = values[0] if reaction == "orr" else values[1] - values[0]
            own = steps["orr_limiting"] if reaction == "orr" else steps["oer_overpotential"]
            pairs.append((values[0], values[2]))
        elif len(values) == 1 and reaction == "orr":
            descriptor = values[0]
        elif len(values) == 2 and reaction == "oer":
            descriptor = values[1] - values[0]
        else:
            need = ("ΔG_OH, or ΔG_OH, ΔG_O and ΔG_OOH" if reaction == "orr"
                    else "ΔG_OH and ΔG_O, or all of ΔG_OH, ΔG_O and ΔG_OOH")  # fmt: skip
            raise ElectrochemistryError(f"{label}: give {need}")
        points.append(
            VolcanoPoint(
                label, float(descriptor), float(volcano_line(reaction, descriptor, scaling)), own
            )
        )
    if not points:
        raise ElectrochemistryError("give at least one catalyst")
    fitted = None
    if len(pairs) >= 3 and np.ptp([p[0] for p in pairs]) > 1e-6:
        x, y = np.array(pairs).T
        slope, intercept = np.polyfit(x, y, 1)
        fitted = (float(slope), float(intercept),
                  float(np.sqrt(np.mean((slope * x + intercept - y) ** 2))))  # fmt: skip
    return Volcano(reaction, points, float(scaling), fitted, volcano_top(reaction, scaling))


def parse_catalysts(text: str):
    """Lines of ``label value [value value]``."""
    out = []
    for count, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].replace(",", " ").split()
        if not line:
            continue
        try:
            out.append((line[0], *[float(x) for x in line[1:]]))
        except ValueError:
            raise ElectrochemistryError(f"line {count}: the values after the label are "
                                        "numbers") from None  # fmt: skip
        if len(line) < 2:
            raise ElectrochemistryError(f"line {count}: a label and at least one value")
    if not out:
        raise ElectrochemistryError("nothing to read: each line is a label and its values")
    return out
