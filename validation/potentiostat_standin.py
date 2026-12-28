"""A stand-in for VASP, for testing the potentiostat controller without VASP.

It reads what the controller wrote (POSCAR, POTCAR with the Ne valence, INCAR) and
answers with a model electrochemical cell, in VASP's file formats:

* the voltage is that of a capacitor, U = U_oc + (q - s - p)/C, where q is the
  charge on the metal read back from the Ne ZVAL (q = -n (ZVAL - 8): the electrons
  that a higher ZVAL adds go to the metal, Ne's shell being full), s the charge with which the
  electrolyte screens the field (it relaxes towards ``screen`` x q with time constant
  ``tau_ps``: water dipoles turning, ions moving), and p the charge of protons that
  have crossed to the counter electrode and stay there (``event_charge`` at
  ``event_ps``, as in Surendralal et al.'s Fig. 3). Holding U then takes the charge
  q* = (C (U - U_oc) + p) / (1 - screen);
* on top, Gaussian noise of ``noise`` V correlated over ``corr_fs`` (the solvent);
* OUTCAR has a DIPCOR block with the dipole moment p = sign A U / (e/eps0) for every
  step (several SCF iterations, the last one final) and the POSITION/TOTAL-FORCE
  header that ends a step; ``sign`` = -1 imitates the other VASP convention;
* LOCPOT holds a planar potential whose step across the dipole sheet is U at the last
  step (electron potential energy: higher on the Ne side when U > 0);
* OSZICAR, CONTCAR and XDATCAR as VASP writes them.

The model's own state (time, screening charge, noise) is kept in ``model.json`` in
the run folder, so a run interrupted with ``stop_after`` and resumed continues it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

E_OVER_EPS0 = 180.9512


@dataclass
class Model:
    u_oc: float = -0.35  # V at q = 0
    capacitance: float = 0.12  # e/V, the cell with its electrolyte
    screen: float = 0.4  # share of q the electrolyte screens in the steady state
    tau_ps: float = 1.5
    event_ps: float | None = None
    event_charge: float = 0.0  # e
    noise: float = 0.6  # V
    corr_fs: float = 20.0
    sign: int = 1  # +1: dipole printed as U A/(e/eps0); -1: the other convention
    electrons_to: int = 1  # +1: ZVAL's electrons go to the metal (as they do); -1: to Ne
    write_locpot: bool = True
    stop_after: int | None = None  # steps: imitate a job killed at the wall time
    seed: int = 7


class StandIn:
    def __init__(self, model: Model | None = None):
        self.model = model or Model()
        self.calls = 0

    def __call__(self, work: Path, folder: Path) -> None:
        self.calls += 1
        m = self.model
        state_path = folder / "model.json"
        state = (json.loads(state_path.read_text()) if state_path.is_file()
                 else {"t_ps": 0.0, "s": 0.0, "p": 0.0, "eta": 0.0, "step": 0})  # fmt: skip
        settings = json.loads((folder / "potentiostat.json").read_text())
        area = float(settings["area"])
        incar = (work / "INCAR").read_text()
        nsw = int(re.search(r"^\s*NSW\s*=\s*(\d+)", incar, re.M).group(1))
        potim = float(re.search(r"^\s*POTIM\s*=\s*([0-9.]+)", incar, re.M).group(1))
        poscar = (work / "POSCAR").read_text()
        names = poscar.splitlines()[5].split()
        counts = [int(x) for x in poscar.splitlines()[6].split()]
        n_ne = counts[names.index("Ne")]
        potcar = (work / "POTCAR").read_text()
        ne_block = potcar.split("End of Dataset")[names.index("Ne")]
        zval = float(re.search(r"ZVAL\s*=\s*([-+0-9.Ee]+)", ne_block).group(1))
        second = [ln for ln in ne_block.strip().splitlines() if ln.strip()][1]
        assert abs(float(second) - zval) < 1e-9, "the two valences of the Ne POTCAR differ"
        q = -m.electrons_to * n_ne * (zval - 8.0)
        rng = np.random.default_rng(m.seed + state["step"])
        dt = potim / 1000.0
        a = math.exp(-potim / m.corr_fs)
        out = ["  vasp.6 stand-in (LumaCryst validation)\n"]
        osz, us = [], []
        steps = nsw if m.stop_after is None else min(nsw, m.stop_after)
        for i in range(steps):
            t = state["t_ps"] + dt
            if m.event_ps is not None and state["t_ps"] < m.event_ps <= t:
                state["p"] += m.event_charge
            state["s"] += (m.screen * q - state["s"]) * (1 - math.exp(-dt / m.tau_ps))
            state["eta"] = a * state["eta"] + math.sqrt(1 - a * a) * rng.normal()
            u = m.u_oc + (q - state["s"] - state["p"]) / m.capacitance + m.noise * state["eta"]
            p = m.sign * u * area / E_OVER_EPS0
            for scf in range(3):
                wobble = 0.0 if scf == 2 else 0.01 * (2 - scf)
                out.append(" DIPCOR: dipole corrections for dipol\n direction 3 min pos 1,\n")
                out.append(f" dipolmoment           0.000000      0.000000"
                           f"  {p + wobble:12.6f} electrons x Angstroem\n")  # fmt: skip
            out.append(" POSITION                                       TOTAL-FORCE (eV/Angst)\n")
            out.append(" " + "-" * 83 + "\n")
            osz.append(f"{i + 1:6d} T=   450. E= {-500.0 + 0.1 * rng.normal():.8E} "
                       f"F= -.50000000E+03 E0= -.50000000E+03  EK= 0.1E+02 SP= 0.0E+00 "
                       f"SK= 0.0E+00\n")  # fmt: skip
            us.append(u)
            state["t_ps"] = t
            state["step"] += 1
        if m.stop_after is None:
            out.append(" General timing and accounting informations for this job:\n")
        (work / "OUTCAR").write_text("".join(out))
        (work / "OSZICAR").write_text("".join(osz))
        if m.stop_after is not None:
            return  # killed: no CONTCAR, no LOCPOT, and the model does not keep this
        state_path.write_text(json.dumps(state))
        (work / "CONTCAR").write_text(poscar)
        (work / "XDATCAR").write_text(_xdatcar(poscar, steps))
        (work / "WAVECAR").write_bytes(b"\0" * 16)
        if m.write_locpot:
            (work / "LOCPOT").write_text(_locpot(poscar, us[-1], settings["sheet_frac"]))

    def describe(self) -> dict:
        return asdict(self.model)

    def charge_for(self, u: float, protons: float = 0.0) -> float:
        """The charge that holds U in the steady state."""
        m = self.model
        return (m.capacitance * (u - m.u_oc) + protons) / (1.0 - m.screen)


def _xdatcar(poscar: str, steps: int) -> str:
    lines = poscar.splitlines()
    head = lines[:7]
    n = sum(int(x) for x in lines[6].split())
    k = 7
    if lines[k].strip()[:1] in "sS":
        k += 1
    coords = lines[k + 1 : k + 1 + n]
    text = "\n".join(head) + "\n"
    for frame in range(1, steps + 1, max(1, steps // 5)):
        text += f"Direct configuration= {frame:5d}\n"
        text += "\n".join(" ".join(c.split()[:3]) for c in coords) + "\n"
    return text


def _locpot(poscar: str, u: float, sheet_frac: float) -> str:
    """A LOCPOT whose planar average is flat at 0 just above the sheet (metal side)
    and at u just below it (Ne side), with a linear field in between."""
    lines = poscar.splitlines()
    n = sum(int(x) for x in lines[6].split())
    k = 7
    if lines[k].strip()[:1] in "sS":
        k += 1
    head = lines[:7] + ["Direct"] + [" ".join(c.split()[:3]) for c in lines[k + 1 : k + 1 + n]]
    nz = 120
    z = (np.arange(nz) / nz - sheet_frac) % 1.0
    v = np.where(z < 0.12, 0.0, np.where(z > 0.88, u, u * (z - 0.12) / 0.76))
    grid = np.repeat(v[:, None], 4, axis=1)  # nx * ny = 2 * 2 per plane
    values = grid.ravel()
    body = "\n".join(" ".join(f"{x:.6E}" for x in values[i:i + 5])
                     for i in range(0, len(values), 5))  # fmt: skip
    return "\n".join(head) + "\n\n    2    2  120\n" + body + "\n"


VALENCE = {"Mg": 2.0, "H": 1.0, "O": 6.0, "Ne": 8.0, "Li": 1.0, "Na": 1.0, "K": 7.0,
           "F": 7.0, "Be": 2.0, "Ni": 10.0, "Cr": 6.0, "W": 6.0, "Mo": 6.0, "Nb": 5.0,
           "Ta": 5.0, "Cu": 11.0, "Pt": 10.0}  # fmt: skip


def fake_potcar(elements: list[str]) -> str:
    """POTCAR text in VASP's layout (title, valence, PSCTR header, End of Dataset):
    enough for the controller and the stand-in, nothing a real VASP could use."""
    out = []
    for e in elements:
        z = VALENCE.get(e, 4.0)
        out.append(
            f"  PAW_PBE {e} 01Jan2000\n {z:.17f}\n parameters from PSCTR are:\n"
            f"   VRHFIN ={e}: fake\n   TITEL  = PAW_PBE {e} 01Jan2000\n"
            f"   POMASS =    1.000; ZVAL   =    {z:.3f}    mass and valenz\n"
            f"   ENMAX  =  400.000; ENMIN  =  300.000 eV\n End of Dataset\n"
        )
    return "".join(out)
