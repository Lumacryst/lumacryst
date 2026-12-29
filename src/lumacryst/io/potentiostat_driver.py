#!/usr/bin/env python3
"""Computational potentiostat for VASP, written by LumaCryst (R44).

The method is Surendralal, Todorova, Finnis and Neugebauer, Phys. Rev. Lett. 120,
246801 (2018): the cell holds the metal (working electrode), the electrolyte, and a
layer of Ne pseudo-atoms (counter electrode). The charge q on the metal is set
through the ZVAL of the Ne POTCAR: each of the n Ne atoms gets ZVAL = 8 - q/n, and
VASP's electron count, taken from the POTCARs, changes by -q with it, so the cell
stays neutral. Ne's 2p shell is full and lies far below the metal's Fermi level,
and its next level far above it, so the Ne keeps its eight electrons whatever its
ZVAL: the electrons added or taken are the metal's. Positive q takes electrons from
the metal and leaves the Ne layer negative: anodic, U up. (The first real run, Mg in
water, showed it: 0.034 electrons added through ZVAL lowered U by 0.11 V at once.)
The voltage between the electrodes is read from VASP's dipole correction, and the
control loop shown by the authors is run:

    MD for one segment -> <U> over the segment -> q <- q + dq, dq = C (U_target - <U>)

C starts from a guess (four times the empty cell's parallel-plate capacitance when
there is an electrolyte) and is tuned as the run goes: errors that keep their sign
from segment to segment raise it, errors that alternate lower it, aiming at half of
each error corrected per segment. U is the electrostatic potential of the metal side
minus that of the Ne side.

Signs and units. VASP prints the dipole moment per MD step; the sign of that number
changed between VASP versions (electrons against elementary charges). So the script
does not assume it: at the end of every segment VASP writes LOCPOT (LVHAR), the
planar-averaged potential is read on both sides of the dipole sheet, and the step
there fixes both the sign and the scale of U = s * (e/eps0) * p / A. If the voltage
still falls as charge is put on the metal, a sign is wrong, and the script says so and
flips it: the charge's, when LOCPOT has fixed U's, else U's.

Files (all in this folder): potentiostat.json (settings), POSCAR.initial,
POTCAR.base, INCAR.template, KPOINTS. Written: work/ (VASP runs here), chunks/NNNN/
(each segment's XDATCAR, OSZICAR, vasp.out), state.json (to resume after a job
ends), potentiostat.csv (per segment), potentiostat_steps.csv (per MD step),
potentiostat.log. Run it again after the job is stopped: it carries on from the
last finished segment.

Needs Python 3.8+ and NumPy. Usage:  python3 potentiostat.py [--dry-run]
The VASP command is "vasp_command" in potentiostat.json, or $LUMACRYST_VASP.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

E_OVER_EPS0 = 180.9512  # V·Å: a dipole sheet p (e·Å) over A (Å²) steps the potential by this
HERE = Path(__file__).resolve().parent
GAIN_RATE = 0.2  # how fast the gain follows the errors: about 20 % a segment at most
L_MAX = 1.0  # the largest share of an error corrected per segment (unstable at 2)


# ----------------------------------------------------------------------------- settings
def signed(x: float, digits: int) -> str:
    """``x`` with its sign, as ``+0.00000`` and never ``-0.00000``: a rounded zero (or a
    zero whose sign was turned round) has no sign worth showing."""
    return f"{round(float(x), digits) + 0.0:+.{digits}f}"


def load_settings(folder: Path = HERE) -> dict:
    with open(folder / "potentiostat.json", encoding="utf-8") as f:
        s = json.load(f)
    s.setdefault("steps_per_segment", 250)
    s.setdefault("timestep_fs", 1.0)
    s.setdefault("total_ps", 50.0)
    s.setdefault("average_skip", 0.2)
    s.setdefault("dq_max", None)
    s.setdefault("damping", 0.8)
    s.setdefault("counter_element", "Ne")
    s.setdefault("zval0", 8.0)
    s.setdefault("keep", "small")
    s.setdefault("capacitance_min", 0.25 * float(s["capacitance0"]))
    s.setdefault("du_max", 0.3)
    return s


def target_at(schedule: dict, t: float, open_circuit: float | None) -> float | None:
    """The voltage asked for at time t (ps); None while the cell is held at q = 0."""
    hold = float(schedule.get("hold_ps", 0.0))
    if t < hold - 1e-9:
        return None
    t = t - hold
    kind = schedule.get("kind", "constant")
    if kind == "table":
        points = sorted((float(a), float(b)) for a, b in schedule["points"])
        value = points[0][1]
        for time_ps, u in points:
            if t + 1e-9 >= time_ps:
                value = u
        return value
    every = float(schedule.get("every_ps", 5.0))
    k = math.floor(t / every + 1e-9) if every > 0 else 0
    if kind == "sweep":
        step = float(schedule["step"])
        u = float(schedule["start"]) + k * step
        stop = schedule.get("stop")
        if stop is not None:
            u = min(u, float(stop)) if step > 0 else max(u, float(stop))
        return u
    # constant, reached in steps of at most ramp_step from the open-circuit voltage
    goal = float(schedule["target"])
    ramp = float(schedule.get("ramp_step", 0.0) or 0.0)
    if ramp <= 0 or open_circuit is None:
        return goal
    start = open_circuit
    n = math.ceil(abs(goal - start) / ramp) if ramp > 0 else 0
    if k >= n:
        return goal
    return start + (goal - start) * (k + 1) / max(n, 1)


# ----------------------------------------------------------------------------- VASP files
def potcar_with_charge(base: str, element: str, zval0: float, extra: float) -> str:
    """POTCAR text with the ZVAL of ``element``'s block raised by ``extra`` (-q/n for a
    charge q on the metal).

    VASP takes the valence of each species from its POTCAR, and the electron count
    (NELECT) from those, so the pseudo-atom and its extra electrons go together.
    Both places a POTCAR gives the valence are changed: the number on the block's
    second line and the ZVAL in its PSCTR header."""
    blocks = re.split(r"(?<=End of Dataset\n)", base)
    out, found = [], False
    for block in blocks:
        if not block.strip():
            out.append(block)
            continue
        first = block.lstrip().splitlines()[0].split()
        name = first[1].split("_")[0] if len(first) > 1 else ""
        if name == element:
            found = True
            new = zval0 + extra
            lines = block.split("\n")
            # the valence on the second line of the block
            for i, line in enumerate(lines):
                if line.strip():
                    j = i + 1
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    lines[j] = f"   {new:.12f}"
                    break
            block = "\n".join(lines)
            block, n = re.subn(r"ZVAL\s*=\s*[-+0-9.Ee]+", f"ZVAL   = {new:.9f}", block, count=1)
            if n != 1:
                raise RuntimeError(f"no ZVAL in the {element} POTCAR")
        out.append(block)
    if not found:
        raise RuntimeError(f"POTCAR.base has no {element} block")
    return "".join(out)


def set_tag(incar: str, tag: str, value: str | None) -> str:
    """INCAR text with ``tag`` set to ``value`` (None removes it)."""
    lines = [ln for ln in incar.splitlines()
             if not re.match(rf"^\s*{tag}\s*=", ln, re.IGNORECASE)]  # fmt: skip
    if value is not None:
        lines.append(f"{tag} = {value}")
    return "\n".join(lines) + "\n"


def get_tag(incar: str, tag: str) -> str | None:
    for ln in incar.splitlines():
        m = re.match(rf"^\s*{tag}\s*=\s*([^#!]*)", ln, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def poscar_counts(poscar: str) -> tuple[list[str], list[int]]:
    lines = poscar.splitlines()
    names = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    return names, counts


def zvals(potcar: str) -> dict[str, float]:
    out = {}
    for block in re.split(r"(?<=End of Dataset\n)", potcar):
        if not block.strip():
            continue
        first = block.lstrip().splitlines()[0].split()
        name = first[1].split("_")[0] if len(first) > 1 else ""
        m = re.search(r"ZVAL\s*=\s*([-+0-9.Ee]+)", block)
        if name and m:
            out[name] = float(m.group(1))
    return out


# ----------------------------------------------------------------------------- outputs
def dipoles(outcar: str) -> list[float]:
    """The dipole moment along c (e·Å as VASP prints it) of every finished ionic step:
    the last "dipolmoment" line before each "POSITION ... TOTAL-FORCE" block."""
    out, last = [], None
    for line in outcar.splitlines():
        if "dipolmoment" in line:
            parts = line.split()
            try:
                last = float(parts[parts.index("dipolmoment") + 3])
            except (ValueError, IndexError):
                continue
        elif "TOTAL-FORCE" in line and "POSITION" in line and last is not None:
            out.append(last)
    return out


def finished(outcar: str) -> bool:
    return "General timing and accounting" in outcar


def oszicar_steps(text: str) -> list[tuple[float, float]]:
    """(temperature K, total energy eV) of each MD step in OSZICAR."""
    out = []
    for line in text.splitlines():
        m = re.search(r"T=\s*([-0-9.Ee+]+)\s+E=\s*([-0-9.Ee+]+)", line)
        if m:
            out.append((float(m.group(1)), float(m.group(2))))
    return out


def _number(text: str) -> float:
    """A number as VASP prints it, Infinity, NaN and ***** (overflow) included."""
    try:
        return float(text)
    except ValueError:
        return math.nan if "nan" in text.lower() else math.inf


def scf_trouble(text: str, nelm: int, temperature: float) -> dict:
    """What went wrong with the electrons or the temperature in an OSZICAR.

    VASP does not stop an MD step whose electrons have not converged in NELM
    iterations: it moves the atoms with those forces and goes on. A few such steps can
    pass, but they can also throw the atoms (owner's first run, 27 Dec: steps 81-83 at
    NELM, then T = 34096 K, then Infinity and a crash in nonlr.F). Returns the steps
    that reached NELM, the first step whose temperature ran away (above three times the
    thermostat's, or not finite) and the largest temperature."""
    unconverged, runaway, hottest, count, step = [], None, 0.0, 0, 0
    for line in text.splitlines():
        head = line.split(":", 1)[0].strip()
        if head in ("DAV", "RMM", "CG", "DIA", "SDA"):
            count += 1
            continue
        m = re.search(r"^\s*(\d+)\s+T=\s*(\S+)", line)
        if m:
            step = int(m.group(1))
            t = _number(m.group(2))
            if count >= nelm:
                unconverged.append(step)
            if runaway is None and (not math.isfinite(t) or t > 3 * temperature):
                runaway = step
            hottest = max(hottest, t) if not math.isnan(t) else math.inf
            count = 0
    return {"unconverged": unconverged, "runaway": runaway, "hottest": hottest,
            "steps": step}  # fmt: skip


def trouble_message(trouble: dict, nelm: int) -> str:
    bad = trouble["unconverged"]
    parts = []
    if bad:
        shown = ", ".join(map(str, bad[:8])) + (" …" if len(bad) > 8 else "")
        parts.append(f"the electrons did not converge in NELM = {nelm} iterations at MD "
                     f"step{'s' if len(bad) > 1 else ''} {shown}")  # fmt: skip
    if trouble["runaway"] is not None:
        hot = trouble["hottest"]
        parts.append(
            f"the temperature ran away from step {trouble['runaway']} "
            f"({'not finite' if not math.isfinite(hot) else f'up to {hot:.0f} K'})"
        )
    return "; ".join(parts)


ADVICE = (
    "Unconverged electrons give wrong forces. Use ALGO = Normal (Davidson, sturdier "
    "than Fast) in INCAR.template, or a smaller POTIM, delete work/ and run this "
    "script again: the segment is repeated from its start."
)


def planar_average(locpot: str) -> tuple[np.ndarray, float]:
    """(V(z) averaged over a and b, length of c in Å) from a LOCPOT."""
    lines = locpot.splitlines()
    scale = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[k].split()[:3]] for k in (2, 3, 4)]) * scale
    k = 5
    if not lines[k].split()[0].lstrip("-").replace(".", "").isdigit():
        k += 1  # the line of element names
    natoms = sum(int(x) for x in lines[k].split())
    k += 1
    if lines[k].strip()[:1] in "sS":
        k += 1
    k += 1 + natoms
    while not lines[k].strip():
        k += 1
    nx, ny, nz = (int(x) for x in lines[k].split()[:3])
    values = np.array(" ".join(lines[k + 1 :]).split()[: nx * ny * nz], float)
    grid = values.reshape(nz, ny, nx)
    return grid.mean(axis=(1, 2)), float(np.linalg.norm(cell[2]))


def locpot_voltage(locpot: str, sheet_frac: float, inner: float = 1.0,
                   outer: float = 3.0) -> float:  # fmt: skip
    """U from LOCPOT: the potential energy of an electron just past the dipole sheet
    on the Ne side minus that just before it on the metal side. LOCPOT holds the
    electron's potential energy (eV), so this is the electrostatic potential of the
    metal side minus the Ne side, in V. The metal lies above the sheet (along +c)
    and the Ne layer below it, across the periodic boundary."""
    v, length = planar_average(locpot)
    n = len(v)
    z = (np.arange(n) / n - sheet_frac) % 1.0 * length  # distance above the sheet
    above = (z >= inner) & (z <= outer)
    below = (length - z >= inner) & (length - z <= outer)
    if not above.any() or not below.any():
        raise RuntimeError("the vacuum is too thin to read the potential beside the sheet")
    return float(v[below].mean() - v[above].mean())


# ----------------------------------------------------------------------------- the loop
class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, text: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + text
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run(folder: Path = HERE, dry_run: bool = False, runner=None) -> dict:
    """Run segments until total_ps; returns the final state. ``runner(work, out)``
    runs VASP in ``work`` (tests pass a stand-in); by default the shell command."""
    s = load_settings(folder)
    log = Log(folder / "potentiostat.log")
    state_path = folder / "state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file()
             else {"segment": 0, "time_ps": 0.0, "q": 0.0, "scale": None, "flips": 0,
                   "capacitance": float(s.get("capacitance_guess", s["capacitance0"])),
                   "history": [], "open_circuit": None, "q_on_metal": True})  # fmt: skip
    if not state.get("q_on_metal"):
        # Written by an earlier version, whose q was the charge on the Ne (ZVAL = 8 + q/n,
        # taken to be its electrons). The same ZVAL is the opposite charge on the metal.
        state["q"] = -float(state["q"])
        for row in state["history"]:
            row["q"] = -float(row["q"])
        state["q_on_metal"] = True
        state.setdefault("charge_sign", 1)
        for name, column in (("potentiostat.csv", "q"), ("potentiostat_steps.csv", "q_e")):
            _negate_column(folder / name, column)
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        log(
            "q is now the charge on the metal (ZVAL = 8 - q/n): the run so far had it as "
            "the Ne's, with the opposite sign, so its signs are turned round here and in "
            "the two .csv files (the originals are kept as *.before-sign-fix.csv). The "
            "valences used stay the same. Earlier versions added charge the wrong way."
        )
    state.setdefault("charge_sign", 1)
    work = folder / "work"
    work.mkdir(exist_ok=True)
    base_potcar = (folder / "POTCAR.base").read_text(encoding="utf-8")
    template = (folder / "INCAR.template").read_text(encoding="utf-8")
    if get_tag(template, "NELECT") is not None:
        template = set_tag(template, "NELECT", None)
        log("NELECT removed from INCAR.template: VASP must count the electrons from the "
            "POTCARs, whose Ne valence carries the charge")  # fmt: skip
    poscar0 = (folder / "POSCAR.initial").read_text(encoding="utf-8")
    names, counts = poscar_counts(poscar0)
    if names[-1] != s["counter_element"]:
        raise SystemExit(f"the last species in POSCAR must be {s['counter_element']}")
    n_counter = counts[-1]
    if get_tag(template, "NBANDS") is None:
        z = zvals(base_potcar)
        nelect = sum(z[nm] * c for nm, c in zip(names, counts))  # noqa: B905 (runs on Python 3.8)
        nbands = math.ceil(nelect / 2 + sum(counts) / 2) + 8
        template = set_tag(template, "NBANDS", str(nbands))
        if state["segment"] == 0:
            log(f"NBANDS fixed at {nbands}, so the WAVECAR of one segment fits the next "
                "whatever the charge")  # fmt: skip
    steps = int(s["steps_per_segment"])
    dt = float(s["timestep_fs"]) / 1000.0
    vasp = os.environ.get("LUMACRYST_VASP") or s.get("vasp_command", "vasp_gam")
    area = float(s["area"])
    if dry_run:
        t, rows = 0.0, []
        while t < float(s["total_ps"]) - 1e-9 and len(rows) < 40:
            rows.append((round(t, 3), target_at(s["schedule"], t, 0.0)))
            t += steps * dt
        print("segment start (ps), target (V; None = held at q = 0, open circuit = 0 here):")
        for row in rows:
            print(" ", row)
        return state
    while state["time_ps"] < float(s["total_ps"]) - 1e-9:
        k = state["segment"]
        t0 = state["time_ps"]
        target = target_at(s["schedule"], t0, state["open_circuit"])
        q = state["q"] if target is not None else 0.0
        extra = -state["charge_sign"] * q / n_counter
        (work / "POTCAR").write_text(
            potcar_with_charge(base_potcar, s["counter_element"], float(s["zval0"]), extra),
            encoding="utf-8")  # fmt: skip
        incar = set_tag(template, "NSW", str(steps))
        if (work / "WAVECAR").is_file() and (work / "WAVECAR").stat().st_size > 0:
            incar = set_tag(incar, "ISTART", "1")
        (work / "INCAR").write_text(incar, encoding="utf-8")
        shutil.copy(folder / "KPOINTS", work / "KPOINTS")
        start = folder / "chunks" / f"{k - 1:04d}" / "CONTCAR" if k > 0 else None
        if start is not None and start.is_file():
            shutil.copy(start, work / "POSCAR")
        else:
            (work / "POSCAR").write_text(poscar0, encoding="utf-8")
        for stale in ("OUTCAR", "OSZICAR", "LOCPOT", "CONTCAR", "XDATCAR"):
            (work / stale).unlink(missing_ok=True)
        log(
            f"segment {k}: t = {t0:.3f} ps, q = {signed(q, 5)} e on the metal "
            f"(ZVAL {s['zval0'] + extra:.6f}), "
            + (f"target {signed(target, 3)} V" if target is not None else "held at q = 0")
        )
        if runner is not None:
            runner(work, folder)
        else:
            with open(work / "vasp.out", "w", encoding="utf-8") as out:
                code = subprocess.call(vasp, shell=True, cwd=work, stdout=out,
                                       stderr=subprocess.STDOUT)  # fmt: skip
            if code != 0:
                log(f"VASP ended with code {code}; see work/vasp.out")
        outcar = (work / "OUTCAR").read_text(encoding="utf-8", errors="replace") \
            if (work / "OUTCAR").is_file() else ""  # fmt: skip
        p = dipoles(outcar)
        oszicar = (work / "OSZICAR").read_text(encoding="utf-8", errors="replace") \
            if (work / "OSZICAR").is_file() else ""  # fmt: skip
        nelm = int(get_tag(template, "NELM") or 60)
        trouble = scf_trouble(oszicar, nelm, float(get_tag(template, "TEBEG") or 300.0))
        if not finished(outcar) or len(p) < steps:
            why = trouble_message(trouble, nelm)
            log(
                f"segment {k} did not finish ({len(p)} of {steps} steps)"
                + (f": {why}. {ADVICE}" if why else ": run this script again to repeat it")
            )
            break
        if trouble["runaway"] is not None:
            # finished, but on forces that threw the atoms: not a segment to build on
            log(f"segment {k} is not used: {trouble_message(trouble, nelm)}. {ADVICE}")
            break
        if trouble["unconverged"]:
            log(f"segment {k}: warning, {trouble_message(trouble, nelm)}; the temperature "
                "stayed in range, so the segment is kept")  # fmt: skip
        # sign and scale of U from the LOCPOT at the segment's end
        raw = np.array(p[:steps]) * E_OVER_EPS0 / area
        u_end = None
        if (work / "LOCPOT").is_file():
            u_end = locpot_voltage((work / "LOCPOT").read_text(encoding="utf-8"),
                                   float(s["sheet_frac"]))  # fmt: skip
        if u_end is not None and abs(raw[-1]) > 1e-6:
            ratio = u_end / raw[-1]
            if state["scale"] is None:
                state["scale"] = ratio
                state["scale_from_locpot"] = True
                log(f"U = {ratio:+.4f} × (e/ε0) p/A from LOCPOT at the end of segment {k} "
                    f"({'as' if abs(abs(ratio) - 1) < 0.25 else 'NOT as'} expected for a "
                    "dipole sheet: |factor| near 1)")  # fmt: skip
            elif abs(u_end - state["scale"] * raw[-1]) > 0.25:
                # compared as voltages: as a ratio, a last step near 0 V reads as a
                # wild factor (owner's run, segments 26 and 29) for a small difference
                log(
                    f"segment {k}: the LOCPOT at the last step gives U = {signed(u_end, 3)} V, "
                    f"the dipole {signed(state['scale'] * raw[-1], 3)} V: check that the "
                    "dipole sheet is in the vacuum and nothing has crossed the Ne layer"
                )
        scale = state["scale"] if state["scale"] is not None else 1.0
        if state["scale"] is None and not state.get("warned"):
            state["warned"] = True
            log("no LOCPOT (LVHAR) to fix the sign of the dipole moment: +1 assumed until "
                "the voltage's answer to the charge says otherwise")  # fmt: skip
        u = raw * scale
        skip = round(float(s["average_skip"]) * steps) if k > 0 else 0
        mean = float(u[skip:].mean())
        sem = mean_error(u[skip:])
        thermo = oszicar_steps((work / "OSZICAR").read_text(encoding="utf-8", errors="replace")
                               if (work / "OSZICAR").is_file() else "")  # fmt: skip
        # the open-circuit voltage, and the capacitance learnt from the segments so far
        history = state["history"]
        c0 = float(s["capacitance0"])
        if target is None:
            held = [r["u_mean"] for r in history if r["target"] is None] + [mean]
            state["open_circuit"] = float(np.mean(held))
        else:
            now = {"target": target, "q": q, "u_mean": mean, "u_sem": sem, "t_start": t0}
            fit = _capacitance_fit([*history, now])  # (dU/dq, its error) or None
            if fit is not None:
                slope, err = fit
                if slope < -3 * err:
                    state["negative"] = state.get("negative", 0) + 1
                    if state["negative"] >= 2 and s.get("auto_flip", True):
                        state["flips"] += 1
                        state["negative"] = 0
                        if state.get("scale_from_locpot"):
                            # U's sign is the LOCPOT's, so the charge went the wrong way:
                            # turn its direction round, keeping the charge in the cell
                            state["charge_sign"] = -state["charge_sign"]
                            q = -q
                            now["q"] = q
                            for row in history:
                                row["q"] = -row["q"]
                            log("the voltage fell as charge was put on the metal: the "
                                "charge went the wrong way, and its direction is turned "
                                "round (the charge in the cell stays as it was)")  # fmt: skip
                        else:
                            state["scale"] = -scale
                            log("the voltage fell as charge was put on the metal: the sign "
                                "of U was wrong and is flipped (no LOCPOT to fix it)")  # fmt: skip
                elif slope > 3 * err:
                    state["negative"] = 0
            # The gain, from how the errors follow one another. For this loop driven by
            # noise alone, with a share L of each error corrected per segment, the lag-1
            # correlation of the errors is exactly -L/2; slow following (a step not yet
            # reached, a proton arriving) makes it positive. The gain is steered to
            # L = 0.5: half of an error corrected per segment, far from the instability
            # at L = 2. The gain moves by at most about 20 % a segment.
            errors = gain_errors(history, target, mean)
            if len(errors) >= 6 and not s.get("gain"):
                e = np.array(errors)
                r1 = float(e[:-1] @ e[1:]) / float(e @ e) if float(e @ e) > 0 else 0.0
                state["capacitance"] *= math.exp(GAIN_RATE * (r1 + 0.25))
                state["capacitance"] = min(max(state["capacitance"],
                                               float(s["capacitance_min"])), 50 * c0)  # fmt: skip
            # and never more than a whole error corrected at once by the measured dU/dq
            # (L <= 1, half-way to the instability), whatever the errors suggested
            if fit is not None and fit[0] > 3 * fit[1] and not s.get("gain"):
                state["capacitance"] = min(state["capacitance"],
                                           L_MAX / (float(s["damping"]) * fit[0]))  # fmt: skip
        dq, gain = 0.0, None
        if target is not None:
            gain = float(s["gain"]) if s.get("gain") else s["damping"] * state["capacitance"]
            # never correct more than du_max of error at once, nor move more than dq_max
            error = max(-float(s["du_max"]), min(float(s["du_max"]), target - mean))
            dq = gain * error
            if s.get("dq_max"):
                dq = max(-float(s["dq_max"]), min(float(s["dq_max"]), dq))
        row = {"segment": k, "t_start": t0, "t_end": t0 + steps * dt, "target": target,
               "q": q, "u_mean": mean, "u_sem": sem, "u_end_locpot": u_end, "dq": dq,
               "gain": gain if target is not None else None,
               "capacitance": state["capacitance"], "scale": state["scale"]}  # fmt: skip
        history.append(row)
        _append_csv(folder / "potentiostat.csv", row)
        with open(folder / "potentiostat_steps.csv", "a", encoding="utf-8") as f:
            if f.tell() == 0:
                f.write("t_ps,U_V,target_V,q_e,T_K,E_eV,segment\n")
            for i, value in enumerate(u):
                temp, energy = thermo[i] if i < len(thermo) else (float("nan"), float("nan"))
                f.write(f"{t0 + (i + 1) * dt:.4f},{value:.5f},"
                        f"{'' if target is None else f'{target:.4f}'},{q:.6f},"
                        f"{temp:.2f},{energy:.6f},{k}\n")  # fmt: skip
        keep = folder / "chunks" / f"{k:04d}"
        keep.mkdir(parents=True, exist_ok=True)
        for name in ("CONTCAR", "XDATCAR", "OSZICAR", "vasp.out", "INCAR"):
            if (work / name).is_file():
                shutil.copy(work / name, keep / name)
        if s["keep"] == "all":
            for name in ("OUTCAR", "LOCPOT", "vasprun.xml"):
                if (work / name).is_file():
                    shutil.copy(work / name, keep / name)
        log(f"segment {k}: <U> = {signed(mean, 3)} ± {sem:.3f} V"
            + (f", target {signed(target, 3)} V, dq = {signed(dq, 5)} e, "
               f"gain {state['capacitance']:.4f} e/V"
               if target is not None else " (open circuit)"))  # fmt: skip
        state["q"] = q + dq
        state["segment"] = k + 1
        state["time_ps"] = t0 + steps * dt
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return state


def gain_errors(history: list, target: float, mean: float) -> list:
    """The errors (target - <U>) that tell the gain whether the loop is slow: those at
    this target, the newest last, at most twelve.

    Errors at another target do not count. Nor do those before <U> first crossed this
    target: while the voltage is still climbing to it, every error has one sign, and
    that says the gain is too low only until the target is reached. Counted after,
    the climb kept the gain rising for segments while the voltage swung round the
    target (owner's run 8342008, 29 Dec: from 0.42 to 1.12 e/V in six segments)."""
    same = []
    for r in reversed(history[-11:]):
        if r["target"] is None or abs(r["target"] - target) > 1e-9:
            break
        same.append(r["target"] - r["u_mean"])
    errors = [*reversed(same), target - mean]
    # the whole climb at this target, for where it ended
    climb = []
    for r in reversed(history):
        if r["target"] is None or abs(r["target"] - target) > 1e-9:
            break
        climb.append(r["target"] - r["u_mean"])
    climb = [*reversed(climb), target - mean]
    first = climb[0]
    crossed = next((i for i, x in enumerate(climb) if x * first < 0), None)
    if crossed is None:
        return errors  # still on the way: slow following is what the gain should answer
    since = len(climb) - crossed
    return errors[-since:]


def mean_error(x) -> float:
    """Standard error of the mean of a correlated series: sigma sqrt(tau / n), with
    the integrated autocorrelation time tau = 1 + 2 sum rho(k) summed until rho
    first falls below zero (the solvent's noise is far from independent step to
    step)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 4:
        return float(np.std(x))
    d = x - x.mean()
    var = float(d @ d) / n
    if var <= 0:
        return 0.0
    tau = 1.0
    for k in range(1, n // 2):
        rho = float(d[:-k] @ d[k:]) / (n * var)
        if rho <= 0:
            break
        tau += 2 * rho
    return math.sqrt(var * tau / n)


def _capacitance_fit(rows: list, window: int = 16):
    """(dU/dq, its standard error) from how <U> answered each change of q over the
    last ``window`` segments under charge; None while that tells too little.

    Each change dq = g (U_target - <U>_prev) was computed from a noisy average, and
    the same noise sits in <U>_next - <U>_prev, so a plain regression of the one on
    the other is biased (closed-loop identification): it overstates dU/dq by
    g var(<U>) / dq^2. The bias is known and is subtracted. Differences between
    neighbouring segments cancel slow drift, such as the electrolyte screening."""
    under = [r for r in rows if r["target"] is not None][-window:]
    if len(under) < 6:
        return None
    num = den = bias = 0.0
    terms = []
    for i in range(1, len(under)):
        prev, now = under[i - 1], under[i]
        dq = now["q"] - prev["q"]
        du = now["u_mean"] - prev["u_mean"]
        gain = prev.get("gain") or 0.0
        num += dq * du
        den += dq * dq
        bias += gain * prev["u_sem"] ** 2
        terms.append((dq, du))
    noise = math.fsum(r["u_sem"] ** 2 for r in under) / len(under)
    if den < 4 * noise * (sum(r.get("gain") or 0.0 for r in under) / len(under)) ** 2:
        return None  # the charge moved by less than its own noise
    slope = (num - bias) / den
    resid = [du - slope * dq for dq, du in terms]
    err = math.sqrt(max(math.fsum(x * x for x in resid) / max(1, len(resid) - 1), 0.0) / den)
    return slope, err


def _negate_column(path: Path, column: str) -> None:
    """Turn round the sign of one column of a .csv, keeping the original beside it."""
    if not path.is_file():
        return
    keep = path.with_name(path.stem + ".before-sign-fix.csv")
    if not keep.is_file():
        shutil.copy(path, keep)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return
    head = lines[0].split(",")
    if column not in head:
        return
    i = head.index(column)
    out = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        if i < len(cells) and cells[i].strip():
            value = -float(cells[i])
            cells[i] = f"{value + 0.0:.6f}" if column == "q_e" else f"{value + 0.0:.6g}"
        out.append(",".join(cells))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _append_csv(path: Path, row: dict) -> None:
    new = not path.is_file()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(",".join(row) + "\n")
        f.write(",".join("" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))
                         for v in row.values()) + "\n")  # fmt: skip


if __name__ == "__main__":
    run(dry_run="--dry-run" in sys.argv)
