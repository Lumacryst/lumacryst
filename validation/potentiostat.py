"""Validation for the computational potentiostat (R44).

Method: Surendralal, Todorova, Finnis, Neugebauer, Phys. Rev. Lett. 120, 246801
(2018), with its Supplemental Material. VASP is not run: a stand-in
(validation/potentiostat_standin.py) reads what the controller wrote and answers with
a model cell in VASP's file formats, whose exact steady state is known.

The cell
1. **The paper's cell.** A 3 x 4 orthogonal Mg(0001) slab with 64 H2O and the Ne plane
   16.65 Å above the metal surface (the Supplemental Material's numbers): the water
   is at 1.09 g/cm³ between the electrodes, the Ne layer's nearest neighbours are
   within 2 % of solid Ne's 3.16 Å, no water atom is within 2 Å of an electrode, and
   the Ne atoms and two back Mg layers are held.
2. **e/eps0.** The potential step of a dipole sheet, p/(eps0 A), uses e/eps0 =
   180.951 V Å (CODATA 2018), and the empty cell's capacitance is eps0 A / d.

The charge
3. **Neutral pseudo-atoms.** A charge q on the metal lowers each of the n Ne valences
   (both places a POTCAR holds it) by exactly q/n, so VASP's electron count falls by
   exactly q: the Ne's shell is full, so the electrons taken are the metal's.

The controller, against the model cell U = U_oc + (q - s - p)/C with q on the metal
(screening s relaxing to 0.4 q in 1.5 ps, a proton p = 0.08 e reaching the Ne at 13 ps,
noise 0.6 V), on the paper's sweep (0.86 V, +0.17 V every 5 ps, 1 ps at open circuit first)
4. **Holds the voltage** of each level, after the first and away from the proton,
   to within 0.2 V over its last 2 ps, for cells whose capacitance spans twelvefold
   (0.04, 0.12, 0.5 e/V), with no gain given. A 2 ps average of this noise is itself
   uncertain by about 0.1 V; over eight seeds the worst level was 0.19 V off.
5. **Holds the right charge**: on those levels, q comes within 10 % of the exact
   steady state q* = (C (U - U_oc) + p) / (1 - 0.4) (the cells hold 0.07 to 1.8 e).
6. **Answers the proton** as in the paper's Fig. 3: at the level after it, q exceeds
   the run without a proton by p / (1 - 0.4) = 0.133 e, within 0.03 e.
7. **Signs.** Either VASP convention for the printed dipole gives the same run (the
   LOCPOT sets the sign); without LOCPOT, a wrong sign is found and flipped. A cell
   that took ZVAL's electrons on the Ne instead (the opposite of Ne's full shell) is
   found from the voltage's answer and the charge's direction turned round.
8. **Resumes exactly** after a job killed in mid-segment.

Not checked here: a real VASP run (the dipole printout and the LOCPOT convention are
taken from VASP's documentation and forum, and the controller checks both at run time).

Run: python validation/potentiostat.py   (exit status 1 on failure)
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from ase.build import hcp0001
from ase.geometry import get_distances

sys.path.insert(0, str(Path(__file__).resolve().parent))
from potentiostat_standin import Model, StandIn, fake_potcar

from lumacryst.builders import potentiostat_cell as pc
from lumacryst.io import potentiostat as po
from lumacryst.io import potentiostat_driver as drv

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def the_cell() -> tuple[bool, object]:
    ok = True
    slab = hcp0001("Mg", a=3.19, c=5.18, size=(3, 4, 4), orthogonal=True, vacuum=8)
    c = pc.build_cell(slab, pc.CellSettings(count=64))
    a, roles = c.atoms, c.roles
    mass = a[roles == pc.ROLE_ELECTROLYTE].get_masses().sum()
    density = mass / (c.gap * c.area * 0.602214076)
    ok &= check("64 H2O, 3 x 4 Mg(0001), 16.65 Å", "a liquid, ~1 g/cm³",
                f"{density:.2f} g/cm³", 0.95 < density < 1.15)  # fmt: skip
    ok &= check("Ne nearest neighbours", "3.16 Å (solid Ne)", f"{c.counter_spacing[0]:.2f} Å",
                abs(c.counter_spacing[0] / 3.16 - 1) < 0.02)  # fmt: skip
    e = np.flatnonzero(roles == pc.ROLE_ELECTROLYTE)
    rest = np.flatnonzero(roles != pc.ROLE_ELECTROLYTE)
    closest = get_distances(a.positions[e], a.positions[rest], cell=a.cell, pbc=True)[1].min()
    ok &= check("closest water atom to an electrode", "> 2 Å", f"{closest:.2f} Å", closest > 2)
    held = set(a.constraints[0].index)
    ok &= check("held: Ne and two back Mg layers", "12 + 24", str(len(held)), len(held) == 36)
    e_over_eps0 = 1.602176634e-19 / 8.8541878128e-12 * 1e10
    ok &= check("e/eps0", f"{e_over_eps0:.4f} V Å", f"{pc.E_OVER_EPS0:.4f}",
                abs(pc.E_OVER_EPS0 - e_over_eps0) < 1e-3)  # fmt: skip
    plate = po.plate_voltage(0.1, c.area, c.gap)
    ok &= check("empty cell, 0.1 e", "q d/(eps0 A)", f"{plate:.3f} V",
                abs(plate * c.capacitance_estimate - 0.1) < 1e-12)  # fmt: skip
    base = fake_potcar(["Mg", "O", "H", "Ne"])
    out = drv.potcar_with_charge(base, "Ne", 8.0, -0.0375 / 12)
    z0, z1 = drv.zvals(base), drv.zvals(out)
    counts = {"Mg": 48, "O": 64, "H": 128, "Ne": 12}
    extra = sum((z1[k] - z0[k]) * n for k, n in counts.items())
    ok &= check("electrons taken for q = +0.0375 e on the metal", "-0.0375",
                f"{extra:.10f}", abs(extra + 0.0375) < 1e-9)  # fmt: skip
    return ok, c


def _run(cell, folder: Path, model: Model, **kw):
    po.write_run(cell, folder, po.PotentiostatSettings(**kw))
    elements = (folder / "POSCAR.initial").read_text().splitlines()[5].split()
    (folder / "POTCAR.base").write_text(fake_potcar(elements))
    standin = StandIn(model)
    with redirect_stdout(io.StringIO()):
        state = drv.run(folder, runner=standin)
    return state, po.read_run(folder), standin


SWEEP = {"kind": "sweep", "start": 0.86, "step": 0.17, "every_ps": 5.0, "total_ps": 31.0,
         "hold_ps": 1.0}  # fmt: skip


def the_controller(cell, tmp: Path) -> bool:
    ok = True
    for capacitance in (0.04, 0.12, 0.5):
        model = Model(capacitance=capacitance, event_ps=13.0, event_charge=0.08)
        _state, run, standin = _run(cell, tmp / f"c{capacitance}", model, **SWEEP)
        u_err, q_err = [], []
        for level in sorted({r["target"] for r in run.segments if r["target"] is not None}):
            seg = [r for r in run.segments if r["target"] == level]
            if seg[0]["t_start"] < 7 or seg[0]["t_start"] < 13 <= seg[-1]["t_end"]:
                continue  # the first level, and the one the proton arrives in
            late = [r for r in seg if r["t_start"] >= seg[-1]["t_end"] - 2.0]
            u_err.append(abs(np.mean([r["u_mean"] for r in late]) - level))
            exact = standin.charge_for(level, 0.08)
            q_err.append(abs(np.mean([r["q"] for r in late]) - exact) / exact)
        ok &= check(f"held, C = {capacitance} e/V", "within 0.2 V", f"worst {max(u_err):.3f} V",
                    max(u_err) < 0.2)  # fmt: skip
        ok &= check(f"charge, C = {capacitance} e/V", "q* within 10 %",
                    f"worst {100 * max(q_err):.1f} %", max(q_err) < 0.10)  # fmt: skip
    # the proton: the same run without it
    _s, with_p, _ = _run(cell, tmp / "p1", Model(event_ps=13.0, event_charge=0.08), **SWEEP)
    _s, without, _ = _run(cell, tmp / "p0", Model(), **SWEEP)

    def q_at(run, level):
        seg = [r for r in run.segments if r["target"] is not None and abs(r["target"] - level)
               < 1e-6]  # fmt: skip
        return np.mean([r["q"] for r in seg if r["t_start"] >= seg[-1]["t_end"] - 2.0])

    jump = q_at(with_p, 1.37) - q_at(without, 1.37)
    ok &= check("charge for a proton of 0.08 e", "0.133 e", f"{jump:.3f} e",
                abs(jump - 0.08 / 0.6) < 0.03)  # fmt: skip
    # signs
    short = {**SWEEP, "total_ps": 8.0}
    _s, plus, _ = _run(cell, tmp / "s+", Model(), **short)
    st, minus, _ = _run(cell, tmp / "s-", Model(sign=-1), **short)
    same = np.allclose(plus.u, minus.u) and np.allclose(plus.q, minus.q)
    ok &= check("other VASP sign convention", "the same run",
                f"factor {st['scale']:+.3f}, same: {same}", same)  # fmt: skip
    st, flipped, _ = _run(cell, tmp / "nolocpot", Model(sign=-1, write_locpot=False),
                          kind="constant", target=1.0, ramp_step=0.0, total_ps=15.0,
                          hold_ps=1.0)  # fmt: skip
    late = np.mean([r["u_mean"] for r in flipped.segments if r["t_start"] > 10])
    ok &= check("no LOCPOT, wrong sign", "found, flipped, held",
                f"{st['flips']} flip, <U> {late:.2f} V for 1.00",
                st["flips"] == 1 and abs(late - 1.0) < 0.15)  # fmt: skip
    st, turned, _ = _run(cell, tmp / "turned", Model(electrons_to=-1),
                         kind="constant", target=1.0, ramp_step=0.0, total_ps=15.0,
                         hold_ps=1.0)  # fmt: skip
    late = np.mean([r["u_mean"] for r in turned.segments if r["t_start"] > 10])
    ok &= check("charge the wrong way, LOCPOT", "found, turned round, held",
                f"{st['flips']} flip, charge sign {st['charge_sign']:+d}, <U> {late:.2f} V",
                st["flips"] == 1 and st["charge_sign"] == -1
                and abs(late - 1.0) < 0.15)  # fmt: skip
    # resuming
    _s, whole, _ = _run(cell, tmp / "whole", Model(), **short)
    folder = tmp / "cut"
    po.write_run(cell, folder, po.PotentiostatSettings(**short))
    elements = (folder / "POSCAR.initial").read_text().splitlines()[5].split()
    (folder / "POTCAR.base").write_text(fake_potcar(elements))
    model = Model()
    standin = StandIn(model)

    def killed_once(work, run_folder):
        model.stop_after = 120 if standin.calls == 9 else None
        standin(work, run_folder)

    with redirect_stdout(io.StringIO()):
        drv.run(folder, runner=killed_once)
        stopped = json.loads((folder / "state.json").read_text())["segment"]
        model.stop_after = None
        drv.run(folder, runner=standin)
    cut = po.read_run(folder)
    same = len(cut.t) == len(whole.t) and np.allclose(cut.u, whole.u)
    ok &= check("killed in segment 9, run again", "the same run",
                f"stopped after {stopped}, same: {same}", same and stopped == 9)  # fmt: skip
    return ok


def main() -> int:
    good, cell = the_cell()
    with tempfile.TemporaryDirectory() as tmp:
        good &= the_controller(cell, Path(tmp))
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, ok in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if ok else 'FAIL'}")
    print("\nAll checks passed." if good else "\nSome checks FAILED.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
