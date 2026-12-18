"""Validation of Quantum ESPRESSO inputs (R50) by running them with pw.x.

Every input here is written by LumaCryst and run through the ``run.sh`` it writes;
the numbers are read from pw.x's own output. Needs pw.x, dos.x, projwfc.x and
bands.x (``LUMACRYST_QE_BIN``: their folder, else the PATH) and a folder of
pseudopotentials for Si, Al, H, Fe, Cr and Ni (``LUMACRYST_QE_PSEUDO``;
``tools/qe_test_pseudos.py`` makes pslibrary's with ld1.x). Without them it says
so and stops, passing. ``LUMACRYST_QE_MPI`` (for example ``mpirun -np 2``) runs
pw.x in parallel.

1. **Silicon, scf**: converges; the pressure at a = 5.47 Å is small.
2. **Silicon, vc-relax** from a = 5.60 Å: the lattice constant it ends at equals
   the minimum of an equation of state fitted to five scf runs written by the same
   code, to 0.01 Å.
3. **Silicon, bands**: scf, bands on the Setyawan–Curtarolo path and bands.x run;
   the gap is indirect, from Γ to near X, and about 0.6 eV (PBE).
4. **Silicon, DOS**: scf, nscf with tetrahedra, dos.x and projwfc.x run; the
   integrated DOS at the Fermi energy is the 8 valence electrons.
5. **Iron, ferromagnetic**: 2.2-2.6 μB per atom.
6. **Chromium, antiferromagnetic order** (the order LumaCryst enumerates): two
   species with opposite moments, total moment 0, absolute moment above 1 μB/atom.
7. **NiO with U**: the HUBBARD card is read (U on Ni-3d), AFM-II order, Ni moment
   1.5-1.9 μB.
8. **Al(111) slab with H on one face**: bottom layer held, dipole correction on;
   the held atoms do not move and pw.x reports the dipole it corrects.
9. **Charged and dispersion**: tot_charge = +1 leaves 7 electrons in Si2; DFT-D3
   adds its energy.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name, reference, ours, good) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def tools() -> tuple[dict[str, str], Path | None]:
    folder = os.environ.get("LUMACRYST_QE_BIN")
    found = {}
    for program in ("pw.x", "dos.x", "projwfc.x", "bands.x"):
        path = Path(folder) / program if folder else shutil.which(program)
        if path and Path(path).is_file():
            found[program] = str(path)
    pseudo = os.environ.get("LUMACRYST_QE_PSEUDO")
    return found, Path(pseudo) if pseudo else None


def run(run_obj, folder: Path, programs: dict[str, str]) -> Path:
    from lumacryst.io.qe_inputs import write_inputs

    write_inputs(run_obj, folder)
    mpi = os.environ.get("LUMACRYST_QE_MPI", "")
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PW": f"{mpi} {programs['pw.x']}".strip(), "DOS": programs.get("dos.x", "dos.x"),
           "PROJWFC": programs.get("projwfc.x", "projwfc.x"),
           "BANDS": programs.get("bands.x", "bands.x")}  # fmt: skip
    for attempt in (1, 2):  # MPI start-up on shared runners fails now and then
        done = subprocess.run(["bash", str(folder / "run.sh")], env=env, timeout=1800,
                              capture_output=True, text=True)  # fmt: skip
        if done.returncode == 0:
            return folder
        outputs = sorted(folder.glob("*.out"), key=lambda p: p.stat().st_mtime)
        tail = outputs[-1].read_text(errors="replace")[-1500:] if outputs else ""
        print(f"{folder.name}: run.sh ended with {done.returncode} (attempt {attempt})\n"
              f"{done.stderr[-1500:]}\n{tail}", file=sys.stderr)  # fmt: skip
    raise RuntimeError(f"{folder.name}: pw.x failed twice; see above")


def last(pattern: str, text: str, cast=float):
    hits = re.findall(pattern, text)
    return cast(hits[-1]) if hits else None


def structure(atoms):
    from lumacryst.core.data import Structure

    return Structure.from_ase(atoms)


def silicon(lib, programs, tmp: Path) -> bool:
    from ase.build import bulk

    from lumacryst.io.qe_inputs import QeSettings, prepare

    out = (run(prepare(structure(bulk("Si", "diamond", a=5.47)), QeSettings(task="static"),
                       lib), tmp / "si-scf", programs) / "scf.out").read_text()  # fmt: skip
    p = last(r"P=\s*([-\d.]+)", out)
    converged = "convergence has been achieved" in out
    ok = check("Si scf", "converges; |P| small at a = 5.47 A", f"P = {p} kbar",
               converged and p is not None and abs(p) < 15)  # fmt: skip

    # equation of state from five scf runs, against vc-relax
    a_list = np.linspace(5.39, 5.55, 5)
    energies = []
    for a in a_list:
        text = (run(prepare(structure(bulk("Si", "diamond", a=a)),
                            QeSettings(task="static"), lib), tmp / f"si-{a:.3f}",
                    programs) / "scf.out").read_text()  # fmt: skip
        energies.append(last(r"!\s+total energy\s+=\s+([-\d.]+)", text))
    from ase.eos import EquationOfState

    v0, _e0, _b = EquationOfState(a_list**3 / 4, energies).fit()
    a_eos = (4 * v0) ** (1 / 3)
    folder = run(prepare(structure(bulk("Si", "diamond", a=5.60)), QeSettings(task="relax"),
                         lib), tmp / "si-vc", programs)  # fmt: skip
    from ase.io import read

    final = read(folder / "relax.out", format="espresso-out", index=-1)
    a_vc = float(np.linalg.norm(final.cell[0]) * np.sqrt(2))
    ok &= check("Si vc-relax from 5.60 A", f"EOS of five scf runs: {a_eos:.4f} A",
                f"{a_vc:.4f} A", abs(a_vc - a_eos) < 0.01)  # fmt: skip

    folder = run(prepare(structure(bulk("Si", "diamond", a=5.47)), QeSettings(task="bands"),
                         lib), tmp / "si-bands", programs)  # fmt: skip
    text = (folder / "bands.out").read_text()
    # "k = 0.0000 0.7071-0.0000 (  145 PWs)   bands (ev):" then the energies; QE glues
    # the coordinates together, so they are read by their four decimals
    body = text.split("End of band structure calculation")[-1].split("Writing")[0]
    parts = re.split(r"\n\s*k =(.*?)bands \(ev\):", body)
    kpts = np.array([[float(x) for x in re.findall(r"-?\d+\.\d{4}", parts[i])[:3]]
                     for i in range(1, len(parts), 2)])  # fmt: skip
    eig = np.array([[float(x) for x in re.findall(r"-?\d+\.\d+", parts[i + 1])][:8]
                    for i in range(1, len(parts), 2)])  # fmt: skip
    vbm_k, cbm_k = int(np.argmax(eig[:, 3])), int(np.argmin(eig[:, 4]))
    gap = float(eig[:, 4].min() - eig[:, 3].max())
    indirect = np.linalg.norm(kpts[vbm_k]) < 1e-6 and np.linalg.norm(kpts[cbm_k]) > 0.5
    ok &= check("Si bands: gap", "indirect, G to near X, about 0.6 eV (PBE)",
                f"{gap:.3f} eV, VBM at {kpts[vbm_k].round(3)}, CBM at {kpts[cbm_k].round(3)}",
                indirect and 0.45 < gap < 0.75
                and (folder / "bands.dat.gnu").is_file())  # fmt: skip

    folder = run(prepare(structure(bulk("Si", "diamond", a=5.47)), QeSettings(task="dos"),
                         lib), tmp / "si-dos", programs)  # fmt: skip
    dos_text = (folder / "dos.dat").read_text()
    ef = float(re.search(r"EFermi\s*=\s*([-\d.]+)", dos_text).group(1))
    data = np.loadtxt(folder / "dos.dat")
    count = float(np.interp(ef, data[:, 0], data[:, 2]))
    pdos = sorted(p.name for p in folder.glob("pdos.pdos_atm*"))
    ok &= check("Si DOS: integrated at E_F", "8 valence electrons",
                f"{count:.3f}; {len(pdos)} projected files",
                abs(count - 8) < 0.05 and len(pdos) >= 2)  # fmt: skip
    return ok


def magnets(lib, programs, tmp: Path) -> bool:
    from ase.build import bulk

    from lumacryst.analysis.magnetic_order import enumerate_orders
    from lumacryst.io.qe_inputs import QeSettings, prepare

    out = (run(prepare(structure(bulk("Fe", "bcc", a=2.83)),
                       QeSettings(task="static", kspacing=0.3), lib), tmp / "fe",
               programs) / "scf.out").read_text()  # fmt: skip
    m = last(r"total magnetization\s*=\s*([-\d.]+)", out)
    ok = check("bcc Fe, ferromagnetic", "2.2-2.6 muB per atom", f"{m} muB",
               m is not None and 2.2 < m < 2.6)  # fmt: skip

    cr = structure(bulk("Cr", "bcc", a=2.88, cubic=True))
    order = next(o for o in enumerate_orders(cr) if o.name.startswith("B2"))
    r = prepare(cr, QeSettings(task="static", kspacing=0.3, magnetic_order=order), lib)
    labels = re.findall(r"^\s+(Cr\d?)\s+[\d.]+\s+\S+\.UPF", r.inputs["scf.in"], re.M)
    out = (run(r, tmp / "cr", programs) / "scf.out").read_text()
    total = last(r"total magnetization\s*=\s*([-\d.]+)", out)
    absolute = last(r"absolute magnetization\s*=\s*([-\d.]+)", out)
    n = len(r.structure)
    ok &= check(f"Cr, order {order.name}", "two species; total 0, |m| > 1 muB/atom",
                f"species {labels}; total {total}, absolute {absolute} over {n} atoms",
                len(labels) == 2 and abs(total) < 0.05 and absolute / n > 1.0)  # fmt: skip

    from ase.build import bulk as b2

    nio = b2("NiO", "rocksalt", a=4.17)  # primitive: type II is then a 4-atom cell
    afm2 = next(o for o in enumerate_orders(structure(nio)) if "Type II" in o.name)
    r = prepare(structure(nio), QeSettings(task="static", kspacing=0.35, magnetic_order=afm2),
                lib)  # fmt: skip
    hub = re.findall(r"^\s+U\s+(\S+)\s+([\d.]+)", r.inputs["scf.in"], re.M)
    out = (run(r, tmp / "nio", programs) / "scf.out").read_text()
    sites = re.findall(r"atom\s+\d+\s+\(R=[^)]*\)\s+charge=\s*[\d.]+\s+magn=\s*([-\d.]+)", out)
    if not sites:
        sites = re.findall(r"magn=\s*([-\d.]+)", out)
    last_block = [abs(float(x)) for x in sites[-len(r.structure) :]] if sites else []
    ni = max(last_block) if last_block else float("nan")
    ok &= check(f"NiO with U, order {afm2.name}", "HUBBARD on Ni-3d; Ni 1.5-1.9 muB",
                f"{hub}; largest site moment {ni:.2f}",
                bool(hub) and all("3d" in h[0] for h in hub) and "convergence has been "
                "achieved" in out and 1.5 < ni < 1.9)  # fmt: skip
    return ok


def slab(lib, programs, tmp: Path) -> bool:
    from ase.build import add_adsorbate, fcc111
    from ase.constraints import FixAtoms

    from lumacryst.io.qe_inputs import QeSettings, prepare

    atoms = fcc111("Al", size=(1, 1, 3), a=4.04, vacuum=7.0)
    add_adsorbate(atoms, "H", 1.0, "ontop")
    atoms.center(vacuum=7.0, axis=2)
    bottom = atoms.positions[:, 2] < atoms.positions[:, 2].min() + 0.5
    atoms.set_constraint(FixAtoms(mask=bottom))
    r = prepare(structure(atoms), QeSettings(task="relax_ions", kspacing=0.4), lib)
    folder = run(r, tmp / "al-slab", programs)
    out = (folder / "relax.out").read_text()
    from ase.io import read

    first = read(folder / "relax.out", format="espresso-out", index=0)
    final = read(folder / "relax.out", format="espresso-out", index=-1)
    held = np.abs(final.positions[bottom] - first.positions[bottom]).max()
    moved = np.abs(final.positions[~bottom] - first.positions[~bottom]).max()
    dip = last(r"Computed dipole along edir\(\d\) :\s*\n\s*Elec\. dipole\s+([-\d.]+)", out) \
        or last(r"Dipole\s+([-\d.]+)\s+Ry au", out)  # fmt: skip
    return check("Al(111) + H, bottom held, dipole on", "held atoms still; dipole reported",
                 f"held moved {held:.1e} A, others {moved:.3f} A; dipole {dip}",
                 "tefield" in r.inputs["relax.in"] and held < 1e-6 and moved > 1e-3
                 and dip is not None and ("bfgs converged" in out
                                          or "End of BFGS" in out))  # fmt: skip


def charged(lib, programs, tmp: Path) -> bool:
    from ase.build import bulk

    from lumacryst.io.qe_inputs import QeSettings, prepare

    out = (run(prepare(structure(bulk("Si", "diamond", a=5.47)),
                       QeSettings(task="static", charge=1.0, kspacing=0.4), lib),
               tmp / "si-plus", programs) / "scf.out").read_text()  # fmt: skip
    n = last(r"number of electrons\s*=\s*([\d.]+)", out)
    ok = check("Si2 with tot_charge = +1", "7 electrons", f"{n}", n == 7.0)
    out = (run(prepare(structure(bulk("Si", "diamond", a=5.47)),
                       QeSettings(task="static", vdw="D3BJ", kspacing=0.4), lib),
               tmp / "si-d3", programs) / "scf.out").read_text()  # fmt: skip
    d3 = last(r"DFT-D3 Dispersion\s*=\s*([-\d.]+)", out)
    ok &= check("DFT-D3(BJ)", "a dispersion energy in the output", f"{d3} Ry",
                d3 is not None and d3 < 0)  # fmt: skip
    return ok


def main() -> int:
    programs, pseudo = tools()
    if "pw.x" not in programs or pseudo is None or not pseudo.is_dir():
        print("Skipped: needs pw.x (LUMACRYST_QE_BIN or the PATH) and a pseudopotential "
              "folder (LUMACRYST_QE_PSEUDO); tools/qe_test_pseudos.py makes one.")  # fmt: skip
        return 0
    from lumacryst.io.pseudopotentials import PseudoLibrary

    lib = PseudoLibrary(pseudo)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        ok = silicon(lib, programs, tmp) & magnets(lib, programs, tmp) & slab(lib, programs, tmp) \
            & charged(lib, programs, tmp)  # fmt: skip
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<60}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
