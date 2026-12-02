"""A fake POTCAR library for tests: real header layout, made-up numbers, no VASP data.

Real POTCARs are licensed to VASP users and must never be committed.
"""

from pathlib import Path

#: symbol -> (ENMAX, ZVAL). ZVAL is the valence count the symbol implies (e.g. Fe_pv:
#: 3p6 3d7 4s1 = 14); ENMAX values are round placeholders.
FAKE = {
    "Fe": (270.0, 8.0), "Fe_pv": (300.0, 14.0), "Fe_sv": (390.0, 16.0),
    "O": (400.0, 6.0), "O_s": (280.0, 6.0), "O_h": (760.0, 6.0),
    "Si": (250.0, 4.0), "Pt": (230.0, 10.0), "Pt_pv": (300.0, 16.0),
    "Li": (140.0, 1.0), "Li_sv": (500.0, 3.0), "Ni": (270.0, 10.0), "Ni_pv": (370.0, 16.0),
    "F": (400.0, 7.0), "Na_pv": (260.0, 7.0), "Cl": (260.0, 7.0), "H": (250.0, 1.0),
}  # fmt: skip


def header(symbol: str, enmax: float, zval: float) -> str:
    return (
        f"  PAW_PBE {symbol} 01Jan2000 FAKE\n {zval:.16f}\n parameters from PSCTR are:\n"
        f"   VRHFIN ={symbol.split('_')[0]}: fake\n   LEXCH  = PE\n"
        f"   TITEL  = PAW_PBE {symbol} 01Jan2000 FAKE\n"
        f"   POMASS =   1.000; ZVAL   =   {zval:.3f}    mass and valenz\n"
        f"   ENMAX  =  {enmax:.3f}; ENMIN  =  {0.75 * enmax:.3f} eV\n"
        " (fake data for LumaCryst tests)\n End of Dataset\n"
    )


def make_library(root: Path, layout: str = "vasp", set_name: str = "potpaw_PBE.54") -> Path:
    """``layout`` "vasp": set/Fe_pv/POTCAR; "pymatgen": POT_GGA_PAW_PBE_54/POTCAR.Fe_pv."""
    root = Path(root)
    if layout == "vasp":
        folder = root / set_name
        for sym, (enmax, zval) in FAKE.items():
            (folder / sym).mkdir(parents=True, exist_ok=True)
            (folder / sym / "POTCAR").write_text(header(sym, enmax, zval))
    else:
        folder = root / "POT_GGA_PAW_PBE_54"
        folder.mkdir(parents=True, exist_ok=True)
        for sym, (enmax, zval) in FAKE.items():
            import gzip

            with gzip.open(folder / f"POTCAR.{sym}.gz", "wt") as fh:
                fh.write(header(sym, enmax, zval))
    return root
