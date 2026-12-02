"""VASP inputs (I01-I04): settings, POTCAR library, INCAR/KPOINTS, folders, CLI."""

import gzip

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule

from fake_potcars import make_library
from lumacryst.cli.main import main
from lumacryst.core import settings
from lumacryst.core.data import Structure
from lumacryst.io import potcar as pot
from lumacryst.io.vasp_inputs import (
    VaspSettings,
    build_incar,
    compress,
    kpoint_mesh,
    prepare,
    slab_centre,
    write_inputs,
)


@pytest.fixture
def library(tmp_path):
    return pot.PotcarLibrary(make_library(tmp_path / "potcars"))


@pytest.fixture
def fe2o3():
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PS

    pmg = PS.from_spacegroup("R-3c", Lattice.hexagonal(5.04, 13.75), ["Fe", "O"],
                             [[0, 0, 0.3553], [0.3059, 0, 0.25]])  # fmt: skip
    return Structure.from_pymatgen(pmg)


def incar_dict(text: str) -> dict:
    from pymatgen.io.vasp.inputs import Incar

    return Incar.from_str(text)


# --------------------------------------------------------------------------- settings
def test_settings_round_trip(tmp_path):
    assert settings.get("missing", 7) == 7
    settings.set("a", {"b": 1})
    assert settings.get("a") == {"b": 1} and settings.settings_path().is_file()
    settings.set("a", None)
    assert settings.get("a") is None
    settings.settings_path().write_text("{broken")
    assert settings.load() == {}  # a corrupt file is ignored, not fatal


# --------------------------------------------------------------------------- POTCARs
def test_library_layouts(tmp_path):
    vasp = pot.PotcarLibrary(make_library(tmp_path / "a"))  # folder of sets
    assert list(vasp.sets) == ["potpaw_PBE.54"]
    assert vasp.variants("Fe") == ["Fe", "Fe_pv", "Fe_sv"]
    assert vasp.variants("F") == ["F"]  # not Fe
    info = vasp.info("Fe_pv")
    assert (info.enmax, info.zval) == (300.0, 14.0) and "Fe_pv" in info.titel
    direct = pot.PotcarLibrary(tmp_path / "a" / "potpaw_PBE.54")  # a set itself
    assert direct.variants("O") == ["O", "O_h", "O_s"]
    pmg = pot.PotcarLibrary(make_library(tmp_path / "b", layout="pymatgen"))
    assert pmg.variants("Fe") == ["Fe", "Fe_pv", "Fe_sv"]
    assert pmg.info("O").enmax == 400.0  # read through gzip
    make_library(tmp_path / "a", set_name="potpaw_PBE.64")
    assert pot.PotcarLibrary(tmp_path / "a").default_set() == "potpaw_PBE.64"


def test_library_errors(tmp_path):
    with pytest.raises(pot.PotcarError, match="not found"):
        pot.PotcarLibrary(tmp_path / "nowhere")
    (tmp_path / "empty").mkdir()
    with pytest.raises(pot.PotcarError, match="No POTCAR files"):
        pot.PotcarLibrary(tmp_path / "empty")
    lib = pot.PotcarLibrary(make_library(tmp_path / "x"))
    with pytest.raises(pot.PotcarError):
        lib.path("Xx_pv")
    with pytest.raises(pot.PotcarError):
        pot.preset_choices("nonsense")


def test_presets_come_from_pymatgen():
    assert pot.default_symbol("Fe") == "Fe_pv"
    assert pot.default_symbol("Ba", "pbe_64") == "Ba_sv_GW"
    assert pot.default_symbol("W", "materials_project") == "W_pv"
    assert pot.default_symbol("W", "pbe_54") == "W_sv"


def test_potcar_assembly_and_spec(library, tmp_path):
    out = tmp_path / "POTCAR"
    infos = pot.write_potcar(["Fe_pv", "O"], library, None, out)
    text = out.read_text()
    assert text.index("Fe_pv") < text.index("PAW_PBE O ") and text.count("End of Dataset") == 2
    assert [i.zval for i in infos] == [14.0, 6.0]
    pot.write_spec(["Fe_pv", "O"], tmp_path / "POTCAR.spec")
    assert (tmp_path / "POTCAR.spec").read_text() == "Fe_pv\nO\n"


def test_configured_library(library):
    assert pot.configured_library() is None
    settings.set(pot.SETTINGS_KEY, str(library.root))
    assert pot.configured_library().root == library.root
    settings.set(pot.SETTINGS_KEY, "/moved/away")
    assert pot.configured_library() is None


# --------------------------------------------------------------------------- INCAR
def test_compress():
    assert compress([5, 5, 5, 0.6, 0.6, 5]) == "3*5 2*0.6 5"
    assert compress([1.5]) == "1.5"


def test_incar_contents(fe2o3, library):
    f = prepare(fe2o3, VaspSettings(), library)[0]
    d = incar_dict(f.incar)
    assert f.incar.isascii()
    assert d["ENCUT"] == 520 and d["ISIF"] == 3 and d["ISPIN"] == 2  # 1.3 × 400
    assert d["MAGMOM"] == [5.0] * 12 + [0.6] * 18
    assert d["LDAUU"] == [5.3, 0] and d["LDAUL"] == [2, -1]
    assert "NELECT = 276" in "\n".join(f.notes)
    s = VaspSettings(spin="off", hubbard_u="off", functional="PBEsol", vdw="D3BJ", encut=600)
    d = incar_dict(prepare(fe2o3, s, library)[0].incar)
    assert d["ISPIN"] == 1 and "LDAU" not in d and str(d["GGA"]).upper() == "PS"
    assert d["IVDW"] == 12 and d["ENCUT"] == 600


@pytest.mark.parametrize("functional,tag", [("r2SCAN", "METAGGA"), ("HSE06", "LHFCALC")])
def test_functionals(functional, tag):
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    d = incar_dict(prepare(s, VaspSettings(functional=functional, task="static"))[0].incar)
    assert tag in d and "GGA" not in d


def test_tasks():
    si = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    static = incar_dict(prepare(si, VaspSettings(task="static"))[0].incar)
    assert static["NSW"] == 0 and static["LCHARG"] is True and static["LORBIT"] == 11
    dos = prepare(si, VaspSettings(task="dos"))[0]
    d = incar_dict(dos.incar)
    assert d["ISMEAR"] == -5 and d["ICHARG"] == 11 and d["NEDOS"] == 3001
    dense = [int(x) for x in dos.kpoints.splitlines()[3].split()]
    normal = kpoint_mesh(si, 0.25)
    assert all(a > b for a, b in zip(dense, normal, strict=True))  # DOS: denser mesh
    ions = incar_dict(prepare(si, VaspSettings(task="relax_ions"))[0].incar)
    assert ions["ISIF"] == 2


def test_band_workflow(tmp_path, library):
    conv = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    files = prepare(conv, VaspSettings(task="bands"), library)
    assert [f.name for f in files] == ["1-scf", "2-bands"]
    assert all(len(f.structure) == 2 for f in files)  # standard primitive cell
    assert incar_dict(files[1].incar)["ICHARG"] == 11
    assert files[1].kpoints.splitlines()[2].lower().startswith("line")
    written = write_inputs(files, tmp_path / "si", library)
    assert [p.name for p in written] == ["1-scf", "2-bands"]
    assert (tmp_path / "si" / "2-bands" / "POTCAR").is_file()
    slab = Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=8))
    with pytest.raises(ValueError, match="bulk"):
        prepare(slab, VaspSettings(task="bands"))


def test_slabs_and_molecules():
    a = fcc111("Pt", (2, 2, 4), vacuum=8)
    slab = Structure.from_ase(a)
    d = incar_dict(build_incar(slab, VaspSettings(), [])[0].text())
    assert d["ISIF"] == 2 and d["LDIPOL"] is True and d["IDIPOL"] == 3
    assert kpoint_mesh(slab, 0.25)[2] == 1
    assert slab_centre(slab, 2) == pytest.approx(0.5, abs=0.02)
    a.positions[:, 2] += a.cell[2, 2] * 0.45  # push the slab across the boundary
    a.wrap()
    centre = slab_centre(Structure.from_ase(a), 2)
    assert min(abs(centre - 0.95), abs(centre + 0.05)) < 0.02
    off = incar_dict(build_incar(slab, VaspSettings(dipole="off"), [])[0].text())
    assert "LDIPOL" not in off
    h2o = Atoms(molecule("H2O"), cell=[10, 10, 10], pbc=True)
    assert kpoint_mesh(Structure.from_ase(h2o), 0.25) == (1, 1, 1)


def test_order_and_overrides(tmp_path, library):
    mixed = Structure.from_ase(Atoms("FeOFeO", positions=np.arange(12).reshape(4, 3) * 0.8,
                                     cell=[8, 8, 8], pbc=True))  # fmt: skip
    f = prepare(mixed, VaspSettings(task="static", hubbard_u="off",
                                    potcars={"Fe": "Fe_sv"}), library)[0]  # fmt: skip
    assert f.structure.symbols == ["Fe", "Fe", "O", "O"]
    assert incar_dict(f.incar)["MAGMOM"] == [5, 5, 0.6, 0.6]
    assert f.potcar_symbols == ["Fe_sv", "O"]
    out = write_inputs([f], tmp_path / "o", library, incar_override="SYSTEM = edited\n")
    assert (out[0] / "INCAR").read_text() == "SYSTEM = edited\n"
    assert "Fe_sv" in (out[0] / "README.txt").read_text()
    missing = prepare(mixed, VaspSettings(potcars={"Fe": "Fe_nope"}), library)[0]
    assert any("Fe_nope not found" in n for n in missing.notes)
    out = write_inputs([missing], tmp_path / "m", library)
    assert (out[0] / "POTCAR.spec").read_text() == "Fe_nope\nO\n"
    assert not (out[0] / "POTCAR").exists()


def test_gzip_potcar_concatenates(tmp_path):
    root = make_library(tmp_path / "p", layout="pymatgen")
    lib = pot.PotcarLibrary(root)
    pot.write_potcar(["Si"], lib, None, tmp_path / "POTCAR")
    with gzip.open(root / "POT_GGA_PAW_PBE_54" / "POTCAR.Si.gz", "rt") as fh:
        assert (tmp_path / "POTCAR").read_text() == fh.read()


# --------------------------------------------------------------------------- CLI
def test_cli(tmp_path, capsys):
    from ase.io import write

    src = tmp_path / "Si.cif"
    write(src, bulk("Si", "diamond", a=5.43))
    lib = make_library(tmp_path / "pots")
    out = tmp_path / "run"
    assert main(["vasp-inputs", str(src), "-o", str(out), "--task", "static",
                 "--potcar-dir", str(lib), "--kspacing", "0.3"]) == 0  # fmt: skip
    assert {p.name for p in out.iterdir()} == {"INCAR", "KPOINTS", "POSCAR", "POTCAR",
                                               "README.txt"}  # fmt: skip
    assert "NELECT = 8" in capsys.readouterr().out
    out2 = tmp_path / "nolib"
    assert main(["vasp-inputs", str(src), "-o", str(out2), "--potcar", "Si=Si_GW"]) == 0
    assert (out2 / "POTCAR.spec").read_text() == "Si_GW\n"
    assert main(["vasp-inputs", str(src), "--potcar-dir", str(tmp_path / "none")]) == 1


# --------------------------------------------------------------------------- hybrids (I06)
def test_hybrid_band_workflow(library, tmp_path):
    from pymatgen.io.vasp.inputs import Kpoints

    si = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    files = prepare(si, VaspSettings(task="bands", functional="HSE06", hybrid_divisions=10),
                    library)  # fmt: skip
    scf, bands = (incar_dict(f.incar) for f in files)
    assert scf["LHFCALC"] and scf["LWAVE"] is True
    assert bands["ISTART"] == 1 and "ICHARG" not in bands and bands["LHFCALC"]
    written = write_inputs(files, tmp_path / "hse", library)
    kp = Kpoints.from_file(str(written[1] / "KPOINTS"))
    w = np.asarray(kp.kpts_weights)
    n_zero = int((w == 0).sum())
    assert n_zero == 10 * 10 and w.sum() == np.prod(kpoint_mesh(si, 0.25))
    assert "zero-weight" in files[1].notes[0]
    dos = prepare(si, VaspSettings(task="dos", functional="HSE06"))[0]
    assert "ICHARG" not in incar_dict(dos.incar) and "Hybrid DOS" in " ".join(dos.notes)


def test_irreducible_kpoints():
    from lumacryst.analysis.kpath import irreducible_kpoints

    si = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    frac, weights = irreducible_kpoints(si, (8, 8, 8))
    assert len(frac) == 29 and weights.sum() == 512
    assert np.all(frac > -0.5 - 1e-9) and np.all(frac <= 0.5 + 1e-9)
    ni = bulk("Ni", "fcc", a=3.52, cubic=True)
    up_down = [2.0 if z < 0.25 else -2.0 for z in ni.get_scaled_positions()[:, 2]]
    fm = irreducible_kpoints(Structure.from_ase(ni), (4, 4, 4), [2.0] * 4)[0]
    af = irreducible_kpoints(Structure.from_ase(ni), (4, 4, 4), up_down)[0]
    assert len(af) > len(fm)
