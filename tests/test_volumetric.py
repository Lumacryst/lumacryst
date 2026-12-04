"""Volumetric data (A04): readers, units, grid geometry, pipeline behaviour."""

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.core.data import VolumetricGrid
from lumacryst.io.readers import ReadError, read_structure
from lumacryst.io.volumetric import guess_volumetric_format

SHAPE = (24, 24, 24)


def gaussian_density(atoms, shape=SHAPE, sigma=0.5, electrons=(8.0,)):
    """Periodic sum of normalised Gaussians, one per atom (e/Å³), on a VASP-style grid."""
    cell = atoms.cell.array
    frac = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), -1)
    rho = np.zeros(shape)
    for pos, q in zip(atoms.positions, np.resize(electrons, len(atoms)), strict=True):
        f0 = np.linalg.solve(cell.T, pos)
        d = frac - f0
        d -= np.round(d)  # minimum image
        r2 = np.sum((d @ cell) ** 2, axis=-1)
        rho += q * np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2) ** 1.5
    return rho


@pytest.fixture
def nacl():
    return bulk("NaCl", "rocksalt", a=5.64, cubic=True)


def write_vasp(path, atoms, channels):
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.outputs import VolumetricData

    s = AseAtomsAdaptor.get_structure(atoms)
    VolumetricData(s, channels).write_file(str(path))
    return path


def test_format_guessing(tmp_path):
    cases = {
        "CHGCAR": "vasp-charge",
        "CHG": "vasp-charge",
        "PARCHG.0012.ALLK": "vasp-charge",
        "AECCAR2": "vasp-charge",
        "Pt111_CHGCAR": "vasp-charge",
        "CHGCAR.relax": "vasp-charge",
        "LOCPOT": "vasp-potential",
        "slab.LOCPOT": "vasp-potential",
        "ELFCAR": "vasp-elf",
        "density.cube": "cube",
        "POSCAR": None,
        "structure.cif": None,
    }
    for name, fmt in cases.items():
        assert guess_volumetric_format(tmp_path / name) == fmt, name


def test_chgcar_units_and_integration(tmp_path, nacl):
    rho = gaussian_density(nacl, electrons=(1.0, 2.0))  # 4 Na + 4 Cl in the cubic cell
    mag = 0.25 * gaussian_density(nacl, electrons=(1.0, 0.0))
    v = nacl.get_volume()
    path = write_vasp(tmp_path / "CHGCAR", nacl, {"total": rho * v, "diff": mag * v})
    data = read_structure(path)
    g = data.volumetric
    assert data.structure.formula == "Cl4Na4" and g.kind == "charge" and g.periodic
    assert g.shape == SHAPE and g.names == ["density", "magnetization"]
    assert g.units == {"density": "e/Å³", "magnetization": "μB/Å³"}
    assert g.integrate("density") == pytest.approx(12.0, rel=1e-4)  # 4×1 + 4×2 electrons
    assert g.integrate("magnetization") == pytest.approx(1.0, rel=1e-4)  # 4 × 0.25
    assert np.allclose(g.cell, nacl.cell.array, atol=1e-6)
    # The density peaks on the atoms: grid point (0, 0, 0) is the Na at the origin.
    assert g["density"][0, 0, 0] == pytest.approx(rho[0, 0, 0], rel=1e-4)


def test_locpot_and_elfcar(tmp_path, nacl):
    pot = -5 + np.cos(2 * np.pi * np.arange(SHAPE[2]) / SHAPE[2])[None, None, :] * np.ones(SHAPE)
    data = read_structure(write_vasp(tmp_path / "LOCPOT", nacl, {"total": pot}))
    g = data.volumetric
    assert g.kind == "potential" and g.units == {"potential": "eV"}
    assert np.allclose(g["potential"], pot, atol=1e-5)  # not scaled by the volume

    elf = np.clip(gaussian_density(nacl) / 0.5, 0, 1)
    data = read_structure(write_vasp(tmp_path / "ELFCAR", nacl, {"total": elf, "diff": elf}))
    g = data.volumetric
    assert g.kind == "elf" and g.names == ["ELF up", "ELF down"]
    assert g["ELF up"].min() >= 0 and g["ELF up"].max() <= 1


def test_cube_round_trip(tmp_path, nacl):
    from ase.io.cube import write_cube

    rho = gaussian_density(nacl)
    path = tmp_path / "density.cube"
    with open(path, "w") as fh:
        write_cube(fh, nacl, rho)
    g = read_structure(path).volumetric
    assert g.periodic and g.shape == SHAPE
    assert np.allclose(g.cell, nacl.cell.array, atol=1e-4)
    assert np.allclose(g["value"], rho, rtol=1e-4, atol=1e-8)


def test_xsf_round_trip(tmp_path, nacl):
    from ase.io.xsf import write_xsf

    rho = gaussian_density(nacl)
    path = tmp_path / "density.xsf"
    # Standard periodic XSF (VESTA, Quantum ESPRESSO): n+1 points per axis spanning the
    # cell, the last plane repeating the first.
    padded = np.pad(rho, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    with open(path, "w") as fh:
        write_xsf(fh, [nacl], data=padded, origin=np.zeros(3), span_vectors=nacl.cell.array)
    g = read_structure(path).volumetric
    assert g.periodic and g.shape == SHAPE
    assert np.allclose(g["value"], rho, rtol=1e-4, atol=1e-6)  # file has ~6 decimals


def test_plain_xsf_is_a_structure(tmp_path, nacl):
    from ase.io import write

    path = tmp_path / "plain.xsf"
    write(path, nacl)
    data = read_structure(path)
    assert data.volumetric is None and len(data.structure) == 8


def test_bad_file(tmp_path):
    path = tmp_path / "CHGCAR"
    path.write_text("not a chgcar\n")
    with pytest.raises(ReadError):
        read_structure(path)


def test_grid_geometry():
    cell = np.diag([4.0, 5.0, 6.0])
    g = VolumetricGrid({"v": np.zeros((4, 5, 6))}, cell, origin=(1, 0, 0))
    assert np.allclose(g.step_matrix, np.eye(3))
    assert np.allclose(g.to_cartesian([2, 0, 3]), [3, 0, 3])
    assert g.voxel_volume == pytest.approx(1.0)
    open_grid = VolumetricGrid({"v": np.zeros((5, 6, 7))}, cell, periodic=False)
    assert np.allclose(open_grid.step_matrix, np.eye(3))  # n - 1 intervals
    with pytest.raises(ValueError):
        VolumetricGrid({"a": np.zeros((2, 2, 2)), "b": np.zeros((3, 2, 2))}, cell)
    t = g.tile((2, 1, 3))
    assert t.shape == (8, 5, 18) and np.allclose(t.cell, np.diag([8.0, 5.0, 18.0]))


def test_pipeline_keeps_tiles_or_drops_the_grid(tmp_path, nacl):
    from lumacryst.commands.context import context_for
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import DeleteAtoms, SetVacuum, Supercell, Wrap

    rho = gaussian_density(nacl)
    path = write_vasp(tmp_path / "CHGCAR", nacl, {"total": rho * nacl.get_volume()})
    doc = Document.open(path)
    assert context_for(doc.data).has_volumetric
    total = doc.data.volumetric.integrate("density")

    doc.apply(Wrap())
    assert doc.data.volumetric is not None  # same cell
    doc.apply(DeleteAtoms((0,)))
    assert doc.data.volumetric is not None  # the density is still the computed one
    doc.apply(Supercell((2, 1, 1)))
    g = doc.data.volumetric
    assert g.shape == (48, 24, 24) and g.integrate("density") == pytest.approx(2 * total)
    doc.apply(SetVacuum(vacuum=10.0))
    assert doc.data.volumetric is None  # the grid no longer fits the cell
    assert not context_for(doc.data).has_volumetric
    doc.undo()
    assert doc.data.volumetric is not None


# ------------------------------------------------------- grid conversion (F11)
def _test_grid(kind="charge"):
    from ase.build import bulk

    from lumacryst.core.data import Structure, VolumetricGrid

    s = Structure.from_ase(bulk("Si", "diamond", a=5.43, cubic=True))
    f = np.arange(8) / 8
    x, _y, _z = np.meshgrid(f, f, f, indexing="ij")
    values = (np.sin(2 * np.pi * x) + 2.0).astype(np.float32)
    unit = "e/Å³" if kind == "charge" else "eV"
    return s, VolumetricGrid({"value": values}, s.cell, kind=kind, units={"value": unit})


@pytest.mark.parametrize("kind", ["charge", "potential", "elf"])
def test_every_grid_format_round_trips(tmp_path, kind):
    """CHGCAR, cube and XSF all come back with the same numbers (F11)."""
    from lumacryst.io.volumetric import read_volumetric, write_volumetric

    s, grid = _test_grid(kind)
    vasp_name = {"charge": "CHGCAR_t", "potential": "LOCPOT_t", "elf": "ELFCAR_t"}[kind]
    for name in (vasp_name, "field.cube", "field.xsf"):
        path = write_volumetric(tmp_path / name, s, grid)
        back_s, back = read_volumetric(path)
        assert back.channels, name
        assert np.allclose(back[back.names[0]], grid["value"], atol=1e-5), name
        assert back.periodic and np.allclose(back.cell, grid.cell, atol=1e-4), name
        assert back_s.to_ase().get_chemical_formula() == s.to_ase().get_chemical_formula()


def test_convert_grid_between_formats(tmp_path):
    from lumacryst.io.volumetric import VolumetricReadError, convert, read_volumetric
    from lumacryst.io.volumetric import write_volumetric as write

    s, grid = _test_grid()
    start = write(tmp_path / "CHGCAR", s, grid)
    chain = convert(start, tmp_path / "a.cube")
    chain = convert(chain, tmp_path / "b.xsf")
    chain = convert(chain, tmp_path / "CHGCAR_back")
    _s, back = read_volumetric(chain)
    assert np.allclose(back[back.names[0]], grid["value"], atol=1e-5)
    # the format can be named instead of being read from the suffix
    named = convert(start, tmp_path / "plain", format="xsf")
    assert "BEGIN_DATAGRID_3D" in named.read_text()
    with pytest.raises(VolumetricReadError):
        convert(tmp_path / "nothing-here", tmp_path / "x.cube")


def test_xsf_file_looks_like_xcrysden(tmp_path):
    from lumacryst.io.volumetric import guess_volumetric_format, write_volumetric

    s, grid = _test_grid()
    path = write_volumetric(tmp_path / "field.xsf", s, grid)
    text = path.read_text()
    assert text.startswith("CRYSTAL") and "PRIMVEC" in text and "PRIMCOORD" in text
    assert text.count("BEGIN_BLOCK_DATAGRID_3D") == 1 and "END_BLOCK_DATAGRID_3D" in text
    assert " 9 9 9" in text  # a periodic grid repeats the first plane
    assert guess_volumetric_format(path) == "xsf"
    # an explicit suffix wins over a VASP-looking name
    vasp_named = write_volumetric(tmp_path / "CHGCAR_x.cube", s, grid)
    assert guess_volumetric_format(vasp_named) == "cube"
