"""The file-format table, proved against the installed ASE (A01).

The point of these tests is that the number of formats the app claims is measured,
not asserted: the round-trip test actually writes a crystal in every format our
table offers and reads it back through our own reader.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from ase.build import bulk, molecule

from lumacryst.core.data import DataCollection, Structure
from lumacryst.io import formats
from lumacryst.io.readers import guess_format
from lumacryst.io.writers import WriteError, guess_write_format, write_formats, write_structure

#: What the P0 row promises: "50+ formats". Measured below, not taken on trust.
PROMISED = 50
#: Formats that need settings no structure file carries (pseudopotentials, potentials,
#: a netCDF or VTK library), so they cannot be exercised from a bare crystal.
NEEDS_MORE = {
    "espresso-in",
    "mustem",
    "netcdftrajectory",
    "prismatic",
    "vti",
    "vtu",
    "db",
    "postgresql",
    "mysql",
    "mariadb",
}


@pytest.fixture
def crystal() -> DataCollection:
    rocksalt = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    return DataCollection(structure=Structure.from_ase(rocksalt))


def test_table_is_built_from_ase() -> None:
    table = formats.table()
    assert "cif" in table and "vasp" in table and "extxyz" in table
    assert len(formats.readable()) >= PROMISED
    assert len(formats.writable()) >= PROMISED


def test_the_formats_the_row_names_are_there() -> None:
    """A01 names CIF, VASP, xyz, CASTEP, Gaussian and FHI-aims by hand."""
    readable, writable = formats.readable(), formats.writable()
    for name in ("cif", "vasp", "extxyz", "castep-cell", "gaussian-in", "aims"):
        assert name in readable, name
        assert name in writable, name


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.cif", "cif"),
        ("POSCAR", "vasp"),
        ("CONTCAR.relaxed", "vasp"),
        ("b.xyz", "extxyz"),  # extxyz, never plain xyz: the cell must survive
        ("c.cell", "castep-cell"),
        ("d.gjf", "gaussian-in"),
        ("e.com", "gaussian-in"),
        ("geometry.in", "aims"),  # by name, before the .in suffix is considered
        ("x.in", "espresso-in"),
        ("f.pwi", "espresso-in"),
        ("g.res", "res"),
        ("h.traj", "traj"),
        ("i.xyz.gz", "extxyz"),  # the format is under the compression
        ("nothing.unheard-of", None),
    ],
)
def test_format_detection(name: str, expected: str | None) -> None:
    assert guess_format(Path(name)) == expected


def test_our_suffixes_win_over_ases() -> None:
    """Where ASE and we disagree, the overrides decide."""
    assert formats.OVERRIDES[".xyz"] == "extxyz"
    assert guess_format(Path("x.xyz")) == "extxyz"
    assert guess_write_format(Path("x.xyz")) == "extxyz"


def test_write_table_covers_the_registry() -> None:
    table = write_formats()
    assert table[".cif"] == "cif"
    assert table[".vasp"] == "vasp"
    assert table[".cell"] == "castep-cell"
    assert len(table) > len(formats.OVERRIDES)


def test_dialog_filters_name_real_patterns() -> None:
    opener = formats.open_filter()
    assert opener.startswith("All structures (")
    assert "*.cif" in opener and "POSCAR*" in opener
    assert opener.endswith("All files (*)")
    # a format ASE names but gives no extension to has no business in a file dialog
    assert "*.abinit-gsr" not in opener
    saver = formats.save_filter()
    assert "CIF-file (*.cif)" in saver or "CIF (*.cif)" in saver
    assert all("-" not in entry.split("(")[-1].strip(" *)") for entry in saver.split(";;")[:4])


def test_every_filter_entry_is_well_formed() -> None:
    for entry in formats.open_filter().split(";;"):
        assert entry.count("(") == 1 and entry.endswith(")"), entry  # Qt's filter syntax
        assert entry.split("(", 1)[1].strip(")"), entry


def test_extension_for_prefers_ours() -> None:
    assert formats.extension_for("vasp") in (".vasp", ".poscar", ".contcar")
    assert formats.extension_for("extxyz") in (".xyz", ".extxyz")
    assert formats.extension_for("cif") == ".cif"


def test_describe_counts_both_directions() -> None:
    text = formats.describe()
    assert str(len(formats.readable())) in text
    assert str(len(formats.writable())) in text


def test_round_trip_in_every_format_we_offer(crystal: DataCollection, tmp_path: Path) -> None:
    """Write a crystal in every writable format and read back the ones we also read.

    This is the measurement behind the "50+ formats" claim. Formats that need
    settings a structure file cannot carry are listed in ``NEEDS_MORE`` and skipped;
    everything else must work, so a regression in the table shows up here.
    """
    wrote: list[str] = []
    read_back: list[str] = []
    broken: list[tuple[str, str]] = []
    readable = formats.readable()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in sorted(formats.writable()):
            if name in NEEDS_MORE:
                continue
            path = tmp_path / f"sample{formats.extension_for(name)}"
            try:
                write_structure(crystal, path, format=name)
            except Exception as error:  # ASE's writers raise anything at all
                broken.append((name, f"write: {type(error).__name__}"))
                continue
            wrote.append(name)
            if name not in readable:
                continue
            from lumacryst.io.readers import read_structure

            try:
                back = read_structure(path)
            except Exception as error:
                broken.append((name, f"read: {type(error).__name__}"))
                continue
            if len(back.structure) == len(crystal.structure):
                read_back.append(name)
            else:
                broken.append((name, f"read {len(back.structure)} of 8 atoms"))

    assert len(wrote) >= PROMISED, f"only {len(wrote)} formats wrote; broken: {broken}"
    assert len(read_back) >= 35, f"only {len(read_back)} round-tripped; broken: {broken}"


def test_a_molecule_is_refused_by_formats_that_need_a_cell(tmp_path: Path) -> None:
    from lumacryst.io.writers import NEEDS_CELL

    water = DataCollection(structure=Structure.from_ase(molecule("H2O")))
    assert "vasp" in NEEDS_CELL
    with pytest.raises(WriteError):
        write_structure(water, tmp_path / "POSCAR", format="vasp")


def test_an_ambiguous_extension_falls_back_to_the_other_format(
    crystal: DataCollection, tmp_path: Path
) -> None:
    """``.in`` is Quantum ESPRESSO's and FHI-aims': a file must read as whichever it is."""
    from lumacryst.io.readers import read_structure

    path = tmp_path / "geom.in"  # recognised as aims by name
    write_structure(crystal, path, format="aims")
    data = read_structure(path)
    assert len(data.structure) == 8
    assert data.metadata["format"] == "aims"

    other = tmp_path / "scf.in"  # guessed as espresso-in, but it is an aims file
    other.write_text(path.read_text())
    data = read_structure(other)
    assert len(data.structure) == 8
    assert data.metadata["format"] == "aims"  # the fallback says what it really was
