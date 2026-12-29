"""Multi-walled nanotubes (R52)."""

import pytest

from lumacryst.builders.lowdim import (
    BuildError,
    build_from_params,
    choose_walls,
    multiwall_nanotube,
    nanotube,
    tube_radius,
)


def test_chosen_walls_keep_the_family_and_spacing():
    assert choose_walls(5, 5, 3, 3.4, 1.42) == [(5, 5), (10, 10), (15, 15)]
    assert choose_walls(9, 0, 2, 3.4, 1.42) == [(9, 0), (18, 0)]
    with pytest.raises(BuildError, match="armchair"):
        choose_walls(6, 4, 2, 3.4, 1.42)


def test_walls_make_one_tube_with_the_single_walls_atoms():
    atoms, report = multiwall_nanotube([(5, 5), (10, 10)], length=3)
    assert len(atoms) == len(nanotube(5, 5, length=3)) + len(nanotube(10, 10, length=3))
    assert atoms.pbc.tolist() == [False, False, True]
    assert atoms.cell[2, 2] == pytest.approx(3 * nanotube(5, 5).cell[2, 2])
    assert report.strains == (0.0, 0.0)
    assert "(5,5) @ (10,10)" in report.text()
    _mixed, report = multiwall_nanotube([(10, 0), (10, 10)])
    assert 0 < max(map(abs, report.strains)) < 0.01 and "strain" in report.text()


def test_walls_refuse_what_cannot_be_built():
    with pytest.raises(BuildError, match="inside out"):
        multiwall_nanotube([(10, 10), (5, 5)])
    with pytest.raises(BuildError, match="share a repeat"):
        multiwall_nanotube([(7, 2), (13, 5)], max_strain=0.001)


def test_walls_from_the_pipeline_builder_and_saved_as_lists():
    made = build_from_params(kind="walls", walls=[[5, 5], [10, 10]], length=1, symbol="C",
                             vacuum=8.0, passivate=False)  # fmt: skip
    assert len(made) == 60


# ------------------------------------------------------- walls of several materials
def test_the_general_roller_gives_ases_carbon_tube():
    """Rolled from a graphene sheet, (n, m) gives ASE's tube: atoms, radius, period."""
    import numpy as np
    from ase import Atoms

    from lumacryst.builders.lowdim import honeycomb_sheet, roll_sheet
    from lumacryst.core.neighbors import neighbor_list

    for n, m in ((5, 5), (9, 0), (6, 4)):
        positions, symbols, radius, period = roll_sheet(honeycomb_sheet("C"), n, m)
        assert radius == pytest.approx(tube_radius(n, m, 1.42))
        centred = positions + np.array([20.0, 20.0, 0.0])
        ours = Atoms(symbols, positions=centred, cell=[40, 40, period],
                     pbc=(False, False, True))  # fmt: skip
        theirs = nanotube(n, m)
        assert len(ours) == len(theirs) and period == pytest.approx(theirs.cell[2, 2])
        d1, d2 = (np.sort(neighbor_list("d", t, 3.0)) for t in (ours, theirs))
        assert np.allclose(d1, d2, atol=1e-6)


def test_carbon_in_boron_nitride_in_mos2():
    import numpy as np

    from lumacryst.builders.lowdim import choose_mixed_walls, mixed_walls
    from lumacryst.core.neighbors import neighbor_list

    walls = choose_mixed_walls(5, 5, ["C", "BN", "MoS2"], 3.3)
    assert walls == [("C", 5, 5), ("BN", 10, 10), ("MoS2", 13, 13)]
    atoms, report = mixed_walls(walls, max_length=30.0)
    symbols = np.array(atoms.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", atoms, 2.6)
    b_to_n = (symbols[i] == "B") & (symbols[j] == "N") & (d < 1.7)
    assert set(np.bincount(i[b_to_n], minlength=len(atoms))[symbols == "B"]) == {3}
    mo_to_s = (symbols[i] == "Mo") & (symbols[j] == "S")
    assert set(np.bincount(i[mo_to_s], minlength=len(atoms))[symbols == "Mo"]) == {6}
    assert report.materials == ("C", "BN", "MoS2")
    assert min(report.gaps) > 2.5 and max(abs(e) for e in report.strains) < 0.03
    assert "C (5,5) @ BN (10,10) @ MoS2 (13,13)" in report.text()
    # a shorter repeat costs strain, a longer one saves it
    _short, tight = mixed_walls(walls, max_length=13.0)
    assert tight.length < 13.0 and max(map(abs, tight.strains)) > max(map(abs, report.strains))


def test_mixed_walls_refuse_what_cannot_be_built():
    from lumacryst.builders.lowdim import mixed_walls, wall_sheet

    with pytest.raises(BuildError, match="clear"):
        mixed_walls([("C", 10, 10), ("MoS2", 10, 10)])
    with pytest.raises(BuildError, match="no sheet called"):
        wall_sheet("Unobtainium")
    with pytest.raises(BuildError, match="share a repeat"):
        mixed_walls([("C", 5, 5), ("MoS2", 13, 13)], max_length=5.0, max_strain=0.01)


def test_a_sheet_of_your_own_is_saved_with_the_tube():
    import json

    from ase.build import mx2

    from lumacryst.builders.lowdim import sheet_from_atoms

    sheet = sheet_from_atoms(mx2("WS2", a=3.155, thickness=3.14, vacuum=5.0)).to_dict()
    params = {"kind": "walls", "walls": [["C", 6, 6], ["sheet", 10, 10]], "length": 1,
              "symbol": "C", "vacuum": 8.0, "passivate": False, "max_length": 30.0,
              "sheets": {"sheet": sheet}}  # fmt: skip
    made = build_from_params(**json.loads(json.dumps(params)))
    assert sorted(set(made.get_chemical_symbols())) == ["C", "S", "W"]


def test_walls_of_one_element_keep_their_atoms_in_order():
    """Projects saved before mixed walls existed must rebuild the same atoms, in the
    same order, so their later steps still point at the right ones."""
    import numpy as np

    old, _ = multiwall_nanotube([(5, 5), (10, 10)], length=2)
    new = build_from_params(kind="walls", walls=[[5, 5], [10, 10]], length=2, symbol="C",
                            vacuum=10.0, passivate=False)  # fmt: skip
    assert np.allclose(old.positions, new.positions)


def test_a_wall_of_the_open_sheet_builds_through_the_pipeline_and_reopens():
    """The window passes the open sheet as a dict: the pipeline must cache and save it."""
    import json

    from ase.build import mx2

    from lumacryst.builders.lowdim import sheet_from_atoms
    from lumacryst.pipeline.document import Document, PipelineState

    sheet = sheet_from_atoms(mx2("WS2", a=3.155, thickness=3.14, vacuum=5.0), name="sheet")
    doc = Document.build(
        "lowdim", kind="walls", walls=(("C", 6, 6), ("sheet", 12, 12)), length=1,
        symbol="C", vacuum=10.0, passivate=False, max_length=30.0,
        sheets={"sheet": sheet.to_dict()},
    )  # fmt: skip
    saved = json.loads(json.dumps(doc.state.to_dict()))
    again = Document.from_state(PipelineState.from_dict(saved))
    a, b = doc.data.structure, again.data.structure
    assert set(a.symbols) == {"C", "W", "S"}
    assert list(a.symbols) == list(b.symbols)
    assert abs(a.positions - b.positions).max() < 1e-9
