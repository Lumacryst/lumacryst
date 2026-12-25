"""Multi-walled nanotubes (R52)."""

import pytest

from lumacryst.builders.lowdim import (
    BuildError,
    build_from_params,
    choose_walls,
    multiwall_nanotube,
    nanotube,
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
