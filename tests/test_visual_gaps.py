"""The last P1 visual and editing rows: E09 VESTA colours, E10 legend and scale bar,
B14 centring, A13 units and rounding."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.data import atomic_numbers

from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import Center, ConvertUnits, RoundCoordinates, StepError
from lumacryst.visual.build import Style, build_scene
from lumacryst.visual.elements import COLOR_SCHEMES, SCHEMES, element_colors


def _data(atoms) -> DataCollection:
    from lumacryst.analysis.bonding import detect_bonds

    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


# --------------------------------------------------------------------- E09 VESTA
def test_vesta_is_one_of_the_schemes() -> None:
    assert "vesta" in SCHEMES
    assert "vesta" in COLOR_SCHEMES
    assert COLOR_SCHEMES["vesta"].shape == COLOR_SCHEMES["jmol"].shape


def test_vesta_colours_are_vestas_own() -> None:
    """The table is pymatgen's, so a few entries a crystallographer would know."""
    pymatgen_vesta = pytest.importorskip("pymatgen.vis.structure_vtk").EL_COLORS["VESTA"]
    table = COLOR_SCHEMES["vesta"]
    for symbol in ("Na", "O", "Fe", "Si", "C"):
        expected = np.asarray(pymatgen_vesta[symbol], float) / 255.0
        np.testing.assert_allclose(table[atomic_numbers[symbol]], expected, atol=1e-6)


def test_vesta_differs_from_jmol_where_it_should() -> None:
    """Sodium is violet in Jmol and pale yellow in VESTA: the schemes are not aliases."""
    z = atomic_numbers["Na"]
    assert not np.allclose(COLOR_SCHEMES["vesta"][z], COLOR_SCHEMES["jmol"][z])


def test_atoms_can_be_coloured_with_it() -> None:
    numbers = np.array([atomic_numbers["Na"], atomic_numbers["Cl"]])
    colors = element_colors(numbers, "vesta")
    assert colors.shape == (2, 4)
    assert (colors[:, 3] == 1.0).all()
    assert not np.allclose(colors[:, :3], element_colors(numbers, "jmol")[:, :3])


def test_an_element_vesta_does_not_name_still_gets_a_colour() -> None:
    """A gap in the table falls back to Jmol, not to the unknown-element magenta.

    VESTA's table happens to name every element up to 109, so the fallback is tested
    on the mechanism rather than on a real gap: the table starts as Jmol's and only
    the entries VESTA names are overwritten.
    """
    from lumacryst.visual.elements import _vesta_table

    table = _vesta_table()
    assert table.shape == COLOR_SCHEMES["jmol"].shape
    # element 0 is ASE's placeholder and no scheme names it, so it must still be Jmol's
    np.testing.assert_allclose(table[0], COLOR_SCHEMES["jmol"][0])


# ------------------------------------------------------------ E10 legend, scale bar
def test_the_legend_lists_each_element_with_its_count() -> None:
    scene = build_scene(_data(bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
                        Style(show_legend=True))  # fmt: skip
    assert scene.legend is not None
    labels = [label for label, _ in scene.legend.entries]
    assert labels == ["Na (4)", "Cl (4)"]
    assert len(scene.legend) == 2


def test_the_legend_uses_the_scheme_the_atoms_are_drawn_in() -> None:
    data = _data(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    vesta = build_scene(data, Style(show_legend=True, color_scheme="vesta")).legend
    jmol = build_scene(data, Style(show_legend=True, color_scheme="jmol")).legend
    assert vesta.entries[0][1] != jmol.entries[0][1]


def test_there_is_no_element_legend_when_colouring_by_a_property() -> None:
    """An element key would be a lie when the colours come from a colour map."""
    data = _data(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert build_scene(data, Style(show_legend=True, color_by="coordination")).legend is None


def test_nothing_is_drawn_unless_asked_for() -> None:
    scene = build_scene(_data(bulk("Cu", "fcc", a=3.6, cubic=True)), Style())
    assert scene.legend is None and scene.scale_bar is None


def test_the_scale_bar_is_a_round_length_that_follows_the_camera() -> None:
    small = build_scene(_data(bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
                        Style(show_scale_bar=True))  # fmt: skip
    big = build_scene(_data(bulk("Cu", "fcc", a=3.6, cubic=True) * (8, 8, 8)),
                      Style(show_scale_bar=True))  # fmt: skip
    from lumacryst.visual.build import BAR_STEPS

    assert small.scale_bar.length in BAR_STEPS
    assert big.scale_bar.length in BAR_STEPS
    assert big.scale_bar.length > small.scale_bar.length
    assert small.scale_bar.label.endswith("Å")
    assert big.scale_bar.label.endswith("nm"), "a big cell reads better in nanometres"


def test_the_bar_is_about_a_quarter_of_the_view() -> None:
    from lumacryst.visual.build import BAR_SHARE

    scene = build_scene(_data(bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
                        Style(show_scale_bar=True))  # fmt: skip
    wanted = 2 * scene.camera.radius * BAR_SHARE
    assert 0.4 * wanted <= scene.scale_bar.length <= 2.5 * wanted


def test_both_take_their_colour_from_the_canvas() -> None:
    data = _data(bulk("Cu", "fcc", a=3.6, cubic=True))
    light = build_scene(data, Style(show_legend=True, show_scale_bar=True))
    dark = build_scene(data, Style(show_legend=True, show_scale_bar=True,
                                   background=(0.05, 0.05, 0.08, 1.0)))  # fmt: skip
    assert light.legend.color != dark.legend.color
    assert light.scale_bar.color != dark.scale_bar.color


def test_they_are_remembered_between_sessions() -> None:
    from lumacryst.visual.build import remembered

    kept = remembered(Style(show_legend=True, show_scale_bar=True, scale_bar_corner="top-left"))
    assert kept["show_legend"] is True
    assert kept["show_scale_bar"] is True
    assert kept["scale_bar_corner"] == "top-left"


def test_a_corner_can_be_chosen() -> None:
    scene = build_scene(
        _data(bulk("Cu", "fcc", a=3.6, cubic=True)),
        Style(
            show_legend=True,
            legend_corner="bottom-left",
            show_scale_bar=True,
            scale_bar_corner="top-right",
        ),
    )
    assert scene.legend.corner == "bottom-left"
    assert scene.scale_bar.corner == "top-right"


def test_they_are_drawn_in_the_corners_and_nowhere_else() -> None:
    """Rendered, not just described: the overlay must not wipe the frame under it."""
    pytest.importorskip("pygfx")
    from lumacryst.render.realtime.view import render_image

    data = _data(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    plain = render_image(build_scene(data, Style()), size=(320, 240))
    both = render_image(
        build_scene(data, Style(show_legend=True, show_scale_bar=True)), size=(320, 240)
    )
    changed = (plain != both).any(axis=2)
    assert changed.any(), "nothing was drawn"
    assert changed.sum() < 0.2 * changed.size, "the overlay covered the whole frame"
    assert changed[:70, -120:].any(), "no legend in the top-right corner"
    assert changed[-45:, -150:].any(), "no scale bar in the bottom-right corner"
    assert not changed[100:140, 130:190].any(), "the structure itself was disturbed"


# --------------------------------------------------------------------- B14 centring
def test_centring_in_the_cell_moves_the_atoms_not_the_cell() -> None:
    water = molecule("H2O")
    water.set_cell([10, 10, 10])
    water.pbc = True
    out = Center(about="cell").apply(_data(water))
    positions = out.structure.positions
    np.testing.assert_allclose(np.diag(out.structure.cell), [10, 10, 10])
    middle = (positions.min(axis=0) + positions.max(axis=0)) / 2
    np.testing.assert_allclose(middle, [5, 5, 5], atol=1e-6)


def test_centring_on_the_origin() -> None:
    cluster = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
    out = Center(about="origin").apply(_data(cluster))
    np.testing.assert_allclose(out.structure.positions.mean(axis=0), [0, 0, 0], atol=1e-9)


def test_centring_with_vacuum_grows_the_cell() -> None:
    out = Center(about="vacuum", vacuum=8.0).apply(_data(molecule("CH4")))
    assert out.structure.has_cell
    assert np.diag(out.structure.cell).min() > 16.0  # 8 Å on each side


def test_one_axis_at_a_time(tmp_path) -> None:
    slab = bulk("Cu", "fcc", a=3.6, cubic=True)
    before = Structure.from_ase(slab).positions.copy()
    out = Center(about="cell", axes=(True, True, False)).apply(_data(slab))
    moved = out.structure.positions - before
    assert abs(moved[:, 2]).max() < 1e-9, "c was asked to be left alone"
    assert abs(moved[:, :2]).max() > 0


def test_centring_describes_itself_and_refuses_nonsense() -> None:
    assert Center(about="cell").describe() == "Centre in the cell"
    assert "along ab" in Center(about="cell", axes=(True, True, False)).describe()
    assert "vacuum" in Center(about="vacuum", vacuum=5).describe()
    data = _data(bulk("Cu", "fcc", a=3.6, cubic=True))
    with pytest.raises(StepError, match="at least one direction"):
        Center(axes=(False, False, False)).apply(data)
    with pytest.raises(StepError, match="not a way to centre"):
        Center(about="sideways").apply(data)


def test_centring_writes_itself_out_as_python() -> None:
    for about in ("cell", "origin", "vacuum"):
        lines = Center(about=about).python()
        assert lines and any("atoms" in line for line in lines)


# ------------------------------------------------------------- A13 units, rounding
def test_coordinates_read_as_bohr_become_angstroms() -> None:
    from ase.units import Bohr

    si = bulk("Si", "diamond", a=5.43 / Bohr)  # the numbers were really Bohr
    out = ConvertUnits("bohr").apply(_data(si))
    a = float(np.linalg.norm(out.structure.cell[0]))
    assert a == pytest.approx(5.43 / np.sqrt(2), rel=1e-6)


def test_nanometres_and_picometres_too() -> None:
    assert ConvertUnits("nm").factor() == pytest.approx(10.0)
    assert ConvertUnits("pm").factor() == pytest.approx(0.01)
    assert ConvertUnits("angstrom").factor() == pytest.approx(1.0)


def test_the_cell_can_be_left_alone() -> None:
    si = bulk("Si", "diamond", a=5.43)
    before = np.asarray(Structure.from_ase(si).cell)
    out = ConvertUnits("nm", cell=False).apply(_data(si))
    np.testing.assert_allclose(np.asarray(out.structure.cell), before)


def test_an_unknown_unit_is_refused() -> None:
    with pytest.raises(StepError, match="not a length unit"):
        ConvertUnits("furlong").apply(_data(bulk("Si", "diamond", a=5.43)))


def test_rounding_cleans_up_relaxation_noise() -> None:
    si = bulk("Si", "diamond", a=5.43)
    si.positions[1] += 1.1e-6
    out = RoundCoordinates(decimals=4).apply(_data(si))
    fractional = out.structure.to_ase().get_scaled_positions(wrap=False)
    np.testing.assert_allclose(fractional[1], [0.25, 0.25, 0.25], atol=1e-9)


def test_cartesian_rounding_works_without_a_cell() -> None:
    water = molecule("H2O")
    out = RoundCoordinates(decimals=2, fractional=False).apply(_data(water))
    assert np.allclose(out.structure.positions, np.round(out.structure.positions, 2))


def test_fractional_rounding_needs_a_cell() -> None:
    with pytest.raises(StepError, match="needs a unit cell"):
        RoundCoordinates(fractional=True).apply(_data(molecule("H2O")))


def test_too_many_decimals_is_refused() -> None:
    with pytest.raises(StepError, match="between 0 and 12"):
        RoundCoordinates(decimals=50).apply(_data(bulk("Si", "diamond", a=5.43)))


def test_both_steps_describe_themselves() -> None:
    assert ConvertUnits("bohr").describe() == "Read coordinates as bohr → Å"
    assert RoundCoordinates(3).describe() == "Round fractional coordinates to 3 dp"
    assert "Cartesian" in RoundCoordinates(3, fractional=False).describe()
