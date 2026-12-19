"""Colour rules (E09, E11): an expression, a colour and a legend name, drawn over the
element, property or structure colours, as OVITO's select-then-assign-colour.

The case they were made for: after a structure identification the boundary atoms
are white and the bulk one colour, and the solutes keep a colour of their own.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import structure_id as sid
from lumacryst.analysis.selection import SelectionError, colour_rules, data_names, evaluate
from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual.build import Style, atom_colors, rule_masks, style_from_dict, style_to_dict

GB = ("structure == 'other'", "#ffffff", "GB Fe")
BULK = ("structure == 'bcc'", "#1d3b14", "Bulk Fe")
MN = ("element == 'Mn'", "#3b0f5c", "Mn")
P = ("element == 'P'", "#5b8fdc", "P")


def iron_with_solutes() -> DataCollection:
    """bcc Fe with 2 Mn and 1 P inside, and a hole that leaves some atoms 'other'."""
    from lumacryst.pipeline.steps import IdentifyStructure

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (6, 6, 6)
    atoms.symbols[[10, 200]] = "Mn"
    atoms.symbols[100] = "P"
    del atoms[[300, 301, 302]]
    data = DataCollection(structure=Structure.from_ase(atoms), source="test")
    return IdentifyStructure(method="ptm").apply(data)


needs_pyscal = pytest.mark.skipif(not sid.available(), reason="pyscal3 is not installed")


def _plain() -> DataCollection:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2)
    atoms.symbols[0] = "Mn"
    return DataCollection(structure=Structure.from_ase(atoms), source="test")


# ---------------------------------------------------------------- the name
@needs_pyscal
def test_structure_names_the_latest_identification_case_blind() -> None:
    data = iron_with_solutes()
    names = data_names(data)
    s = data.structure
    other = evaluate("structure == 'other'", s, names)
    assert 0 < other.sum() < len(s) / 4
    assert (evaluate("structure == 'Other'", s, names) == other).all()
    assert (evaluate("structure in ('OTHER',)", s, names) == other).all()
    assert (evaluate("structure != 'other'", s, names) == ~other).all()
    both = evaluate("structure == 'BCC' and element == 'Mn'", s, names)
    assert both.sum() == 2


def test_structure_without_an_identification_says_what_to_run() -> None:
    data = _plain()
    assert data_names(data) == {}
    with pytest.raises(SelectionError, match="Identify"):
        evaluate("structure == 'other'", data.structure, data_names(data))


# ---------------------------------------------------------------- colours
def test_a_rule_colours_only_its_atoms_and_a_later_rule_wins() -> None:
    data = _plain()
    base = atom_colors(data, Style())
    red = atom_colors(data, Style(colour_rules=(("element == 'Mn'", "#ff0000", "Mn"),)))
    assert np.allclose(red[0, :3], [1, 0, 0]) and np.allclose(red[1:], base[1:])
    rules = (("index <= 2", "#00ff00", "first"), ("element == 'Mn'", "#0000ff", "Mn"))
    both = atom_colors(data, Style(colour_rules=rules))
    assert np.allclose(both[0, :3], [0, 0, 1]) and np.allclose(both[1, :3], [0, 1, 0])


def test_a_broken_rule_is_reported_and_draws_nothing() -> None:
    data = _plain()
    style = Style(colour_rules=(("element ==", "#ff0000", "bad"),))
    assert np.allclose(atom_colors(data, style), atom_colors(data, Style()))
    [(_rule, mask, error)] = rule_masks(data, style)
    assert mask is None and error
    [(_rule, mask, error)] = colour_rules(style.colour_rules, data.structure)
    assert mask is None and error


@needs_pyscal
def test_the_legend_counts_each_atom_once_as_in_the_figure() -> None:
    """Bulk Fe + GB Fe + Mn + P = every atom: the solutes are not counted as bulk."""
    from lumacryst.visual.build import _legend

    data = iron_with_solutes()
    prop = list(data.metadata["structure_id"])[-1]
    style = Style(color_by=prop, color_map="labels", show_legend=True,
                  colour_rules=(BULK, GB, MN, P))  # fmt: skip
    legend = _legend(data, style)
    texts = [text for text, _colour in legend.entries]
    counts = {t.split(" (")[0]: int(t.rsplit("(", 1)[1].rstrip(")")) for t in texts}
    assert list(counts) == ["Bulk Fe", "GB Fe", "Mn", "P"]
    assert counts["Mn"] == 2 and counts["P"] == 1
    assert sum(counts.values()) == len(data.structure)


def test_element_rows_lose_the_atoms_a_rule_took() -> None:
    from lumacryst.visual.build import _legend

    data = _plain()
    legend = _legend(data, Style(show_legend=True, colour_rules=(
        ("element == 'Mn'", "#ff0000", "Solute"),)))  # fmt: skip
    texts = [t for t, _c in legend.entries]
    assert (
        "Fe (15)" in texts and "Solute (1)" in texts and not any(t.startswith("Mn") for t in texts)
    )


def test_rules_are_saved_with_the_style_and_follow_a_new_structure() -> None:
    from lumacryst.visual.build import STRUCTURE_FIELDS

    style = Style(colour_rules=(GB, MN))
    assert style_from_dict(style_to_dict(style)) == style
    assert "colour_rules" not in STRUCTURE_FIELDS
