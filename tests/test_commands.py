import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule, nanotube
from ase.cluster import Icosahedron

from lumacryst.commands.catalog import build_registry
from lumacryst.commands.context import Context, classify, context_for, vacuum_gaps
from lumacryst.commands.registry import TABS, Command, CommandRegistry, needs_kind
from lumacryst.core.data import DataCollection, Structure


def S(atoms):
    return Structure.from_ase(atoms)


@pytest.mark.parametrize(
    "atoms, kind, dims",
    [
        (bulk("Si", "diamond", a=5.43), "bulk", 3),
        (fcc111("Pt", (3, 3, 4), vacuum=8.0, periodic=True), "slab", 2),
        (fcc111("Pt", (3, 3, 4), vacuum=8.0), "slab", 2),  # pbc=(T, T, F)
        (nanotube(6, 0, length=4, vacuum=6.0), "wire", 1),
        (molecule("H2O"), "molecule", 0),
    ],
)
def test_classify(atoms, kind, dims):
    assert classify(S(atoms)) == (kind, dims)


def test_classify_cluster_in_periodic_box():
    cl = Icosahedron("Pt", noshells=3)
    cl.center(vacuum=8.0)
    cl.pbc = True
    assert classify(S(cl)) == ("cluster", 0)


def test_vacuum_gap_is_measured_perpendicular():
    slab = fcc111("Pt", (2, 2, 3), vacuum=7.5, periodic=True)
    gaps = vacuum_gaps(S(slab))
    assert gaps[2] == pytest.approx(15.0, abs=0.01)
    assert gaps[0] < 3 and gaps[1] < 3


def test_context_for():
    assert not context_for(None).has_structure
    ctx = context_for(DataCollection(structure=S(bulk("Cu"))), n_selected=2)
    assert ctx.kind == "bulk" and ctx.n_atoms == 1 and ctx.n_selected == 2


def test_catalog_is_valid_and_covers_all_tabs():
    reg = build_registry()
    assert len(reg) > 40
    assert set(reg.layout()) == set(TABS)
    for cmd in reg:
        assert cmd.title and cmd.icon and cmd.tooltip
    shortcuts = [c.shortcut for c in reg if c.shortcut]
    assert len(shortcuts) == len(set(shortcuts)), "duplicate shortcuts"


def test_planned_commands_are_disabled_with_their_feature_id():
    """A tool that is not built yet keeps its place in the ribbon but cannot be
    clicked, and says which feature it belongs to."""
    reg = build_registry()
    sites = reg["surface.sites"]
    assert sites.planned == "D04" and sites.handler is None
    ok, reason = sites.availability(Context(kind="slab", n_atoms=10))
    assert not ok and "future version" in reason and "D04" in reason
    # once a handler is bound it follows the context rules like any other tool
    reg.bind("surface.sites", lambda: None)
    assert reg["surface.sites"].availability(Context(kind="slab", n_atoms=10)) == (True, "")
    ok, reason = reg["surface.sites"].availability(Context(kind="bulk", n_atoms=8, has_cell=True))
    assert not ok and "slab or cluster" in reason


def test_ribbon_sizes_valid():
    assert {c.size for c in build_registry()} <= {"large", "small"}


def test_requirements_give_reasons():
    reg = build_registry()
    reg.bind("surface.sites", lambda: None)
    sites = reg["surface.sites"]
    assert sites.availability(Context(kind="slab", n_atoms=50)) == (True, "")
    ok, reason = sites.availability(Context(kind="bulk", n_atoms=8, has_cell=True))
    assert not ok and "slab or cluster" in reason and "bulk" in reason
    ok, reason = sites.availability(Context())
    assert not ok and "first" in reason


def test_registry_rejects_duplicates_and_bad_tabs():
    reg = CommandRegistry()
    reg.register(Command("a", "A", "Home", "G"))
    with pytest.raises(ValueError):
        reg.register(Command("a", "A", "Home", "G"))
    with pytest.raises(ValueError):
        reg.register(Command("b", "B", "Nowhere", "G"))


def test_unbound_command_disabled():
    cmd = Command("x", "X", "Home", "G")
    assert cmd.availability(Context()) == (False, "Not available.")


def test_layout_can_hide_planned():
    reg = build_registry()
    reg.bind("file.open", lambda: None)
    layout = reg.layout(include_planned=False)
    ids = [c.id for groups in layout.values() for cmds in groups.values() for c in cmds]
    assert "file.open" in ids
    assert "surface.sites" not in ids
    assert all(not reg[i].planned for i in ids)


def test_needs_kind_message():
    req = needs_kind("slab")
    assert req(Context(kind="slab", n_atoms=3)) is None
    assert "molecule" in req(Context(kind="molecule", n_atoms=3))


def test_single_atom_without_cell_is_molecule():
    assert classify(S(Atoms("Cu"))) == ("molecule", 0)
