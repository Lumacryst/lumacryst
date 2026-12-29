import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule
from ase.io import write

from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.readers import ReadError
from lumacryst.pipeline import steps as steps_module
from lumacryst.pipeline.document import Document, FileSource, PipelineState
from lumacryst.pipeline.steps import (
    STEP_TYPES,
    AddAdlayer,
    AddAdsorbate,
    AddAtoms,
    BondRules,
    BuildBicrystal,
    BuildInterface,
    BuildPolycrystal,
    CarveNanocrystal,
    Center,
    CleaveSlab,
    CleaveStack,
    Constrain,
    ConvertUnits,
    CutRibbon,
    CutWire,
    DeleteAtoms,
    DensityDifference,
    FillRegion,
    FixAtoms,
    FixLayers,
    GrainBoundary,
    IdentifyStructure,
    InsertCrack,
    InsertDislocation,
    InsertLoop,
    InsertStackingFault,
    MergeStructures,
    NearSurfaceAlloy,
    OrientCrystal,
    Passivate,
    PointDefect,
    ProcessTrajectory,
    Rattle,
    Relax,
    RemoveDuplicates,
    RemoveProperty,
    ResolveDisorder,
    Roll,
    RoundCoordinates,
    Separate,
    SetCell,
    SetElement,
    SetGeometry,
    SetOrdering,
    SetProperty,
    SetRecoil,
    SetStructure,
    SetVacuum,
    SetVelocities,
    SortAtoms,
    SpinSpiral,
    StackWith,
    StandardCell,
    Step,
    StepError,
    Strain,
    Supercell,
    Symmetrize,
    TidyCell,
    TransformAtoms,
    Twist,
    Wrap,
)


def doc_of(atoms):
    return Document.from_data(DataCollection(structure=Structure.from_ase(atoms)))


# --- steps ------------------------------------------------------------------------
def test_delete_atoms_and_bonds_recomputed():
    d = doc_of(molecule("H2O"))
    d.apply(DeleteAtoms((1,)))
    assert d.data.structure.symbols == ["O", "H"]
    assert len(d.data.bonds) == 1


def test_set_element():
    d = doc_of(molecule("CH4"))
    d.apply(SetElement((1, 2), "F"))
    assert d.data.structure.formula == "CH2F2"


def test_supercell_and_wrap():
    d = doc_of(bulk("Si", "diamond", a=5.43))
    d.apply(Supercell((2, 2, 3)))
    assert len(d.data.structure) == 2 * 12
    atoms = d.data.structure.to_ase()
    atoms.positions += 50.0
    d2 = Document.from_data(DataCollection(structure=Structure.from_ase(atoms)), "shifted")
    d2.apply(Wrap())
    frac = d2.data.structure.to_ase().get_scaled_positions(wrap=False)
    assert frac.min() >= -1e-9 and frac.max() < 1 + 1e-9


@pytest.mark.parametrize(
    "step",
    [DeleteAtoms((99,)), DeleteAtoms(()), SetElement((0,), "Xx"), Supercell((0, 1, 1))],
)
def test_invalid_steps_raise_and_change_nothing(step):
    d = doc_of(molecule("H2O"))
    before = d.state
    with pytest.raises(StepError):
        d.apply(step)
    assert d.state == before and not d.can_undo


def test_supercell_needs_cell():
    with pytest.raises(StepError):
        doc_of(molecule("H2O")).apply(Supercell((2, 2, 2)))


def test_step_descriptions():
    assert DeleteAtoms((1, 2, 2)).describe() == "Delete 2 atoms"
    assert DeleteAtoms((4,)).describe() == "Delete 1 atom"
    assert SetElement((0,), "O").describe() == "Replace 1 atom with O"
    assert Supercell((2, 2, 1)).describe() == "Supercell 2×2×1"


# --- undo / redo -----------------------------------------------------------------
def test_undo_redo_cycle():
    d = doc_of(fcc111("Pt", (2, 2, 3), vacuum=6.0))
    n0 = len(d.data.structure)
    d.apply(DeleteAtoms((0,)))
    d.apply(Supercell((2, 1, 1)))
    assert len(d.data.structure) == 2 * (n0 - 1)
    assert d.undo_label == "Supercell 2×1×1"
    assert d.undo() == "Supercell 2×1×1"
    assert len(d.data.structure) == n0 - 1
    assert d.undo() == "Delete 1 atom"
    assert len(d.data.structure) == n0 and not d.can_undo and d.undo() is None
    assert d.redo() == "Delete 1 atom" and d.redo() == "Supercell 2×1×1"
    assert len(d.data.structure) == 2 * (n0 - 1) and not d.can_redo


def test_new_edit_clears_redo():
    d = doc_of(molecule("CH4"))
    d.apply(DeleteAtoms((4,)))
    d.undo()
    d.apply(SetElement((1,), "Cl"))
    assert not d.can_redo


def test_history_limit():
    d = doc_of(molecule("CH4"))
    d.max_history = 3
    for k in range(5):
        d.apply(SetElement((1,), ["F", "Cl", "Br", "I", "F"][k]))
    undone = 0
    while d.undo():
        undone += 1
    assert undone == 3


def test_cache_reuses_prefix(monkeypatch):
    d = doc_of(bulk("Cu", cubic=True))
    d.apply(Supercell((2, 2, 2)))
    calls = []
    original = Supercell.apply
    monkeypatch.setattr(Supercell, "apply", lambda self, x: calls.append(1) or original(self, x))
    d.apply(DeleteAtoms((0,)))
    d.undo()
    d.redo()
    assert calls == []  # the supercell result came from the cache


# --- files and serialization -------------------------------------------------------
def test_open_file_and_json_roundtrip(tmp_path):
    path = tmp_path / "water.xyz"
    write(path, molecule("H2O"))
    d = Document.open(path)
    d.apply(SetElement((0,), "S"))
    d.apply(DeleteAtoms((2,)))
    state = PipelineState.from_json(d.state.to_json())
    assert state == d.state
    assert isinstance(state.source, FileSource)
    again = Document(state.source)
    for s in state.steps:
        again.apply(s)
    np.testing.assert_allclose(again.data.structure.positions, d.data.structure.positions)
    assert again.data.structure.symbols == ["S", "H"]


def test_open_bad_file_raises(tmp_path):
    bad = tmp_path / "x.cif"
    bad.write_text("garbage")
    with pytest.raises(ReadError):
        Document.open(bad)


def test_every_step_type_roundtrips():
    examples = {
        "delete_atoms": DeleteAtoms((1, 3)),
        "set_element": SetElement((0,), "N"),
        "supercell": Supercell((2, 3, 1)),
        "wrap": Wrap(),
        "carve_nanocrystal": CarveNanocrystal(((1, 1, 1), (1, 0, 0)), (1.0, 1.15), 20.0, False),
        "build_polycrystal": BuildPolycrystal(30.0, 4, 1, 0.0, (("Fe", "bcc", 2.866, 0.4),), "KS"),
        "build_bicrystal": BuildBicrystal(
            (40.0, 20.0, 20.0),
            "x",
            "z",
            15.0,
            True,
            True,
            0.0,
            (0.0, 0.3, 0.0),
            (1, 1, 0),
            (0, 0, 1),
            True,
            ("Fe", "Fe"),
            ((0.0, 0.0, 0.0), (1.435, 1.435, 1.435)),
            ((2.87, 0.0, 0.0), (0.0, 2.87, 0.0), (0.0, 0.0, 2.87)),
            "Fe",
        ),
        "set_cell": SetCell((3.7, 3.61, 3.61), (90.0, 90.0, 80.0), True),
        "process_trajectory": ProcessTrajectory(True, False, 5, False),
        "tidy_cell": TidyCell("reduce", "minkowski", False, 10.0, False),
        "roll": Roll(0, 2, 360.0, 12.0, 0.0),
        "twist": Twist(2, 180.0),
        "dislocation_loop": InsertLoop((1, 0, 0), 8.0, "interstitial", (0.4, 0.5, 0.6)),
        "stacking_fault": InsertStackingFault("twin", 15, 2, 0.4, True, 12.0, (2, 3)),
        "core_shell": steps_module.CoreShell("add", ("O",), (("O", -2.86),), 0.1, 0.8),
        "change_setting": steps_module.ChangeSetting(526, "", 0.01),
        "insert_crack": InsertCrack("II", 0.4, 40.0, 0.28, (0.5, 0.4, 0.5), "z", "x", True, 8.0),
        "insert_dislocation": InsertDislocation(
            (1, 1, -2), (1, 1, 1), (-0.5, 0.5, 0.0), 20.0, 0.0, 0.3, (168.4, 121.4, 75.4), 4.0
        ),
        "identify_structure": IdentifyStructure("cna", 0.0, ""),
        "set_velocities": SetVelocities(300.0, True, False, False, 7),
        "set_recoil": SetRecoil(3, 750.0, (1.0, 3.0, 5.0), True, False),
        "set_geometry": SetGeometry((0, 1, 2), 104.5, "atom"),
        "near_surface_alloy": NearSurfaceAlloy("Cu", (2, 3), 0.5, "both", "Pt", 4),
        "cleave_stack": CleaveStack(7.5, 12.0),
        "cut_wire": CutWire((1, 1, 0), 9.0, 3, "square", 8.0, True),
        "cut_ribbon": CutRibbon(5, 2, 1, 12.0, True),
        "constrain": Constrain("plane", (0, 1), (0.0, 0.0, 1.0), 5.0, 0.0),
        "fill_region": FillRegion("H2O", 4, (0.0, 0.0, 0.5), (1.0, 1.0, 1.0), 2.0, 3),
        "build_interface": BuildInterface(
            film_symbols=("Ag",),
            film_positions=((0.0, 0.0, 0.0),),
            film_cell=((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
            film_name="Ag",
            film_miller=(1, 1, 1),
            substrate_miller=(1, 1, 1),
        ),
        "stack_with": StackWith("self", "AB", 3.35, 15.0, 2),
        "grain_boundary": GrainBoundary((0, 0, 1), 5, (1, 2, 0), 2, 8.0, (0.0, 0.0), 0, False),
        "add_adsorbate": AddAdsorbate("CO", (0.0, 1.0, 2.0), (0.0, 0.0, 1.0), 1.8, 0.0, "ontop"),
        "cleave_slab": CleaveSlab((1, 1, 1), 9.0, 15.0, 0, (2, 2), True),
        "set_vacuum": SetVacuum(12.0),
        "fix_layers": FixLayers(2),
        "fix_atoms": FixAtoms((0, 1), True),
        "density_difference": DensityDifference(("A/CHGCAR", "B/CHGCAR"), (-1.0, -0.5), "density"),
        "standard_cell": StandardCell("conventional", 0.1, -1.0),
        "symmetrize": Symmetrize(0.05),
        "add_atoms": AddAtoms(("O", "H"), ((0.0, 0.0, 1.0), (0.5, 0.5, 0.5)), True),
        "transform_atoms": TransformAtoms(
            (0, 2), (0, -1, 0, 1, 0, 0, 0, 0, 1), (1, 2, 3), (0.5, 0, 0), "Rotate 90° about z"
        ),
        "point_defect": PointDefect("interstitial", (), "Li", ((1.0, 2.0, 3.0),), "octahedral"),
        "bond_rules": BondRules(1.2, 0.3, True, (("Si", "O", 1.0, 1.9),), True, 2.4, 130.0),
        "set_property": SetProperty("charge", (0.5, -0.5), (1, 3), "e"),
        "remove_property": RemoveProperty("charge"),
        "strain": Strain((0.01, 0.0, -0.01, 0.0, 0.02, 0.0), False),
        "sort_atoms": SortAtoms("z", True),
        "remove_duplicates": RemoveDuplicates(0.2, False),
        "orient": OrientCrystal((1.0, -1.0, 0.0), (1.0, 1.0, -2.0), (1.0, 1.0, 1.0), True, 0.02),
        "spin_spiral": SpinSpiral((0.27806, 0.0, 0.1936), "cycloid", (0, 0, 1), 1.024, 0.71),
        "rattle": Rattle(0.03, 7, (0, 2)),
        "separate": Separate(0.9, 10),
        "resolve_disorder": ResolveDisorder("random", 4),
        "merge": MergeStructures("other.cif", "stack", 1, 1.5, (0.0, 0.0, 0.0), False, 0.3),
        "passivate": Passivate("H", 1.1, 0.4),
        "reconstruct": steps_module.Reconstruct("dimer_rows", 0, 2.3, True),
        "center": Center(about="cell", vacuum=10.0, axes=(True, True, False)),
        "convert_units": ConvertUnits("bohr", cell=True),
        "round_coordinates": RoundCoordinates(decimals=4, fractional=True, cell=False),
        "swap_axes": steps_module.SwapAxes((1, 2, 0)),
        "set_occupancy": steps_module.SetOccupancy((0, 1), (("Cu", 0.5), ("Au", 0.25))),
        "add_adlayer": AddAdlayer(
            species=("CO", "O"),
            positions=((0.0, 0.0, 10.0), (2.8, 0.0, 10.0)),
            normals=((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
            heights=(1.8, 1.5),
            label="Adlayer (CO, O)",
        ),
        "set_ordering": SetOrdering(
            indices=(0, 3), elements=("Ni", "Ni"), label="Ordering (Ni2 Pt2)"
        ),
        "relax": Relax(
            positions=((0.0, 0.0, 0.0), (1.36, 1.36, 1.36)),
            calculator="emt",
            optimiser="bfgs",
            fmax=0.05,
            steps_taken=12,
            converged=True,
        ),
        "set_structure": SetStructure(
            symbols=("Si", "Si"),
            positions=((0.0, 0.0, 0.0), (1.36, 1.36, 1.36)),
            cell=((5.43, 0.0, 0.0), (0.0, 5.43, 0.0), (0.0, 0.0, 5.43)),
            pbc=(True, True, True),
            label="Console edit",
        ),
    }
    assert set(examples) == set(STEP_TYPES)
    for step in examples.values():
        assert Step.from_dict(step.to_dict()) == step
