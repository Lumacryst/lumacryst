"""fcc planar faults (N02): stacking faults and twin boundaries named from the
number of adjacent hcp-like {111} layers, checked on stackings built layer by layer."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from lumacryst.analysis import planar_faults as pf
from lumacryst.analysis.structure_id import identify

D = 2.55  # nearest-neighbour distance of copper
SITES = {"A": (0.0, 0.0), "B": (1 / 3, 1 / 3), "C": (2 / 3, 2 / 3)}


def stacking(sequence: str, n: int = 6, noise: float = 0.0, seed: int = 0) -> Atoms:
    """Close-packed planes in the order given, periodic in all three directions."""
    a1 = D * np.array([1.0, 0.0, 0.0])
    a2 = D * np.array([0.5, np.sqrt(3) / 2, 0.0])
    h = D * np.sqrt(2 / 3)
    cell = [n * a1, n * a2, [0.0, 0.0, len(sequence) * h]]
    pos = []
    for k, letter in enumerate(sequence):
        u0, v0 = SITES[letter]
        for i in range(n):
            for j in range(n):
                pos.append((i + u0) * a1 + (j + v0) * a2 + [0.0, 0.0, k * h])
    atoms = Atoms("Cu" * len(pos), positions=pos, cell=cell, pbc=True)
    if noise:
        atoms.positions += np.random.default_rng(seed).normal(0, noise, (len(atoms), 3))
    return atoms


def expected(sequence: str) -> list[str]:
    """Each layer's fault from the stacking rule alone: a plane between two planes in
    the same site is hcp-like; runs of such planes name the fault."""
    L = len(sequence)
    hcp = [sequence[k - 1] == sequence[(k + 1) % L] for k in range(L)]
    out = ["fcc"] * L
    seen = set()
    for start in range(L):
        if not hcp[start] or hcp[start - 1] or start in seen:
            continue
        run = [start]
        while hcp[(run[-1] + 1) % L]:
            run.append((run[-1] + 1) % L)
        seen.update(run)
        kind = pf.TWIN if len(run) == 1 else pf.ISF if len(run) == 2 else pf.MULTI
        for r in run:
            out[r] = kind
    single = list(out)
    for r in range(L):  # two single layers with one fcc layer between: extrinsic
        if single[r] == pf.TWIN and pf.TWIN in (single[(r + 2) % L], single[r - 2]):
            out[r] = pf.ESF
    return out


PERFECT = "ABC" * 8
CASES = {
    "intrinsic": PERFECT[:12] + PERFECT[13:],  # one plane removed
    "extrinsic": PERFECT[:13] + "C" + PERFECT[13:],  # one plane inserted: …ABCA C BCA…
    "twins": "ABC" * 4 + "ACB" * 4,  # a twin boundary each way round the cell
    "lamella": "ABC" * 4 + "BABAB" + "ABC" * 3,  # five hcp-like planes, and a twin
}


def _layers(atoms, codes, sequence):
    n = len(atoms) // len(sequence)
    names = np.asarray(pf.LABELS, dtype=object)[codes]
    return [set(names[k * n : (k + 1) * n]) for k in range(len(sequence))]


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_each_layer_is_named_by_the_stacking_rule(name, noise) -> None:
    sequence = CASES[name]
    assert all(sequence[k] != sequence[k - 1] for k in range(len(sequence)))  # closes
    atoms = stacking(sequence, noise=noise)
    report = identify(atoms, "fcc_faults")
    want = expected(sequence)
    assert any(w != "fcc" for w in want)
    for k, (got, kind) in enumerate(zip(_layers(atoms, report.codes, sequence), want, strict=True)):
        assert got == {kind}, (name, k, got, kind)


def test_the_cases_cover_every_fault() -> None:
    kinds = {k for s in CASES.values() for k in expected(s)}
    assert kinds >= {pf.ISF, pf.ESF, pf.TWIN, pf.MULTI}


def test_a_perfect_crystal_has_no_fault() -> None:
    report = identify(stacking(PERFECT), "fcc_faults")
    assert report.counts["fcc"] == len(PERFECT) * 36
    assert not any(report.counts[k] for k in (pf.HCP, pf.ISF, pf.ESF, pf.TWIN, pf.MULTI))


def test_areas_count_each_fault_once() -> None:
    """An intrinsic fault across the whole cell has the cell's cross-section as its
    area; so does each of two twin boundaries."""
    n = 6
    section = n * n * (np.sqrt(3) / 2) * D**2
    isf = identify(stacking(CASES["intrinsic"]), "fcc_faults").extras["areas"]
    assert isf[pf.ISF] == pytest.approx(section, rel=1e-6)
    twins = identify(stacking(CASES["twins"]), "fcc_faults").extras["areas"]
    assert twins[pf.TWIN] == pytest.approx(2 * section, rel=1e-6)
    esf = identify(stacking(CASES["extrinsic"]), "fcc_faults").extras["areas"]
    assert esf[pf.ESF] == pytest.approx(section, rel=1e-6)


def test_an_isolated_hcp_atom_is_not_a_fault() -> None:
    names = np.array(["fcc"] * len(stacking(PERFECT)), dtype=object)
    names[40] = "hcp"
    report = pf.classify(stacking(PERFECT), names)
    assert report.counts[pf.HCP] == 1 and report.counts[pf.TWIN] == 0


def test_the_step_lets_an_expression_select_a_fault() -> None:
    from lumacryst.analysis.selection import data_names, evaluate
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import IdentifyStructure

    atoms = stacking(CASES["intrinsic"])
    data = IdentifyStructure(method="fcc_faults").apply(
        DataCollection(structure=Structure.from_ase(atoms), source="t"))  # fmt: skip
    mask = evaluate("structure == 'intrinsic stacking fault'", data.structure, data_names(data))
    assert mask.sum() == 2 * 36
