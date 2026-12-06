"""Does the headless chain give what the GUI gives? (O05, O09)

A command-line chain exists so a user can put in a script what they worked out in
the window. If the two disagree, the script is worthless, so this builds the same
thing both ways and compares atom for atom.

Run: python validation/workflow.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import read

from lumacryst.cli import chain
from lumacryst.pipeline import steps
from lumacryst.pipeline.document import Document, Evaluator, FileSource, PipelineState
from lumacryst.pipeline.snapshots import Snapshots, compare


def main() -> int:
    work = Path(tempfile.mkdtemp())
    source = work / "cu.cif"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(source)

    print("Chain against pipeline (O05)")
    print("-" * 64)
    argv = [
        str(source),
        "--duplicate",
        "2",
        "2",
        "1",
        "--vacuum",
        "c",
        "12",
        "--centre",
        "cell",
        "-o",
        str(work / "chain.vasp"),
    ]
    assert chain.run(argv) == 0
    from_chain = read(work / "chain.vasp")

    # The same operations, built as a pipeline the way the window would.
    _, built, _, _ = chain.parse(argv)
    state = PipelineState(FileSource(str(source)), tuple(built))
    evaluator = Evaluator()
    from_pipeline = evaluator.evaluate(state).structure.to_ase()

    same_count = len(from_chain) == len(from_pipeline)
    same_cell = np.allclose(np.asarray(from_chain.cell), np.asarray(from_pipeline.cell), atol=1e-6)
    moved = float(
        np.abs(np.asarray(from_chain.positions) - np.asarray(from_pipeline.positions)).max()
    )
    print(f"  atoms       chain {len(from_chain):>4}   pipeline {len(from_pipeline):>4}")
    print(
        f"  cell c      chain {from_chain.cell[2][2]:7.3f}   "
        f"pipeline {from_pipeline.cell[2][2]:7.3f}"
    )
    print(f"  largest position difference  {moved:.2e} Å")
    ok = same_count and same_cell and moved < 1e-9
    print(f"  {'agree' if ok else 'DISAGREE'}\n")

    print("Order is not cosmetic (O05)")
    print("-" * 64)
    for order in (
        ("--duplicate", "1", "1", "2", "--vacuum", "c", "12"),
        ("--vacuum", "c", "12", "--duplicate", "1", "1", "2"),
    ):
        out = work / "order.vasp"
        assert chain.run([str(source), *order, "-o", str(out)]) == 0
        print(f"  {' '.join(order):<44} c = {read(out).cell[2][2]:7.3f} Å")
    print("  (the same operations, different results: the parser must keep order)\n")

    print("Snapshots round-trip (O09)")
    print("-" * 64)
    document = Document(FileSource(str(source)))
    evaluator = document.evaluator
    store = Snapshots()
    store.take("as read", document.state)
    document.apply(steps.Supercell((2, 1, 1)))
    store.take("doubled", document.state)

    went_back = compare(store.get("as read").state, document.state, evaluator)
    print(f"  from “as read” to now: {went_back.text()}")
    document._change(store.get("as read").state, "back")
    returned = compare(store.get("as read").state, document.state, evaluator)
    print(f"  after going back:      {returned.text()}")
    print(
        f"  atoms now {len(document.data.structure)} "
        f"(started at {len(evaluator.evaluate(store.get('as read').state).structure)})"
    )
    round_trip = returned.same
    print(f"  {'the snapshot rebuilt exactly' if round_trip else 'DID NOT COME BACK'}\n")

    good = ok and round_trip
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
