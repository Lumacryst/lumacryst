"""One DFT folder per structure, with job scripts (R61; the pattern R01's sets use).

A scan is a list of structures whose energies will be compared, so every one gets the same
settings. This writes them: VASP inputs in ``folder/<name>``, a ``job.sh`` in each sized to
its structure, and ``submit_all.sh`` for the lot. Each folder is reported to the window
(:func:`lumacryst.core.cancel.tracked`), and each POTCAR combination is read once.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path


def write_runs(runs, folder, settings=None, library=None, job=None, parallel=None,
               meshes=None) -> list[Path]:  # fmt: skip
    """``runs``: (name, ase.Atoms) pairs. ``job``: a :class:`jobscripts.JobSpec` or None;
    ``parallel``: a :class:`training_set.Parallel` that sizes each job;
    ``meshes``: a k-point mesh by run name, where runs that differ a little must share one.
    Returns the run folders."""
    from lumacryst.builders.training_set import _submit_all, allocate
    from lumacryst.core.cancel import tracked
    from lumacryst.core.data import Structure
    from lumacryst.io import jobscripts
    from lumacryst.io import vasp_inputs as vi

    settings = settings or vi.VaspSettings(task="relax_ions")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if parallel is not None and job is not None:
        parallel = replace(parallel, nodes=job.nodes, tasks_per_node=job.tasks_per_node)
    potcars: dict = {}
    written = []
    for name, atoms in tracked(runs, lambda run: run[0]):
        structure, chosen, share = Structure.from_ase(atoms), settings, None
        if meshes and name in meshes:
            chosen = replace(chosen, kmesh=tuple(meshes[name]))
        if parallel is not None:
            mesh = chosen.kmesh or vi.kpoint_mesh(structure, chosen.kspacing)
            share = allocate(len(atoms), math.prod(mesh), parallel)
            chosen = replace(chosen, ncore=share.ncore, kpar=share.kpar)
        files = vi.prepare(structure, chosen, library)
        vi.write_inputs(files, folder / name, library, chosen.potcar_set, potcar_cache=potcars)
        if job is not None:
            sized = replace(job, name=name[:15])
            if share is not None:
                sized = replace(sized, nodes=share.nodes, tasks_per_node=share.tasks_per_node)
            if sized.code == "vasp" and not sized.command.strip():
                binary, _why = jobscripts.vasp_binary_for(files[0].incar, files[0].kpoints)
                sized = replace(sized, command=binary)
            jobscripts.write(sized, folder / name / "job.sh")
        written.append(folder / name)
    if job is not None:
        _submit_all(folder, [p.name for p in written], jobscripts.submit_command(job))
    return written
