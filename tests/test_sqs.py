"""Quasirandom alloys as a background search (B09), and removing one add-on."""

from __future__ import annotations

import stat
import sys

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders import alloys
from lumacryst.builders.alloys import AlloyError
from lumacryst.core.data import Structure

icet = pytest.importorskip("icet")


@pytest.fixture
def nickel():
    return Structure.from_ase(bulk("Ni", cubic=True, a=3.56))


def test_a_composition_is_read_the_ways_people_write_it():
    quarter = {"Co": 0.25, "Cr": 0.25, "Fe": 0.25, "Ni": 0.25}
    assert alloys.parse_composition("Co Cr Fe Ni") == quarter
    assert alloys.parse_composition("Co, Cr, Fe, Ni") == quarter
    assert alloys.parse_composition("Co 1 Cr 1 Fe 1 Ni 1") == quarter
    assert alloys.parse_composition("Co25Cr25Fe25Ni25") == quarter
    assert alloys.parse_composition("Ni0.75Al0.25") == {"Ni": 0.75, "Al": 0.25}
    assert alloys.parse_composition("Fe: 2, Mn = 1 P 1") == {"Fe": 0.5, "Mn": 0.25, "P": 0.25}
    for bad in ("Ni", "", "Ni Xx", "Ni Ni", "Ni 0 Al 1", "Ni Al and more"):
        with pytest.raises(AlloyError):
            alloys.parse_composition(bad)
    # fractions become whole atoms that add up, the largest remainders first
    assert alloys.whole_counts(quarter, 32) == {"Co": 8, "Cr": 8, "Fe": 8, "Ni": 8}
    assert sum(alloys.whole_counts({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, 32).values()) == 32
    assert alloys.whole_counts({"Fe": 0.7, "Cr": 0.3}, 10) == {"Fe": 7, "Cr": 3}
    with pytest.raises(AlloyError, match="too few"):
        alloys.whole_counts({"Fe": 0.99, "Cr": 0.01}, 8)


def test_candidates_of_a_high_entropy_alloy_come_back_ranked(nickel):
    """The owner's case: equiatomic CoCrFeNi. The old dialog could only set the
    fraction of the first element."""
    seen = []
    found = alloys.sqs_candidates(
        nickel, alloys.parse_composition("Co Cr Fe Ni"), repeat=(2, 2, 2), cutoffs=(5.0, 3.0),
        count=3, steps=600, seed=4, progress=lambda done, total, text: seen.append((done, total)),
    )  # fmt: skip
    assert len(found) == 3 and seen[0] == (0, 3) and seen[-1] == (3, 3)
    for candidate in found:
        symbols = candidate.atoms.get_chemical_symbols()
        assert len(symbols) == 32 and all(symbols.count(e) == 8 for e in ("Co", "Cr", "Fe", "Ni"))
        assert candidate.report.deviations and candidate.objective is None
    scores = [c.report.score for c in found]
    assert scores == sorted(scores)  # best first, by the measure an SQS is judged by
    # better than a random decoration of the same cell, which is the point of an SQS
    rng = np.random.default_rng(0)
    space = alloys._cluster_space(
        nickel.to_ase(), ("Co", "Cr", "Fe", "Ni"), [0, 1, 2, 3], (5.0, 3.0)
    )
    target = alloys._random_vector(space, {e: 0.25 for e in ("Co", "Cr", "Fe", "Ni")})
    assert target is not None
    from mchammer.calculators.target_vector_calculator import compare_cluster_vectors

    shuffled = []
    for _ in range(20):
        atoms = found[0].atoms.copy()
        atoms.set_chemical_symbols(list(rng.permutation(atoms.get_chemical_symbols())))
        vector = space.get_cluster_vector(atoms)
        shuffled.append(float(compare_cluster_vectors(vector, target, space.as_list)))
    assert scores[0] < min(shuffled)
    # an unequal alloy: the random correlations are not zero, and are matched all the same
    uneven = alloys.sqs_candidates(nickel, {"Ni": 0.75, "Al": 0.25}, repeat=(2, 2, 2),
                                   cutoffs=(5.0,), count=1, steps=600)  # fmt: skip
    assert uneven[0].atoms.get_chemical_symbols().count("Al") == 8
    assert uneven[0].report.pair_range > 2.5  # the first shell, at least, exactly random
    assert "pair correlations are random out to" in uneven[0].report.text()


def test_one_sublattice_can_be_mixed_and_the_rest_left():
    salt = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    found = alloys.sqs_candidates(salt, {"Na": 0.5, "K": 0.5}, repeat=(1, 1, 2),
                                  cutoffs=(6.0,), count=1, steps=300, sublattice="Na")  # fmt: skip
    symbols = found[0].atoms.get_chemical_symbols()
    assert (symbols.count("Cl"), symbols.count("Na"), symbols.count("K")) == (8, 4, 4)
    with pytest.raises(AlloyError, match="no Mg sites"):
        alloys.sqs_candidates(salt, {"Na": 0.5, "K": 0.5}, sublattice="Mg")
    with pytest.raises(AlloyError, match=r"too many|more than"):
        alloys.sqs_candidates(salt, {"Na": 0.5, "K": 0.5}, repeat=(9, 9, 9))


FAKE_MCSQS = '''#!{python}
"""A stand-in for ATAT's mcsqs, for tests: the same files, no search."""
import sys, shutil, glob, random
args = " ".join(sys.argv[1:])
if "-best" in args:
    best = sorted(glob.glob("bestcorr[0-9]*.out"),
                  key=lambda p: float(open(p).read().strip().split("=")[-1]))[0]
    shutil.copy(best, "bestcorr.out")
    shutil.copy(best.replace("corr", "sqs"), "bestsqs.out")
elif "-n" in args:
    from pymatgen.core import Structure
    from pymatgen.io.atat import Mcsqs
    ip = args.split("-ip")[-1].strip() if "-ip" in args else ""
    parent = Structure.from_file("rndstr.in")
    random.seed(int(ip or 0))
    mixed = [i for i, site in enumerate(parent) if not site.is_ordered]
    pool = []
    for element, share in parent[mixed[0]].species.items():
        pool += [element] * round(share * len(mixed))
    random.shuffle(pool)
    species = [site.species for site in parent]
    for i, element in zip(mixed, pool):
        species[i] = element
    made = Structure(parent.lattice, species, parent.frac_coords)
    open(f"bestsqs{{ip}}.out", "w").write(Mcsqs(made).to_str())
    corr = f"2 2.5 0.1 0.0 0.1\\nObjective_function= -0.{{ip or 9}}\\n"
    open(f"bestcorr{{ip}}.out", "w").write(corr)
else:
    open("clusters.out", "w").write("1\\n2.5\\n2\\n0 0 0 0 0\\n0.5 0.5 0 0 0\\n\\n")
'''


@pytest.fixture
def fake_atat(tmp_path):
    if sys.platform == "win32":
        pytest.skip("the stand-in programs are scripts with a shebang line")
    folder = tmp_path / "atat"
    folder.mkdir()
    mcsqs = folder / "mcsqs"
    mcsqs.write_text(FAKE_MCSQS.format(python=sys.executable), encoding="utf-8")
    str2cif = folder / "str2cif"
    str2cif.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(sys.stdin.read())\n")
    for path in (mcsqs, str2cif):
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return folder


def test_atat_is_run_through_pymatgen_and_every_run_is_a_candidate(nickel, fake_atat, tmp_path,
                                                                    monkeypatch):  # fmt: skip
    """With stand-ins for mcsqs and str2cif that write ATAT's files: the real
    programs have not been run by these tests."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert alloys.find_mcsqs() is None and alloys.find_mcsqs(str(fake_atat)) is not None
    with pytest.raises(AlloyError, match="separate program"):
        alloys.sqs_candidates(nickel, {"Co": 0.5, "Ni": 0.5}, engine="mcsqs")
    found = alloys.sqs_candidates(
        nickel, alloys.parse_composition("Co Cr Fe Ni"), repeat=(2, 2, 1), cutoffs=(5.0, 3.0),
        engine="mcsqs", count=3, minutes=0.5, instances=2, atat=str(fake_atat),
        workdir=tmp_path / "run",
    )  # fmt: skip
    assert len(found) == 3  # at least as many runs as candidates asked for
    for candidate in found:
        symbols = candidate.atoms.get_chemical_symbols()
        assert len(symbols) == 16 and all(symbols.count(e) == 4 for e in ("Co", "Cr", "Fe", "Ni"))
        assert candidate.objective is not None and candidate.source.startswith("mcsqs, bestsqs")
        assert candidate.report.deviations  # scored the same way as the built-in ones
    assert [c.report.score for c in found] == sorted(c.report.score for c in found)
    # what a stopped search leaves can be read without ATAT's programs
    left = alloys.collect_mcsqs(tmp_path / "run")
    assert len(left) == 3 and {name for _, _, name in left} == {"bestsqs1", "bestsqs2", "bestsqs3"}


def test_one_add_on_can_be_removed_and_shared_packages_stay(tmp_path, monkeypatch):
    """Asked for by the owner: there was only Remove All."""
    from lumacryst.core import addons

    folder = tmp_path / "addons" / "py"
    monkeypatch.setattr(addons, "folder", lambda: folder)

    def package(name, requires=(), files=("__init__.py", "core.py")):
        module = name.replace("-", "_")
        (folder / module).mkdir(parents=True)
        record = []
        for file in files:
            (folder / module / file).write_text("x = 1\n")
            record.append(f"{module}/{file},,")
        (folder / module / "__pycache__").mkdir()
        (folder / module / "__pycache__" / "core.cpython-312.pyc").write_bytes(b"0")
        info = folder / f"{module}-1.0.dist-info"
        info.mkdir()
        lines = ["Metadata-Version: 2.1", f"Name: {name}", "Version: 1.0"]
        lines += [f"Requires-Dist: {r}" for r in requires]
        (info / "METADATA").write_text("\n".join(lines) + "\n")
        record += [f"{info.name}/METADATA,,", f"{info.name}/RECORD,,"]
        (info / "RECORD").write_text("\n".join(record) + "\n")

    package("mace-torch", ["torch>=2", "e3nn", 'pytest; extra == "dev"'])
    package("chgnet", ["torch>=2", "pymatgen"])  # pymatgen is the app's: not in the folder
    package("torch", ["sympy"])
    package("sympy")
    package("e3nn", ["opt-einsum-fx"])
    package("opt-einsum-fx")
    package("rdkit")

    mace, chgnet, rdkit = (addons.by_key(k) for k in ("mace", "chgnet", "rdkit"))
    assert all(addons.in_folder(a) for a in (mace, chgnet, rdkit))
    assert not addons.in_folder(addons.by_key("phonopy"))  # it came with the app
    removed, kept = addons.remove(mace)
    assert sorted(removed) == ["e3nn", "mace-torch", "opt-einsum-fx"]
    assert kept == ["sympy", "torch"]  # CHGNet still needs them
    left = sorted(p.name for p in folder.iterdir())
    assert left == ["chgnet", "chgnet-1.0.dist-info", "rdkit", "rdkit-1.0.dist-info", "sympy",
                    "sympy-1.0.dist-info", "torch", "torch-1.0.dist-info"]  # fmt: skip
    assert not addons.in_folder(mace) and addons.in_folder(chgnet)
    removed, kept = addons.remove(chgnet)
    assert sorted(removed) == ["chgnet", "sympy", "torch"] and kept == []
    assert sorted(p.name for p in folder.iterdir()) == ["rdkit", "rdkit-1.0.dist-info"]
    assert addons.remove(mace) == ([], [])  # nothing of it is left
