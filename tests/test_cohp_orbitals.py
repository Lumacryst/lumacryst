"""COHP: orbital pairs of a bond and groups of equivalent bonds (J08)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from lumacryst.analysis import cohp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))

E = np.linspace(-10, 5, 601)
SHELLS = {"Na": ("3s",), "Cl": ("3s", "3p_x", "3p_y", "3p_z")}
BONDS = [  # (first, second, length, strength); the third is written back to front
    ("Na1", "Cl2", 2.8200, 1.00),
    ("Na1", "Cl3", 2.8203, 1.10),
    ("Cl4", "Na1", 2.8198, 0.90),
    ("Na1", "Na5", 3.9881, 0.10),
    ("Na1", "Na6", 3.9880, 0.12),
]


def element(site):
    return site.rstrip("0123456789")


def write_resolved(path):
    """A COHPCAR with orbital-resolved entries, as LOBSTER lays one out. Each orbital
    pair is a Gaussian of its own, and a bond's total is the sum of its pairs."""
    de = E[1] - E[0]
    labels, curves = ["Average"], []
    for number, (a, b, length, strength) in enumerate(BONDS, 1):
        parts = []
        for i, left in enumerate(SHELLS[element(a)]):
            for j, right in enumerate(SHELLS[element(b)]):
                centre = -6.0 + 1.5 * (left.startswith("3p") + right.startswith("3p"))
                height = -strength * (0.5 if "p" in left + right else 1.0) * (1 + 0.1 * (i + j))
                parts.append((f"No.{number}:{a}[{left}]->{b}[{right}]({length:.4f})",
                              height * np.exp(-0.5 * ((E - centre) / 0.6) ** 2)))  # fmt: skip
        labels.append(f"No.{number}:{a}->{b}({length:.4f})")
        curves.append(np.sum([c for _l, c in parts], axis=0))
        for label, curve in parts:
            labels.append(label)
            curves.append(curve)
    average = np.mean([curves[k] for k, lab in enumerate(labels[1:]) if "[" not in lab], axis=0)
    columns = []
    for c in [average, *curves]:
        columns += [c, np.cumsum(c) * de]
    lines = [
        "  made-up COHP",
        f"  {len(labels)}  1  {len(E)}  {E[0]:.5f}  {E[-1]:.5f}  2.5",
        *labels,
    ]
    lines += [f"{E[i]:10.5f} " + " ".join(f"{c[i]:.9f}" for c in columns) for i in range(len(E))]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def resolved(tmp_path):
    return cohp.read(write_resolved(tmp_path / "COHPCAR.lobster"))


def test_orbital_pairs_add_up_to_the_bond(resolved):
    assert len(resolved.bonds) == 5 and "orbital-resolved" in resolved.notes[0]
    first = resolved.bonds[0]
    assert [p.orbitals for p in first.parts] == ["3s–3s", "3s–3p_x", "3s–3p_y", "3s–3p_z"]
    assert first.parts[1].name == "Na1–Cl2 3s–3p_x"
    for bond in resolved.bonds:
        assert np.sum([p.values for p in bond.parts], axis=0) == pytest.approx(
            bond.values, abs=1e-7
        )
        shells = bond.by_shell()
        assert np.sum([p.values for p in shells], axis=0) == pytest.approx(bond.values, abs=1e-7)
    assert [p.orbitals for p in first.by_shell()] == ["3s–3s", "3s–3p"]
    # by shell, 3s–3p is the three orientations together
    p = first.by_shell()[1]
    assert p.values == pytest.approx(np.sum([q.values for q in first.parts[1:]], axis=0))


def test_equivalent_bonds_become_one_row(resolved):
    groups = resolved.groups()
    assert [(g.count, g.atoms) for g in groups] == [(3, ("Na", "Cl")), (2, ("Na", "Na"))]
    salt = groups[0]
    assert salt.name == "3 × Na–Cl" and salt.length == pytest.approx(2.8200, abs=2e-4)
    members = resolved.bonds[:3]
    assert salt.values == pytest.approx(np.mean([b.values for b in members], axis=0))
    assert resolved.at_fermi(salt) == pytest.approx(
        np.mean([resolved.at_fermi(b) for b in members])
    )
    # the bond written Cl→Na is read the same way round as the others
    assert sorted(p.orbitals for p in salt.parts) == ["3s–3p", "3s–3s"]
    assert np.sum([p.values for p in salt.parts], axis=0) == pytest.approx(salt.values, abs=1e-7)
    # and Na–Na has one 3s–3s part
    assert [p.orbitals for p in groups[1].parts] == ["3s–3s"]
    assert len(resolved.groups(tolerance=1e-5)) == 5  # too strict: nothing is equivalent
    strongest = resolved.table(groups)[0][0]
    assert strongest is salt


def test_a_file_without_orbital_entries_still_groups(tmp_path):
    from dft_post import write_cohpcar

    write_cohpcar(tmp_path / "COHPCAR.lobster", 2)
    c = cohp.read(tmp_path / "COHPCAR.lobster")
    assert not c.notes and not c.bonds[0].parts and c.bonds[0].by_shell() == []
    assert [g.count for g in c.groups()] == [1, 1]
    assert cohp.element_of("Fe12") == "Fe" and cohp.element_of("O") == "O"


@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_cohp_window_groups_and_splits(window, tmp_path):
    w = window.show_cohp()
    assert w.open(write_resolved(tmp_path / "COHPCAR.lobster")) is not None
    assert w.list.count() == 2 and w.list.item(0).text().startswith("3 × Na–Cl")
    assert "5 bonds in 2 groups" in w.summary.toPlainText()
    w.split.setCurrentIndex(1)  # by shell
    assert [p.orbitals for p in w.parts()] == ["3s–3s", "3s–3p"]
    assert "3 × Na–Cl by shell" in w.summary.toPlainText()
    w.split.setCurrentIndex(2)  # a group has no common p_x: still by shell
    assert len(w.parts()) == 2
    w.grouped.setChecked(False)
    assert w.list.count() == 5 and w.list.item(0).text().startswith("2: Na1–Cl3")
    assert [p.orbitals for p in w.parts()] == ["3s–3s", "3s–3p_x", "3s–3p_y", "3s–3p_z"]
    w.split.setCurrentIndex(0)
    assert w.parts() == [] and w.export_data(tmp_path / "out.csv") is not None
    w.grouped.setChecked(True)
    w.close()
