"""Validation of learning from a table (R45), on data whose answer is known.

1. **Alloy descriptors** of NbMoTaW: mixing entropy R ln 4, VEC 5.5, and δ and Δχ
   against the values worked out by hand from the tabulated metallic radii and
   Pauling electronegativities (δ is 2.31 % in Senkov et al., Intermetallics 19,
   698 (2011)).
2. **Reading a table**: compositions, categories (BCC is not boron-carbon) and
   sample names are told apart; missing values do not stop a model.
3. **A straight line**: y = 3 x1 − 2 x2 + noise 0.1 is found by the linear model
   (R² above 0.99, error near the noise), and its uncertainty is honest: about 95 %
   of new points fall within two standard deviations.
4. **Friedman's function** (Friedman, Ann. Stat. 19, 1 (1991)): ten features, five
   of which matter, one through sin(π x1 x2). Forest, boosting, Gaussian process and
   networks beat the straight line, and permutation importance puts the five that
   matter above the five that do not.
5. **Classes**: two overlapping Gaussian clouds whose best possible accuracy is
   known (Φ(d/2)); the models come within 0.05 of it and none above it by more
   than the noise.
6. **Leakage**: repeated measurements of the same 40 alloys. Folds that split an
   alloy's repeats score a nearest-neighbour model high; folds that keep them
   together (groups) show it predicts nothing, which is the truth.
7. **New rows**: a point far outside the training data is flagged, one inside is
   not; a Gaussian process is less sure away from its data than at it.
8. **Saving**: a model saved and loaded predicts the same numbers.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from lumacryst.analysis import learning as ml

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def descriptors() -> bool:
    f = ml.composition_features(pd.Series(["NbMoTaW", "Nb0.25Mo0.25Ta0.25W0.25", "W"]))
    ok = check("ΔS_mix of NbMoTaW", f"R ln 4 = {ml.R_GAS * math.log(4):.4f} J/mol/K",
               f"{f.dS_mix[0]:.4f}", abs(f.dS_mix[0] - ml.R_GAS * math.log(4)) < 1e-9)  # fmt: skip
    ok &= check("same alloy written two ways", "same features", "", np.allclose(
        f.iloc[0].to_numpy(float), f.iloc[1].to_numpy(float), equal_nan=True))  # fmt: skip
    ok &= check("VEC of NbMoTaW", "(5 + 6 + 5 + 6)/4 = 5.5", f"{f.VEC[0]:.4f}",
                abs(f.VEC[0] - 5.5) < 1e-12)  # fmt: skip
    from pymatgen.core import Element

    r = np.array([float(Element(e).metallic_radius) for e in ("Nb", "Mo", "Ta", "W")])
    delta = 100 * math.sqrt(np.mean((1 - r / r.mean()) ** 2))
    ok &= check("δ of NbMoTaW", f"{delta:.3f} % by hand (2.31 % Senkov 2011)",
                f"{f.delta[0]:.3f} %", abs(f.delta[0] - delta) < 1e-9
                and abs(f.delta[0] - 2.31) < 0.15)  # fmt: skip
    chi = np.array([1.6, 2.16, 1.5, 2.36])  # Pauling
    d_chi = math.sqrt(np.mean((chi - chi.mean()) ** 2))
    ok &= check("Δχ of NbMoTaW", f"{d_chi:.4f} from Pauling values", f"{f.d_chi[0]:.4f}",
                abs(f.d_chi[0] - d_chi) < 1e-9)  # fmt: skip
    ok &= check("pure W", "ΔS 0, δ 0", f"{f.dS_mix[2]:.2g}, {f.delta[2]:.2g}",
                abs(f.dS_mix[2]) < 1e-12 and abs(f.delta[2]) < 1e-12)  # fmt: skip
    return ok


def table() -> bool:
    rng = np.random.default_rng(0)
    n = 40
    frame = pd.DataFrame(
        {
            "sample": [f"S{i:03d}" for i in range(n)],
            "alloy": [f"Nb{a:.2f}Mo{1 - a:.2f}" for a in rng.uniform(0.1, 0.9, n)],
            "phase": rng.choice(["BCC", "FCC", "BCC+Laves"], n),
            "T (K)": rng.uniform(600, 1200, n),
            "rate": rng.normal(size=n),
        }
    )
    frame.loc[3, "T (K)"] = np.nan
    kinds = ml.column_kinds(frame)
    want = {"sample": ml.IGNORE, "alloy": ml.COMPOSITION, "phase": ml.CATEGORY,
            "T (K)": ml.NUMBER, "rate": ml.NUMBER}  # fmt: skip
    ok = check("column kinds", "names / composition / category / numbers",
               ", ".join(kinds[c] for c in want), kinds == want)  # fmt: skip
    design = ml.Design.guess(frame, "rate")
    cmp = ml.compare(frame, design, ["linear", "forest"], folds=4)
    ok &= check("a missing value and a category", "models run", "; ".join(
        r.error or "ran" for r in cmp.results), all(not r.error for r in cmp.results))  # fmt: skip
    return ok


def line() -> bool:
    rng = np.random.default_rng(1)
    n = 200
    x = rng.uniform(-1, 1, (n, 3))
    frame = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2],
                          "y": 3 * x[:, 0] - 2 * x[:, 1] + rng.normal(0, 0.1, n)})  # fmt: skip
    design = ml.Design.guess(frame, "y")
    cmp = ml.compare(frame, design, ["linear"], folds=5)
    r2, rmse = cmp.results[0].scores["R²"][0], cmp.results[0].scores["RMSE"][0]
    ok = check("straight line, linear model", "R² > 0.99, RMSE ≈ 0.1",
               f"R² {r2:.4f}, RMSE {rmse:.3f}", r2 > 0.99 and 0.08 < rmse < 0.13)  # fmt: skip
    model = ml.fit(frame, design, "linear")
    xt = rng.uniform(-1, 1, (2000, 3))
    new = pd.DataFrame({"x1": xt[:, 0], "x2": xt[:, 1], "x3": xt[:, 2]})
    truth = 3 * xt[:, 0] - 2 * xt[:, 1] + rng.normal(0, 0.1, 2000)
    p = model.predict(new)
    inside = np.mean(np.abs(p["y"] - truth) < 2 * p["±"])
    ok &= check("uncertainty of the linear model", "≈ 95 % within 2 std",
                f"{100 * inside:.1f} %", 0.92 < inside < 0.98)  # fmt: skip
    return ok


def friedman() -> bool:
    from sklearn.datasets import make_friedman1

    X, y = make_friedman1(n_samples=400, n_features=10, noise=1.0, random_state=0)
    frame = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(10)]).assign(y=y)
    design = ml.Design.guess(frame, "y")
    cmp = ml.compare(frame, design, ["linear", "forest", "boosting", "gp", "network"], folds=5)
    score = {r.key: r.scores["R²"][0] for r in cmp.results}
    ok = check("Friedman #1: nonlinear models beat the line", "line ≈ 0.7, others higher",
               ", ".join(f"{k} {v:.3f}" for k, v in score.items()),
               all(score[k] > score["linear"] + 0.05 for k in ("forest", "boosting", "gp",
                                                               "network")))  # fmt: skip
    ok &= check("Friedman #1: Gaussian process", "R² > 0.9 (noise 1, spread of y 5)",
                f"{score['gp']:.3f}", score["gp"] > 0.9)  # fmt: skip
    ex = ml.explain(cmp, "boosting", shuffles=3)
    top = {name for name, _, _ in ex.ranked(5)}
    ok &= check("importance finds the five features that matter", "x1 … x5",
                ", ".join(sorted(top)), top == {f"x{i}" for i in range(1, 6)})  # fmt: skip
    noise = max(v for name, v, _ in ex.ranked() if name not in top)
    ok &= check("importance of the five that do not", "≈ 0", f"largest {noise:.4f}",
                abs(noise) < 0.02)  # fmt: skip
    model = ml.fit(frame, design, "boosting")
    grid, pd4 = model.partial_dependence("x4", 11)
    slope = np.polyfit(grid, pd4, 1)[0]
    ok &= check("partial dependence on x4", "slope 10 (y has 10 x4)", f"{slope:.2f}",
                8.0 < slope < 11.0)  # fmt: skip
    return ok


def classes() -> bool:
    from scipy.stats import norm

    rng = np.random.default_rng(2)
    n, d = 600, 1.5
    label = rng.integers(0, 2, n)
    x = rng.normal(0, 1, (n, 2))
    x[:, 0] += d * label
    frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "phase": np.where(label, "BCC", "FCC")})
    design = ml.Design.guess(frame, "phase")
    best = norm.cdf(d / 2)
    cmp = ml.compare(frame, design, ["linear", "forest", "gp", "network"], folds=5)
    acc = {r.key: r.scores["accuracy"][0] for r in cmp.results}
    ok = check("task found", "classification", design.task, design.task == ml.CLASSIFICATION)
    ok &= check("two clouds: best possible accuracy", f"{best:.3f}",
                ", ".join(f"{k} {v:.3f}" for k, v in acc.items()),
                all(best - 0.06 < v < best + 0.04 for v in acc.values()))  # fmt: skip
    return ok


def leakage() -> bool:
    rng = np.random.default_rng(3)
    alloys = [f"Nb{a:.3f}Ta{1 - a:.3f}" for a in rng.uniform(0.1, 0.9, 40)]
    true = rng.normal(0, 1, 40)  # each alloy's value: not decided by its composition
    frame = pd.DataFrame([{"alloy": alloys[i], "rate": true[i] + rng.normal(0, 0.05)}
                          for i in range(40) for _ in range(4)])  # fmt: skip
    design = ml.Design.guess(frame, "rate")
    split = ml.compare(frame, design, ["neighbours"], folds=5).results[0].scores["R²"][0]
    design.groups = "alloy"
    kept = ml.compare(frame, design, ["neighbours"], folds=5).results[0].scores["R²"][0]
    return check("repeats of one alloy in training and test", "random folds look good, "
                 "groups show R² ≤ 0", f"random {split:.2f}, by alloy {kept:.2f}",
                 split > 0.9 and kept < 0.1)  # fmt: skip


def new_rows() -> bool:
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, (80, 2))
    frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "y": np.sin(3 * x[:, 0]) + x[:, 1]})
    design = ml.Design.guess(frame, "y")
    model = ml.fit(frame, design, "gp")
    p = model.predict(pd.DataFrame({"a": [0.5, 4.0], "b": [0.5, 4.0]}))
    flags = p["far from the training data"].tolist()
    ok = check("a row far outside the data", "flagged; one inside is not",
               f"{flags}, outside: {p['outside the training range'].tolist()[1]!r}",
               flags == [False, True] and "a" in p["outside the training range"][1])  # fmt: skip
    ok &= check("Gaussian process away from its data", "less sure",
                f"± {p['±'][0]:.3f} inside, {p['±'][1]:.3f} outside",
                p["±"][1] > 5 * p["±"][0])  # fmt: skip
    alloys = pd.DataFrame({"alloy": [f"Cu{a:.2f}Ni{1 - a:.2f}" for a in x[:, 0]],
                           "y": x[:, 0] ** 2})  # fmt: skip
    m2 = ml.fit(alloys, ml.Design.guess(alloys, "y"), "forest")
    p2 = m2.predict(pd.DataFrame({"alloy": ["Cu0.5Ni0.5", "Cu0.5Fe0.5"]}))
    far, why = p2["far from the training data"].tolist(), p2["outside the training range"][1]
    ok &= check("an element the model never saw", "Fe in CuFe flagged, CuNi not",
                f"{far}, {why!r}", far == [False, True] and "x_Fe" in why)  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        path = model.save(Path(tmp) / "m.lcmodel")
        again = ml.load(path).predict(pd.DataFrame({"a": [0.3], "b": [0.7]}))
        first = model.predict(pd.DataFrame({"a": [0.3], "b": [0.7]}))
    ok &= check("saved and loaded", "same prediction", f"{again['y'][0]:.6f}",
                abs(again["y"][0] - first["y"][0]) < 1e-12)  # fmt: skip
    return ok


def main() -> int:
    ok = descriptors() & table() & line() & friedman() & classes() & leakage() & new_rows()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<40}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
