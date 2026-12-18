"""Learn from Data (R45): the headless parts quickly, and the window end to end.
The numbers themselves are checked against known answers in validation/learning.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lumacryst.analysis import learning as ml


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


@pytest.fixture
def alloys():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.05, 0.95, 60)
    return pd.DataFrame(
        {
            "sample": [f"S{i:03d}" for i in range(60)],
            "alloy": [f"Nb{x:.3f}Ta{1 - x:.3f}" for x in a],
            "phase": np.where(a > 0.5, "BCC", "BCC+Laves"),
            "rate": 2.0 * a + rng.normal(0, 0.02, 60),
        }
    )


def test_reading_and_kinds(tmp_path, alloys):
    for name, write in (("t.csv", lambda p: alloys.to_csv(p, index=False)),
                        ("t.xlsx", lambda p: alloys.to_excel(p, index=False)),
                        ("t.tsv", lambda p: alloys.to_csv(p, sep="\t", index=False))):  # fmt: skip
        path = tmp_path / name
        write(path)
        frame = ml.read_table(path)
        assert list(frame.columns) == list(alloys.columns)
        assert ml.column_kinds(frame) == {"sample": "ignore", "alloy": "composition",
                                          "phase": "category", "rate": "number"}  # fmt: skip
    (tmp_path / "bad.csv").write_text("value\n1\n")
    with pytest.raises(ml.LearningError):
        ml.read_table(tmp_path / "bad.csv")


def test_tasks_and_errors(alloys):
    assert ml.task_for(alloys, "rate") == ml.REGRESSION
    assert ml.task_for(alloys, "phase") == ml.CLASSIFICATION
    design = ml.Design.guess(alloys, "rate")
    assert "sample" not in design.kinds and "rate" not in design.kinds
    with pytest.raises(ml.LearningError, match="at least 8"):
        ml.Design.guess(alloys.head(5), "rate").rows(alloys.head(5))
    design.log_target = True
    shifted = alloys.assign(rate=alloys.rate - 5)
    with pytest.raises(ml.LearningError, match="above 0"):
        design.rows(shifted)


def test_compare_explain_fit_predict(alloys, tmp_path):
    design = ml.Design.guess(alloys, "rate")
    seen = []
    c = ml.compare(alloys, design, ["linear", "forest"], folds=3,
                   progress=lambda d, t, s: seen.append((d, t)))  # fmt: skip
    assert seen[-1][0] == seen[-1][1] == 6
    assert c.best().key == "linear" and c.best().scores["R²"][0] > 0.95
    assert "knowing nothing" in c.summary()
    ex = ml.explain(c, "linear", shuffles=2)
    assert ex.ranked(1)[0][0] in ("x_Nb", "x_Ta")  # the composition decides the rate
    model = ml.fit(alloys, design, "linear")
    out = model.predict(pd.DataFrame({"alloy": ["Nb0.5Ta0.5", "Nb0.5W0.5"],
                                      "phase": ["BCC", "BCC"]}))  # fmt: skip
    assert out["rate"][0] == pytest.approx(1.0, abs=0.05)
    assert out["far from the training data"].tolist() == [False, True]
    assert ml.load(model.save(tmp_path / "m.lcmodel")).predict(alloys.head(3))[
        "rate"
    ].tolist() == pytest.approx(model.predict(alloys.head(3))["rate"])
    (tmp_path / "other.lcmodel").write_bytes(b"\x80\x04N.")  # a pickle of None
    with pytest.raises(ml.LearningError):
        ml.load(tmp_path / "other.lcmodel")


def test_stop_keeps_what_is_done(alloys):
    design = ml.Design.guess(alloys, "rate")
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3

    c = ml.compare(alloys, design, ["linear", "forest"], folds=3, stop=stop)
    assert [r.key for r in c.results] == ["linear"]


def test_classification_and_failure_of_one_model(alloys):
    design = ml.Design.guess(alloys, "phase")
    design.kinds = {"alloy": "composition"}
    c = ml.compare(alloys, design, ["linear", "neighbours"], folds=3)
    assert all(r.scores["accuracy"][0] > 0.8 for r in c.results)
    bad = design.__class__(**{**design.__dict__, "kinds": {"alloy": "composition"}})
    original = ml._estimator

    def broken(key, *a):
        if key == "neighbours":
            raise RuntimeError("no")
        return original(key, *a)

    ml._estimator = broken
    try:
        c = ml.compare(alloys, bad, ["neighbours", "linear"], folds=3)
    finally:
        ml._estimator = original
    assert c.results[0].error == "no" and not c.results[1].error


def test_window(window, tmp_path):
    lw = window.show_learning()
    assert lw.open_example()
    lw.target.setCurrentIndex(1)
    lw.set_kind("lattice constant (Å)", "ignore")
    lw.choose_models(["linear", "boosting"])
    lw.folds.setValue(3)
    lw.compare()
    lw.wait()
    assert lw.comparison is not None and lw.shown.count() == 2
    assert lw.comparison.best().scores["R²"][0] > 0.8
    lw.explain()
    lw.wait()
    assert lw.explanation is not None and lw.dependence_feature.count() > 0
    grid, values = lw.partial_dependence()
    assert len(grid) == len(values) == 30
    lw.typed_rows.setPlainText("alloy\nCu0.5Ni0.5\nNbMoTaW\n")
    shown = lw.predict_typed()
    assert shown["far from the training data"].tolist() == [False, True]
    assert lw.save_predictions(tmp_path / "p.csv").is_file()
    saved = lw.save_model(tmp_path / "m.lcmodel")
    lw.open_model(saved)
    assert lw.predict_model.currentData() == "loaded"
    assert lw.typed_rows.toPlainText().strip() == "alloy"
    assert lw.predict_typed() is None  # a header and no rows: asked for rows
    lw.typed_rows.appendPlainText("Cu0.3Ni0.7")
    assert lw.predict_typed() is not None
    lw.close()
