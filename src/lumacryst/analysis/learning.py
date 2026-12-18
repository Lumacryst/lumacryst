"""Learning from a table of data (R45): the user's own measurements or computed
results, one row per sample, with a column to predict.

What it does, in the order a user meets it:

* **Reads** CSV, TSV, whitespace-separated text, Excel and JSON tables
  (:func:`read_table`) and says what each column looks like (:func:`column_kinds`):
  numbers, categories, or **compositions** such as ``Nb0.25Mo0.25Ta0.25W0.25``.
* **Turns compositions into numbers** (:func:`composition_features`): element
  fractions; fraction-weighted mean, spread, smallest and largest of element
  properties (Z, mass, Pauling electronegativity, metallic radius, valence
  electrons, melting point, density); and the descriptors used for concentrated
  alloys: mixing entropy, atomic size mismatch δ, electronegativity difference
  Δχ and valence electron concentration (Yang and Zhang, Mater. Chem. Phys. 132,
  233 (2012); Guo et al., J. Appl. Phys. 109, 103505 (2011)).
* **Prepares** the rest: missing numbers filled with the column's median,
  categories one-hot encoded, everything scaled; done inside each training fold,
  so nothing about the test rows leaks into the model.
* **Compares models** by cross-validation (:func:`compare`): linear (Bayesian
  ridge or logistic), random forest, gradient boosting, Gaussian process, a small
  ensemble of neural networks, k nearest neighbours and support vectors; for
  regression or classification, with groups kept together when a column names
  them (the same alloy measured several times must not sit in both training and
  test). Every score is out of fold, with its spread over folds, beside the score
  of a model that knows nothing (the mean, or the commonest class).
* **Explains** a model (:func:`explain`): permutation importance measured on the
  held-out folds, which features move together (so their importance is shared),
  and partial dependence of the prediction on one feature.
* **Predicts** new rows (:func:`fit`, :class:`Model.predict`) with an uncertainty
  where the model has one (forest, Gaussian process, network ensemble, Bayesian
  ridge, neighbours) and a flag for rows unlike anything it was trained on.

Built on scikit-learn (BSD-3). No network, no GPU. Headless.
"""

from __future__ import annotations

import math
import pickle
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

R_GAS = 8.314462618  # J/(mol K)

NUMBER, CATEGORY, COMPOSITION, IGNORE = "number", "category", "composition", "ignore"
KINDS = (NUMBER, CATEGORY, COMPOSITION, IGNORE)
REGRESSION, CLASSIFICATION = "regression", "classification"

#: Element properties averaged over a composition: key -> (label, unit).
PROPERTIES = {
    "Z": ("atomic number", ""),
    "mass": ("atomic mass", "u"),
    "chi": ("Pauling electronegativity", ""),
    "radius": ("metallic radius", "Å"),
    "vec": ("valence electrons", ""),
    "tm": ("melting point", "K"),
    "density": ("density", "g/cm³"),
}
#: Groups of composition features a user can ask for.
COMPOSITION_SETS = ("fractions", "statistics", "alloy")


class LearningError(ValueError):
    """Something about the table or the request that a user can fix."""


# ------------------------------------------------------------------ reading tables
def read_table(path: str | Path):
    """A pandas DataFrame from a CSV, TSV, text, Excel or JSON file."""
    import pandas as pd

    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix in (".xlsx", ".xlsm", ".xls"):
            frame = pd.read_excel(path)
        elif suffix == ".json":
            frame = pd.read_json(path)
        else:
            # the usual separators in turn (pandas' sniffer once split "value" at its v)
            order = [",", ";", "\t", r"\s+"]
            if suffix == ".tsv":
                order = ["\t", ","]
            elif suffix in (".txt", ".dat"):
                order = [r"\s+", ",", ";", "\t"]
            frame = None
            for sep in order:
                frame = pd.read_csv(path, sep=sep, comment="#" if sep == r"\s+" else None,
                                    engine="python" if sep == r"\s+" else "c")  # fmt: skip
                if len(frame.columns) > 1:
                    break
    except ImportError as error:  # read_excel without openpyxl
        raise LearningError(f"Reading {path.name} needs {error.name}: {error}") from error
    except (ValueError, OSError, UnicodeDecodeError) as error:
        raise LearningError(f"Could not read {path.name}: {error}") from error
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty or len(frame.columns) < 2:
        raise LearningError(f"{path.name} needs at least two columns and one row.")
    return frame


def _composition(text):
    from pymatgen.core import Composition

    if not isinstance(text, str) or not text.strip():
        return None
    try:
        comp = Composition(text.replace(" ", ""))
    except Exception:
        return None
    return comp if comp.num_atoms > 0 else None


def _looks_like_composition(name: str, values) -> bool:
    texts = [v for v in values if isinstance(v, str) and v.strip()]
    if not texts:
        return False
    hinted = any(w in name.lower() for w in ("comp", "formula", "alloy", "material"))
    comps = [_composition(t) for t in texts]
    parsed = [t for t, c in zip(texts, comps, strict=True) if c is not None]
    if len(parsed) < 0.9 * len(texts):
        return False
    # labels such as S001 read as sulfur: a column of different one-element
    # "compositions" is a column of names
    if all(len(c.elements) == 1 for c in comps if c) and len(set(texts)) > 3 and not hinted:
        return False
    # "BCC" parses as B C2: a composition must show a digit or a two-letter element
    import re

    real = sum(bool(re.search(r"\d|[A-Z][a-z]", t)) for t in parsed)
    return hinted or real >= 0.8 * len(parsed)


def column_kinds(frame) -> dict[str, str]:
    """What each column looks like: number, category or composition. A column whose
    values are all different strings (sample names) is ignored."""
    import pandas as pd

    kinds = {}
    for name in frame.columns:
        col = frame[name]
        if pd.api.types.is_numeric_dtype(col):
            kinds[name] = NUMBER
            continue
        values = col.dropna().tolist()
        numeric = pd.to_numeric(col, errors="coerce")
        named = name.lower().strip() in ("id", "name", "sample", "label", "index") or any(
            w in name.lower() for w in ("sample", " id", "_id", "name"))  # fmt: skip
        if values and numeric.notna().sum() >= 0.9 * len(values):
            kinds[name] = NUMBER
        elif named and len(set(values)) == len(values):
            kinds[name] = IGNORE  # a label per row (sample names)
        elif _looks_like_composition(name, values):
            kinds[name] = COMPOSITION
        elif values and len(set(values)) == len(values) and len(values) > 10:
            kinds[name] = IGNORE  # a label per row (sample names)
        else:
            kinds[name] = CATEGORY
    return kinds


def task_for(frame, target: str) -> str:
    """Regression for a numeric target with many values, otherwise classification."""
    import pandas as pd

    col = frame[target].dropna()
    numeric = pd.to_numeric(col, errors="coerce")
    if numeric.notna().all() and numeric.nunique() > max(10, 0.05 * len(col)):
        return REGRESSION
    if numeric.notna().all() and numeric.nunique() > 20:
        return REGRESSION
    return CLASSIFICATION


# -------------------------------------------------------------- composition features
def _element_table(symbols):
    """Element properties for the symbols, from pymatgen's element data."""
    from pymatgen.core import Element

    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return math.nan

    import warnings

    table = {}
    for symbol in symbols:
        el = Element(symbol)
        with warnings.catch_warnings():  # "No data available for metallic_radius"
            warnings.simplefilter("ignore", UserWarning)
            table[symbol] = _properties(el, number)
    return table


def _properties(el, number) -> dict[str, float]:
    group = el.group
    return {
        "Z": float(el.Z),
        "mass": number(el.atomic_mass),
        "chi": number(el.X),
        "radius": number(el.metallic_radius)
        if number(el.metallic_radius) > 0
        else number(el.atomic_radius),
        # valence electrons as used for VEC: the group for s and d blocks, group
        # minus 10 for the p block (Al 3, Si 4); f block counted as 3
        "vec": float(group if group <= 12 else group - 10) if group else 3.0,
        "tm": number(el.melting_point),
        "density": number(el.density_of_solid) / 1000.0
        if number(el.density_of_solid) > 0
        else math.nan,  # kg/m³ -> g/cm³
    }


def composition_features(values, sets: Sequence[str] = COMPOSITION_SETS, prefix: str = ""):
    """A DataFrame of numbers describing each composition in ``values``.

    ``sets``: ``fractions`` (x_El per element that occurs anywhere), ``statistics``
    (mean, spread, min, max of each element property, fraction weighted) and
    ``alloy`` (ΔS_mix in J/mol/K, δ in %, Δχ, VEC). A composition that cannot be
    read gives a row of NaN, which the model fills like any missing value.
    """
    import pandas as pd

    comps = [_composition(v) for v in values]
    symbols = sorted({e.symbol for c in comps if c for e in c.elements},
                     key=lambda s: _element_table([s])[s]["Z"])  # fmt: skip
    table = _element_table(symbols)
    rows = []
    for comp in comps:
        row: dict[str, float] = {}
        if comp is None:
            rows.append(row)
            continue
        frac = comp.fractional_composition
        els = [e.symbol for e in frac.elements]
        c = np.array([frac[e] for e in els], float)
        if "fractions" in sets:
            for s in symbols:
                row[f"x_{s}"] = float(frac[s]) if s in els else 0.0
        props = {k: np.array([table[e][k] for e in els]) for k in PROPERTIES}
        if "statistics" in sets:
            for k, v in props.items():
                ok = np.isfinite(v)
                if not ok.any():
                    continue
                w = c[ok] / c[ok].sum()
                mean = float(w @ v[ok])
                row[f"mean_{k}"] = mean
                row[f"spread_{k}"] = float(np.sqrt(w @ (v[ok] - mean) ** 2))
                row[f"min_{k}"] = float(v[ok].min())
                row[f"max_{k}"] = float(v[ok].max())
        if "alloy" in sets:
            row["dS_mix"] = float(-R_GAS * np.sum(c * np.log(c)))
            r = props["radius"]
            if np.isfinite(r).all():
                rbar = float(c @ r)
                row["delta"] = float(100 * np.sqrt(c @ (1 - r / rbar) ** 2))
            chi = props["chi"]
            if np.isfinite(chi).all():
                row["d_chi"] = float(np.sqrt(c @ (chi - c @ chi) ** 2))
            row["VEC"] = float(c @ props["vec"])
            row["n_elements"] = float(len(els))
        rows.append(row)
    out = pd.DataFrame(rows, index=getattr(values, "index", None))
    if prefix:
        out.columns = [f"{prefix}{c}" for c in out.columns]
    return out


# ------------------------------------------------------------------ the design matrix
@dataclass
class Design:
    """Which columns feed the model, and how."""

    target: str
    kinds: dict[str, str]  # feature column -> kind (no target, no ignored)
    task: str = REGRESSION
    groups: str | None = None  # a column whose rows stay together in cross-validation
    # element statistics add 28 features that mostly repeat the fractions; asked for
    composition_sets: tuple[str, ...] = ("fractions", "alloy")
    log_target: bool = False

    @classmethod
    def guess(cls, frame, target: str, **kw) -> Design:
        kinds = {c: k for c, k in column_kinds(frame).items() if c != target and k != IGNORE}
        if target not in frame.columns:
            raise LearningError(f"There is no column {target!r}.")
        return cls(target=target, kinds=kinds, task=kw.pop("task", None) or
                   task_for(frame, target), **kw)  # fmt: skip

    def features(self, frame):
        """The table of numbers and categories the pipeline sees, one row per sample:
        compositions expanded into their features, other columns as they are."""
        import pandas as pd

        parts = []
        for name, kind in self.kinds.items():
            if name not in frame.columns:
                raise LearningError(f"The rows have no column {name!r}; the model reads "
                                    f"{', '.join(self.kinds)}.")  # fmt: skip
            if kind == COMPOSITION:
                prefix = (
                    "" if sum(k == COMPOSITION for k in self.kinds.values()) == 1 else f"{name}:"
                )
                parts.append(composition_features(frame[name], self.composition_sets, prefix))
            elif kind == NUMBER:
                parts.append(pd.to_numeric(frame[name], errors="coerce").rename(name).to_frame())
            elif kind == CATEGORY:
                parts.append(frame[name].astype("string").rename(name).to_frame())
        if not parts:
            raise LearningError("Choose at least one column to learn from.")
        X = pd.concat(parts, axis=1)
        X.index = frame.index
        empty = [c for c in X.columns if X[c].isna().all()]
        return X.drop(columns=empty)

    def rows(self, frame):
        """Feature table and target, for the rows whose target is known."""
        import pandas as pd

        y = frame[self.target]
        if self.task == REGRESSION:
            y = pd.to_numeric(y, errors="coerce")
        keep = y.notna()
        if keep.sum() < 8:
            raise LearningError(f"Only {int(keep.sum())} rows have a value of "
                                f"{self.target!r}: at least 8 are needed.")  # fmt: skip
        X = self.features(frame.loc[keep])
        y = y.loc[keep]
        if self.task == CLASSIFICATION:
            y = y.astype(str)
            counts = y.value_counts()
            if len(counts) < 2:
                raise LearningError(f"{self.target!r} has only one class.")
        elif self.log_target:
            if (y <= 0).any():
                raise LearningError("A logarithm of the target needs every value above 0.")
            y = np.log10(y)
        groups = frame.loc[keep, self.groups].astype(str) if self.groups else None
        return X, y, groups


# ---------------------------------------------------------------------- the models
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin  # noqa: E402


class _Networks(BaseEstimator):
    """Five small neural networks with different starting weights; their mean is
    the prediction and their spread an uncertainty."""

    classify = False

    def __init__(self, members: int = 5, hidden=(64, 64), seed: int = 0):
        self.members, self.hidden, self.seed = members, hidden, seed

    def fit(self, X, y):
        import warnings

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        early = len(y) >= 60
        kind = MLPClassifier if self.classify else MLPRegressor
        self.nets_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for k in range(self.members):
                net = kind(hidden_layer_sizes=self.hidden, alpha=1e-3, max_iter=3000,
                           early_stopping=early, random_state=self.seed + k)  # fmt: skip
                self.nets_.append(net.fit(X, y))
        if self.classify:
            self.classes_ = self.nets_[0].classes_
        return self


class NetworkRegressor(RegressorMixin, _Networks):
    def predict(self, X):
        return np.mean([n.predict(X) for n in self.nets_], axis=0)

    def predict_std(self, X):
        return np.std([n.predict(X) for n in self.nets_], axis=0)


class NetworkClassifier(ClassifierMixin, _Networks):
    classify = True

    def predict_proba(self, X):
        return np.mean([n.predict_proba(X) for n in self.nets_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


@dataclass(frozen=True)
class ModelKind:
    key: str
    title: str
    tasks: tuple[str, ...]
    note: str
    uncertainty: bool = False


MODELS = {
    m.key: m
    for m in (
        ModelKind(
            "linear",
            "Linear",
            (REGRESSION, CLASSIFICATION),
            "Bayesian ridge (regression) or logistic regression: the baseline any "
            "other model has to beat; a straight line in every feature",
            True,
        ),
        ModelKind(
            "forest",
            "Random forest",
            (REGRESSION, CLASSIFICATION),
            "300 decision trees on resampled rows; robust with few rows and many "
            "features; uncertainty from the spread of the trees",
            True,
        ),
        ModelKind(
            "boosting",
            "Gradient boosting",
            (REGRESSION, CLASSIFICATION),
            "Shallow trees added one after another, each correcting the last; "
            "often the most accurate on tables of a few hundred rows or more",
        ),
        ModelKind(
            "gp",
            "Gaussian process",
            (REGRESSION, CLASSIFICATION),
            "A smooth function with a length scale per feature; good with tens of "
            "rows, slow above a few thousand; uncertainty from the model",
            True,
        ),
        ModelKind(
            "network",
            "Neural network",
            (REGRESSION, CLASSIFICATION),
            "Five networks of two hidden layers (64 units) from different starting "
            "weights; uncertainty from their spread; wants hundreds of rows",
            True,
        ),
        ModelKind(
            "neighbours",
            "Nearest neighbours",
            (REGRESSION, CLASSIFICATION),
            "The average of the five most similar rows, nearer ones weighted more",
            True,
        ),
        ModelKind(
            "svm",
            "Support vectors",
            (REGRESSION, CLASSIFICATION),
            "Support-vector regression or classification with a Gaussian kernel",
        ),
    )
}
DEFAULT_MODELS = ("linear", "forest", "boosting", "gp", "network")


def _estimator(key: str, task: str, seed: int, n_features: int):
    from sklearn import ensemble, gaussian_process, linear_model, neighbors, svm
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.gaussian_process import kernels
    from sklearn.preprocessing import StandardScaler

    classify = task == CLASSIFICATION

    def scaled(regressor):  # targets put on a unit scale for these models
        return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())

    if key == "linear":
        if classify:
            return linear_model.LogisticRegression(max_iter=5000)
        return linear_model.BayesianRidge()
    if key == "forest":
        kind = ensemble.RandomForestClassifier if classify else ensemble.RandomForestRegressor
        return kind(n_estimators=300, min_samples_leaf=1, random_state=seed, n_jobs=-1)
    if key == "boosting":
        if classify:
            return ensemble.GradientBoostingClassifier(random_state=seed)
        return ensemble.GradientBoostingRegressor(random_state=seed, subsample=0.8)
    if key == "gp":
        kernel = (kernels.ConstantKernel(1.0, (1e-3, 1e3))
                  * kernels.RBF(np.ones(max(n_features, 1)), (1e-2, 1e3))
                  + kernels.WhiteKernel(0.1, (1e-6, 1e1)))  # fmt: skip
        if classify:
            return gaussian_process.GaussianProcessClassifier(kernel=kernel, random_state=seed)
        return scaled(
            gaussian_process.GaussianProcessRegressor(
                kernel=kernel, normalize_y=False, n_restarts_optimizer=0, random_state=seed
            )
        )
    if key == "network":
        return NetworkClassifier(seed=seed) if classify else scaled(NetworkRegressor(seed=seed))
    if key == "neighbours":
        kind = neighbors.KNeighborsClassifier if classify else neighbors.KNeighborsRegressor
        return kind(n_neighbors=5, weights="distance")
    if key == "svm":
        if classify:
            return svm.SVC(C=10.0, probability=True, random_state=seed)
        return scaled(svm.SVR(C=10.0, epsilon=0.05))
    raise LearningError(f"Unknown model {key!r}; choose from {', '.join(MODELS)}.")


def _pipeline(key: str, X, task: str, seed: int):
    """Fill missing values, one-hot encode categories, scale, then the model."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numbers = [c for c in X.columns if X[c].dtype.kind in "fiub"]
    categories = [c for c in X.columns if c not in numbers]
    steps = []
    if numbers:
        steps.append(("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                                           ("scale", StandardScaler())]), numbers))  # fmt: skip
    if categories:
        steps.append(("categories", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
            categories))  # fmt: skip
    prepare = ColumnTransformer(steps)
    width = len(numbers) + sum(X[c].nunique() for c in categories)
    return Pipeline([("prepare", prepare), ("model", _estimator(key, task, seed, width))])


def _fitted(pipe, X, y):
    """Fit, without the warnings scikit-learn gives when a Gaussian process's length
    scale runs to its bound: that is how it says a feature does not matter."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return pipe.fit(X, y)


def _std(pipe, X):
    """The model's own uncertainty of each prediction (same units as the target),
    or None for models that have none."""
    from sklearn.compose import TransformedTargetRegressor

    Z = pipe[:-1].transform(X)
    model = pipe[-1]
    scale = 1.0
    if isinstance(model, TransformedTargetRegressor):
        scale = float(model.transformer_.scale_[0])
        model = model.regressor_
    name = type(model).__name__
    if name == "RandomForestRegressor":
        return np.std([t.predict(Z) for t in model.estimators_], axis=0) * scale
    if name == "GaussianProcessRegressor":
        return model.predict(Z, return_std=True)[1] * scale
    if name == "BayesianRidge":
        return model.predict(Z, return_std=True)[1] * scale
    if name == "NetworkRegressor":
        return model.predict_std(Z) * scale
    if name == "KNeighborsRegressor":
        _, idx = model.kneighbors(Z)
        return np.std(np.asarray(model._y)[idx], axis=1) * scale
    return None


# ------------------------------------------------------------------- cross-validation
def _splits(X, y, groups, task, folds, repeats, seed):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    out = []
    for r in range(repeats):
        if groups is not None:
            n = min(folds, groups.nunique())
            if n < 2:
                raise LearningError("Cross-validation by groups needs at least two groups.")
            # GroupKFold has no shuffle: permute the rows instead, for each repeat
            order = np.random.default_rng(seed + r).permutation(len(y))
            for train, test in GroupKFold(n_splits=n).split(X.iloc[order], y.iloc[order],
                                                            groups.iloc[order]):  # fmt: skip
                out.append((order[train], order[test]))
        elif task == CLASSIFICATION and y.value_counts().min() >= folds:
            out += list(StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(X, y))
        else:
            out += list(KFold(min(folds, len(y)), shuffle=True,
                              random_state=seed + r).split(X, y))  # fmt: skip
    return out


def _scores(task, y_true, y_pred):
    from sklearn import metrics

    if task == REGRESSION:
        return {"R²": metrics.r2_score(y_true, y_pred),
                "MAE": metrics.mean_absolute_error(y_true, y_pred),
                "RMSE": math.sqrt(metrics.mean_squared_error(y_true, y_pred))}  # fmt: skip
    return {"accuracy": metrics.accuracy_score(y_true, y_pred),
            "balanced accuracy": metrics.balanced_accuracy_score(y_true, y_pred),
            "F1 (macro)": metrics.f1_score(y_true, y_pred, average="macro",
                                           zero_division=0)}  # fmt: skip


@dataclass
class ModelScore:
    key: str
    title: str
    scores: dict[str, tuple[float, float]]  # name -> (mean over folds, spread)
    predicted: np.ndarray  # out-of-fold prediction of each row (first repeat's folds)
    seconds: float
    error: str = ""

    def main(self, task) -> float:
        name = "R²" if task == REGRESSION else "balanced accuracy"
        return self.scores.get(name, (math.nan, 0))[0]


@dataclass
class Comparison:
    design: Design
    X: object
    y: object
    groups: object
    folds: int
    repeats: int
    seed: int
    results: list[ModelScore] = field(default_factory=list)
    baseline: dict[str, float] = field(default_factory=dict)

    @property
    def task(self) -> str:
        return self.design.task

    def best(self) -> ModelScore | None:
        ok = [r for r in self.results if not r.error]
        return max(ok, key=lambda r: r.main(self.task)) if ok else None

    def summary(self) -> str:
        d = self.design
        unit = " (log10)" if d.log_target else ""
        lines = [f"{d.task.capitalize()} of {d.target}{unit} from {self.X.shape[1]} features "
                 f"over {len(self.y)} rows; {self.folds}-fold cross-validation"
                 + (f", repeated {self.repeats} times" if self.repeats > 1 else "")
                 + (f", rows of the same {d.groups} kept together" if d.groups else "")
                 + "."]  # fmt: skip
        names = list(self.baseline)
        lines.append("")
        lines.append(f"{'model':<20}" + "".join(f"{n:>22}" for n in names) + f"{'time':>8}")
        lines.append(f"{'knowing nothing':<20}" + "".join(f"{self.baseline[n]:>22.4g}"
                                                         for n in names))  # fmt: skip
        for r in self.results:
            if r.error:
                lines.append(f"{r.title:<20}  failed: {r.error}")
                continue
            cells = "".join(f"{f'{r.scores[n][0]:.4g} ± {r.scores[n][1]:.2g}':>22}" for n in names)
            lines.append(f"{r.title:<20}{cells}{r.seconds:>7.1f}s")
        best = self.best()
        if best is not None:
            lines.append("")
            lines.append(f"Best: {best.title}. Scores are on rows each model did not see; "
                         "± is the spread over folds.")  # fmt: skip
            if d.task == REGRESSION and best.main(d.task) < 0.3:
                lines.append("No model explains much of the target: more rows, other "
                             "features, or a target that the features do not decide.")  # fmt: skip
        return "\n".join(lines)


def compare(frame, design: Design, models: Sequence[str] = DEFAULT_MODELS, folds: int = 5,
            repeats: int = 1, seed: int = 0, progress: Callable | None = None,
            stop: Callable[[], bool] | None = None) -> Comparison:  # fmt: skip
    """Cross-validate each model on the same folds. ``progress(done, total, text)``
    is called between fits; ``stop()`` returning True ends early (what is done stays)."""
    X, y, groups = design.rows(frame)
    if len(y) < folds:
        folds = len(y)
    splits = _splits(X, y, groups, design.task, folds, repeats, seed)
    out = Comparison(design, X, y, groups, folds, repeats, seed)
    yv = y.to_numpy()
    if design.task == REGRESSION:
        out.baseline = _scores(REGRESSION, yv, np.full(len(yv), yv.mean()))
        out.baseline["R²"] = 0.0
    else:
        common = y.value_counts().index[0]
        out.baseline = _scores(CLASSIFICATION, yv, np.full(len(yv), common, dtype=object))
    total, done = len(models) * len(splits), 0
    for key in models:
        kind = MODELS[key]
        if design.task not in kind.tasks:
            continue
        start = time.perf_counter()
        fold_scores: dict[str, list[float]] = {}
        first = np.empty(len(yv), dtype=float if design.task == REGRESSION else object)
        try:
            for k, (train, test) in enumerate(splits):
                if stop is not None and stop():
                    return out
                if progress is not None:
                    progress(done, total, f"{kind.title}: fold {k + 1} of {len(splits)}")
                pipe = _fitted(_pipeline(key, X, design.task, seed), X.iloc[train],
                               y.iloc[train])  # fmt: skip
                pred = pipe.predict(X.iloc[test])
                if k < len(splits) // repeats:
                    first[test] = pred
                for name, value in _scores(design.task, yv[test], pred).items():
                    fold_scores.setdefault(name, []).append(value)
                done += 1
            scores = {n: (float(np.mean(v)), float(np.std(v))) for n, v in fold_scores.items()}
            out.results.append(ModelScore(key, kind.title, scores, first,
                                          time.perf_counter() - start))  # fmt: skip
        except Exception as error:  # one model failing must not lose the others
            done = (models.index(key) + 1) * len(splits)
            out.results.append(ModelScore(key, kind.title, {}, first,
                                          time.perf_counter() - start, str(error)))  # fmt: skip
    if progress is not None:
        progress(total, total, "done")
    return out


# ----------------------------------------------------------------------- explaining
@dataclass
class Explanation:
    model: str
    features: list[str]
    importance: np.ndarray  # mean drop in the main score when the feature is shuffled
    spread: np.ndarray
    score_name: str
    related: list[list[str]]  # groups of features that move together (|r| > 0.9)

    def ranked(self, top: int | None = None):
        order = np.argsort(-self.importance)
        if top:
            order = order[:top]
        return [(self.features[i], float(self.importance[i]), float(self.spread[i]))
                for i in order]  # fmt: skip

    def summary(self, top: int = 15) -> str:
        lines = [f"Permutation importance for {MODELS[self.model].title}: how much "
                 f"{self.score_name} falls on rows the model did not see when one feature "
                 "is shuffled (mean ± spread over folds and shuffles)."]  # fmt: skip
        for name, value, spread in self.ranked(top):
            lines.append(f"  {name:<28}{value:>10.4f} ± {spread:.4f}")
        if self.related:
            lines.append("")
            lines.append("These move together (|r| > 0.9), so they share their importance "
                         "and one may stand for the others:")  # fmt: skip
            lines += ["  " + ", ".join(group) for group in self.related[:10]]
        return "\n".join(lines)


def _related(X, threshold=0.9) -> list[list[str]]:
    numbers = X.select_dtypes("number")
    numbers = numbers.loc[:, numbers.std() > 0]
    if numbers.shape[1] < 2:
        return []
    r = np.abs(np.corrcoef(numbers.fillna(numbers.median()).to_numpy(), rowvar=False))
    names = list(numbers.columns)
    seen, groups = set(), []
    for i in range(len(names)):
        if i in seen:
            continue
        members = [j for j in range(len(names)) if j != i and r[i, j] > threshold]
        if members:
            group = [i, *[j for j in members if j not in seen]]
            seen.update(group)
            groups.append([names[j] for j in group])
    return groups


def explain(comparison: Comparison, model: str, shuffles: int = 5,
            progress: Callable | None = None) -> Explanation:  # fmt: skip
    """Permutation importance of each feature, measured on held-out folds."""
    from sklearn import metrics

    X, y = comparison.X, comparison.y
    task, seed = comparison.task, comparison.seed
    splits = _splits(X, y, comparison.groups, task, comparison.folds, 1, seed)
    score = metrics.r2_score if task == REGRESSION else metrics.balanced_accuracy_score
    drops = {c: [] for c in X.columns}
    rng = np.random.default_rng(seed)
    for k, (train, test) in enumerate(splits):
        if progress is not None:
            progress(k, len(splits), f"fold {k + 1} of {len(splits)}")
        pipe = _fitted(_pipeline(model, X, task, seed), X.iloc[train], y.iloc[train])
        Xt, yt = X.iloc[test].copy(), y.iloc[test].to_numpy()
        base = score(yt, pipe.predict(Xt))
        for c in X.columns:
            original = Xt[c].copy()
            for _ in range(shuffles):
                Xt[c] = original.to_numpy()[rng.permutation(len(Xt))]
                drops[c].append(base - score(yt, pipe.predict(Xt)))
            Xt[c] = original
    names = list(X.columns)
    return Explanation(model, names, np.array([np.mean(drops[c]) for c in names]),
                       np.array([np.std(drops[c]) for c in names]),
                       "R²" if task == REGRESSION else "balanced accuracy",
                       _related(X))  # fmt: skip


# ---------------------------------------------------------------- a fitted model
@dataclass
class Model:
    """A pipeline fitted on every row, with what is needed to use it on new rows."""

    key: str
    design: Design
    pipeline: object
    columns: list[str]  # feature columns, in order
    ranges: dict[str, tuple[float, float]]  # training range of each numeric feature
    reference: np.ndarray  # training rows, prepared, for the distance check
    typical: float  # median distance of a training row to its nearest neighbour
    classes: list[str] = field(default_factory=list)
    trained_on: int = 0
    training: object = None  # the training features, for partial dependence

    @property
    def title(self) -> str:
        return MODELS[self.key].title

    def _prepared(self, X):
        Z = self.pipeline[:-1].transform(X)
        return np.asarray(Z, float)

    def predict(self, frame):
        """A DataFrame: prediction, its uncertainty (if the model has one), and
        whether the row lies outside what the model was trained on."""
        import pandas as pd
        from scipy.spatial import cKDTree

        full = self.design.features(frame)
        # features the model never saw, such as the fraction of an element absent from
        # every training row: dropped for the model, but the row is then unlike the
        # training data however close the rest of it looks
        unseen = [c for c in full.columns if c not in self.columns]
        X = full.reindex(columns=self.columns)
        pred = self.pipeline.predict(X)
        out = pd.DataFrame(index=frame.index)
        name = self.design.target
        if self.design.task == REGRESSION:
            std = _std(self.pipeline, X)
            if self.design.log_target:
                out[name] = 10**pred
                out[f"log10 {name}"] = pred
                if std is not None:
                    out["± (log10)"] = std
            else:
                out[name] = pred
                if std is not None:
                    out["±"] = std
        else:
            out[name] = pred
            proba = self.pipeline.predict_proba(X)
            out["probability"] = proba.max(axis=1)
        d, _ = cKDTree(self.reference).query(self._prepared(X))
        out["distance"] = d / self.typical if self.typical > 0 else d
        outside, new = [], []
        for i, (_, row) in enumerate(X.iterrows()):
            names = [c for c in unseen if pd.notna(full.iloc[i][c]) and full.iloc[i][c] != 0]
            new.append(bool(names))
            names += [c for c, (lo, hi) in self.ranges.items()
                      if pd.notna(row.get(c)) and not (lo - 0.05 * (hi - lo) <= row[c]
                                                       <= hi + 0.05 * (hi - lo))]  # fmt: skip
            outside.append(", ".join(names[:4]) + (" …" if len(names) > 4 else ""))
        out["outside the training range"] = outside
        out["far from the training data"] = (out["distance"] > 3.0) | np.array(new)
        return out

    def partial_dependence(self, feature: str, points: int = 30):
        """The model's prediction averaged over the training rows, with one feature
        set to each of ``points`` values across its training range (Friedman 2001).
        For composition features the others do not follow, so the curve may pass
        through compositions that do not exist: read it as a trend."""
        if feature not in self.ranges:
            raise LearningError(f"{feature!r} is not a numeric feature of this model.")
        X = self.training
        lo, hi = self.ranges[feature]
        grid = np.linspace(lo, hi, points)
        values = []
        for v in grid:
            Xv = X.copy()
            Xv[feature] = v
            if self.design.task == REGRESSION:
                values.append(float(np.mean(self.pipeline.predict(Xv))))
            else:
                values.append(np.mean(self.pipeline.predict_proba(Xv), axis=0))
        return grid, np.array(values)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        with open(path, "wb") as fh:
            pickle.dump({"lumacryst-model": 1, "model": self}, fh)
        return path


def load(path: str | Path) -> Model:
    """A model saved by :meth:`Model.save`. Like every pickle, open only files you
    made or trust: loading one can run code."""
    with open(path, "rb") as fh:
        data = pickle.load(fh)  # the user's own saved model, as the window says
    if not isinstance(data, dict) or data.get("lumacryst-model") != 1:
        raise LearningError(f"{Path(path).name} is not a model saved by LumaCryst.")
    return data["model"]


def fit(frame, design: Design, model: str, seed: int = 0) -> Model:
    """Fit one model on every row whose target is known."""
    from scipy.spatial import cKDTree

    X, y, _ = design.rows(frame)
    pipe = _fitted(_pipeline(model, X, design.task, seed), X, y)
    ranges = {c: (float(X[c].min()), float(X[c].max()))
              for c in X.columns if X[c].dtype.kind in "fiub" and X[c].notna().any()}  # fmt: skip
    Z = np.asarray(pipe[:-1].transform(X), float)
    d, _ = cKDTree(Z).query(Z, k=2)
    typical = float(np.median(d[:, 1])) if len(Z) > 1 else 0.0
    return Model(model, design, pipe, list(X.columns), ranges, Z, typical,
                 [str(c) for c in getattr(pipe, "classes_", [])], len(y), X)  # fmt: skip
