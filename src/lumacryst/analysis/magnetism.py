"""What a spin-polarised run converged to (L04).

* :func:`classify`: non-magnetic, ferromagnetic, antiferromagnetic, ferrimagnetic or
  non-collinear, from the site moments (atoms above ``threshold`` μB count as
  magnetic). Collinear means every moment is parallel or antiparallel to one axis
  within ``angle`` degrees; for non-collinear runs that axis is the largest moment's.
  Compensated means the site moments of the magnetic atoms sum to (almost) zero; the
  cell's total from the code is reported too (it includes the moment between the
  spheres, which an antiferromagnet's total also cancels).
* :func:`order_check`: each atom's final moment against the moment it started from:
  kept, flipped (opposite sign / more than 90° away), quenched (fell below the
  threshold) or induced (started at zero, ended magnetic). A run in which any atom
  flipped or was quenched did not stay in the order it was started in; its energy
  belongs to a different order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.magnetism import MagneticMoments

THRESHOLD = 0.1  # μB: smaller site moments count as non-magnetic
ANGLE = 10.0  # degrees: tolerance for collinearity
COMPENSATED = 0.05  # μB per magnetic atom: net site moment below this counts as zero


@dataclass(frozen=True)
class Classification:
    kind: str  # non-magnetic | ferromagnetic | antiferromagnetic | ferrimagnetic | non-collinear
    axis: np.ndarray | None  # unit vector of the collinear axis
    n_magnetic: int
    n_up: int
    n_down: int
    net_site_moment: float  # μB, along the axis (collinear) or |sum| (non-collinear)
    total: float | None  # μB, the code's cell moment along the axis (or its size)
    per_element: dict[str, float]  # mean |m| of the magnetic atoms of each element
    induced: dict[str, float] = None  # largest |m| on other elements above the threshold

    @property
    def text(self) -> str:
        if self.kind == "non-magnetic":
            return "Non-magnetic (no moment above 0.1 μB on the magnetic elements)"
        parts = [self.kind.capitalize(), f"{self.n_magnetic} magnetic atoms"]
        if self.kind != "non-collinear":
            parts.append(f"{self.n_up} up, {self.n_down} down")
        if self.total is not None:
            parts.append(f"cell moment {round(self.total, 3) + 0.0:.3f} μB")  # no "-0.000"
        text = ", ".join(parts)
        if self.induced:
            text += "; induced: " + ", ".join(f"{el} up to {v:.2f} μB"
                                              for el, v in self.induced.items())  # fmt: skip
        return text


def classify(m: MagneticMoments, symbols, threshold: float = THRESHOLD,
             angle: float = ANGLE, elements=None) -> Classification:  # fmt: skip
    """``elements``: the elements whose moments decide the order (default: the 3d/4f/5f
    elements of :data:`~lumacryst.analysis.magnetic_order.MAGNETIC` when the structure
    has any, else all). Moments on the other atoms (e.g. induced on O) are listed in
    ``induced`` but do not make a ferromagnet ferrimagnetic."""
    from lumacryst.analysis.magnetic_order import MAGNETIC

    symbols = np.asarray(symbols)
    vec = m.moments
    size = np.linalg.norm(vec, axis=1)
    chosen = set(MAGNETIC if elements is None else elements)
    if elements is None and not chosen & set(symbols):
        chosen = set(symbols)
    carrier = np.isin(symbols, list(chosen))
    induced = {str(el): float(size[(symbols == el) & ~carrier].max())
               for el in dict.fromkeys(symbols[~carrier & (size >= threshold)])}  # fmt: skip
    mag = (size >= threshold) & carrier
    per_element: dict[str, float] = {}
    for el in dict.fromkeys(symbols[mag]):
        sel = mag & (symbols == el)
        per_element[str(el)] = float(size[sel].mean())
    if not mag.any():
        return Classification("non-magnetic", None, 0, 0, 0, 0.0, m.total_value, {}, induced)
    axis = vec[mag][np.argmax(size[mag])]
    axis = axis / np.linalg.norm(axis)
    if m.collinear:
        axis = np.array([0.0, 0.0, 1.0])
    cos = (vec[mag] @ axis) / size[mag]
    collinear = np.all(np.abs(cos) >= np.cos(np.radians(angle)))
    if not collinear:
        net = float(np.linalg.norm(vec[mag].sum(axis=0)))
        total = None if m.total is None else float(np.linalg.norm(m.total))
        return Classification("non-collinear", None, int(mag.sum()), 0, 0, net, total,
                              per_element, induced)  # fmt: skip
    signed = vec[mag] @ axis
    up, down = int((signed > 0).sum()), int((signed < 0).sum())
    net = float(signed.sum())
    total = None if m.total is None else float(m.total @ axis)
    if down == 0 or up == 0:
        kind = "ferromagnetic"
        if down and not up:  # all along -axis: same order, flip the axis
            axis, net, total = -axis, -net, None if total is None else -total
            up, down = down, up
    elif abs(net) <= COMPENSATED * mag.sum():
        kind = "antiferromagnetic"
    else:
        kind = "ferrimagnetic"
    return Classification(kind, axis, int(mag.sum()), up, down, net, total, per_element, induced)


@dataclass(frozen=True)
class OrderCheck:
    status: list[str]  # per atom: kept | flipped | quenched | induced | non-magnetic | unknown
    kept: bool  # True when no atom flipped or was quenched

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.status:
            out[s] = out.get(s, 0) + 1
        return out

    @property
    def text(self) -> str:
        c = self.counts
        if "unknown" in c:
            return "Starting moments unknown (no INCAR): order not checked"
        if self.kept:
            extra = f"; {c['induced']} induced" if c.get("induced") else ""
            return f"Kept the starting order ({c.get('kept', 0)} moments kept{extra})"
        changed = [f"{c[k]} {k}" for k in ("flipped", "quenched") if c.get(k)]
        return f"Order changed: {', '.join(changed)} (the energy is not the starting order's)"


def order_check(m: MagneticMoments, threshold: float = THRESHOLD) -> OrderCheck:
    if m.initial is None:
        return OrderCheck(["unknown"] * len(m), False)
    start, end = m.initial, m.moments
    s0, s1 = np.linalg.norm(start, axis=1), np.linalg.norm(end, axis=1)
    status = []
    for a, b, n0, n1 in zip(start, end, s0, s1, strict=True):
        if n0 < threshold:
            status.append("induced" if n1 >= threshold else "non-magnetic")
        elif n1 < threshold:
            status.append("quenched")
        else:
            status.append("kept" if a @ b > 0 else "flipped")
    kept = not any(s in ("flipped", "quenched") for s in status)
    return OrderCheck(status, kept)


def moment_table(symbols, m: MagneticMoments, check: OrderCheck | None = None):
    """Header and rows (strings and floats) for the site-moment table: index, element,
    starting moment, s/p/d/f parts, total and status. Non-collinear runs list the x, y,
    z components and the size instead of the parts."""
    check = check or order_check(m)
    start = m.initial_values
    if m.collinear:
        parts = list(m.orbital)
        header = ["#", "element", "start (μB)", *[f"{k} (μB)" for k in parts], "total (μB)",
                  "status"]  # fmt: skip
        rows = []
        for i, el in enumerate(symbols):
            row = [i, str(el), None if start is None else float(start[i])]
            row += [float(m.orbital[k][i, 2]) for k in parts]
            rows.append([*row, float(m.moments[i, 2]), check.status[i]])
        return header, rows
    header = ["#", "element", "start |m| (μB)", "mx (μB)", "my (μB)", "mz (μB)", "|m| (μB)",
              "status"]  # fmt: skip
    rows = []
    for i, el in enumerate(symbols):
        x, y, z = (float(v) for v in m.moments[i])
        rows.append([i, str(el), None if start is None else float(start[i]), x, y, z,
                     float(np.linalg.norm(m.moments[i])), check.status[i]])  # fmt: skip
    return header, rows


def table_csv(header, rows) -> str:
    import csv
    import io

    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    for row in rows:
        w.writerow(["" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
                    for v in row])  # fmt: skip
    return out.getvalue()
