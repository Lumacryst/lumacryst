"""Colour-blind and greyscale safety (G14): simulation, a checker and a safe palette.

Colour-vision deficiencies are simulated with the Viénot–Brettel–Mollon linear-RGB
matrices, the usual approximation for dichromats (about 8 % of men have one). The
checker reports element pairs that become hard to tell apart under any of them or
in greyscale, which is what a printed figure comes down to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Viénot, Brettel & Mollon (1999), applied to linear RGB.
MATRICES = {
    "protanopia": np.array([[0.170556992, 0.829443014, 0.0],
                            [0.170556991, 0.829443008, 0.0],
                            [-0.004517144, 0.004517144, 1.0]]),
    "deuteranopia": np.array([[0.33066007, 0.66933993, 0.0],
                              [0.33066007, 0.66933993, 0.0],
                              [-0.02785538, 0.02785538, 1.0]]),
    "tritanopia": np.array([[1.0, 0.1273989, -0.1273989],
                            [0.0, 0.8739093, 0.1260907],
                            [0.0, 0.8739093, 0.1260907]]),
}  # fmt: skip
KINDS = ("normal", *MATRICES, "greyscale")

#: Okabe & Ito's eight colour-blind-safe colours, then Paul Tol's muted set; ordered
#: so that the first few differ in lightness as well as hue.
SAFE_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#332288",
    "#44AA99",
    "#882255",
    "#88CCEE",
    "#999933",
    "#AA4499",
    "#117733",
    "#DDCC77",
    "#661100",
)
#: Elements past the palette are drawn in this grey.
SPARE_COLOR = "#BBBBBB"
#: CIE76 colour difference below which two colours are called confusable.
CLOSE = 15.0
#: Lightness difference below which they are confusable in greyscale.
CLOSE_GREY = 8.0


def to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, float), 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(np.asarray(linear, float), 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def simulate(rgb: np.ndarray, kind: str) -> np.ndarray:
    """How ``rgb`` (0–1, sRGB) looks with a colour-vision deficiency, or in greyscale."""
    rgb = np.atleast_2d(np.asarray(rgb, float))[:, :3]
    if kind == "normal":
        return rgb
    linear = to_linear(rgb)
    if kind == "greyscale":
        grey = linear @ np.array([0.2126, 0.7152, 0.0722])
        return to_srgb(np.repeat(grey[:, None], 3, axis=1))
    if kind not in MATRICES:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    return to_srgb(linear @ MATRICES[kind].T)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB colours, for comparing how different they look."""
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])  # fmt: skip
    xyz = to_linear(np.atleast_2d(rgb)[:, :3]) @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]),
                     200 * (f[:, 1] - f[:, 2])], axis=1)  # fmt: skip


def difference(a: np.ndarray, b: np.ndarray, kind: str = "normal") -> float:
    """CIE76 difference between two colours as seen with ``kind`` vision."""
    lab = to_lab(simulate(np.stack([np.asarray(a)[:3], np.asarray(b)[:3]]), kind))
    return float(np.linalg.norm(lab[0] - lab[1]))


@dataclass(frozen=True)
class Clash:
    a: str
    b: str
    kind: str
    difference: float

    def __str__(self) -> str:
        where = "in greyscale" if self.kind == "greyscale" else f"with {self.kind}"
        return f"{self.a} and {self.b} look alike {where}"


def check(labels, colors, close: float = CLOSE) -> list[Clash]:
    """Pairs of colours that are hard to tell apart, worst first.

    ``labels`` are what the colours stand for (element symbols, say) and ``colors``
    their sRGB values.
    """
    colors = np.atleast_2d(np.asarray(colors, float))[:, :3]
    out: dict[tuple[str, str], Clash] = {}
    for kind in KINDS:
        lab = to_lab(simulate(colors, kind))
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if kind == "greyscale":
                    d, limit = abs(lab[i, 0] - lab[j, 0]), CLOSE_GREY
                else:
                    d, limit = float(np.linalg.norm(lab[i] - lab[j])), close
                if d >= limit:
                    continue
                key = (str(labels[i]), str(labels[j]))
                if key not in out or d < out[key].difference:
                    out[key] = Clash(key[0], key[1], kind, d)
    return sorted(out.values(), key=lambda c: c.difference)


def hex_to_rgb(text: str) -> np.ndarray:
    h = text.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])


def _separations(colors: np.ndarray) -> np.ndarray:
    """How different every pair of colours is, as the worst case over all kinds of
    vision (1.0 = just far enough apart to be told apart)."""
    worst = np.full((len(colors), len(colors)), np.inf)
    for kind in KINDS:
        lab = to_lab(simulate(colors, kind))
        if kind == "greyscale":
            d = np.abs(lab[:, None, 0] - lab[None, :, 0]) / CLOSE_GREY
        else:
            d = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2) / CLOSE
        worst = np.minimum(worst, d)
    np.fill_diagonal(worst, np.inf)
    return worst


def safe_palette(n: int) -> np.ndarray:
    """``n`` colours that stay distinct for dichromats and in greyscale.

    Chosen greedily from the palette: each colour added is the one that is hardest to
    confuse with those already chosen, so small sets are as far apart as possible.
    """
    base = np.array([hex_to_rgb(c) for c in SAFE_COLORS])
    sep = _separations(base)
    chosen = [0]
    sep[0, :] = -np.inf  # never pick a colour twice
    while len(chosen) < min(n, len(base)):
        chosen.append(int(np.argmax(sep[:, chosen].min(axis=1))))
        sep[chosen[-1], :] = -np.inf
    colors = list(base[chosen])
    while len(colors) < n:  # past the palette: repeat, lightened in steps
        colors.append(np.clip(colors[len(colors) % len(base)] * 0.6 + 0.4, 0, 1))
    return np.array(colors[:n])
