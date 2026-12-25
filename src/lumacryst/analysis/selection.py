"""Selecting atoms by expression or by layer (E11).

An expression is evaluated for every atom at once. It is parsed, never executed as
Python: only the names, operators and functions below are allowed.

Names (per atom):
    x, y, z            Cartesian position (Å)
    a, b, c            fractional position (periodic structures)
    element            chemical symbol, e.g. element == 'O'
    Z                  atomic number
    index              atom number as shown in labels and tables, from 1
    layer              substrate layer of a slab counted from the top, 1 = topmost
                       (adsorbates have none, so they never match)
    cn                 coordination number: neighbours within 1.2 × the sum of
                       covalent radii (12 in an fcc metal)
    fixed              True for fixed atoms (selective dynamics)
    r                  distance from the centre of the structure (Å)

Operators: comparisons (also chained, 1 < z < 5), ``and``, ``or``, ``not``,
``+ - * / % **``, ``in`` / ``not in`` with a list or tuple of values.
Functions: abs, sqrt, min, max, round.

Examples: ``z > 12 and element == 'O'``, ``element in ('Pt', 'Pd') and layer <= 2``,
``r < 6``, ``index % 2 == 0``.
"""

from __future__ import annotations

import ast
import operator

import numpy as np

from lumacryst.core.data import Structure

FUNCTIONS = {"abs": np.abs, "sqrt": np.sqrt, "min": np.minimum, "max": np.maximum,
             "round": np.round}  # fmt: skip
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}  # fmt: skip
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge}  # fmt: skip


class SelectionError(ValueError):
    pass


def slab_layers(structure: Structure, tol: float = 0.5) -> np.ndarray:
    """Layer of every substrate atom counted from the top (1 = topmost), along the slab
    normal; NaN for adsorbates, so ``layer <= 2`` means the top two substrate layers."""
    from lumacryst.builders.adsorption import substrate_mask
    from lumacryst.builders.crystals import layer_index

    if not structure.has_cell:
        raise SelectionError("layers need a slab with a unit cell")
    sub = np.flatnonzero(substrate_mask(structure))
    out = np.full(len(structure), np.nan)
    if len(sub):
        bottom_up = layer_index(structure.to_ase()[sub.tolist()], tol)
        out[sub] = bottom_up.max() - bottom_up + 1
    return out


def coordination(structure: Structure, factor: float = 1.2) -> np.ndarray:
    """Neighbours within ``factor`` × the sum of covalent radii (12 in fcc metals)."""
    from ase.neighborlist import natural_cutoffs

    from lumacryst.core.neighbors import neighbor_list

    atoms = structure.to_ase()
    i = neighbor_list("i", atoms, natural_cutoffs(atoms, mult=factor))
    return np.bincount(i, minlength=len(atoms))


def variables(structure: Structure) -> dict[str, np.ndarray]:
    n = len(structure)
    pos = structure.positions
    out = {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
           "element": np.array(structure.symbols, dtype=object),
           "Z": np.asarray(structure.numbers), "index": np.arange(1, n + 1),
           "fixed": np.asarray(structure.fixed, bool),
           "r": np.linalg.norm(pos - pos.mean(axis=0), axis=1)}  # fmt: skip
    if structure.has_cell:
        frac = np.linalg.solve(structure.cell.T, pos.T).T
        out.update(a=frac[:, 0], b=frac[:, 1], c=frac[:, 2])
    out.update(atom_properties(structure, taken=set(out) | RESERVED))
    return out


#: Names the expressions give a meaning of their own; a property may not hide them.
RESERVED = {"layer", "cn", "structure", "True", "False"}


def atom_properties(structure: Structure, taken=frozenset()) -> dict[str, np.ndarray]:
    """The structure's numeric per-atom properties whose names can be written in an
    expression: ``grain`` and ``phase`` of a polycrystal (B26, R55), charges, …"""
    out = {}
    n = len(structure)
    for name in getattr(structure, "property_names", ()):
        if not name.isidentifier() or name in taken:
            continue
        try:
            values = np.asarray(structure.get_property(name))
        except Exception:
            continue
        if values.shape == (n,) and np.issubdtype(values.dtype, np.number):
            out[name] = values
    return out


def _lower(value):
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, tuple):
        return tuple(v.lower() if isinstance(v, str) else v for v in value)
    return value


def colour_rules(rules, structure: Structure, extra: dict | None = None):
    """Each rule (expression, colour, label) with the atoms it colours, or the reason
    it colours none: ``[(rule, mask or None, error)]``."""
    out = []
    for rule in rules:
        try:
            out.append((rule, evaluate(rule[0], structure, extra), ""))
        except SelectionError as e:
            out.append((rule, None, str(e)))
    return out


def data_names(data) -> dict[str, np.ndarray]:
    """Names that come from the data rather than the structure itself:
    ``structure``, the kind each atom was given by the latest structure
    identification (PTM, CNA, ...: 'bcc', 'fcc', 'other'), compared without regard
    to case. Empty when the data has none."""
    named = (getattr(data, "metadata", None) or {}).get("structure_id", {})
    if not named:
        return {}
    from lumacryst.analysis.properties import values_of

    prop, info = list(named.items())[-1]
    codes = values_of(data, prop)
    labels = [str(label).lower() for label in info.get("labels", ())]
    if codes is None or not labels:
        return {}
    k = np.nan_to_num(np.asarray(codes, float), nan=0.0).astype(int)
    k = np.where((k >= 0) & (k < len(labels)), k, 0)
    return {"structure": np.array(labels, dtype=object)[k]}


def evaluate(expression: str, structure: Structure, extra: dict | None = None) -> np.ndarray:
    """Boolean mask of the atoms for which ``expression`` is true. ``extra``: more
    names, one value per atom (see :func:`data_names`)."""
    text = expression.strip()
    if not text:
        raise SelectionError("type an expression, e.g. z > 10 and element == 'O'")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise SelectionError(f"cannot read the expression: {e.msg}") from e
    names = variables(structure)
    names.update(extra or {})
    folded = names.get("structure")  # compared case-insensitively
    lazy = {"layer": lambda: slab_layers(structure), "cn": lambda: coordination(structure)}
    n = len(structure)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float | str | bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            if node.id in lazy:
                names[node.id] = lazy[node.id]()
                return names[node.id]
            if node.id in ("True", "False"):
                return node.id == "True"
            hint = "" if "structure" in names else (
                " (structure needs a structure identification: Analyze → Identify)")  # fmt: skip
            own = sorted(k for k in atom_properties(structure, taken=RESERVED) if k in names)
            more = f", or this structure's {', '.join(own)}" if own else ""
            raise SelectionError(
                f"unknown name {node.id!r}; use x, y, z, a, b, c, element, Z, index, layer, "
                f"cn, fixed, r or structure{more}{hint}")  # fmt: skip
        if isinstance(node, ast.BoolOp):
            values = [np.asarray(ev(v), bool) for v in node.values]
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = values[0]
            for v in values[1:]:
                out = fn(out, v)
            return out
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            if isinstance(node.op, ast.Not):
                return np.logical_not(v)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Compare):
            left, result = ev(node.left), np.ones(n, bool)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = ev(comp)
                if folded is not None and (left is folded or right is folded):
                    right = _lower(right) if left is folded else right
                    left = _lower(left) if right is folded else left
                if isinstance(op, ast.In | ast.NotIn):
                    if not isinstance(comp, ast.Tuple | ast.List | ast.Set):
                        raise SelectionError("'in' needs a list of values, e.g. ('O', 'H')")
                    hit = np.isin(np.asarray(left, dtype=object), list(right))
                    part = hit if isinstance(op, ast.In) else ~hit
                elif type(op) in _CMP:
                    part = _CMP[type(op)](left, right)
                else:
                    raise SelectionError("unsupported comparison")
                result = result & np.asarray(part, bool)
                left = right
            return result
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            return tuple(ev(e) for e in node.elts)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and not node.keywords
        ):
            return FUNCTIONS[node.func.id](*(ev(a) for a in node.args))
        raise SelectionError(f"{ast.unparse(node)!r} is not allowed in a selection")

    with np.errstate(all="ignore"):
        try:
            mask = ev(tree)
        except SelectionError:
            raise
        except (TypeError, ValueError, ZeroDivisionError) as e:
            raise SelectionError(f"cannot evaluate: {e}") from e
    mask = np.asarray(mask)
    if mask.dtype != bool:
        raise SelectionError("the expression must be true or false for each atom "
                             "(a comparison such as z > 10)")  # fmt: skip
    if mask.shape == ():
        mask = np.full(n, bool(mask))
    if mask.shape != (n,):
        raise SelectionError("the expression does not give one value per atom")
    return mask
