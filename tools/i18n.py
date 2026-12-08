"""Collect the interface's fixed texts, and build the language catalogues (O11).

    python tools/i18n.py extract            # writes src/lumacryst/translations/strings.json
    python tools/i18n.py merge TABLE...     # adds translations from table files
    python tools/i18n.py status             # how much of each language is done

``extract`` reads the source: the titles, tabs, groups and tooltips of every command,
and the text literals handed to Qt widgets in ``lumacryst/gui``. Each text gets a
kind: "label" (short: names, labels, buttons) or "long" (tooltips, notes).

A table file has one text per line, the number of the text in strings.json and then
its translation in each language, separated by "|":

    # fr|es|de|ko|sv|zh_CN|ru
    12|Cristal massif|Cristal masivo|Volumenkristall|벌크 결정|Bulkkristall|体相晶体|…

A "|" inside a text is written "\\|".

A native speaker can also correct ``<language>.json`` directly: it maps the English
text to the translation, nothing more.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "src" / "lumacryst" / "gui"
OUT = ROOT / "src" / "lumacryst" / "translations"
SETTERS = {
    "setText", "setToolTip", "setWindowTitle", "setTitle", "setPlaceholderText",
    "setStatusTip", "addRow", "addItem", "addTab", "addAction", "addMenu",
    "setHeaderLabels", "setHorizontalHeaderLabels", "setLabelText", "button", "finish",
    "say", "addSection", "information", "warning", "critical", "question", "__init__",
    "getItem",
}  # fmt: skip
WIDGETS = {"QLabel", "QPushButton", "QCheckBox", "QRadioButton", "QGroupBox", "QAction",
           "QDockWidget", "QToolButton", "QMenu"}  # fmt: skip
ATTRIBUTES = {"title", "button", "note"}
UNITS = re.compile(r"[\W\d_]*[A-Za-zµ°Å]{0,3}[\W\d_]*")


def _texts(node) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Tuple | ast.List):
        return [s for e in node.elts for s in _texts(e)]
    return []


def _wanted(text: str, table: bool) -> bool:
    if len(text) < 2 or not re.search(r"[A-Za-z]{2}", text) or UNITS.fullmatch(text):
        return False
    if "(*" in text or "*." in text or "{" in text or "\n" in text:
        return False  # file filters, templates, examples to type over
    if " " not in text and (text[0].islower() or "_" in text or text.isupper()):
        return False  # keys, element symbols, acronyms
    return not (table and text.islower())


def collect() -> dict[str, str]:
    """Every text, with its kind."""
    sys.path.insert(0, str(ROOT / "src"))
    from lumacryst.commands.catalog import build_registry

    found: dict[str, str] = {}

    def add(text: str, kind: str | None = None, table: bool = False) -> None:
        text = text.strip()
        if _wanted(text, table):
            found.setdefault(text, kind or ("label" if len(text.split()) <= 6 else "long"))

    for command in build_registry():
        add(command.title, "label")
        add(command.tab, "label")
        add(command.group, "label")
        add(command.tooltip, "long")
    for path in sorted(GUI.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if name in SETTERS or name in WIDGETS:
                    for argument in node.args:
                        for text in _texts(argument):
                            add(text)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = getattr(node.targets[0], "id", None)
                if target in ATTRIBUTES:
                    for text in _texts(node.value):
                        add(text)
                elif target and target.isupper() and isinstance(node.value, ast.Tuple | ast.List):
                    for text in _texts(node.value):
                        add(text, table=True)
    return found


def extract() -> int:
    found = collect()
    labels = sorted(t for t, kind in found.items() if kind == "label")
    longer = sorted(t for t, kind in found.items() if kind == "long")
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"labels": labels, "long": longer}
    (OUT / "strings.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{len(labels)} labels ({sum(len(t.split()) for t in labels)} words), "
          f"{len(longer)} longer texts ({sum(len(t.split()) for t in longer)} words)")  # fmt: skip
    return 0


def _strings() -> list[str]:
    data = json.loads((OUT / "strings.json").read_text(encoding="utf-8"))
    return data["labels"] + data["long"]


def merge(tables: list[str]) -> int:
    strings = _strings()
    catalogues: dict[str, dict[str, str]] = {}
    languages: list[str] = []
    for table in tables:
        for number, line in enumerate(Path(table).read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("#"):
                languages = [c.strip() for c in line.lstrip("# ").split("|")]
                continue
            if not line.strip():
                continue
            # a "|" that belongs to a text is written "\\|"
            parts = [part.replace("\\|", "|") for part in re.split(r"(?<!\\)\|", line)]
            if len(parts) != len(languages) + 1 or not parts[0].strip().isdigit():
                print(f"{table}:{number}: expected a number and {len(languages)} translations")
                return 1
            index = int(parts[0])
            if not 0 <= index < len(strings):
                print(f"{table}:{number}: there is no text {index}")
                return 1
            for language, text in zip(languages, parts[1:], strict=True):
                if text.strip():
                    catalogues.setdefault(language, {})[strings[index]] = text.strip()
    for language, added in catalogues.items():
        path = OUT / f"{language}.json"
        have = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        have.update(added)
        ordered = {k: have[k] for k in strings if k in have}
        path.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")  # fmt: skip
        print(f"{language}: {len(ordered)} texts")
    return 0


def status() -> int:
    data = json.loads((OUT / "strings.json").read_text(encoding="utf-8"))
    for path in sorted(OUT.glob("*.json")):
        if path.name == "strings.json":
            continue
        have = json.loads(path.read_text(encoding="utf-8"))
        parts = [f"{sum(t in have for t in data[k])}/{len(data[k])} {k}" for k in data]
        print(f"{path.stem}: " + ", ".join(parts))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "extract":
        return extract()
    if len(argv) >= 3 and argv[1] == "merge":
        return merge(argv[2:])
    if len(argv) >= 2 and argv[1] == "status":
        return status()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
