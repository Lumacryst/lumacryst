# Contributing to LumaCryst

Thanks for your interest! LumaCryst is in early development, so the best ways to help right now are trying builds, reporting bugs and suggesting features.

## Development setup

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Workflow

1. Open an issue (or comment on one) before starting larger work.
2. Create a branch from `main`, e.g. `feat/B03-supercell` or `fix/123-cif-occupancy`.
3. Reference the feature ID from `docs/design/feature-inventory.md` in commits and the PR title.
4. Make sure `ruff check .`, `ruff format --check .` and `pytest` pass.
5. Open a pull request; CI runs on Windows, Linux and macOS.

## Design principles

Please read `docs/design/architecture.md` first. In short:
- Wrap ASE, pymatgen and ACAT rather than reimplementing them.
- Keep Qt inside `lumacryst.gui` and GPU libraries inside `lumacryst.render`.
- New scientific analysis needs a validation case in `validation/`.
- Contributions are accepted under the BSD-3-Clause license; do not add GPL-licensed dependencies to the core package.

## Code of conduct

Participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
