# LumaCryst — notes for AI-assisted development

LumaCryst is a cross-platform (Windows / Linux / macOS) desktop application for building, visualizing and analysing crystal structures. The design documents are the source of truth:

- `docs/design/architecture.md`: layers, data model, pipeline, rendering tiers, phases, decision log
- `docs/design/feature-inventory.md`: every planned feature with an ID (e.g. B03, G03, Q01), phase and priority

Mirrors of both docs live in the claude.ai project "Crystal Structrue Development". Keep the two copies in sync when either changes.

## Rules

- **Layering:** only `lumacryst.gui` imports Qt (PySide6). Only `lumacryst.render.*` imports pygfx, wgpu or mitsuba. `core`, `pipeline`, `io`, `builders`, `analysis` and `visual` must run headless.
- **Don't reimplement ASE, pymatgen or ACAT;** wrap them. Reimplemented VASPKIT-style features are clean-room: written from papers and documentation, never from VASPKIT source.
- **Licensing:** our code is BSD-3-Clause. Never add a GPL dependency to the core install. GPL tools (BoltzTraP2, abTEM) may only be separately installed plugins.
- **No network calls** from the app without an explicit user action. Bug reports open a pre-filled GitHub issue in the browser (`lumacryst.support.bug_report`); field ids there must match `.github/ISSUE_TEMPLATE/bug_report.yml` (a test enforces this).
- **Privacy:** pass user-visible reports through `lumacryst.core.paths.redact_home`.
- **Physics features** need a validation case in `validation/` before they count as done.
- **Reference features by ID** in commit messages and PRs, e.g. `feat(B03): supercell step`.
- Python ≥ 3.12. Style is enforced by `ruff check` and `ruff format`. Tests use pytest.

## Commands

```bash
pip install -e ".[dev]"      # core + test tools
pip install -e ".[all,dev]"  # everything incl. GUI and path tracer
pytest
ruff check . && ruff format --check .
lumacryst info
```

## GPU in headless environments

On machines without a working GPU (CI, containers), pygfx needs
`pygfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")` to run on a software adapter. This is also the basis of the app's safe mode (Q04).
