# LumaCryst — Architecture

*v0.3 · 3 Dec 2026 · license BSD-3-Clause · GitHub organization `lumacryst` (to be created)*

Companion to `feature-inventory.md`. Feature IDs below (B03, G03, Q01, …) refer to that document.

---

## 1. Goals and non-goals

**Goals**
1. A free, cross-platform (Windows, Linux, macOS) desktop application for building, visualizing and analysing atomistic structures, from unit cells to million-atom MD.
2. Publication-quality images by default; a one-click path tracer for cover-quality figures.
3. Every capability of ASE, pymatgen and ACAT reachable: polished GUI for common workflows, a live Python console for everything else, and plugins for community additions.
4. Reproducibility: every GUI action is a recorded, editable step that can be saved, replayed, exported as Python, or run headless.

**Non-goals (for 1.0)**
- Running DFT. We prepare inputs and analyse outputs; calculations run elsewhere. Quick ML-potential relaxations (I08) are the only exception.
- Re-implementing ASE, pymatgen or ACAT. We wrap them.
- A web app. Interactive HTML export (G18) covers sharing.

---

## 2. Technology stack

| Layer | Choice | Version at time of writing | Why |
|---|---|---|---|
| Language | Python | supports 3.12–3.14 | NumPy 2.5 needs ≥ 3.12; ASE/pymatgen need ≥ 3.11 |
| GUI | PySide6 (Qt 6) | 6.12 | LGPL, official Qt binding, mature docking/widgets |
| Real-time rendering | pygfx on wgpu-py | pygfx 0.18, wgpu 0.33 | WebGPU → Vulkan / Metal / DX12; modern, BSD-2; avoids deprecated OpenGL on macOS |
| Qt ↔ GPU bridge | rendercanvas | 3.0 | Qt widget canvas + offscreen canvas for headless rendering |
| Path tracing | Mitsuba 3 | 3.9 | BSD; physically based, spectral; CPU (LLVM) everywhere, CUDA on NVIDIA; wheels for Win x64, Linux, macOS arm64 |
| Denoising | Intel Open Image Denoise (`oidn`) | 0.2 | Apache-2.0; makes low-sample path traces clean |
| Science backbone | ASE, pymatgen, ACAT, spglib | ASE 3.30, pymatgen 2026.10.24, spglib 2.8 | See inventory licensing table |
| Plots | Matplotlib (static/export), pyqtgraph (interactive) | — | Both permissive |
| Console | qtconsole + in-process IPython kernel | 5.7 | Proven embeddable console |
| Paths/config | platformdirs | 4.14 | Correct per-OS config/log/cache locations |
| Installers | Briefcase | 0.4 | Builds MSI, macOS .app/.dmg (signing + notarization), AppImage/Flatpak from one config |

**Rule:** pygfx is pre-1.0, so all pygfx usage stays inside `lumacryst.render.realtime`. Nothing else imports it, which lets us patch, fork or swap it without touching the rest of the code.

---

## 3. Layered architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  GUI  (lumacryst.gui)  PySide6: main window, docks, panels, dialogs  │
│        command palette · console · figure composer · bug reporter  │
├────────────────────────────────────────────────────────────────────┤
│  Commands  (lumacryst.commands)  every user action is a Command      │
│        → undo/redo · palette · shortcuts · scripting · CLI         │
├────────────────────────────────────────────────────────────────────┤
│  Pipeline  (lumacryst.pipeline)  Source → Step → Step → … → Data     │
│        non-destructive, cached, evaluated off the GUI thread       │
├───────────────┬──────────────────────┬─────────────────────────────┤
│  Builders     │  Analysis            │  IO                         │
│  (B*, D*)     │  (C, H, J, K, L, M, N)│  (A*, I*) readers/writers  │
│  wrap ASE /   │  wrap pymatgen /     │  wrap ASE / pymatgen +      │
│  pymatgen /   │  ACAT + our own      │  our fast trajectory and    │
│  ACAT + ours  │  algorithms          │  volumetric readers         │
├───────────────┴──────────────────────┴─────────────────────────────┤
│  Visual layer  (lumacryst.visual)  Data → RenderScene description     │
│        styles, colour schemes, bonds, polyhedra, isosurfaces, …    │
├────────────────────────────────────────────────────────────────────┤
│  Render backends  (lumacryst.render)                                 │
│     realtime (pygfx/wgpu) · pathtrace (Mitsuba+OIDN) · export      │
│     (glTF/OBJ/STL/POV-Ray/Blender/HTML)                            │
├────────────────────────────────────────────────────────────────────┤
│  Core  (lumacryst.core)  data model · units · config · logging ·     │
│        plugin registry · diagnostics                               │
└────────────────────────────────────────────────────────────────────┘
```

Dependencies only point downward. `core`, `pipeline`, builders, analysis, IO and `visual` never import Qt, so all of them run headless in the CLI, in Jupyter and in tests.

---

## 4. Core data model (`lumacryst.core.data`)

A **DataCollection** is what flows through the pipeline: one frame of everything the scene knows.

| Object | Contents | Backed by |
|---|---|---|
| `Structure` | positions, numbers, cell, pbc + named per-atom properties (A12) | thin wrapper over `ase.Atoms`; `.to_pymatgen()` / `.from_pymatgen()` on demand |
| `Bonds` | index pairs, periodic image offsets, per-bond properties | NumPy arrays |
| `VolumetricGrid` (implemented) | named 3D channels on one grid (e.g. density + magnetization), grid cell and origin, kind (charge / potential / elf), per-channel units, periodic flag; `DataCollection.volumetric` | NumPy (memory-mapping later for very large grids) |
| `Trajectory` | a frame source (index → `Structure`), with an LRU frame cache | our indexed reader (A05) |
| `Tables` / `Plots` | analysis results (RDF, DOS, bands, …) | pandas-free plain arrays + metadata |
| `Annotations` | labels, measurements, arrows, adsorption-site markers | small dataclasses |

Rules:
- Data objects are **immutable from the outside**. A step returns new objects and shares unchanged arrays (copy-on-write), which keeps undo cheap.
- Units: Å, eV, fs, e internally. Converted only at IO boundaries.

---

## 5. Pipeline (`lumacryst.pipeline`)

Modelled on OVITO's modifier pipeline because it solves undo, reproducibility, scripting and project files at once.

- **Source**: a file, a builder (e.g. `BulkBuilder(element="Pt", lattice="fcc")`) or a database query.
- **Step**: a pure function `DataCollection → DataCollection` with typed, serializable parameters (dataclasses + a small schema). Examples: `Supercell(2,2,1)`, `CleaveSlab(hkl=(1,1,1), layers=4, vacuum=15)`, `AddAdsorbate(site=…, species="CO")`, `ComputeRDF(rmax=8)`.
- **Evaluation**: lazy, per-frame, cached per step. Parameter changes invalidate downstream caches only. Long steps run in a worker pool with progress and cancellation; the GUI never blocks.
- **Serialization**: a pipeline is a JSON document. It is used in four places:
  1. project files (A07) — JSON + NumPy archive in one `.lumacryst` zip,
  2. undo/redo (H05) — the pipeline's history,
  3. Python export (O03) — each step emits the equivalent ASE/pymatgen code,
  4. CLI (O05) — `lumacryst run pipeline.json` or chained flags.
- **Editing atoms by hand** is also a step (`ManualEdit` with a recorded diff), so even mouse edits replay exactly.

---

## 6. Rendering

### 6.1 One scene description, many backends
The visual layer converts data into a backend-neutral **RenderScene**:

| Primitive | Fields |
|---|---|
| `SphereBatch` | centers, radii, colors, material id, pick ids |
| `CylinderBatch` | p0, p1, radii, two-colour split, material id |
| `Mesh` | vertices, normals, faces, per-vertex colour or colour-map + scalar (isosurfaces, polyhedra, Wulff shapes) |
| `Lines` | unit cell, trajectories, k-paths |
| `Volume` | grid + transfer function (F07) |
| `Overlay` | text, legend, colour bar, axes triad, scale bar (screen space) |
| `Camera`, `Lights`, `Materials`, `Environment` | everything needed to reproduce the image |

Because every backend consumes the same RenderScene, a figure framed in the viewport comes out **identical** from the path tracer or an export. A **render recipe** (G16) is simply a serialized RenderScene minus the data.

### 6.2 Tier 1: real-time (`render.realtime`, pygfx/wgpu)
- Atoms and bonds drawn as **ray-cast impostors** (custom WGSL shaders): a quad or box per atom whose fragment shader computes the exact sphere/cylinder surface and depth. Pixel-perfect at any zoom, with one instance buffer per batch. Target: ≥ 1 M atoms interactive on a mid-range GPU.
- Post-processing: SSAO/HBAO ambient occlusion, shadow mapping, outline/silhouette pass (G13), FXAA/TAA, optional depth cueing.
- Picking via an ID buffer (atom/bond/site index per pixel), so H01 measurements and D06 site clicks are exact.
- Offscreen canvas for high-resolution export (G02) and headless CI image tests.

### 6.3 Tier 2: publication path tracing (`render.pathtrace`, Mitsuba 3 + OIDN)
- RenderScene → Mitsuba scene dict (`render/pathtrace/mitsuba_backend.py`). Atoms and bonds are **instanced**: one unit sphere and one unit cylinder per colour, placed by per-atom transforms, so scene load time grows slowly with atom count (plain shapes on the scalar variant, see below). Two-colour bonds are split at the midpoint; the cell is drawn as thin dark cylinders; site markers are not rendered.
- **Camera:** the viewport camera is converted to a backend-neutral `ViewCamera` (eye, forward, up, vertical FOV or orthographic height) by `render.realtime.view.view_camera`, so the path tracer frames exactly what the user framed. Tests check the silhouette against the real-time render (IoU > 0.9, perspective and orthographic, landscape and portrait).
- **Materials (G12):** principled BSDF; glossy (default), matte, metallic (applied to metals only). Colours are converted from sRGB to linear.
- **Lighting (G12):** a constant environment plus rectangular area lights placed in the camera frame at 4× the scene radius. Presets: studio (key and fill), soft, dramatic. Calibrated so that an environment of 1.0 alone reproduces the atom colour (no washed-out carbon).
- Variant selection at run time: `cuda_ad_rgb` (NVIDIA) → `llvm_ad_rgb` (CPU, all platforms) → `scalar_rgb` fallback, each probed with a 4×4 render. `LUMACRYST_MITSUBA_VARIANT` forces one.
- **LLVM on Windows (upstream):** Dr.Jit's CPU backend compiles with whatever LLVM library it finds. With the LLVM installed on GitHub's Windows runners, renders abort with "Failed to materialize symbols: `__real@…`" (constant-pool symbols). If a render child on `llvm_ad_rgb` crashes, the render is retried once on `scalar_rgb`, which is kept for the session. Mitsuba 3.9's scalar variant crashes on instanced shapes, so scenes for it use plain spheres and cylinders (checked identical to the LLVM render: silhouette IoU 1.0). To report to Dr.Jit.
- **Rendering:** progressive passes (16 spp each, different seeds) for progress and cancel; an AOV integrator also writes albedo and shading normals. Quality presets: preview 16, good 64, publication 256 spp.
- **Denoising (G10):** OIDN `RT` filter in HDR mode, guided by the albedo and normal images. The Python binding does not wrap `oidnSetFilter1b`, so we call it from the library the binding loaded; its Linux wheel ships `libtbb.so.12.5` without the `libtbb.so.12` link, so we preload it (`RTLD_GLOBAL`) when the plain import fails. Any denoiser failure keeps the noisy image.
- **Output:** premultiplied RGBA, composited over the chosen background (or kept transparent), converted to sRGB 8-bit; saved at 300 dpi.
- **Every render runs in a child process** (GUI, CLI and tests) (`render/pathtrace/process.py`, `spawn` start method), watched by a `QThread` that relays progress. Mitsuba aborted when called from a Qt worker thread on Windows; a process also keeps a native renderer crash from taking the session down, and makes Stop instant (the child is terminated mid-pass). The child is `python -m lumacryst.render.pathtrace.process` talking pickled messages over stdin/stdout (not `multiprocessing`, whose `spawn` method re-imports `__main__` and fails in Jupyter, stdin scripts and frozen apps). Mitsuba also aborted intermittently on Windows when it shared a process with Qt and wgpu, so nothing but the render child ever imports Dr.Jit.
- **Windows exit crash (upstream):** once `drjit` 1.5.0 (Mitsuba 3.9.1) is imported, Python crashes with an access violation during interpreter shutdown on Windows; the work itself completes. The render child therefore leaves through `lumacryst.core.exit.hard_exit` after delivering its result (on Windows `TerminateProcess`, since even `os._exit` runs DLL detach routines); the CLI and `tests/conftest.py` do the same as a safeguard if Dr.Jit was loaded. To report to Dr.Jit; packaged apps must verify on Windows.
- No ground plane yet (a shadow catcher belongs with G06 cover-art effects).
- Intel Macs: no Mitsuba/OIDN wheels, so tier 2 is hidden there and tier-1 offscreen export is used instead.

### 6.4 Tier 3: export (`render.export`)
glTF/GLB, OBJ/STL (trimesh, pygltflib), POV-Ray (ASE writer as a base), Blender scene script, and a self-contained interactive HTML page (G18).

### 6.5 Prototype findings (2 Dec 2026)
A test scene (CO on Pt(111), 108 atoms) was rendered with both tiers in a CPU-only container:
- **pygfx/wgpu** ran on a software adapter (Mesa llvmpipe) once the `float32-filterable` feature was disabled via `pygfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")`. That flag becomes our **safe mode** (Q04) for machines without a working GPU driver.
- **Mitsuba 3** (`llvm_ad_rgb`, 1200×900, 32 spp) rendered in ~13 s on CPU; OIDN denoising worked once its TBB runtime library was present. The installer must bundle `libtbb`.

---

## 7. GUI (`lumacryst.gui`)

- **Main window**: menu bar, then the **ribbon toolbar**, then the central viewport(s) (multi-viewport layouts, G09); left dock = pipeline editor, right dock = context panel for the selected step/object, bottom dock = console / plots / log.
- **Command system** (`lumacryst.commands`, implemented): every action is a `Command` (id, title, tab, group, icon, shortcut, tooltip, requirements, handler). Menus, the ribbon, the command palette (O07), keyboard shortcuts, undo, scripting and the CLI all go through it, so there is one implementation per action. The full catalogue lives in `commands/catalog.py`; tools not yet built carry their feature ID (`planned="D04"`).
- **Ribbon toolbar** (implemented): tabs Home · View · Build · Surface · Analyze · Electronic · Dynamics · Render, each with labelled groups of icon buttons (Lucide icons, ISC). Double-clicking a tab collapses the ribbon to give the viewport more room.
- **Context-aware tools** (implemented): each command declares requirements (needs a structure / a cell / a slab or cluster / a trajectory / volumetric data / DFT output / a selection). The current context is derived from the data; slabs, wires, clusters and bulk are told apart by vacuum gaps along each lattice direction (≥ 5 Å). Unavailable tools are **greyed out, not hidden**, and their tooltip says why and what to do (e.g. "Needs a slab or cluster; the current structure looks like a bulk.").
- **Builder dialogs**: every builder (bulk, slab, interface, nanoparticle, moiré, defects, …) opens a dialog that collects its parameters with a live preview; *OK* adds the corresponding pipeline step, the structure appears, and from then on the ribbon tools act on it. Re-opening the step reopens the same dialog to change parameters.
- **Selection and context menu**: clicking selects atoms (shift/ctrl to extend, box/lasso selection, select by element/layer/expression via E11). Right-clicking the selection shows everything applicable to it: info (H02), measure (H01), delete / replace element / move (B05, B28), fix (B13), use as adsorption site (D07), colour, hide, and so on. The menu is built from the same command registry, filtered by the selection-aware requirements. Picking uses the ID buffer already written by the impostor shaders. Arrives together with undo/redo (pipeline), since edits must be undoable.
- **Panels are plugins too**: built-in panels register the same way third-party ones do (O04), which keeps the plugin API honest.
- **Console** (O01): in-process IPython kernel with `lumacryst.app`, `scene`, `pipeline`, `atoms` (current frame as `ase.Atoms`) pre-imported. Assigning `atoms` or calling `scene.show(obj)` updates the viewport through the command system (undoable).
- **Threading**: Qt owns the main thread; pipeline evaluation and path tracing run in workers and post results back through signals.
- **Themes**: light/dark, HiDPI aware; colour-blind-safe palettes available everywhere (G14).

---

## 8. Plugin system (`lumacryst.core.plugins`)

- Discovery through Python entry points (group `lumacryst.plugins`) plus a user plugin folder.
- Extension points: `Reader`, `Writer`, `Builder`, `Step`, `Panel`, `Command`, `Exporter`, `RenderBackend`, `ColourScheme`.
- Versioned API (`lumacryst.api` with semantic versioning). Plugins declare the API version they need, and incompatible plugins are disabled with a clear message.
- GPL-licensed tools (BoltzTraP2, abTEM) are offered only as separately installed plugins and are never bundled.

---

## 9. Support and bug reporting (section Q)

- **Report a Bug** (Q01): Help menu + toolbar icon. Opens a dialog showing exactly what will be shared: app version, OS, Python, GPU adapter and driver, library versions, the last 200 log lines and, optionally, the current structure. On submit, it opens `github.com/lumacryst/lumacryst/issues/new` with a pre-filled issue form. Logs too long for a URL are copied to the clipboard with a prompt to paste them. **No network call is made by LumaCryst itself.**
- **Crash handler** (Q02): `sys.excepthook`, Qt message handler and wgpu device-lost callbacks write a report to the platformdirs log folder and offer the bug dialog on next start.
- **Diagnostics** (Q03): "Copy system info" and a GPU self-test (renders a known scene, checks the pixels).
- **Safe mode** (Q04): `--safe-mode` flag or automatic after a GPU crash; uses the software adapter path validated in the prototype.
- **Logging**: rotating log files per session in the platformdirs log directory.

---

## 10. Repository layout (monorepo `lumacryst/lumacryst`)

```
lumacryst/
├── src/lumacryst/
│   ├── core/          data model, units, config, logging, plugins, diagnostics
│   ├── pipeline/      sources, steps, evaluator, cache, serialization, codegen
│   ├── io/            readers/writers, fast trajectory + volumetric readers
│   ├── builders/      bulk, slab, adsorbates (ACAT), nanostructures, defects, moiré, …
│   ├── analysis/      symmetry, bonding, electronic, mechanical, MD, structure ID
│   ├── visual/        styles, colour schemes, RenderScene construction
│   ├── render/
│   │   ├── realtime/  pygfx/wgpu backend + WGSL shaders
│   │   ├── pathtrace/ Mitsuba + OIDN backend
│   │   └── export/    glTF, OBJ/STL, POV-Ray, Blender, HTML
│   ├── commands/      command registry + built-in commands
│   ├── gui/           main window, docks, panels, dialogs, console, bug reporter
│   ├── cli/           `lumacryst` command-line entry point
│   └── api/           stable public API for scripts and plugins
├── tests/             unit, integration, GUI (pytest-qt), image-regression
├── validation/        reference calculations + expected results for physics features
├── docs/              user guide, gallery, API reference (Sphinx or MkDocs)
├── examples/          example structures and scripts used by the gallery (O10)
├── packaging/         Briefcase config, icons, signing scripts
├── .github/           CI workflows, issue forms (bug, feature), PR template
├── pyproject.toml
├── LICENSE            BSD-3-Clause
├── CITATION.cff
├── CONTRIBUTING.md
└── CODE_OF_CONDUCT.md
```

---

## 11. Quality: testing, CI and validation

- **CI matrix** (GitHub Actions): Windows x64, Ubuntu x64, macOS arm64 × Python 3.12 / 3.13 / 3.14.
- **Unit tests** for every step and builder (pytest); **GUI tests** with pytest-qt; **image-regression tests** using the offscreen software adapter (the same path as safe mode), comparing against reference images with a tolerance.
- **Physics validation** (`validation/`): each analysis feature (elastic constants, effective masses, work function, optical spectra, defect energies, …) ships with a reference dataset and an expected result from the literature or an established code. Features don't count as "done" until validated.
- **Performance budget tests**: load + first frame for 1 M atoms; RDF on 100 k atoms; isosurface on a 300³ grid.
- Style: ruff (lint + format), mypy on `core`, `pipeline` and `api`.

---

## 12. Packaging and distribution

- `pip install lumacryst` (pure-Python wheel; dependencies from PyPI) for power users.
- Standalone installers built by Briefcase in CI: Windows MSI, macOS .dmg (arm64; Intel build without tier 2), Linux AppImage + Flatpak.
- **Code signing** is needed to avoid OS security warnings: Apple Developer Program (macOS notarization) and a Windows signing certificate or Azure Trusted Signing. These cost money; budget for them, or seek sponsorship (e.g. NumFOCUS affiliation later).
- conda-forge recipe after 1.0.
- Native libraries to verify inside installers: Mitsuba/Dr.Jit LLVM backend, OIDN + TBB, wgpu-native, spglib.

---

## 13. Phase 0 — scope and acceptance criteria

**Deliverable:** a signed-or-unsigned test build on all three platforms that a colleague can install and try.

| # | Criterion |
|---|---|
| 1 | Repo, license, CI matrix green on Windows / Linux / macOS |
| 2 | Opens CIF, POSCAR/CONTCAR, XYZ/extXYZ, PDB and LAMMPS data via drag-and-drop or File → Open (A01, A08) |
| 3 | Impostor sphere + cylinder renderer with ambient occlusion and outlines; 1 M atoms rotate smoothly on a mid-range GPU (E01, E02, G01) |
| 4 | Unit cell, ball-and-stick and space-filling styles; CPK/Jmol/VESTA colours (E03, E09) |
| 5 | Screenshot export at 4× screen resolution with transparent background (G02) |
| 6 | Pipeline skeleton with two real steps (`Supercell`, `Wrap`) and undo/redo (O02, H05) |
| 7 | Report a Bug dialog, crash handler, diagnostics, safe mode (Q01–Q04) |
| 8 | Installers produced by CI for all three platforms |

Path tracing (tier 2) starts in Phase 1 using the prototype as its seed.

---

## 14. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| pygfx/wgpu API changes (pre-1.0) | Renderer breakage | Pin versions; isolate in `render.realtime`; contribute fixes upstream |
| Older/odd GPU drivers (especially Windows laptops) | Crashes on startup | Safe mode, GPU self-test, crash handler that auto-suggests safe mode |
| Packaging the scientific stack cross-platform | Installer failures | Build installers in CI from day one; smoke-test each artifact on clean VMs |
| Mitsuba scene load time for 100k+ atoms | Slow path tracing | Instanced shapes; cap atom count with a warning; tier-1 high-res as fallback |
| Scope (210 features) | Burnout, nothing ships | Strict phases; H features first; release early (0.x) to gather users |
| Physics correctness of reimplemented VASPKIT features | Wrong published numbers | `validation/` suite; features gated on validation |
| Single-maintainer bus factor | Project stalls | GitHub organization, contributor docs, plugin API so others can add features |

---

## 15. Decision log

| Date | Decision |
|---|---|
| 2 Dec 2026 | **Slices (F02):** a slice is the lattice plane hkl·x = s (fractional), s ∈ [0, 1) in units of d_hkl. It is sampled over the plane's own 2D lattice (a Gauss-reduced basis of the lattice vectors in the plane), so the image is periodic and has no blank corners. Interpolation is cubic with wrap-around (scipy.ndimage); non-periodic grids give NaN outside. Of the equivalent planes s + m, the one through the middle of the cell is drawn, with the 2D cell over the 3D cell and its corner on a translate of the plane lattice, so the 2D map and the translucent plane in the 3D view (a `MeshBatch` with role "plane", shown while the Slices window is open) match. Colours: viridis, or RdBu_r centred on 0 for signed data; log scale for densities. Atoms within a tolerance of the plane are drawn with element colours. Validation: grid-layer slices are exact, oblique slices of an analytic field in a triclinic cell agree to 1e-5, every sample lies on its plane, the 2D-cell area equals V/d_hkl, and the atom counts on NaCl (001)/(111) are as expected. |
| 2 Dec 2026 | **VASP inputs (I01-I04):** **POTCARs** are never shipped. The user picks their library folder once. It is stored in `core/settings.py` (JSON in the platformdirs config folder; `LUMACRYST_CONFIG_DIR` overrides it, and the tests always use a temporary one). Both the VASP layout (`potpaw_PBE.54/Fe_pv/POTCAR[.gz]`) and pymatgen's (`POT_GGA_PAW_PBE_54/POTCAR.Fe_pv.gz`) are recognised, as a set or as a folder of sets (the newest PBE set is the default). POTCAR choices come from pymatgen's input-set files (MPRelaxSet, PBE54Base, PBE64Base). Their names are pymatgen's, and we do not call any of them "VASP recommended". Headers give ENMAX and ZVAL: ENCUT = 1.3 × the largest ENMAX (rounded up to 10 eV), and NELECT is reported. Without a library, or when a symbol is missing, `POTCAR.spec` is written and the notes say why. **INCARs** are our own annotated templates (every line carries a comment, ASCII only), following the VASP manual. MAGMOM and U values follow the Materials Project rules, read from pymatgen's config: U when the most electronegative element is O or F. Spin is on automatically for 3d/4f/5f magnetic elements; antiferromagnetic orders are I04 below. Slabs keep their cell (ISIF = 2) and get a dipole correction along the vacuum, centred on the slab even when it wraps across the boundary. Atoms are grouped by element before anything is built, so POSCAR, MAGMOM, LDAU lists and POTCAR share one order. **k-points:** Γ-centred, N_i = max(1, ⌈\|b_i\| / spacing⌉) (VASP's KSPACING rule), one k-point along vacuum (> 5 Å) and Γ only for molecules. The DOS task uses a 2× denser mesh. **Band structures** write `1-scf` and `2-bands` on the standard primitive cell of the Setyawan–Curtarolo path (bulk only for now; hybrids, see I06 below). **Validation:** POTCAR symbols, U per element and MAGMOM equal pymatgen's MPRelaxSet for five compounds; meshes equal the KSPACING rule for all seven lattice systems; every written file is read back by pymatgen's parsers; POTCAR assembly is checked with a fake library (`tests/fake_potcars.py`, made-up numbers, no VASP data). |
| 2 Dec 2026 | **Effective masses and Brillouin zones (J04, C08, part of I02):** Effective masses are fitted by us, not with sumo, whose dependencies are heavy and pinned, for a few lines of textbook physics. The fit is E₀ + c·k² at high-symmetry extrema (where dE/dk = 0), or a full parabola across an extremum that falls between k-points. Each fit uses the 3 nearest points by default, and fits are reported with their span and RMS. Every band within 2 meV of the edge is included (Si: heavy and light holes), each direction is reported once although Γ recurs on the path, and a non-magnetic spin-polarised run reports one channel. Validation: exact parabolas return their mass to 1e-9; a GaAs-like Kane band shows that the error scales as step² (≈ 20 % at a 0.04 Å⁻¹ spacing, which the dialog warns about); Si m_l = 0.937 (exp. 0.916). **k-paths:** from the calculation (labels and breaks), Setyawan–Curtarolo via pymatgen (standard primitive cell), or Hinuma via seekpath directly (MIT, now a dependency), so the zone, the points and the cell always come from the same primitive cell. Latimer–Munro was left out: its labels are generic. A standard path for a different cell setting shows a warning and offers the primitive POSCAR next to the line-mode KPOINTS (ASCII only). **Zone:** pymatgen's Wigner–Seitz cell, drawn with matplotlib 3D (orthographic, rotatable). Validated for all seven lattice systems: the zone volume equals the reciprocal cell volume, Γ is inside, no path point lies outside, and KPOINTS round-trips. `analysis/symmetry.py` now holds the space-group label used by the GUI. |
| 3 Dec 2026 | **Nanoparticles, particle sites, coverage (B07, D05, D08):** **Builder** (`builders/nanoparticles.py`): ASE's `Icosahedron`, `Decahedron`, `Octahedron` and `wulff_construction`, plus our own sphere cut around the atom nearest the centre of a bulk block. The result is converted to a plain `Atoms`, because ASE's `Cluster` class fails on slicing. It is centred with vacuum on every side and periodic, ready for plane-wave codes, and is a `BuildSource` ("nanoparticle"). **Sites** (`find_cluster_sites`, chosen automatically for structures classified as clusters or molecules): surface atoms lie within 0.6 Å of a plane of the convex hull. They are triangulated through the convex hull of their directions from the centre (a spherical Delaunay triangulation), which assumes a star-shaped particle. Re-entrant grooves (Marks decahedra) are bridged, and sites inside them are missed (documented). Edges and triangles are classified as on slabs: bridge; fcc or hcp, with hcp when an atom lies below along the inward normal; 4-fold from two triangles that share a square diagonal. Morphology counts the distinct hull planes an atom lies on (vertex ≥ 3, edge 2, facet 1). For on-particle sites the substrate is every metal atom. On slabs the tolerance for calling a hollow close-packed was relaxed from 0.05 to 0.1 d0, so rattled or relaxed hollows keep their fcc/hcp name (bcc(110) 3-fold hollows differ by 0.155 d0); the slab comparison with ACAT is unchanged. **Coverage** (`analysis/coverage.py`): adsorbate molecules come from natural cutoffs × 1.1 across periodic boundaries. The binding atom is the heavy atom nearest the substrate (H only for pure-H adsorbates, so CH3 binds via C). The site is the one whose axis passes closest, on the bare substrate; height and offset are reported. Coverage is molecules per on-top site. The analysis and the window use the current structure, edits included. **Validation** (`validation/catalysis.py`, a new CI step): magic numbers of icosahedra, cuboctahedra and octahedra; sphere contents; Euler's V − E + F = 2 for six particles and the textbook site counts (icosahedra 55 and 147, cuboctahedron 55); 147-atom icosahedron with 12/60/20 vertex/edge/facet atoms; random layers of six adsorbates on Pt(111), Pt(100) and Ru(0001) give the placed sites and agree with ACAT's `SlabAdsorbateCoverage`; on particles, the placed sites with their morphology. |
| 3 Dec 2026 | **Trajectories and MD analysis (A05, M01–M03):** **Reading** (`io/trajectory.py`): text formats are scanned once for each frame's byte range: atom-count lines for XYZ, `ITEM: TIMESTEP` for LAMMPS dumps, `Direct configuration` lines for XDATCAR, with the 7-line header reused or, in variable-cell files, taken from before each frame. A frame is parsed by ASE from its block alone, with an LRU cache of 64 frames. `.traj` has its own random access; other multi-frame formats are read whole. A file with one frame is a plain structure. Indexing failures fall back to the plain reader. `DataCollection.trajectory` holds the reader and `metadata` the frame, the frame count (which enables the Dynamics tools) and the time step when the file has one (extended-XYZ `time`). **Frames in the pipeline:** the evaluator's cache key is (source, frame, step prefix). A frame other than 0 starts from frame 0's data with that frame's atoms (bonds detected again), then the same steps run, so edits apply to every frame. The frame is view state (`Document.set_frame`): saved in projects, not undoable. **Playback:** a timeline widget with a QTimer. **Analysis** (`analysis/md.py`) uses the frames as stored in the file, not the edited ones, so it stays fast and does not depend on the steps. RDF: ASE's neighbour list (images included, so r_max may exceed half the cell); histograms with exact shell volumes and the per-frame volume. The normalisation is that of LAMMPS and ASE (N_a N_b / V), so partials are symmetric and sum to the total. MSD: unwrapping by minimum-image steps in the later frame's cell; mass-weighted drift removal; FFT MSD over all origins (Calandrini et al. 2011); D from a least-squares line over 10–50 % of the longest lag by default, with d = number of directions. The fit's standard error is reported, with a note that it underestimates the real uncertainty. **Validation** (`validation/md.py`, a new CI step): random-access frames equal ASE's sequential reading for four formats; a variable-cell XDATCAR; RDF equals ASE's `get_rdf` to 1e-13; sum rule; fcc coordination 12/18/42; ideal gas g = 1 within 3 %; FFT MSD equals the definition; ballistic motion is exact; isotropic and anisotropic Brownian D within 3 %; drift removal. |
| 3 Dec 2026 | **Polyhedra, planes, labels, axes (E05, E06, E10):** all are style settings (saved with projects, not undoable edits) turned into RenderScene primitives by `visual/decorations.py`. **Polyhedra:** for each displayed copy of a central atom, the convex hull (scipy Qhull) of its bonded-neighbour vectors (bond offsets give the right images), computed once per atom and translated; triangles wound to their outward normals; flat-shaded meshes (role "polyhedron") per element colour; edges between triangles of different planes only, so square faces show no diagonal; coplanar neighbours give a flat polygon, collinear ones nothing. Automatic centres: elements whose atoms have 3–8 neighbours, all more electronegative (pymatgen's Pauling values), which gives TiO6 in SrTiO3 and rutile and leaves out 12-coordinate Sr. **Lattice planes:** the plane h·f = d (fractional f; d in units of d_hkl from the origin, VESTA's convention) is intersected with the box of displayed cells; corners ordered around the centroid, a translucent mesh (role "lattice-plane") with an outline. **Labels:** a `LabelBatch` (positions, texts, size in Å). In pygfx they are world-space `Text` objects turned to face the camera every frame (`SceneGraph.face`) and drawn without depth test. Screen-space text was tried first: it does not render on the software adapter used by safe mode and CI. Labels scale with zoom like the atoms. Only home-cell atoms are labelled. The path tracer leaves labels out. **Axis triad:** a second small scene (three lines with letters, along the cell vectors or x, y, z) rendered after the main pass into a 90 px rectangle in the bottom-left corner, with an orthographic camera that copies the main camera's rotation. It is drawn in the view only, not in exported images. |
| 3 Dec 2026 | **Measurements and symmetry (H01, C01–C03, C05, B04):** **Measurements** (`analysis/geometry.py`) are made on points, not atom indices, so the view measures between the images that were clicked (the scene graph reports the centre of the clicked instance); for atoms given by index (selection, scripts) each next atom is taken at the image nearest the previous one (`find_mic`), which equals ASE's minimum-image values. Angles use atan2 of |u×v| and u·v (accurate near 0° and 180°); dihedrals follow IUPAC, in (−180°, 180°]. Measure is a checkable tool (M) with a dock: choose distance, angle or dihedral, then click; clicking the same atom twice is ignored, empty space starts again, edits clear the picks. Lines are `LineSegments` with `dashed` and `on_top` (no depth test), which the path tracer leaves out. **Symmetry** (`analysis/symmetry.py`) is spglib's dataset with tolerances `symprec` (default 0.01 Å; presets 1e-5, 1e-3, 0.01, 0.1) and `angle_tolerance` (5°). Wyckoff multiplicities are given for the conventional cell (orbit size × N_conventional / N). Letters are in spglib's standard setting (origin choice 1 for groups with two). Slabs get the space group of their 3D cell, with a note. Molecules (no periodic cell) get their Schoenflies point group from pymatgen's `PointGroupAnalyzer`. **Cells** are steps: `StandardCell` (spglib `standardize_cell`, `no_idealize`: the lattice keeps its orientation and atoms their relaxed positions; fixed flags and moments are dropped) and `Symmetrize` (ASE's `refine_symmetry`: same cell setting and atom order, refused if an atom would move more than 0.5 Å; fixed flags kept). **Validation** (`validation/symmetry.py`, a new CI step): nine crystals built from Wyckoff positions with ASE's own space-group tables come back with the same group and letters; tolerance and symmetrize behave as described; primitive and conventional counts and volume ratios for fcc, bcc, diamond, rock salt and hcp; nine molecular point groups (including D∞h, C∞v and Ih); 300 random chains in a triclinic cell match ASE to 1e-13. |
| 3 Dec 2026 | **Project files (A07):** a `.lumacryst` file is a zip: `project.json` (format version, app version, the pipeline as in §5, the view: style without transient fields such as the open slice plane, and the camera state) plus `files/<k>/<name>`, one folder per original folder, so names that repeat (three CHGCARs for AB − A − B) do not collide and companion files stay next to their data file. **What is embedded:** every file the pipeline reads (the file source and files named by steps, through `Step.file_paths()` / `Step.relocate()`) and the files the readers look for next to them (OUTCAR and its INCAR, KPOINTS next to a vasprun.xml, OUTCAR/vasprun.xml next to volumetric files for E_F), found by the same lookup functions the readers use. Already-compressed files are stored, others deflated; the zip is written to a `.part` file and renamed, so a failed save never leaves a broken project. Above 300 MB the app asks whether to embed or link; linked files are looked for at their absolute path, then at their path relative to the project. **Opening:** embedded files are unpacked once per content (hash of names and CRCs) into the cache folder (`LUMACRYST_CACHE_DIR` overrides it); unsafe names (absolute, `..`) are refused; a project from a newer format version is refused with a message. The document is rebuilt by applying the saved steps one by one, so each can be undone. Structures from scripts (in-memory sources) are saved as extended XYZ, atoms only. Unknown or invalid style entries are ignored, so projects stay readable across versions. **Modified** = the pipeline state or style differs from the last save/open (states are values, so undoing back to the saved state clears it); replacing or closing modified work asks Save / Discard / Cancel. |
| 3 Dec 2026 | **Free-energy corrections (D16):** the thermodynamics is ASE's (`HarmonicThermo` for adsorbates, `IdealGasThermo` for gases); `analysis/thermo.py` chooses the modes and reports. **Adsorbates:** every real mode is a harmonic oscillator, F = E + ZPE + ∫Cv dT − TS. **Gases:** the 3N − 6 (3N − 5 linear, 0 monatomic) highest real modes are vibrations, the rest (VASP prints all 3N) are taken as translations and rotations, with a warning if one of them is above 100 cm⁻¹; G = E + ZPE + ∫Cp dT − TS at pressure p. Linearity and the rotational symmetry number come from pymatgen's `PointGroupAnalyzer` (D∞h → 2, C∞v → 1), for a molecule made whole across the cell boundary; bulk crystals and slabs are refused. The spin S defaults to half the OUTCAR's cell moment, rounded to a half-integer. **Soft modes:** an optional floor (50 cm⁻¹ offered) raises lower modes to it, since such modes dominate the entropy and are not harmonic; it is off by default and the result warns when soft modes are present. Imaginary modes are always left out and reported (above 50i cm⁻¹ as "not a minimum"). **Reading:** VASP prints each mode twice (before and after division by √mass), so modes are read once by index; ASE's `read_vib_freq` returns both copies. The structure and energy are the first (undisplaced) configuration of the OUTCAR. **Validation** (`validation/thermo.py`, a new CI step): with experimental fundamentals and geometries, S°(298.15 K, 1 bar) of H₂O, CO, N₂, O₂ (triplet), CO₂, NH₃ and CH₄ is within 0.25 J/mol/K of NIST-JANAF and H(298) − H(0) within 0.02 kJ/mol; S, ∫C dT and ZPE equal the textbook formulas written out independently (5·10⁻⁷, the difference between CODATA 2014 and 2018 constants); the classical and low-temperature limits hold; symmetry numbers are right for all seven gases. |
| 3 Dec 2026 | **Elastic constants (K01, K02):** stress–strain only. The energy–strain route needs about three times as many runs for the same tensor and its second derivatives are noisier; it is left out until someone needs it (EMT energies are used to *validate* the stress fit). **Fit** (`analysis/elastic.py`): pymatgen's `ElasticTensor.from_pseudoinverse` (least squares over all pairs) after subtracting the undeformed cell's residual stress; every one of the six strain components must appear or the fit is refused. The raw tensor is kept and also symmetrised (Voigt symmetry, then `fit_to_structure` with the point group); a symmetrised tensor that differs from the raw one by more than a few GPa, strains above 3 %, a residual stress above 1 GPa and a clearly asymmetric raw tensor are warnings; the RMS misfit of the stresses is reported. **Stability** is Born's condition in its general form, all six eigenvalues of C positive (Mouhat & Coudert 2014), not the per-system inequalities. **Moduli:** Voigt, Reuss, Hill K and G; E = 9KG/(3K+G) and Poisson's ratio from the Hill values; universal anisotropy A^U = 5 G_V/G_R + K_V/K_R − 6; pymatgen's Debye temperature; Zener ratio and Cauchy pressure for cubic crystals; Reuss averages and derived moduli are not reported for unstable tensors. **Conventions** (`io/elastic.py`): stresses in GPa, tensile positive. VASP prints kB with the sign of a pressure, so stress = −0.1 × value (pymatgen's `vasp=True`); ASE stresses are converted from eV/Å³. Strains are never taken from folder names: each run's Green–Lagrange strain is computed from its cell and the reference cell (rotations give zero strain), and runs with no strain are the reference. **Inputs:** each Voigt component alone at ±½ and ±1 × the chosen strain (default 1 %), F = sqrt(I + 2E) so the written cell has exactly that Green–Lagrange strain; bulk only (vacuum would be strained); ions relaxed by default (needed for any crystal whose atoms are not all at inversion centres). **Validation** (`validation/elastic.py`, a new CI step): Materials Project PBE strain–stress data for Cu (pymatgen test set) give C11/C12/C44 within 0.6 % of pymatgen's own fit; EMT Cu stress-fit Cij equal the finite-difference second derivatives of the EMT energy density within 0.3 % and (C11 + 2 C12)/3 equals the EOS B0 (K04) within 0.2 %; relaxed hcp Cu obeys the hexagonal relations (C66 = (C11 − C12)/2 …) within 0.3 GPa before symmetrisation; the eigenvalue test agrees with the cubic Born conditions on 500 random tensors; VASP-sign input reproduces pymatgen's `vasp=True` result; written cells carry the requested strains to 1e-16. |
| 2 Dec 2026 | **Equations of state (K04):** the fits are pymatgen's `EOS` (Birch–Murnaghan, Vinet, Murnaghan, Birch, Poirier–Tarantola, deltafactor, numerical); `analysis/eos.py` adds the bookkeeping. Points are normalised per atom (default; runs of different cells of one compound fit together) or per cell (same atom count only); different compounds are refused. A fit needs 4 points; fewer than 6, a minimum outside the sampled volumes, a range under 2 % on one side of V0 and a negative B0 are reported as warnings. A reference structure (the current one in the app) is scaled isotropically to V0; a cubic cell gives a0. **Points** (`io/eos.py`): VASP runs give energy(σ→0) of the last ionic step (pymatgen's `Vasprun.final_energy`, or ASE's OUTCAR reader when there is no vasprun.xml), folders mean the run inside; multi-frame files with energies give one point per frame; tables are volume, energy[, atoms]. **Making the points:** strained copies of a bulk crystal (volume factors 1 ± span, isotropic, fractional coordinates kept) written as VASP inputs in V_0.940 … folders, static or with the atoms relaxed in each cell; slabs and molecules are refused (their vacuum would be scaled too). **Plot:** E(V) with the curve, V0, a results box and a residual panel. **Validation** (`validation/eos.py`, a new CI step): textbook Birch–Murnaghan, Vinet and Murnaghan data come back to 1e-13; EMT copper matches ASE's `EquationOfState` (V0 11.5654 Å³, B0 134.39 GPa) and the finite-difference V d²E/dV² (134.48 GPa) without any fitted form; four forms agree within 3 %; primitive + conventional cells per atom give the primitive result and a0 = 3.5898 Å; warnings fire; strained POSCARs have exactly the requested volumes. |
| 2 Dec 2026 | **Density differences (F03):** `analysis/difference.py`. The current grid plus Σ weight × other grids (default weights −1, so AB − A − B), point by point: the grids must have the same number of points and the same cell (within 10⁻³ Å) and the same periodicity, otherwise the user is told to run every part with the cell and NGXF/NGYF/NGZF of the whole system. Charge files are already in e/Å³, so the electron count of every term and of the result are reported (the result should integrate to N_AB − N_A − N_B, normally 0). In the app the difference is a pipeline step (`DensityDifference`: file paths, weights, channel; JSON-serialisable, undoable) that puts "difference" first among the grid's channels, so the isosurface panel shows its ± lobes and the slices and planar-average windows work on it. **Charge displacement** Δq(z) (Belpassi et al. 2008) is the cumulative planar integral of the difference, in the planar-average window and the CLI. **Writing:** `io.volumetric.write_volumetric`: VASP format (charge × cell volume, as VASP stores it; other data as is) or Gaussian cube in atomic units. The arithmetic itself is plain NumPy on our arrays; pymatgen's `VolumetricData` arithmetic is the reference. **Validation:** on CHGCAR files of a CO/Pt(111)-like Gaussian model in which the bonded system moves 0.35 e upwards, AB − A − B equals pymatgen's arithmetic (7·10⁻⁷ relative), conserves charge (10⁻⁸ e), and Δq(z) recovers −0.3499 e between the two sites; mismatched grids and cells are refused; CHGCAR_diff and cube files read back unchanged. |
| 2 Dec 2026 | **Planar averages and work function (F05, D17):** `analysis/potential.py`. Planar averages are means over the grid planes with one index fixed (lattice planes, so any cell works); their position is the distance along the planes' normal, f·V/\|a_j×a_k\|. The macroscopic average (Baldereschi–Baroni–Resta) convolves with one or two boxes, integrating the periodic linear interpolant exactly; the default box is the commonest spacing between atomic layers. **Vacuum level:** inside the widest gap between atoms (≥ 5 Å) the plateaus are the stretches of ≥ 2 Å where the planar average changes by < 0.01 eV/Å. One level gives Φ = V_vac − E_F; two levels more than 0.02 eV apart (a dipole correction, or an asymmetric slab) give a work function for each surface, top (above the highest atom) and bottom. Nothing flat: the middle third is used and the result says the vacuum is too thin. A fixed fraction of the gap was tried first and rejected: on Dy(0001) the potential is still rising 8 Å from the surface. pymatgen's `WorkFunctionAnalyzer` is the reference rather than the engine: it needs a POSCAR, LOCPOT and OUTCAR by name, averages along c only and reports a single vacuum level. **E_F** comes from the last "E-fermi" of the OUTCAR next to the volumetric file (same suffix first), else the vasprun.xml. **Spin-polarised LOCPOTs** hold one potential per spin (as pymatgen now reads them), not total and difference: channels "potential up/down" (fixes the earlier "potential difference" label). **Test data:** pymatgen's Dy slab LOCPOT, block-averaged in the surface plane (planar averages along c unchanged to 1e-13; 16.6 MB → 70 kB). **Validation:** planar averages equal pymatgen's on all three axes and an analytic triclinic field; the macroscopic average removes a cosine of its period and applies the box's sinc factor to a slow sine; Φ(Dy) = 3.182 eV against pymatgen's 3.186 eV (3.4 meV); the macroscopic average is flat inside the slab and within 0.04 eV of pymatgen's bulk-like average; a synthetic dipole step of 0.6 eV gives two work functions 0.6 eV apart. |
| 2 Dec 2026 | **Magnetic moments (L04, E07):** `DataCollection.magnetism` holds a `MagneticMoments` of plain arrays (`core/magnetism.py`): per-atom moments as (N, 3) (collinear runs along z), their s/p/d/f parts, the cell moment, the starting moments and the final energy. Site tables are parsed by pymatgen's `Outcar`; the cell moment is the last "number of electron … magnetization" line (a vector for non-collinear runs). Starting moments are MAGMOM from the INCAR next to the OUTCAR, or VASP's default of 1 μB per atom when a spin-polarised INCAR has none. An OUTCAR opens on its own (final ionic step via ASE) and is picked up next to a vasprun.xml (same suffix first). Steps keep the moments while the atoms are the same; Supercell tiles them, Delete keeps the rest. **Analysis** (`analysis/magnetism.py`): the order is decided by the 3d/4f/5f atoms (all atoms when there are none) above 0.1 μB, so small induced moments on O do not turn a ferromagnet into a ferrimagnet; collinear within 10°; compensated below 0.05 μB per magnetic atom. Each atom is checked against its starting moment: kept, flipped, quenched or induced; a flipped or quenched atom means the run's energy belongs to another order. Site moments are integrated in RWIGS spheres and are not expected to add up to the cell moment (said in the window). **Arrows:** cylinder shaft + cone head (a closed `MeshBatch`, role "arrow"), centred on the atom; automatic scale makes the largest arrow stick out 0.7 Å on each side; vermillion up / blue down (Okabe–Ito), non-collinear in five shades by z; drawn by both renderers. **Exchange constants are deferred:** the released pymatgen `HeisenbergMapper` (2026.10.24) needs all orderings in one supercell and groups bonds by length, so it cannot fit the I04 orders, which come in different cells. pymatgen rewrote it on 30 Nov 2026 (parent cell, mixed supercells, symmetry-distinct bonds, least squares with leave-one-out error), on master only; we wrap it once released rather than write our own (owner's decision). **Validation:** site moments equal an independent parse of the OUTCAR tables (collinear, and x/y/z of a spin-orbit run); the default-MAGMOM rule reproduces the first cell magnetization VASP prints; NiO with SOC is a compensated antiferromagnet with 1.671 μB on Ni; an isolated Fe atom that collapsed from 1 μB is flagged as quenched; a vasprun.xml brings its OUTCAR's moments. |
| 2 Dec 2026 | **Antiferromagnetic orders (I04):** `analysis/magnetic_order.py` describes a collinear order as neutron crystallographers do: a propagation vector q in {0, ½}³ (reciprocal basis of the given cell) and a sign per magnetic atom, moment = m_j s_j cos(2π q·n). q = 0 keeps the cell; each of the seven other q's gives the one cell of twice the volume whose translations n have 2q·n even, Minkowski-reduced in the periodic directions (never doubled along vacuum). **Symmetry-distinct orders** are found exactly, without comparing structures: an operation (R, t) of the non-magnetic crystal maps q to R⁻ᵀq and the signs to permuted signs times (−1)^(2q'·L) (L the lattice vector an atom lands in); with a global spin flip this gives each order's orbit and one representative per orbit. Only compensated orders (zero net moment per element) are listed; sign patterns are tried for up to 8 magnetic atoms per cell, beyond that only q ≠ 0 with one sign per cell. **Names:** an order is called by its classic name only when it is a simple up-down alternation of sheets (found by searching Miller indices up to 2 on a 2×2×2 block of the magnetic cell) and its first two neighbour shells match: A/C/G (2/4/6 of 6 antiparallel), fcc type I (8 of 12, 0 of 6) and type II (6 of 12, 6 of 6), bcc B2 (8 of 8). Everything else is "AFM n" with q, sheets, antiparallel neighbours and cell size. **Inputs:** `VaspSettings.magnetic_order`; MAGMOM takes the Materials Project magnitudes with the order's signs (non-magnetic elements 0); moments already stored in a structure are used as they are. Band paths of a magnetic cell are computed with the spins as different species (pymatgen `Species(spin=)` for Setyawan–Curtarolo, typed atoms for seekpath), so NiO type II gets its rhombohedral path, and hybrid meshes use the same moments. **Validation:** for six cells (cubic and tetragonal perovskite, NiO primitive and conventional, bcc Cr, rutile MnF₂) a brute-force build of every compensated configuration grouped by pymatgen's StructureMatcher (tight tolerances, spins as species) gives exactly our list, one order per group; the named orders equal their textbook sign formulas; NiO type II has R-3m (166) magnetic symmetry; MnF₂'s observed order is in the list. |
| 2 Dec 2026 | **Hybrid band structures (I06):** hybrids cannot be run non-self-consistently from a CHGCAR, so the band step repeats the SCF with the path added at zero weight (the scheme in the VASP manual). `1-scf` writes WAVECAR (LWAVE = .TRUE.); `2-bands` starts from it (ISTART = 1, no ICHARG) and its KPOINTS is our own explicit Reciprocal file: the irreducible points of the SCF's Γ-centred mesh with integer weights, then `hybrid_divisions` points per path segment (default 12) with weight 0 and labels at the corners. The irreducible points come from spglib's `get_ir_reciprocal_mesh` (time reversal on); atoms are typed by element and magnetic moment, so magnetic order lowers the symmetry. Our own writer is used because pymatgen's writes "None" for unlabelled points. A hybrid DOS is a self-consistent run on the denser mesh. The band reader uses KPOINTS labels for explicit lists too, so these runs come back labelled. **Validation:** the irreducible set equals an independent reduction (orbits of the integer mesh under the crystal rotations and −k) in count and weights for six cells, including the textbook 29 points of fcc Si 8×8×8 and AFM-I Ni (40 points against 20 for the ferromagnet); pymatgen reads the written file back with 512 total weight and the zero-weight path. |
| 2 Dec 2026 | **Electronic structure (A03, J01-J03):** `DataCollection.electronic` holds an `ElectronicStructure` of plain arrays (`core/electronic.py`: Bands, DOS, GapInfo); pymatgen parses vasprun.xml, nothing pymatgen-specific is kept. **Band paths:** line-mode KPOINTS, explicit lists that walk in regular steps, and the zero-weight k-points of hybrid runs. Path length is computed by us: repeated joint points and jumps (> 4 regular steps, e.g. K\|U) add no length. **Labels:** from a KPOINTS next to the vasprun, else Γ plus pymatgen's Setyawan–Curtarolo points when the cell is the standard primitive one. **Gap:** our own analysis from occupations (`analysis/electronic.py`). A band filled at some k-points and empty at others means a metal, even when filled and empty states are far apart on a coarse mesh. On pymatgen's LiFePO₄ test run this disagrees with pymatgen's quick estimate (2.54 eV "gap"); the edges agree and the validation documents why. **Electron count:** uses the code's integrated DOS, because narrow core states (Li 1s) fall between DOS grid points; NELECT is reproduced within 0.003 e. **DOS of a band-path run** is not shown (k-points on lines). The DOS of the SCF run can be added (window: Load DOS from…; CLI: `--dos-file`), keeping the SCF Fermi level. **Plots:** matplotlib object API (no pyplot), Okabe–Ito palette, journal type sizes, fixed 100 dpi on screen (user matplotlibrc files may change defaults). Spin-polarised runs that came out non-magnetic (same occupations, mean difference < 5 meV) are drawn as one set of bands. **Reference data:** six real vasprun.xml files from pymatgen's test suite (MIT, attributed) in `tests/data/vasp`. |
| 2 Dec 2026 | **Volumetric data and isosurfaces (A04, F01, F04, F09):** `DataCollection.volumetric` holds a `VolumetricGrid`. VASP files are recognised by name (CHGCAR, CHG, PARCHG, AECCAR, LOCPOT, ELFCAR, also as prefixes or suffixes) and parsed with pymatgen. Charge files are divided by the cell volume (densities in e/Å³ that integrate to the electron count; magnetization in μB/Å³), LOCPOT stays in eV, and spin-polarised ELFCAR gives one ELF per spin. Cube and XSF (periodic XSF drops its duplicated last plane) keep file units. Steps keep the grid while the cell is unchanged, Supercell tiles it, and anything that changes the cell (cleave, vacuum) drops it. Isosurfaces: scikit-image marching cubes on a grid padded by one wrapped plane (surfaces close across cell faces), sampled to ≤ 3 M points in the viewport and full resolution for path tracing, triangles wound to match their outward normals, cached per grid and settings, copied to repeated cells. Default levels: ELF 0.75; signed data ±15 % of max \|value\|; potentials the mean; densities the 85th percentile. In the path tracer they are two-sided glossy meshes with a stochastic opacity mask (translucency converges slowly: Publication quality advised). `validation/volumetric.py`: electron counts and moments to 1e-9 against analytic totals and pymatgen's convention in five cells (incl. a 60° primitive cell and a slab), isosurface radius within 0.003 Å and area within 0.1 % of exact spheres in cubic, hexagonal and triclinic cells. |
| 2 Dec 2026 | **Path tracing (G03, G10, G12):** Mitsuba 3 with instanced spheres and cylinders, the viewport camera passed through a backend-neutral `ViewCamera`, three materials and three lighting presets, and OIDN guided by albedo and normals. Renders run in a child process (watched by a `QThread` in the GUI) (progress, instant stop, preview, save; a renderer crash cannot take the session down) and from `lumacryst render --pathtrace`. Speed on a two-core CPU: 1200 × 900 at 256 spp in about 2 minutes. The floor was dropped after tests (it showed a horizon band); G06 will add a shadow catcher. |
| 2 Dec 2026 | **Periodic display (E03):** the structure stays as stored; the visual layer draws *display instances* (atom + image offset, atoms wrapped into the cell). Boundary atoms on (VESTA convention; half-bond stubs suppressed then). Bonded neighbours: one shell of images across the boundary, then completion along non-metal–non-metal bonds so molecules arrive whole without growing metal/ionic lattices; automatic mode = on for slabs, wires, clusters, molecules, off for bulk. Repeat images up to 10×10×10, display only. Picking an image selects its atom; selection tints every image. Vectorized: 108k atoms in ~0.05 s. Dimensionality analysis moved to `analysis/dimensionality.py`. |
| 2 Dec 2026 | **ACAT removed from the app:** the Adsorption panel has a single engine (LumaCryst's own). ACAT is an optional dependency used only as the reference in validation; we do not wait for upstream fixes. Later catalysis tools (D08–D12) will be written in LumaCryst. |
| 2 Dec 2026 | **Builders (B01, D01, D02, D03, B13, B14, A06):** builder output is a saveable `BuildSource` (builder name + parameters), so built structures are part of the pipeline like files. Cleaving uses pymatgen's SlabGenerator with oxidation states guessed first (needed for the polarity check), c perpendicular to the surface, then a Gauss reduction of the in-plane cell (e.g. fcc(211): 129° → 90°). Fixed atoms are ASE `FixAtoms` constraints, drawn muted, and exported as POSCAR selective dynamics (atoms grouped by element, coordinates wrapped). |
| 2 Dec 2026 | **Merging:** Claude merges pull requests itself once every CI check passes (owner's request). |
| 2 Dec 2026 | **Adsorption sites (D04, D06, D07):** LumaCryst's own site finder is the default engine. It works on any slab without naming the facet and without asap3: exposed atoms (not covered from above), periodic 2D Delaunay triangulation, bridge/3-fold/4-fold sites from near-neighbour edges and squares, fcc vs hcp by an atom below the hollow along the local normal, "3fold" for non-equilateral hollows, step vs terrace from coordination. `validation/adsorption_sites.py` shows **identical site counts and positions (< 0.15 Å) to ACAT** on fcc(111), fcc(100), fcc(211), hcp(0001), bcc(110), bcc(100). ACAT stays available as an engine for named facets. ACAT crashes on fcc(110) and bcc(111) with current NumPy (`TypeError`) and its cluster sites need asap3: both to report upstream. Adsorbates are placed by clicking coloured markers; placement is an undoable `AddAdsorbate` step; occupied sites are hidden. |
| 2 Dec 2026 | **Pipeline implemented (first version):** a `Document` holds an immutable `PipelineState` (source + tuple of frozen, JSON-serializable steps); undo/redo swaps states; an LRU cache keyed by (source, steps prefix) makes undo/redo instant. First steps: DeleteAtoms, SetElement, Supercell, Wrap. Step indices refer to the step's input, so the selection is cleared after every edit. Selection itself is view state, not undoable. Clicks pick the *visible* atom via the GPU ID buffer; a click is a press/release within 4 px (larger movements rotate or pan). |
| 2 Dec 2026 | **Placeholders:** tools not built yet look and behave like normal buttons (same context rules) and report "coming in a future version (feature …)" when clicked. |
| 2 Dec 2026 | **UI model:** ribbon toolbar with category tabs generated from the command registry; context-aware tools greyed out with reasons; dialog-driven builders; click-to-select atoms with a context menu of all applicable actions. |
| 2 Dec 2026 | **Next steps order:** (1) command system + ribbon, (2) pipeline with undo/redo + selection, (3) adsorption-site tool (D04–D07) pulled forward from Phase 2 as the first builder. |
| 2 Dec 2026 | **ACAT + NumPy ≥ 2.4:** ACAT 2.0.3 calls `np.in1d`, removed in recent NumPy. LumaCryst's ACAT wrapper installs an `np.isin`-based shim before importing ACAT; with it, site identification works without asap3 (also on Windows): Pt(111) 96 sites (16 top, 48 bridge, 16 fcc, 16 hcp), Pt(100) top/bridge/4-fold, Pt(211) step/terrace/corner sites, ~0.1–0.2 s each. Report upstream to ACAT. |
| 2 Dec 2026 | **CI:** this account gets one macOS runner at a time; workflows must contain at most one macOS job per run. |
| 2 Dec 2026 | **Name changed to LumaCryst** ("luma", light + crystal). PyPI name `lumacryst` free; no existing software or trademark with this name found. GitHub organization and repo: `lumacryst/lumacryst` (fallback `lumacryst-dev` if taken). Python package, CLI command and project-file extension all use `lumacryst`. |
| 2 Dec 2026 | Python ≥ 3.12, PySide6, pygfx/wgpu for real-time, Mitsuba 3 + OIDN for path tracing, Briefcase for installers. |
| 2 Dec 2026 | OVITO-style non-destructive pipeline as the core abstraction (undo, project files, code export and CLI all derive from it). |
| 2 Dec 2026 | Single RenderScene description shared by all render backends. |
| 2 Dec 2026 | GitHub organization `lumacryst`, repo `lumacryst`; Report a Bug uses pre-filled GitHub issue forms, with no network calls from the app. |
| 2 Dec 2026 | Prototype confirmed both rendering tiers work, including on a CPU-only software adapter (basis for safe mode). |
