"""The ``lumacryst`` command."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import lumacryst
from lumacryst.core import diagnostics
from lumacryst.core.logging import recent_log_lines, setup_logging
from lumacryst.support.bug_report import build_bug_report


def _cmd_info(args: argparse.Namespace) -> int:
    info = diagnostics.collect(include_gpu=not args.no_gpu)
    if args.json:
        print(json.dumps(info.to_dict(), indent=2))
    else:
        print(diagnostics.format_markdown(info))
    return 0


def _cmd_gather(args: argparse.Namespace) -> int:
    """Many snapshots into one multi-frame file (A10)."""
    from lumacryst.io.multiframe import MultiFrameError, gather

    try:
        got = gather(args.files, args.output)
    except MultiFrameError as error:
        print(f"lumacryst gather: {error}")
        return 2
    print(got.summary())
    for path, why in got.skipped:
        print(f"  skipped {path}: {why}")
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    """Collect Runs without the window (R01), to run where the runs are: on a cluster,
    reading them there and copying back one small file is far quicker than reading every
    vasprun.xml across a network share."""
    from ase.io import write

    from lumacryst.builders import training_set as ts

    folder = Path(args.folder)
    output = Path(args.output) if args.output else folder / "collected.extxyz"
    tty = sys.stderr.isatty()

    def report(done: int, total: int, what: str = "") -> None:
        if tty:
            print(f"\r  reading {done + 1} of {total}: {what:<40}", end="", file=sys.stderr)

    try:
        got = ts.collect(folder, every=args.every, skip=args.skip, report=report)
    except (ts.TrainingSetError, OSError) as error:
        if tty:
            print(file=sys.stderr)
        print(f"lumacryst collect: {error}")
        return 2
    if tty:
        print(file=sys.stderr)
    write(output, got.frames, format="extxyz", write_results=False)
    print(got.summary())
    print(f"Saved as {output}. Open it in Dynamics → ML Potentials → Training Files → "
          "Choose a Set…")  # fmt: skip
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    """One file per frame of a multi-frame file (A10)."""
    from lumacryst.io.multiframe import MultiFrameError, split

    try:
        out = split(args.file, args.output, every=args.every, suffix=args.suffix)
    except MultiFrameError as error:
        print(f"lumacryst split: {error}")
        return 2
    print(out.summary())
    if out.paths:
        print(f"  {out.paths[0].parent}")
    return 0


def _cmd_benchmark_read(args: argparse.Namespace) -> int:
    """How fast a file can be read, and whether parallel reads help (A05, A09)."""
    from pathlib import Path

    from lumacryst.io import prefetch

    path = Path(args.file)
    if not path.is_file():
        print(f"{path}: not a file")
        return 2
    size = path.stat().st_size
    limit = int(args.limit * (1 << 20)) if args.limit else prefetch.SAMPLE
    blocks = tuple(int(b) * (1 << 20) for b in args.blocks) if args.blocks else prefetch.TRY_BLOCKS
    workers = tuple(int(w) for w in args.workers) if args.workers else prefetch.TRY_WORKERS

    print(f"{path}  {size / 1e9:.2f} GB; reading up to {limit / 1e6:.0f} MB per run")
    print(f"{'block':>8} {'threads':>8} {'MB read':>9} {'seconds':>8} {'MB/s':>8} {'ready':>6}")
    rows = []
    for chunk in blocks:
        for n in workers:
            row = prefetch.measure(path, chunk, n, limit)
            rows.append(row)
            print(f"{row['chunk'] >> 20:>7} M {row['workers']:>8} {row['bytes'] / 1e6:>9.0f}"
                  f" {row['seconds']:>8.2f} {row['mb_per_s']:>8.0f} {row['ready']:>6}")  # fmt: skip
    top = prefetch.best(rows)
    one = next((r for r in rows if r["workers"] == 1), None)
    if top and one and one["mb_per_s"] > 0:
        gain = top["mb_per_s"] / one["mb_per_s"]
        print(f"\nfastest: {top['chunk'] >> 20} MB blocks × {top['workers']} threads"
              f" at {top['mb_per_s']:.0f} MB/s, {gain:.1f}× one read at a time")  # fmt: skip
        if gain > 1.5:
            print(f"this storage rewards parallel reads: set read_workers to "
                  f"{top['workers']} in the settings file")  # fmt: skip
        else:
            print("one read at a time is as fast as several here (local storage)")
    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


def _cmd_report_bug(args: argparse.Namespace) -> int:
    info = diagnostics.collect(include_gpu=not args.no_gpu)
    report = build_bug_report(
        title=args.title or "",
        system_info=diagnostics.format_markdown(info),
        logs="\n".join(recent_log_lines(200)),
    )
    print("Review and submit your report here:\n")
    print(report.url)
    if report.overflow:
        print("\nSome details did not fit in the link. Please paste this into the issue:\n")
        print(report.overflow)
    if not args.no_open:
        webbrowser.open(report.url)
    return 0


def _size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1600x1200") from None
    if not (16 <= w <= 16384 and 16 <= h <= 16384):
        raise argparse.ArgumentTypeError("width and height must be between 16 and 16384")
    return w, h


def _cmd_render(args: argparse.Namespace) -> int:
    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.visual.build import Style, build_scene

    try:
        data = read_structure(args.input)
    except ReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        from PIL import Image

        from lumacryst.render.realtime.view import render_image
    except ImportError:
        print(
            "error: rendering needs the GUI extras: pip install 'lumacryst[gui]'", file=sys.stderr
        )
        return 1
    from lumacryst.visual.isosurface import IsoSettings

    vol = data.volumetric
    if vol is not None and args.iso_channel and args.iso_channel not in vol.channels:
        names = ", ".join(vol.names)
        print(f"error: no channel {args.iso_channel!r}; choose from {names}", file=sys.stderr)
        return 1
    style = Style(
        mode=args.style,
        color_scheme=args.colors,
        show_cell=not args.no_cell,
        projection=args.projection,
        show_iso=not args.no_iso,
        iso=IsoSettings(channel=args.iso_channel, level=args.iso_level, opacity=args.iso_opacity),
        iso_full_resolution=args.pathtrace,
        show_cloud=args.cloud,
        show_moments=not args.no_moments,
        moment_scale=args.moment_scale,
    )
    if args.pathtrace:
        return _pathtrace(data, style, args, Image)
    from lumacryst.render.export import vector

    if Path(args.output).suffix.lower() in vector.FORMATS:  # real vector art (G04)
        written, warnings = vector.write(
            build_scene(data, style), args.output, size=args.size,
            transparent=args.transparent,
        )  # fmt: skip
        for why in warnings:
            print(f"note: {why}")
        print(f"Saved {written} as vector art")
        return 0
    img = render_image(
        build_scene(data, style),
        size=args.size,
        transparent=args.transparent,
        safe_mode=args.safe_mode,
    )
    Image.fromarray(img).save(args.output)
    print(f"Saved {args.output} ({args.size[0]}x{args.size[1]})")
    return 0


def _pathtrace(data, style, args, Image) -> int:
    from lumacryst.render.pathtrace import mitsuba_backend as mb
    from lumacryst.render.realtime.view import camera_for, view_camera
    from lumacryst.visual.build import build_scene

    if not mb.available():
        print("error: path tracing needs: pip install 'lumacryst[pathtrace]'", file=sys.stderr)
        return 1
    rs = build_scene(data, style)
    settings = mb.PathTraceSettings(
        size=args.size,
        spp=args.spp or mb.QUALITY[args.quality],
        material=args.material,
        lighting=args.lighting,
        background=None if args.transparent else (1.0, 1.0, 1.0, 1.0),
        denoise=not args.no_denoise,
        environment=args.environment,
        show_environment=args.show_environment,
        ground=args.ground,
        aperture=max(0.0, args.dof),
    )

    def progress(f: float) -> None:
        print(f"\r  {f:4.0%}", end="", file=sys.stderr, flush=True)

    print(f"Path tracing at {settings.spp} samples per pixel", file=sys.stderr)
    from lumacryst.render.pathtrace.process import RenderProcessError, render_in_process

    try:
        img = render_in_process(
            rs,
            view_camera(camera_for(rs, args.size), args.size),
            settings,
            mb.metal_mask_for(data.structure.numbers),
            progress=progress,
        )
    except RenderProcessError as e:
        print(f"\nerror: path tracing failed: {e}", file=sys.stderr)
        return 1
    print(file=sys.stderr)
    Image.fromarray(img).save(args.output)
    print(f"Saved {args.output} ({args.size[0]}x{args.size[1]}, {settings.spp} spp)")
    return 0


def _cmd_magnetism(args: argparse.Namespace) -> int:
    """Site moments, order and order check of a spin-polarised run (L04)."""
    import json

    from lumacryst.analysis.magnetism import classify, moment_table, order_check, table_csv
    from lumacryst.io.readers import ReadError, read_structure

    try:
        data = read_structure(args.input, bonds=False)
    except ReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    m = data.magnetism
    if m is None:
        why = data.metadata.get("warning", "no OUTCAR with site moments found")
        print(f"error: {why}", file=sys.stderr)
        return 1
    symbols = data.structure.symbols
    kind, check = classify(m, symbols), order_check(m)
    header, rows = moment_table(symbols, m, check)
    if args.json:
        print(json.dumps({"order": kind.kind, "summary": kind.text, "order_check": check.text,
                          "kept_starting_order": None if m.initial is None else check.kept,
                          "energy_eV": m.energy,
                          "cell_moment_muB": kind.total,
                          "sites": [dict(zip(header, row, strict=True)) for row in rows]},
                         indent=2, ensure_ascii=False))  # fmt: skip
    else:
        print(kind.text)
        print(check.text)
        if m.energy is not None:
            print(f"Energy: {m.energy:.6f} eV")
        print(table_csv(header, rows).replace(",", "\t"), end="")
        for note in m.notes:
            print(f"note: {note}")
    if args.output:
        Path(args.output).write_text(table_csv(header, rows), encoding="utf-8")
        print(f"Saved {args.output}", file=sys.stderr)
    return 0


def _cmd_planar(args: argparse.Namespace) -> int:
    """Planar/macroscopic averages and the work function (F05, D17)."""
    import json

    from lumacryst.analysis import potential as pot
    from lumacryst.io.volumetric import VolumetricReadError, fermi_level_near, read_volumetric
    from lumacryst.visual import potential as plots

    try:
        structure, grid = read_volumetric(args.input)
    except VolumetricReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.channel and args.channel not in grid.channels:
        print(f"error: no channel {args.channel!r}; choose from {', '.join(grid.names)}",
              file=sys.stderr)  # fmt: skip
        return 1
    if args.axis == "auto":
        gaps = [pot.vacuum_gap(structure, k) for k in range(3)]
        widths = [0.0 if g is None else g[1] - g[0] for g in gaps]
        axis = widths.index(max(widths)) if max(widths) > 0 else 2
    else:
        axis = "abc".index(args.axis)
    try:
        avg = pot.planar_average(grid, args.channel, axis)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    window = pot.layer_spacing(structure, axis) if args.window == "auto" else float(args.window)
    macro = pot.macroscopic_average(avg, window, args.window2) if window else None
    efermi, source = args.efermi, "--efermi"
    if efermi is None:
        found = fermi_level_near(args.input)
        efermi, source = found if found else (None, None)
    wf = None
    out = {"channel": avg.channel, "axis": "abc"[axis], "period_A": avg.period,
           "window_A": window or None}  # fmt: skip
    if grid.kind == "potential":
        try:
            wf = pot.work_function(avg, structure, efermi)
        except ValueError as e:
            print(f"note: {e}", file=sys.stderr)
    if wf is not None:
        out.update({"efermi_eV": efermi, "efermi_from": source, "vacuum_level_eV": wf.vacuum_level,
                    "work_function_eV": wf.phi, "dipole_step": wf.dipole,
                    "work_function_top_eV": wf.phi_top, "work_function_bottom_eV": wf.phi_bottom,
                    "vacuum_flat": wf.top.flat and wf.bottom.flat})  # fmt: skip
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"Planar average of {avg.channel} along {'abc'[axis]} (period {avg.period:.4f} Å)")
        if macro is not None:
            print(f"Macroscopic average window: {window:.4f} Å")
        if wf is not None:
            print(wf.text)
            if source:
                print(f"Fermi level from {source}")
    if args.output:
        if str(args.output).lower().endswith(".csv"):
            plots.export_csv(avg, macro, args.output)
        else:
            plots.figure(avg, macro, wf).savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {args.output}", file=sys.stderr)
    return 0


FIGURE_LABEL_STYLES = ("(a)", "a", "a.", "(A)", "A", "none")


def write_formats() -> dict[str, str]:
    from lumacryst.io.writers import WRITE_FORMATS

    return WRITE_FORMATS


def volumetric_formats() -> tuple[str, ...]:
    from lumacryst.io.volumetric import FORMATS

    return FORMATS


def _cmd_figure(args: argparse.Namespace) -> int:
    """Multi-panel journal figure (G15)."""
    from lumacryst.render.export.figure import (
        JOURNAL_WIDTHS,
        FigureError,
        FigureLayout,
        FigureSpec,
        Panel,
        read_spec,
        render_figure,
        write_spec,
    )

    try:
        if args.spec:
            spec = read_spec(args.spec)
            panels, layout = list(spec.panels), spec.layout
        else:
            captions = args.captions or []
            panels = [Panel(source=f, caption=captions[k] if k < len(captions) else "")
                      for k, f in enumerate(args.inputs)]  # fmt: skip
            named = {"single": 85.0, "1.5": 114.0, "double": 180.0, "page": 190.0}
            width = named[args.width] if args.width in named else float(args.width)
            layout = FigureLayout(
                columns=args.columns, width_mm=float(width), dpi=args.dpi,
                panel_aspect=args.aspect, label_style=args.labels,
                transparent=args.transparent, share_camera=not args.free_cameras,
                share_scale=not args.free_scale,
            )  # fmt: skip
        if not panels:
            print("error: give at least one structure file", file=sys.stderr)
            return 1
        out = render_figure(panels, layout, args.output, recipe=args.recipe or "",
                            safe_mode=args.safe_mode)  # fmt: skip
        if args.save_spec:
            write_spec(args.save_spec, FigureSpec(tuple(panels), layout))
    except (FigureError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    rows = layout.rows(len(panels))
    w, h = layout.figure_mm(len(panels), any(p.caption for p in panels))
    print(f"Saved {out} ({len(panels)} panels, {rows}x{layout.columns}, "
          f"{w:.0f}x{h:.0f} mm at {layout.dpi} dpi)", file=sys.stderr)  # fmt: skip
    _ = JOURNAL_WIDTHS
    return 0


def _cmd_batch_render(args: argparse.Namespace) -> int:
    """Render many structures with one style (G19)."""
    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.visual import recipe as recipes
    from lumacryst.visual.build import Style, build_scene

    try:
        from PIL import Image

        from lumacryst.render.realtime.view import render_image
    except ImportError:
        print("error: rendering needs the GUI extras: pip install 'lumacryst[gui]'",
              file=sys.stderr)  # fmt: skip
        return 1
    style = Style()
    camera = None
    if args.recipe:
        try:
            recipe = recipes.load(args.recipe)
        except recipes.RecipeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        style = recipes.style_from(recipe, style)
        camera = recipe.camera if not args.free_camera else None
    folder = Path(args.directory) if args.directory else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    failed = 0
    for source in args.inputs:
        path = Path(source)
        target = (folder or path.parent) / f"{path.stem}{args.suffix}.png"
        try:
            data = read_structure(source)
            img = render_image(build_scene(data, style), size=args.size,
                               camera_state=camera, transparent=args.transparent,
                               safe_mode=args.safe_mode)  # fmt: skip
            Image.fromarray(img).save(target)
        except (ReadError, OSError, ValueError) as e:
            print(f"{source}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"{source} -> {target}")
    done = len(args.inputs) - failed
    print(f"Rendered {done} of {len(args.inputs)} structures"
          + (f"; {failed} failed." if failed else "."), file=sys.stderr)  # fmt: skip
    return 0 if not failed else 1


def _cmd_convert(args: argparse.Namespace) -> int:
    """Batch structure conversion (A06)."""
    from lumacryst.io.writers import WriteError, convert_files, summary

    try:
        results = convert_files(args.inputs, args.to, args.directory, args.suffix,
                                overwrite=not args.no_overwrite)  # fmt: skip
    except WriteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for r in results:
        if r.ok:
            print(f"{r.source} -> {r.output} ({r.n_atoms} atoms)")
        else:
            print(f"{r.source}: {r.error}", file=sys.stderr)
    print(summary(results), file=sys.stderr)
    return 0 if all(r.ok for r in results) else 1


def _cmd_convert_grid(args: argparse.Namespace) -> int:
    """Convert a volumetric file between CHGCAR, cube and XSF (F11)."""
    from lumacryst.io.volumetric import VolumetricReadError, convert, guess_write_format

    try:
        out = convert(args.input, args.output, channel=args.channel,
                      format=args.format, source_format=args.input_format)  # fmt: skip
    except (VolumetricReadError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {out} ({args.format or guess_write_format(out)})", file=sys.stderr)
    return 0


def _cmd_difference(args: argparse.Namespace) -> int:
    """Density difference: base + sum of weight × other (F03)."""
    from lumacryst.analysis.difference import GridMismatch, charge_displacement, difference
    from lumacryst.analysis.potential import vacuum_gap
    from lumacryst.core.data import VolumetricGrid
    from lumacryst.io.volumetric import VolumetricReadError, read_volumetric, write_volumetric

    weights = args.weights or [-1.0] * len(args.others)
    if len(weights) != len(args.others):
        print("error: give one weight per subtracted file", file=sys.stderr)
        return 1
    try:
        structure, base = read_volumetric(args.base)
        others = [read_volumetric(f)[1] for f in args.others]
        diff, report = difference(base, others, args.channel, weights,
                                  [Path(f).name for f in args.others])  # fmt: skip
    except (VolumetricReadError, GridMismatch, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    unit = base.units.get(args.channel or base.names[0], "")
    grid = VolumetricGrid({"difference": diff}, base.cell, base.origin, kind=base.kind,
                          units={"difference": unit}, periodic=base.periodic)  # fmt: skip
    print(report.text)
    print(f"Difference: min {diff.min():.4g}, max {diff.max():.4g} {unit}")
    if args.output:
        try:
            write_volumetric(args.output, structure, grid)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"Saved {args.output}", file=sys.stderr)
    if args.displacement:
        if args.axis == "auto":
            gaps = [vacuum_gap(structure, k) for k in range(3)]
            widths = [0.0 if g is None else g[1] - g[0] for g in gaps]
            axis = widths.index(max(widths)) if max(widths) > 0 else 2
        else:
            axis = "abc".index(args.axis)
        cd = charge_displacement(grid, "difference", axis)
        rows = "\n".join(f"{z:.5f},{q:.6f}" for z, q in zip(cd.z, cd.dq, strict=True))
        Path(args.displacement).write_text("z (Å),Δq (e)\n" + rows + "\n", encoding="utf-8")
        print(f"Saved {args.displacement} (charge displacement along {'abc'[axis]})",
              file=sys.stderr)  # fmt: skip
    return 0


def _cmd_eos(args: argparse.Namespace) -> int:
    """Equation-of-state fit of E(V) points (K04)."""
    import json

    from lumacryst.analysis.eos import fit
    from lumacryst.io.eos import EosReadError, read_points
    from lumacryst.visual import eos as plots

    try:
        points = read_points(args.inputs)
        reference = None
        if args.reference:
            from lumacryst.io.readers import ReadError, read_structure

            try:
                reference = read_structure(args.reference, bonds=False).structure
            except ReadError as e:
                raise EosReadError(str(e)) from e
        result = fit(points, args.form, args.per, reference)
    except (EosReadError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"form": result.form, "per": result.per, "V0_A3": result.v0,
                          "E0_eV": result.e0, "B0_GPa": result.b0, "B0_prime": result.b1,
                          "rms_meV": result.rms, "warnings": list(result.warnings),
                          "lattice": result.lattice, "points": len(points)},
                         indent=2, ensure_ascii=False))  # fmt: skip
    else:
        print(f"{len(points)} points")
        print(result.text)
    if args.output:
        if str(args.output).lower().endswith(".csv"):
            plots.export_csv(result, args.output)
        else:
            plots.figure(result).savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        print(f"Saved {args.output}", file=sys.stderr)
    return 0


def _cmd_eos_inputs(args: argparse.Namespace) -> int:
    """VASP inputs for strained copies of a structure (K04 workflow)."""
    from lumacryst.io import potcar as pot
    from lumacryst.io.eos import write_strained_inputs
    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.io.vasp_inputs import VaspSettings

    try:
        structure = read_structure(args.input, bonds=False).structure
    except ReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        library = pot.PotcarLibrary(args.potcar_dir) if args.potcar_dir else (
            pot.configured_library())  # fmt: skip
    except pot.PotcarError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    settings = VaspSettings(task=args.task, functional=args.functional)
    try:
        written = write_strained_inputs(structure, args.output, settings, library,
                                        args.points, args.span / 100)  # fmt: skip
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for folder in written:
        print(folder)
    print(f"{len(written)} folders; fit the finished runs with: lumacryst eos "
          f"{Path(args.output) / 'V_*'}", file=sys.stderr)  # fmt: skip
    return 0


def _cmd_elastic(args: argparse.Namespace) -> int:
    """Elastic constants from strained runs (K01, K02)."""
    import json

    from lumacryst.analysis.elastic import fit
    from lumacryst.io.elastic import ElasticReadError, collect

    reference = None
    try:
        if args.reference:
            from lumacryst.io.readers import ReadError, read_structure

            try:
                reference = read_structure(args.reference, bonds=False).structure
            except ReadError as e:
                raise ElasticReadError(str(e)) from e
        pairs, eq, reference, runs = collect(args.inputs, reference)
        if args.from_energies:
            from lumacryst.io.elastic import fit_energies

            result = fit_energies(runs, reference)
        else:
            result = fit(pairs, reference, eq)
    except (ElasticReadError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    from lumacryst.visual.elastic import to_dict

    doc = to_dict(result)
    if args.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=True))
    else:
        print(result.text)
    if args.output:
        Path(args.output).write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                     encoding="utf-8")  # fmt: skip
        print(f"Saved {args.output}", file=sys.stderr)
    return 0


def _cmd_elastic_inputs(args: argparse.Namespace) -> int:
    """VASP inputs for the deformations of an elastic-constant calculation."""
    from lumacryst.io import potcar as pot
    from lumacryst.io.elastic import write_deformed_inputs
    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.io.vasp_inputs import VaspSettings

    try:
        structure = read_structure(args.input, bonds=False).structure
        library = pot.PotcarLibrary(args.potcar_dir) if args.potcar_dir else (
            pot.configured_library())  # fmt: skip
    except (ReadError, pot.PotcarError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    e = args.strain / 100
    strains = (-e, -e / 2, e / 2, e)
    try:
        written = write_deformed_inputs(structure, args.output,
                                        VaspSettings(task=args.task, functional=args.functional),
                                        library, strains, strains, route=args.route)  # fmt: skip
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for folder in written:
        print(folder)
    print(f"{len(written)} folders; fit the finished runs with: lumacryst elastic {args.output}",
          file=sys.stderr)  # fmt: skip
    return 0


def _cmd_thermo(args: argparse.Namespace) -> int:
    """Free-energy corrections from vibrational frequencies (D16)."""
    import json
    from functools import partial

    import numpy as np

    from lumacryst.analysis.thermo import EV_TO_J_MOL, adsorbate, gas
    from lumacryst.io.thermo import ThermoReadError, parse_list, read_frequencies

    try:
        if args.freqs:
            f = parse_list(args.freqs)
        elif args.input:
            f = read_frequencies(args.input)
        else:
            raise ThermoReadError("give an OUTCAR or a list of frequencies, or --freqs")
        energy = f.energy or 0.0
        if args.gas:
            atoms = f.atoms
            if args.structure:
                from lumacryst.io.readers import ReadError, read_structure

                try:
                    atoms = read_structure(args.structure, bonds=False).structure.to_ase()
                except ReadError as e:
                    raise ThermoReadError(str(e)) from e
            if atoms is None:
                raise ThermoReadError("a gas needs its structure: give --structure")
            spin = args.spin if args.spin is not None else f.spin
            calc = partial(gas, f.real, atoms, pressure=args.pressure, energy=energy,
                           geometry=args.geometry, symmetry_number=args.symmetry, spin=spin,
                           floor=args.floor, imaginary=f.imaginary)  # fmt: skip
        else:
            calc = partial(adsorbate, f.real, energy=energy, floor=args.floor,
                           imaginary=f.imaginary)  # fmt: skip
        result = calc(temperature=args.temperature)
    except (ThermoReadError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        doc = {"model": result.model, "T_K": result.temperature, "p_Pa": result.pressure,
               "ZPE_eV": result.zpe, "heat_eV": result.heat, "TS_eV": result.ts,
               "S_J_mol_K": result.entropy * EV_TO_J_MOL, "correction_eV": result.correction,
               "E_eV": result.energy, "free_energy_eV": result.free_energy,
               "frequencies_cm": np.asarray(result.used).tolist(),
               "imaginary_cm": np.asarray(result.imaginary).tolist(),
               "geometry": result.geometry or None, "symmetry_number": result.symmetry_number,
               "spin": result.spin, "warnings": list(result.warnings)}  # fmt: skip
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(result.text)
    if args.output:
        from lumacryst.visual.thermo import export_csv

        top = max(1000.0, 1.5 * args.temperature)
        scan = [calc(temperature=float(x)) for x in np.linspace(10.0, top, 100)]
        export_csv(result, scan, args.output)
        print(f"Saved {args.output}", file=sys.stderr)
    return 0


def _cmd_electronic(args: argparse.Namespace) -> int:
    """Band gap summary, and band/DOS figures or data (J01-J03)."""
    from lumacryst.analysis.electronic import describe_gap
    from lumacryst.io.electronic import ElectronicReadError, read_vasprun
    from lumacryst.visual import plots

    try:
        structure, es = read_vasprun(args.input, kpoints=args.kpoints)
        if args.dos_file:
            _s, scf = read_vasprun(args.dos_file, projections=False)
            es = es.with_dos(scf, args.dos_file)
    except (ElectronicReadError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    summary = {
        "formula": structure.formula,
        "efermi_eV": es.efermi,
        "nelect": es.nelect,
        "spin_polarised": es.nspin == 2,
        "metal": None if es.gap is None else es.gap.is_metal,
        "gap_eV": None if es.gap is None else es.gap.gap,
        "direct": None if es.gap is None else es.gap.direct,
        "vbm_eV": None if es.gap is None else es.gap.vbm,
        "cbm_eV": None if es.gap is None else es.gap.cbm,
        "description": describe_gap(es.gap, es.bands),
        "plots": plots.available_kinds(es),
    }
    masses = []
    if args.masses:
        from lumacryst.analysis.effective_mass import effective_masses

        try:
            masses = effective_masses(es, n_points=args.mass_points)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        summary["effective_masses"] = [
            {"carrier": m.carrier, "band": m.band + 1, "spin": m.spin, "direction": m.direction,
             "mass_me": round(m.mass, 4), "points": m.n_points, "span_inv_A": round(m.span, 4),
             "rms_meV": round(m.residual * 1000, 2)}
            for m in masses
        ]  # fmt: skip
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"{structure.formula}: {summary['description']}")
        print(f"E_F = {es.efermi:.4f} eV" + (f", {es.nelect:g} electrons" if es.nelect else ""))
        if masses:
            from lumacryst.analysis.electronic import spins_identical

            magnetic = es.nspin == 2 and not spins_identical(es)
            print("\nEffective masses (parabolic fits along the path, in mₑ):")
            for m in masses:
                spin = f" spin {'↑↓'[m.spin]}" if magnetic else ""
                fit = f"({m.n_points} points, rms {m.residual * 1000:.1f} meV)"
                print(f"  {m.carrier:8s} band {m.band + 1:3d}{spin}  {m.direction:16s} "
                      f"{m.mass:8.3f}   {fit}")  # fmt: skip
    if not args.output:
        return 0
    projections = tuple(p.strip() for p in (args.project or "").split(",") if p.strip())
    unknown = [p for p in projections if p not in es.projection_keys]
    if unknown:
        keys = ", ".join(es.projection_keys) or "none in this file"
        print(f"error: unknown projection(s) {unknown}; available: {keys}", file=sys.stderr)
        return 1
    settings = plots.PlotSettings(
        reference=args.reference, emin=args.emin, emax=args.emax, projections=projections,
        dos_smearing=args.broadening,
    )  # fmt: skip
    kind = args.plot
    if kind != "auto" and kind not in plots.available_kinds(es):
        print(f"error: cannot plot {kind!r} from this file; available: "
              f"{', '.join(plots.available_kinds(es)) or 'nothing'}", file=sys.stderr)  # fmt: skip
        return 1
    out = Path(args.output)
    try:
        if out.suffix.lower() == ".csv":
            kind = plots.default_kind(es) if kind == "auto" else kind
            plots.export_csv(es, settings, out, "bands" if kind in ("bands", "both") else "dos")
        else:
            fig = plots.figure(es, settings, kind, size=tuple(args.figsize))
            fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Saved {out}", file=sys.stderr if args.json else sys.stdout)
    return 0


def _cmd_vasp_inputs(args: argparse.Namespace) -> int:
    """INCAR, KPOINTS, POSCAR and POTCAR (or POTCAR.spec) for a structure (I01-I04)."""
    from lumacryst.io import potcar as pot
    from lumacryst.io.readers import ReadError, read_structure
    from lumacryst.io.vasp_inputs import VaspSettings, prepare, write_inputs

    try:
        data = read_structure(args.input, bonds=False)
    except ReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    order = None
    if args.list_orders or args.order:
        from lumacryst.analysis.magnetic_order import enumerate_orders

        orders = enumerate_orders(data.structure)
        if args.list_orders:
            if not orders:
                print("no compensated collinear orders (no magnetic atoms, or none fit)")
            for k, o in enumerate(orders, 1):
                print(f"{k:3d}  {o.name}: {o.description}")
            return 0
        chosen = [o for k, o in enumerate(orders, 1)
                  if args.order in (str(k), o.name, o.name.split(" (")[0])]  # fmt: skip
        if not chosen:
            print(f"error: no order {args.order!r}; see --list-orders", file=sys.stderr)
            return 1
        order = chosen[0]
    library = None
    try:
        library = pot.PotcarLibrary(args.potcar_dir) if args.potcar_dir else (
            pot.configured_library())  # fmt: skip
    except pot.PotcarError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    potcars = dict(item.split("=", 1) for item in (args.potcar or []))
    s = VaspSettings(
        task=args.task, functional=args.functional, spin=args.spin,
        hubbard_u="off" if args.no_u else "auto", vdw=args.vdw, dipole=args.dipole,
        kspacing=args.kspacing, encut=args.encut, preset=args.preset, potcars=potcars,
        potcar_set=args.potcar_set, hybrid_divisions=args.hybrid_divisions,
        magnetic_order=order, charge=args.charge,
    )  # fmt: skip
    try:
        files = prepare(data, s, library)
        written = write_inputs(files, args.output, library, s.potcar_set)
    except (ValueError, OSError, pot.PotcarError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for f, folder in zip(files, written, strict=True):
        print(f"{folder}: {', '.join(f.potcar_symbols)}")
        for note in f.notes:
            print(f"  - {note}")
    return 0


def _cmd_qe_inputs(args: argparse.Namespace) -> int:
    """Quantum ESPRESSO inputs for a structure (R50)."""
    from lumacryst.io import pseudopotentials as pp
    from lumacryst.io.qe_inputs import QeSettings, prepare, write_inputs
    from lumacryst.io.readers import ReadError, read_structure

    try:
        data = read_structure(args.input, bonds=False)
    except ReadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    order = None
    if args.list_orders or args.order:
        from lumacryst.analysis.magnetic_order import enumerate_orders

        orders = enumerate_orders(data.structure)
        if args.list_orders:
            if not orders:
                print("no compensated collinear orders (no magnetic atoms, or none fit)")
            for k, o in enumerate(orders, 1):
                print(f"{k:3d}  {o.name}: {o.description}")
            return 0
        chosen = [o for k, o in enumerate(orders, 1)
                  if args.order in (str(k), o.name, o.name.split(" (")[0])]  # fmt: skip
        if not chosen:
            print(f"error: no order {args.order!r}; see --list-orders", file=sys.stderr)
            return 1
        order = chosen[0]
    try:
        library = pp.PseudoLibrary(args.pseudo_dir) if args.pseudo_dir else (
            pp.configured_library())  # fmt: skip
    except pp.PseudoError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    s = QeSettings(
        task=args.task, functional=args.functional, spin=args.spin,
        hubbard_u="off" if args.no_u else "auto", vdw=args.vdw, dipole=args.dipole,
        kspacing=args.kspacing, ecutwfc=args.ecutwfc, ecutrho=args.ecutrho,
        pseudos=dict(item.split("=", 1) for item in (args.pseudo or [])),
        magnetic_order=order, charge=args.charge,
    )  # fmt: skip
    try:
        run = prepare(data, s, library)
        folder = write_inputs(run, args.output)
    except (ValueError, OSError, pp.PseudoError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{folder}: {', '.join(run.inputs)}; run with {folder}/run.sh")
    for note in run.notes:
        print(f"  - {note}")
    return 0


def _cmd_job_script(args: argparse.Namespace) -> int:
    """A SLURM or PBS script (I07)."""
    from pathlib import Path

    from lumacryst.io import jobscripts as js

    spec = js.JobSpec(
        scheduler=args.scheduler, name=args.name, code=args.code, command=args.command,
        launcher=args.launcher, nodes=args.nodes, tasks_per_node=args.tasks_per_node,
        cpus_per_task=args.cpus_per_task, gpus_per_node=args.gpus_per_node,
        memory_gb=args.mem, walltime=args.time, partition=args.partition,
        account=args.account, qos=args.qos, email=args.email, modules=list(args.modules),
    )  # fmt: skip
    folder = Path(args.folder) if args.folder else Path.cwd()
    try:
        notes = []
        if args.folder or args.code in js.NEEDED:
            spec, notes = js.for_folder(spec, folder)
        notes += js.check(spec)
        if args.output:
            path = js.write(spec, args.output)
            print(f"wrote {path}; submit with: {js.submit_command(spec, path.name)}")
        else:
            print(js.render(spec), end="")
    except (js.JobScriptError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    return 0


def _cmd_md(args: argparse.Namespace) -> int:
    """Molecular dynamics with EMT or an ML potential."""
    from pathlib import Path

    from lumacryst.analysis.calculators import model_key
    from lumacryst.analysis.md_run import MDError, MDSettings, run_md
    from lumacryst.io.readers import ReadError, read_structure

    output = args.output or str(Path(args.input).with_suffix("")) + "-md.extxyz"
    calculator = args.calculator
    if calculator.endswith(".model") or Path(calculator).is_file():
        calculator = model_key(calculator)
    settings = MDSettings(
        calculator=calculator, ensemble=args.ensemble, temperature=args.temperature,
        timestep=args.timestep, steps=args.steps, interval=args.interval,
        friction=args.friction, tau_t=args.tau_t, pressure=args.pressure, tau_p=args.tau_p,
        seed=args.seed,
    )  # fmt: skip

    def progress(step: int, total: int) -> None:
        print(f"\rstep {step}/{total}", end="", file=sys.stderr, flush=True)

    try:
        structure = read_structure(args.input, bonds=False).structure
        report = run_md(structure, settings, output, progress=progress)
    except (ReadError, MDError, OSError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 2
    print(file=sys.stderr)
    print(report.text())
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Are two structures the same? (C09). Exit status 0 same, 1 different, 2 error."""
    import json

    from lumacryst.analysis.compare import CompareError, compare
    from lumacryst.io.readers import ReadError, read_structure

    try:
        a = read_structure(args.a, bonds=False).structure
        b = read_structure(args.b, bonds=False).structure
        r = compare(a, b, ltol=args.ltol, stol=args.stol, angle_tol=args.angle_tol,
                    scale=args.scale, rmsd_tol=args.rmsd)  # fmt: skip
    except (ReadError, CompareError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        out = {"same": r.same, "same_framework": r.same_framework, "verdict": r.verdict,
               "species_map": r.species_map, "rms": r.rms, "max_displacement": r.max_displacement,
               "volume_change": r.volume_change, "notes": list(r.notes),
               "a": r.a.__dict__, "b": r.b.__dict__,
               "displacements": None if r.displacements is None else r.displacements.tolist(),
               "mapping": None if r.mapping is None else [int(i) for i in r.mapping]}  # fmt: skip
        print(json.dumps(out, indent=1))
    else:
        print(r.verdict)
        for name, s in (("A", r.a), ("B", r.b)):
            sg = f", {s.spacegroup}" if s.spacegroup else ""
            vol = f", {s.volume_per_atom:.3f} Å³/atom" if s.volume_per_atom else ""
            n = f"{s.n_atoms} atom" + ("" if s.n_atoms == 1 else "s")
            print(f"  {name}: {s.formula}, {n}{sg}{vol}")
        if r.rms is not None:
            print(f"  displacements after the best match: RMS {r.rms:.4f} Å, "
                  f"largest {r.max_displacement:.4f} Å")  # fmt: skip
        if r.volume_change is not None and abs(r.volume_change) >= 5e-5:
            print(f"  volume per atom of B: {r.volume_change * 100:+.2f} %")
        for note in r.notes:
            print(f"  note: {note}")
    return 0 if r.same else 1


def _cmd_gui(args: argparse.Namespace) -> int:
    try:
        from lumacryst.gui.app import run
    except ImportError as e:
        print(f"error: the GUI needs extra packages: pip install 'lumacryst[gui]' ({e})")
        return 1
    return run(files=args.files, safe_mode=args.safe_mode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lumacryst",
        description="LumaCryst: crystal structure building, visualization and analysis.",
    )
    parser.add_argument("--version", action="version", version=f"LumaCryst {lumacryst.__version__}")
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="print system diagnostics")
    p_info.add_argument("--json", action="store_true", help="machine-readable output")
    p_info.add_argument("--no-gpu", action="store_true", help="skip the GPU probe")
    p_info.set_defaults(func=_cmd_info)

    p_gather = sub.add_parser("gather", help="write many snapshots into one multi-frame file (A10)")
    p_gather.add_argument("files", nargs="+", help="the files to gather, in order")
    p_gather.add_argument("-o", "--output", help="the multi-frame file to write (.extxyz, .traj)")
    p_gather.set_defaults(func=_cmd_gather)

    p_col = sub.add_parser(
        "collect", help="collect finished DFT runs into one training file (R01)",
        description="Read the finished runs in FOLDER's subfolders (vasprun.xml, else "
        "OUTCAR) into one extended-XYZ training set, as Collect Runs does in the window. "
        "Run it on the cluster where the runs are, then copy the one file back.")  # fmt: skip
    p_col.add_argument("folder", help="the folder written by Write DFT Inputs")
    p_col.add_argument("-o", "--output",
                       help="the file to write (default FOLDER/collected.extxyz)")  # fmt: skip
    p_col.add_argument("--every", type=int, default=0, metavar="N",
                       help="from MD runs, every Nth frame (default: the last only)")  # fmt: skip
    p_col.add_argument("--skip", type=int, default=0, metavar="N",
                       help="from MD runs, skip the first N frames")  # fmt: skip
    p_col.set_defaults(func=_cmd_collect)

    p_split = sub.add_parser("split", help="write one file per frame of a run (A10)")
    p_split.add_argument("file", help="the multi-frame file to split")
    p_split.add_argument("-o", "--output", help="folder for the frames")
    p_split.add_argument("--every", type=int, default=1, metavar="N", help="take every Nth frame")
    p_split.add_argument("--suffix", default=".vasp", help="format of each frame (default .vasp)")
    p_split.set_defaults(func=_cmd_split)

    p_bench = sub.add_parser(
        "benchmark-read",
        help="measure how fast a file reads, and whether parallel reads help (A09)",
    )
    p_bench.add_argument("file", help="the file to read (a large one on the storage in question)")
    p_bench.add_argument("--blocks", nargs="*", metavar="MB", help="block sizes to try, in MB")
    p_bench.add_argument("--workers", nargs="*", metavar="N", help="thread counts to try")
    p_bench.add_argument("--limit", type=float, metavar="MB",
                         help="how much of the file to read per run (default 256)")  # fmt: skip
    p_bench.add_argument("--json", action="store_true", help="also print the rows as JSON")
    p_bench.set_defaults(func=_cmd_benchmark_read)

    p_bug = sub.add_parser("report-bug", help="open a pre-filled GitHub bug report")
    p_bug.add_argument("--title", help="issue title")
    p_bug.add_argument("--no-gpu", action="store_true", help="skip the GPU probe")
    p_bug.add_argument("--no-open", action="store_true", help="print the link only")
    p_bug.set_defaults(func=_cmd_report_bug)

    from lumacryst.render.pathtrace.mitsuba_backend import GROUNDS, LIGHTING, MATERIALS
    from lumacryst.visual.build import STYLES
    from lumacryst.visual.elements import COLOR_SCHEMES

    p_render = sub.add_parser("render", help="render a structure file to an image (no window)")
    p_render.add_argument("input", help="structure file (CIF, POSCAR, XYZ, ...)")
    p_render.add_argument("-o", "--output", default="structure.png", help="output image")
    p_render.add_argument("--size", type=_size, default=(1600, 1200), help="WIDTHxHEIGHT")
    p_render.add_argument("--style", choices=STYLES, default="ball-and-stick")
    p_render.add_argument("--colors", choices=sorted(COLOR_SCHEMES), default="jmol")
    p_render.add_argument(
        "--projection", choices=("perspective", "orthographic"), default="perspective"
    )
    p_render.add_argument("--no-cell", action="store_true", help="hide the unit cell")
    p_render.add_argument("--transparent", action="store_true", help="transparent background")
    p_render.add_argument("--safe-mode", action="store_true", help="software-safe GPU settings")
    iso = p_render.add_argument_group("isosurfaces (CHGCAR, LOCPOT, ELFCAR, cube, ...)")
    iso.add_argument("--iso-level", type=float, help="isosurface level (default: automatic)")
    iso.add_argument("--iso-channel", help="data channel, e.g. density or magnetization")
    iso.add_argument("--iso-opacity", type=float, default=0.6, help="0 to 1 (default 0.6)")
    iso.add_argument("--no-iso", action="store_true", help="do not draw isosurfaces")
    iso.add_argument("--cloud", action="store_true",
                     help="draw the field as a cloud: direct volume rendering (F07; with "
                     "--pathtrace, as a lit, scattering cloud)")  # fmt: skip
    mom = p_render.add_argument_group("magnetic moments (OUTCAR, or initial moments in the file)")
    mom.add_argument("--no-moments", action="store_true", help="do not draw moment arrows")
    mom.add_argument("--moment-scale", type=float, metavar="A_PER_MUB",
                     help="arrow length in Å per μB (default: automatic)")  # fmt: skip
    pt = p_render.add_argument_group("publication path tracing (needs lumacryst[pathtrace])")
    pt.add_argument("--pathtrace", action="store_true", help="path trace instead of rasterize")
    pt.add_argument(
        "--quality", choices=("preview", "good", "publication"), default="good",
        help="samples per pixel preset: 16, 64 or 256",
    )  # fmt: skip
    pt.add_argument("--spp", type=int, help="samples per pixel (overrides --quality)")
    pt.add_argument("--material", choices=MATERIALS, default="glossy")
    pt.add_argument("--lighting", choices=LIGHTING, default="studio")
    pt.add_argument("--no-denoise", action="store_true", help="skip Open Image Denoise")
    pt.add_argument("--environment", default="",
                    help="light with an environment: sky, sunset, softbox, overcast, or an "
                    ".hdr/.exr file (G12)")  # fmt: skip
    pt.add_argument("--show-environment", action="store_true",
                    help="show the environment behind the structure")  # fmt: skip
    pt.add_argument("--ground", choices=GROUNDS, default="none",
                    help="a floor that catches the shadow, or a glossy one (G06)")  # fmt: skip
    pt.add_argument("--dof", type=float, default=0.0, metavar="LENS",
                    help="depth of field: lens radius as a fraction of the structure's size, "
                    "e.g. 0.1 (G06)")  # fmt: skip
    p_render.set_defaults(func=_cmd_render)

    p_el = sub.add_parser(
        "electronic",
        help="band gap, band structure and DOS from vasprun.xml",
        description="Print the band gap; with -o, save a band/DOS figure (PNG, PDF, SVG) "
        "or the plotted data (.csv).",
    )
    p_el.add_argument("input", help="vasprun.xml(.gz)")
    p_el.add_argument("-o", "--output", help="figure (.png .pdf .svg) or data (.csv)")
    p_el.add_argument("--plot", choices=("auto", "bands", "dos", "both"), default="auto")
    p_el.add_argument("--dos-file", help="vasprun.xml of the SCF run, for bands + DOS")
    p_el.add_argument("--kpoints", help="KPOINTS file with path labels (default: next to input)")
    p_el.add_argument("--reference", choices=("auto", "fermi", "vbm"), default="auto",
                      help="energy zero (auto: VBM, or E_F for metals)")  # fmt: skip
    p_el.add_argument("--emin", type=float, default=-4.0, help="eV (default -4)")
    p_el.add_argument("--emax", type=float, default=4.0, help="eV (default 4)")
    p_el.add_argument("--project", help='fat bands / PDOS, e.g. "Fe d,O p"')
    p_el.add_argument("--broadening", type=float, default=0.0, help="extra DOS smearing (eV)")
    p_el.add_argument("--figsize", type=float, nargs=2, default=(6.4, 4.2),
                      metavar=("W", "H"), help="inches (default 6.4 4.2)")  # fmt: skip
    p_el.add_argument("--dpi", type=int, default=300)
    p_el.add_argument("--json", action="store_true", help="print the summary as JSON")
    p_el.add_argument("--masses", action="store_true", help="effective masses at the band edges")
    p_el.add_argument("--mass-points", type=int, default=3, help="points per mass fit (≥ 3)")
    p_el.set_defaults(func=_cmd_electronic)

    from lumacryst.io.potcar import PRESETS
    from lumacryst.io.vasp_inputs import FUNCTIONALS, TASKS, VDW

    p_m = sub.add_parser("magnetism", help="site moments and order of a spin-polarised run",
                         description="Print the order, the check against the starting MAGMOM "
                         "and the site moments of an OUTCAR (or a vasprun.xml with its "
                         "OUTCAR).")  # fmt: skip
    p_m.add_argument("input", help="OUTCAR or vasprun.xml(.gz)")
    p_m.add_argument("-o", "--output", help="save the site moments as CSV")
    p_m.add_argument("--json", action="store_true", help="print everything as JSON")
    p_m.set_defaults(func=_cmd_magnetism)

    p_pa = sub.add_parser(
        "planar-average",
        help="planar/macroscopic averages, work function",
        description="Average volumetric data (LOCPOT, CHGCAR, cube, ...) over lattice planes; "
        "for a slab's LOCPOT also the vacuum level and work function (E_F from the OUTCAR or "
        "vasprun.xml next to the file).",
    )
    p_pa.add_argument("input", help="LOCPOT, CHGCAR, cube, XSF, ...")
    p_pa.add_argument("-o", "--output", help="figure (.png .pdf .svg) or data (.csv)")
    p_pa.add_argument("--channel", help="data channel (default: the first)")
    p_pa.add_argument(
        "--axis",
        choices=("auto", "a", "b", "c"),
        default="auto",
        help="average over planes stacked along this axis (auto: the vacuum)",
    )
    p_pa.add_argument(
        "--window", default="auto", help="macroscopic box in Å (auto: layer spacing; 0: none)"
    )
    p_pa.add_argument("--window2", type=float, help="second box in Å (interfaces)")
    p_pa.add_argument("--efermi", type=float, help="Fermi level in eV (default: from the run)")
    p_pa.add_argument("--dpi", type=int, default=300)
    p_pa.add_argument("--json", action="store_true", help="print the results as JSON")
    p_pa.set_defaults(func=_cmd_planar)

    p_dd = sub.add_parser(
        "density-difference",
        help="charge-density difference, e.g. AB − A − B",
        description="Combine volumetric files on the same grid: BASE + sum of weight × OTHER "
        "(weights default to −1). Prints the electrons of each term and of the result.",
    )
    p_dd.add_argument("base", help="density of the whole system (e.g. AB/CHGCAR)")
    p_dd.add_argument("others", nargs="+", help="densities to subtract (e.g. A/CHGCAR B/CHGCAR)")
    p_dd.add_argument("-w", "--weights", type=float, nargs="+", help="one weight per OTHER")
    p_dd.add_argument("--channel", help="channel to combine (default: the first, the density)")
    p_dd.add_argument(
        "-o", "--output", help="result: CHGCAR_diff (VASP format) or diff.cube (atomic units)"
    )
    p_dd.add_argument("--displacement", metavar="CSV", help="write the charge displacement Δq(z)")
    p_dd.add_argument("--axis", choices=("auto", "a", "b", "c"), default="auto",
                      help="axis of the charge displacement (auto: the vacuum)")  # fmt: skip
    p_dd.set_defaults(func=_cmd_difference)

    p_fig = sub.add_parser(
        "figure",
        help="multi-panel journal figure from several structures",
        description="Render each structure into one panel of a figure, with (a) (b) labels, "
        "at a real journal column width. PNG, PDF, SVG, TIFF and EPS.",
    )
    p_fig.add_argument("inputs", nargs="*", help="structure or project files, one per panel")
    p_fig.add_argument("-o", "--output", required=True, help="figure file (.png .pdf .svg .tif)")
    p_fig.add_argument("--columns", type=int, default=2)
    p_fig.add_argument("--width", default="double",
                       help="column width: single, 1.5, double, page, or millimetres")  # fmt: skip
    p_fig.add_argument("--dpi", type=int, default=300)
    p_fig.add_argument("--aspect", type=float, default=4 / 3, help="panel width / height")
    p_fig.add_argument("--labels", default="(a)", choices=sorted(FIGURE_LABEL_STYLES),
                       help="how panels are labelled")  # fmt: skip
    p_fig.add_argument("--captions", nargs="+", help="caption under each panel")
    p_fig.add_argument("--recipe", help="a .lcrecipe applied to every panel")
    p_fig.add_argument("--transparent", action="store_true")
    p_fig.add_argument("--free-cameras", action="store_true",
                       help="let each panel keep its own camera")  # fmt: skip
    p_fig.add_argument("--free-scale", action="store_true",
                       help="let each panel use its own scale")  # fmt: skip
    p_fig.add_argument("--spec", help="a saved .lcfigure plan to render")
    p_fig.add_argument("--save-spec", help="write the plan to a .lcfigure file")
    p_fig.add_argument("--safe-mode", action="store_true")
    p_fig.set_defaults(func=_cmd_figure)

    p_br = sub.add_parser(
        "batch-render",
        help="render many structures with one style",
        description="Render every structure the same way: same style, same camera if a "
        "recipe carries one. One PNG per input.",
    )
    p_br.add_argument("inputs", nargs="+", help="structure files")
    p_br.add_argument("-d", "--directory", help="where to write (default: next to each input)")
    p_br.add_argument("--suffix", default="", help="text added to each output name")
    p_br.add_argument("--recipe", help="a .lcrecipe with the style and camera to use")
    free_camera_help = "frame each structure on its own, not with the recipe's camera"
    p_br.add_argument("--free-camera", action="store_true", help=free_camera_help)
    p_br.add_argument("--size", type=_size, default=(1200, 900), metavar="WxH")
    p_br.add_argument("--transparent", action="store_true")
    p_br.add_argument("--safe-mode", action="store_true")
    p_br.set_defaults(func=_cmd_batch_render)

    p_cv = sub.add_parser(
        "convert",
        help="convert structure files to another format",
        description="Read structure files and write each one in the chosen format. "
        "Every file is attempted; failures are reported and do not stop the rest.",
    )
    p_cv.add_argument("inputs", nargs="+", help="structure files to convert")
    p_cv.add_argument("--to", required=True, choices=sorted(set(write_formats().values())),
                      help="output format")  # fmt: skip
    p_cv.add_argument("-d", "--directory", help="where to write (default: next to each input)")
    p_cv.add_argument("--suffix", default="", help="text to add to each output name")
    p_cv.add_argument("--no-overwrite", action="store_true",
                      help="skip a file when its output already exists")  # fmt: skip
    p_cv.set_defaults(func=_cmd_convert)

    p_cg = sub.add_parser(
        "convert-grid",
        help="convert a volumetric file between CHGCAR, cube and XSF",
        description="Read a grid file (CHGCAR/CHG/LOCPOT/ELFCAR, cube or XSF) and write it "
        "in another format. The format follows the output name: .cube, .xsf, otherwise VASP.",
    )
    p_cg.add_argument("input", help="grid file to read")
    p_cg.add_argument("output", help="file to write (e.g. density.cube, density.xsf, CHGCAR_x)")
    p_cg.add_argument("--channel", help="channel to write (default: the first)")
    p_cg.add_argument("--format", choices=("cube", "xsf", "vasp"),
                      help="output format, if the name does not say")  # fmt: skip
    p_cg.add_argument("--input-format", choices=volumetric_formats(),
                      help="input format, if it cannot be guessed")  # fmt: skip
    p_cg.set_defaults(func=_cmd_convert_grid)

    p_eos = sub.add_parser(
        "eos",
        help="equation-of-state fit: V0, E0, B0, B0'",
        description="Fit E(V) from VASP runs (folders, vasprun.xml or OUTCAR), multi-frame "
        "files with energies (extxyz, traj) or a table (volume, energy[, atoms]).",
    )
    p_eos.add_argument("inputs", nargs="+", help="runs, files or a table")
    p_eos.add_argument("--form", default="birch_murnaghan",
                       choices=("birch_murnaghan", "vinet", "murnaghan", "birch",
                                "pourier_tarantola", "deltafactor", "numerical_eos"))  # fmt: skip
    p_eos.add_argument("--per", choices=("atom", "cell"), default="atom")
    p_eos.add_argument("--reference", help="structure whose cell is scaled to V0")
    p_eos.add_argument("-o", "--output", help="figure (.png .pdf .svg) or data (.csv)")
    p_eos.add_argument("--dpi", type=int, default=300)
    p_eos.add_argument("--json", action="store_true")
    p_eos.set_defaults(func=_cmd_eos)

    p_ei = sub.add_parser("eos-inputs", help="VASP inputs for strained cells (E(V) workflow)")
    p_ei.add_argument("input", help="structure file")
    p_ei.add_argument("-o", "--output", required=True, help="folder for V_0.940, V_0.960, ...")
    p_ei.add_argument("--points", type=int, default=7, help="number of volumes (7)")
    p_ei.add_argument("--span", type=float, default=6.0, help="± volume change in %% (6)")
    p_ei.add_argument("--task", choices=("static", "relax_ions"), default="static",
                      help="static, or relax the atoms at each fixed cell")  # fmt: skip
    p_ei.add_argument("--functional", default="PBE")
    p_ei.add_argument("--potcar-dir", help="POTCAR library (default: the remembered one)")
    p_ei.set_defaults(func=_cmd_eos_inputs)

    p_el2 = sub.add_parser(
        "elastic",
        help="elastic constants Cij, moduli and stability from strained runs",
        description="Fit Cij to the stresses of strained runs (VASP folders, vasprun.xml, "
        "OUTCAR, or frames with stresses). The strains are computed from the cells.",
    )
    p_el2.add_argument("inputs", nargs="+", help="run folders, files, or a folder of runs")
    p_el2.add_argument("--reference", help="undeformed structure (default: the run in "
                       "'reference/')")  # fmt: skip
    p_el2.add_argument("-o", "--output", help="save the results as JSON")
    p_el2.add_argument("--json", action="store_true")
    p_el2.add_argument("--from-energies", action="store_true",
                       help="fit to the runs' energies instead of their stresses (needs the "
                       "cells written by elastic-inputs --route energy)")  # fmt: skip
    p_el2.set_defaults(func=_cmd_elastic)

    p_ei2 = sub.add_parser("elastic-inputs", help="VASP inputs for an elastic-constant run")
    p_ei2.add_argument("input", help="relaxed bulk structure")
    p_ei2.add_argument(
        "-o", "--output", required=True, help="folder for reference/ and xx_-0.0100, ..."
    )
    p_ei2.add_argument("--strain", type=float, default=1.0, help="largest strain in %% (1.0)")
    p_ei2.add_argument("--task", choices=("relax_ions", "static"), default="relax_ions",
                       help="relax the atoms in each strained cell (default) or not")  # fmt: skip
    p_ei2.add_argument("--functional", default="PBE")
    p_ei2.add_argument("--potcar-dir", help="POTCAR library (default: the remembered one)")
    p_ei2.add_argument("--route", choices=("stress", "energy"), default="stress",
                       help="cells for a fit to stresses (24) or to energies (84)")  # fmt: skip
    p_ei2.set_defaults(func=_cmd_elastic_inputs)

    p_th = sub.add_parser(
        "thermo",
        help="free-energy corrections (ZPE, integral of C dT, TS) from frequencies",
        description="Harmonic (adsorbate, default) or ideal-gas (--gas) corrections from the "
        "OUTCAR of a frequency run (IBRION = 5-8), a list file (cm-1, imaginary as 120i) or "
        "--freqs.",
    )
    p_th.add_argument("input", nargs="?", help="OUTCAR, run folder or list of frequencies")
    p_th.add_argument("--freqs", help="frequencies in cm-1, e.g. '3657,1595,3756'")
    p_th.add_argument("--gas", action="store_true", help="ideal gas instead of adsorbate")
    p_th.add_argument("-T", "--temperature", type=float, default=298.15, help="K (298.15)")
    p_th.add_argument("-p", "--pressure", type=float, default=101325.0, help="Pa, gas (101325)")
    p_th.add_argument("--structure", help="the gas molecule (default: from the OUTCAR)")
    p_th.add_argument("--geometry", choices=("nonlinear", "linear", "monatomic"),
                      help="default: from the point group")  # fmt: skip
    p_th.add_argument("--symmetry", type=int, help="rotational symmetry number (default: "
                      "from the point group)")  # fmt: skip
    p_th.add_argument("--spin", type=float, help="total spin S (default: from the OUTCAR "
                      "moment, else 0)")  # fmt: skip
    p_th.add_argument("--floor", type=float, help="raise modes below this to it (cm-1)")
    p_th.add_argument("-o", "--output", help="CSV with the modes and a temperature scan")
    p_th.add_argument("--json", action="store_true")
    p_th.set_defaults(func=_cmd_thermo)

    p_v = sub.add_parser("vasp-inputs", help="write INCAR, KPOINTS, POSCAR and POTCAR",
                         description="Annotated VASP inputs for a structure. POTCARs come "
                         "from your own library (--potcar-dir, or the folder set in the GUI); "
                         "without one, POTCAR.spec lists the symbols.")  # fmt: skip
    p_v.add_argument("input", help="structure file")
    p_v.add_argument("-o", "--output", default="vasp", help="folder to write (default: vasp)")
    p_v.add_argument("--task", choices=list(TASKS), default="relax")
    p_v.add_argument("--functional", choices=list(FUNCTIONALS), default="PBE")
    p_v.add_argument("--spin", choices=("auto", "on", "off"), default="auto")
    p_v.add_argument("--no-u", action="store_true", help="no DFT+U")
    p_v.add_argument("--vdw", choices=list(VDW), default="none")
    p_v.add_argument("--dipole", choices=("auto", "on", "off"), default="auto")
    p_v.add_argument("--kspacing", type=float, default=0.25, help="1/A incl. 2pi (0.25)")
    p_v.add_argument("--charge", type=float, default=0.0,
                     help="cell charge in |e| (+1: one electron removed); sets NELECT")  # fmt: skip
    p_v.add_argument("--encut", type=float, help="eV (default: 1.3 x largest ENMAX)")
    p_v.add_argument("--list-orders", action="store_true",
                     help="list the antiferromagnetic orders of the cell and stop")  # fmt: skip
    p_v.add_argument("--order", metavar="N|NAME",
                     help="write inputs for an antiferromagnetic order: its number in "
                          "--list-orders or its name, e.g. G-type")  # fmt: skip
    p_v.add_argument("--hybrid-divisions", type=int, default=12, metavar="N",
                     help="HSE bands: zero-weight points per path segment (12)")  # fmt: skip
    p_v.add_argument("--potcar-dir", help="your POTCAR folder (default: the saved one)")
    p_v.add_argument("--potcar-set", help="set inside the folder, e.g. potpaw_PBE.54")
    p_v.add_argument("--preset", choices=list(PRESETS), default="materials_project")
    p_v.add_argument("--potcar", action="append", metavar="EL=SYMBOL",
                     help="override a choice, e.g. --potcar Fe=Fe_sv (repeatable)")  # fmt: skip
    p_v.set_defaults(func=_cmd_vasp_inputs)

    p_q = sub.add_parser("qe-inputs", help="write Quantum ESPRESSO inputs and a run script",
                         description="Annotated Quantum ESPRESSO inputs for a structure: pw.x "
                         "by task, with bands.x, dos.x and projwfc.x where the task needs them, "
                         "and run.sh. Pseudopotentials come from your own folder "
                         "(--pseudo-dir, or the one set in the GUI) and are copied into "
                         "pseudo/.")  # fmt: skip
    p_q.add_argument("input", help="structure file")
    p_q.add_argument("-o", "--output", default="qe", help="folder to write (default: qe)")
    from lumacryst.io import qe_inputs as _qe

    p_q.add_argument("--task", choices=list(_qe.TASKS), default="relax")
    p_q.add_argument("--functional", choices=list(_qe.FUNCTIONALS), default="PBE")
    p_q.add_argument("--spin", choices=("auto", "on", "off"), default="auto")
    p_q.add_argument("--no-u", action="store_true", help="no DFT+U")
    p_q.add_argument("--vdw", choices=list(_qe.VDW), default="none")
    p_q.add_argument("--dipole", choices=("auto", "on", "off"), default="auto")
    p_q.add_argument("--kspacing", type=float, default=0.25, help="1/A incl. 2pi (0.25)")
    p_q.add_argument("--charge", type=float, default=0.0,
                     help="cell charge in |e| (+1: one electron removed); tot_charge")  # fmt: skip
    p_q.add_argument("--ecutwfc", type=float, help="Ry (default: from the pseudopotentials)")
    p_q.add_argument("--ecutrho", type=float, help="Ry (default: from the pseudopotentials)")
    p_q.add_argument("--list-orders", action="store_true",
                     help="list the antiferromagnetic orders of the cell and stop")  # fmt: skip
    p_q.add_argument("--order", metavar="N|NAME",
                     help="write inputs for an antiferromagnetic order: its number in "
                          "--list-orders or its name")  # fmt: skip
    p_q.add_argument("--pseudo-dir", help="your pseudopotential folder (default: the saved one)")
    p_q.add_argument("--pseudo", action="append", metavar="EL=FILE",
                     help="choose a file, e.g. --pseudo Fe=Fe.pbe-spn-kjpaw_psl.1.0.0.UPF "
                          "(repeatable)")  # fmt: skip
    p_q.set_defaults(func=_cmd_qe_inputs)

    p_cmp = sub.add_parser(
        "compare",
        help="are two structures the same?",
        description="Compare two structure files whatever their cell, setting, orientation and "
        "atom order (pymatgen StructureMatcher for crystals; best rotation and atom order for "
        "molecules). Exit status: 0 the same, 1 different, 2 error.",
    )
    p_cmp.add_argument("a", help="first structure (any readable file or .lumacryst project)")
    p_cmp.add_argument("b", help="second structure")
    p_cmp.add_argument("--scale", action="store_true", help="allow different volumes")
    p_cmp.add_argument("--ltol", type=float, default=0.2, help="lattice length tolerance")
    p_cmp.add_argument("--stol", type=float, default=0.3, help="site tolerance")
    p_cmp.add_argument("--angle-tol", type=float, default=5.0, help="angle tolerance (°)")
    p_cmp.add_argument("--rmsd", type=float, default=0.1, help="molecules: RMSD tolerance (Å)")
    p_cmp.add_argument("--json", action="store_true", help="print the results as JSON")
    p_cmp.set_defaults(func=_cmd_compare)

    from lumacryst.analysis.md_run import ENSEMBLES
    from lumacryst.io.jobscripts import CODES, SCHEDULERS

    p_job = sub.add_parser(
        "job-script", help="a SLURM or PBS script to run a calculation on a cluster (I07)",
        description="Write a batch script. Given a folder of VASP inputs, the build "
        "(vasp_std, vasp_gam, vasp_ncl) is chosen from its INCAR and KPOINTS and missing "
        "inputs are named. Nothing is submitted.",
    )  # fmt: skip
    p_job.add_argument("folder", nargs="?", help="the folder with the inputs (default: here)")
    p_job.add_argument("--scheduler", choices=list(SCHEDULERS), default="slurm")
    p_job.add_argument("--code", choices=list(CODES), default="vasp")
    p_job.add_argument("--command", default="", help="the program and its arguments")
    p_job.add_argument("--launcher", default="", help="default: srun (SLURM), mpirun -np N (PBS)")
    p_job.add_argument("--name", default="lumacryst", help="job name")
    p_job.add_argument("-N", "--nodes", type=int, default=1)
    p_job.add_argument("-n", "--tasks-per-node", type=int, default=32)
    p_job.add_argument("-c", "--cpus-per-task", type=int, default=1)
    p_job.add_argument("--gpus-per-node", type=int, default=0)
    p_job.add_argument("--mem", type=float, default=0.0, metavar="GB", help="per node")
    p_job.add_argument("-t", "--time", default="24:00:00", help="walltime, D-HH:MM:SS or HH:MM:SS")
    p_job.add_argument("-p", "--partition", default="", help="partition (SLURM) or queue (PBS)")
    p_job.add_argument("-A", "--account", default="")
    p_job.add_argument("--qos", default="")
    p_job.add_argument("--email", default="")
    p_job.add_argument("-m", "--module", action="append", default=[], dest="modules",
                       help="a module to load (repeat for several)")  # fmt: skip
    p_job.add_argument("-o", "--output", help="write the script here (default: print it)")
    p_job.set_defaults(func=_cmd_job_script)

    p_md = sub.add_parser(
        "md", help="run molecular dynamics with EMT or a machine-learned potential",
        description="Short MD runs for setting up and checking structures, written frame by "
        "frame as extended XYZ. Not a replacement for an MD code.",
    )  # fmt: skip
    p_md.add_argument("input", help="the starting structure")
    p_md.add_argument("-o", "--output", help="the trajectory to write (default <input>-md.extxyz)")
    p_md.add_argument(
        "--calculator",
        default="emt",
        help="emt, mace, chgnet, ilmlip, or a MACE model file you trained "
        "(a path ending in .model)",
    )
    p_md.add_argument("--ensemble", choices=list(ENSEMBLES), default="langevin")
    p_md.add_argument("-T", "--temperature", type=float, default=300.0, help="K")
    p_md.add_argument("--timestep", type=float, default=2.0, help="fs")
    p_md.add_argument("--steps", type=int, default=1000)
    p_md.add_argument("--interval", type=int, default=10, help="write a frame every N steps")
    p_md.add_argument("--friction", type=float, default=10.0, help="Langevin, 1/ps")
    p_md.add_argument("--tau-t", type=float, default=100.0, help="thermostat coupling time, fs")
    p_md.add_argument("--pressure", type=float, default=0.0, help="NPT, GPa")
    p_md.add_argument("--tau-p", type=float, default=1000.0, help="barostat coupling time, fs")
    p_md.add_argument("--seed", type=int, default=1, help="for the starting velocities")
    p_md.set_defaults(func=_cmd_md)

    p_gui = sub.add_parser("gui", help="open the graphical interface (default)")
    p_gui.add_argument("files", nargs="*", help="structure files to open")
    p_gui.add_argument("--safe-mode", action="store_true", help="software-safe GPU settings")
    p_gui.set_defaults(func=_cmd_gui)
    return parser


#: Names that start a subcommand rather than a file to open; kept in step with the
#: parser by a test.
SUBCOMMANDS = (
    "info",
    "benchmark-read",
    "gather",
    "collect",
    "split",
    "report-bug",
    "render",
    "electronic",
    "magnetism",
    "planar-average",
    "density-difference",
    "figure",
    "batch-render",
    "convert",
    "convert-grid",
    "eos",
    "eos-inputs",
    "elastic",
    "elastic-inputs",
    "thermo",
    "vasp-inputs",
    "qe-inputs",
    "compare",
    "job-script",
    "md",
    "gui",
)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    from lumacryst.core import addons

    addons.activate()  # packages added from Help -> Add-ons
    as_program = argv is None
    argv = list(sys.argv[1:] if argv is None else argv)
    # `lumacryst` and `lumacryst file.cif` open the GUI; the same file followed by
    # operations is a headless chain instead (O05).
    if argv and argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help", "--version"):
        from lumacryst.cli import chain

        if chain.looks_like_a_chain(argv):
            from lumacryst.core import plugins

            plugins.load_all()  # a plugin's step must work in a chain too (O04)
            return chain.run(argv)
    if not argv or (argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help", "--version")):
        argv = ["gui", *argv]
    args = build_parser().parse_args(argv)
    if args.command != "gui":  # the GUI loads them itself, before building the window
        from lumacryst.core import plugins

        plugins.load_all()  # a plugin's reader or step must work headless too (O04)
    code = args.func(args)
    if as_program and "drjit" in sys.modules:
        from lumacryst.core.exit import hard_exit

        hard_exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
