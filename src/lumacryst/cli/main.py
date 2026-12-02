"""The ``lumacryst`` command."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser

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
    style = Style(
        mode=args.style,
        color_scheme=args.colors,
        show_cell=not args.no_cell,
        projection=args.projection,
    )
    img = render_image(
        build_scene(data, style),
        size=args.size,
        transparent=args.transparent,
        safe_mode=args.safe_mode,
    )
    Image.fromarray(img).save(args.output)
    print(f"Saved {args.output} ({args.size[0]}x{args.size[1]})")
    return 0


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

    p_bug = sub.add_parser("report-bug", help="open a pre-filled GitHub bug report")
    p_bug.add_argument("--title", help="issue title")
    p_bug.add_argument("--no-gpu", action="store_true", help="skip the GPU probe")
    p_bug.add_argument("--no-open", action="store_true", help="print the link only")
    p_bug.set_defaults(func=_cmd_report_bug)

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
    p_render.set_defaults(func=_cmd_render)

    p_gui = sub.add_parser("gui", help="open the graphical interface (default)")
    p_gui.add_argument("files", nargs="*", help="structure files to open")
    p_gui.add_argument("--safe-mode", action="store_true", help="software-safe GPU settings")
    p_gui.set_defaults(func=_cmd_gui)
    return parser


SUBCOMMANDS = ("info", "report-bug", "render", "gui")


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    argv = list(sys.argv[1:] if argv is None else argv)
    # `lumacryst` and `lumacryst file.cif` open the GUI.
    if not argv or (argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help", "--version")):
        argv = ["gui", *argv]
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
