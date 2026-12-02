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
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        print("\nThe graphical interface is under development (Phase 0).")
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
