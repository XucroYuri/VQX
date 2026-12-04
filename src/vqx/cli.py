"""Command-line interface for the VQX CPU engine."""

import argparse
import sys
from pathlib import Path

from .engine import detect_dimensions, scan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vqx", description="Evaluate a local image batch on CPU.")
    commands = parser.add_subparsers(dest="command", required=True)
    scanner = commands.add_parser("scan", help="hash image files and record their sources")
    scanner.add_argument("directory", metavar="DIR", type=Path)
    scanner.add_argument("--out", required=True, type=Path, metavar="MANIFEST")
    detector = commands.add_parser("detect", help="write one observation per manifest asset")
    detector.add_argument("--manifest", required=True, type=Path)
    detector.add_argument("--detector", required=True, choices=["dimensions"])
    detector.add_argument("--out", required=True, type=Path, metavar="OBS")
    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            assets, sources = scan(args.directory, args.out)
            print(f"assets={assets} sources={sources} -> {args.out}")
        else:
            successes, errors = detect_dimensions(args.manifest, args.out)
            print(f"ok={successes} error={errors} -> {args.out}")
    except (OSError, ValueError) as exc:
        print(f"vqx: {exc}", file=sys.stderr)
        return 1
    return 0
