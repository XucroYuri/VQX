"""Command-line interface for the VQX CPU engine."""

import argparse
import json
import sys
from pathlib import Path

from .engine import batch_status, detect_dimensions, detect_wd, scan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vqx", description="Evaluate a local image batch on CPU.")
    commands = parser.add_subparsers(dest="command", required=True)
    scanner = commands.add_parser("scan", help="hash image files and record their sources")
    scanner.add_argument("directory", metavar="DIR", type=Path)
    scanner.add_argument("--sources", type=Path, metavar="LIST", help="scan only paths from a JSON array relative to DIR")
    scanner.add_argument("--out", required=True, type=Path, metavar="MANIFEST")
    detector = commands.add_parser("detect", help="write one observation per manifest asset")
    detector.add_argument("--detector", required=True, choices=["dimensions", "wd-tags"])
    detector.add_argument("--out", required=True, type=Path, metavar="OBS")
    status = commands.add_parser("status", help="report committed successes for a batch")
    status.add_argument("--detector", choices=["dimensions", "wd-tags"], default="dimensions")
    for command in (detector, status):
        command.add_argument("--manifest", required=True, type=Path, metavar="MANIFEST")
        command.add_argument("--state", type=Path, metavar="DB", required=command is status,
                             help="SQLite batch checkpoint database")
        command.add_argument("--model-dir", type=Path, metavar="DIR", help="local WD model.onnx and selected_tags.csv")
        command.add_argument("--weights-sha256", metavar="HEX", help="select a WD model by its known SHA-256")
        command.add_argument("--threads", type=int, metavar="N", help="WD CPU intra-op threads (default: 2)")
    args = parser.parse_args(argv)
    if args.command != "scan":
        model_options = dict(model_dir=args.model_dir, weights_sha256=args.weights_sha256, threads=args.threads)
        active_parser = detector if args.command == "detect" else status
        if args.detector == "wd-tags" and args.model_dir is None:
            active_parser.error("wd-tags requires --model-dir")
        if args.detector == "dimensions":
            for flag, value in model_options.items():
                if value is not None:
                    active_parser.error(f"--{flag.replace('_', '-')} is only supported for wd-tags")
    try:
        if args.command == "scan":
            assets, sources = scan(args.directory, args.out, sources=args.sources)
            print(f"assets={assets} sources={sources} -> {args.out}")
        elif args.command == "detect":
            detect, options = (detect_wd, model_options) if args.detector == "wd-tags" else (detect_dimensions, {})
            successes, errors = detect(args.manifest, args.out, state=args.state, **options)
            print(f"ok={successes} error={errors} -> {args.out}")
        else:
            report = batch_status(args.manifest, args.state, **model_options)
            print(json.dumps(report, separators=(",", ":")))
    except (OSError, ValueError) as exc:
        print(f"vqx: {exc}", file=sys.stderr)
        return 1
    return 0
