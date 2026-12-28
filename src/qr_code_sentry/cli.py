"""Command-line interface: `qr-code-sentry <command> ...`."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

# command -> (module with a `main(argv) -> int | None`, one-line help)
COMMANDS = {
    "scan": ("qr_code_sentry.cli", "find and decode QR codes, including broken ones, in PDFs and images"),
    "download-model": ("qr_code_sentry.cli", "download the released detector weights now instead of on first scan"),
    "download-data": ("qr_code_sentry.training.download", "download the public training and evaluation data"),
    "synth": ("qr_code_sentry.training.synth", "generate the synthetic QR detection dataset"),
    "build-dataset": ("qr_code_sentry.training.dataset", "assemble the final train/valid/test dataset"),
    "train": ("qr_code_sentry.training.train", "fine-tune RF-DETR on the dataset"),
    "evaluate": ("qr_code_sentry.training.evaluate", "evaluate a checkpoint, overall and per data source"),
    "export": ("qr_code_sentry.training.export", "strip a training checkpoint down to release weights"),
}

EXIT_OK = 0  # QR codes were found and all of them were decoded
EXIT_NONE_FOUND = 1  # no QR code was found in any input
EXIT_ERROR = 2  # unreadable input, bad arguments, missing weights, ...
EXIT_BROKEN = 3  # at least one broken (undecodable) QR code was found

EPILOG = """\
exit codes:
  0  QR codes were found and all of them were decoded
  1  no QR code was found in any input
  2  error (unreadable file, bad arguments, missing weights, ...)
  3  at least one broken (undecodable) QR code was found

examples:
  qr-code-sentry scan invoice.pdf
  qr-code-sentry scan invoice.pdf --json
  qr-code-sentry scan invoice.pdf --out-dir out --annotate   # crops, page images and out/invoice.md
  qr-code-sentry scan photo.jpg scan.tiff --pages 1,3-5 --threshold 0.7
"""


def scan_main(argv: list[str]) -> int:
    from .detector import DEFAULT_THRESHOLD, WEIGHTS_ENV

    parser = argparse.ArgumentParser(
        prog="qr-code-sentry scan",
        description="Find and decode QR codes, including broken ones, in PDFs and images.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="+", type=Path, help="PDF or image files (PNG, JPEG, TIFF, ...)")
    parser.add_argument("--dpi", type=int, default=300, help="PDF render resolution (default: 300)")
    parser.add_argument("--pages", help='1-based pages (or image frames) to scan, e.g. "1,3-5" (default: all)')
    parser.add_argument("--password", help="password for encrypted PDFs")
    parser.add_argument("--out-dir", type=Path, help="save a cropped PNG of each QR code and a Markdown report here")
    parser.add_argument(
        "--annotate", action="store_true", help="with --out-dir, also save each page with codes outlined"
    )
    parser.add_argument("--md", type=Path, help="write a Markdown report to this file (only with a single input)")
    parser.add_argument("--json", action="store_true", help="print results as JSON (a list, one entry per file)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="minimum detector confidence for a QR code zxing-cpp cannot decode to be reported as broken "
        f"(default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument("--weights", help=f"detector weights file (default: ${WEIGHTS_ENV}, else the released model)")
    parser.add_argument("--device", help="torch device, e.g. cpu, cuda, mps (default: best available)")
    args = parser.parse_args(argv)

    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if args.annotate and not args.out_dir:
        parser.error("--annotate needs --out-dir")
    if args.md and len(args.files) > 1:
        parser.error("--md takes a single input; use --out-dir for several")
    for f in args.files:
        if not f.is_file():
            print(f"error: file not found: {f}", file=sys.stderr)
            return EXIT_ERROR

    import pypdfium2 as pdfium
    from PIL import UnidentifiedImageError

    from .detector import QRDetector
    from .report import format_human, format_json, write_markdown
    from .scan import scan

    try:
        detector = QRDetector(args.weights, threshold=args.threshold, device=args.device)
        results = []
        for f in args.files:
            result = scan(
                f, detector, dpi=args.dpi, pages=args.pages, password=args.password,
                out_dir=args.out_dir, annotate=args.annotate,
            )  # fmt: skip
            md_path = args.md or (args.out_dir / f"{f.stem}.md" if args.out_dir else None)
            if md_path:
                write_markdown(result, md_path)
            results.append(result)
    except (pdfium.PdfiumError, UnidentifiedImageError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR

    print(format_json(results) if args.json else "\n\n".join(format_human(r) for r in results))
    if any(r.broken_count for r in results):
        return EXIT_BROKEN
    return EXIT_OK if any(r.qr_codes for r in results) else EXIT_NONE_FOUND


def download_model_main(argv: list[str]) -> int:
    from .detector import WEIGHTS_ENV, WEIGHTS_REVISION

    parser = argparse.ArgumentParser(
        prog="qr-code-sentry download-model",
        description=f"Download the released detector weights ({WEIGHTS_REVISION}) into the Hugging Face cache and "
        "print their path. Optional: `scan` downloads them on first use. Useful for container builds, CI and "
        "machines that scan offline later.",
        epilog=f"example:\n  export {WEIGHTS_ENV}=$(qr-code-sentry download-model)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args(argv)

    from .detector import download_release_weights

    try:
        path = download_release_weights()
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR
    print(path)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        from . import __version__

        if argv and argv[0] in ("-V", "--version"):
            print(f"qr-code-sentry {__version__}")
            return EXIT_OK
        width = max(map(len, COMMANDS))
        print("usage: qr-code-sentry <command> [options]\n\ncommands:")
        for name, (_, help_text) in COMMANDS.items():
            print(f"  {name:<{width}}  {help_text}")
        print("\nRun `qr-code-sentry <command> --help` for a command's options.")
        if argv and argv[0] not in ("-h", "--help"):
            print(f"\nerror: unknown command '{argv[0]}'", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK
    command, rest = argv[0], argv[1:]
    if command == "scan":
        return scan_main(rest)
    if command == "download-model":
        return download_model_main(rest)
    try:
        return importlib.import_module(COMMANDS[command][0]).main(rest) or 0
    except ImportError as e:  # a training dependency is missing, at import time or when RF-DETR checks lazily
        print(f"error: {e}\nTraining commands need the extra: pip install 'qr-code-sentry[train]'", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
