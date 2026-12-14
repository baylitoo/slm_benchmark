"""CLI: ``python -m docie_bench.platform.evals [--target inprocess|http] ...``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from docie_bench.platform.evals.datasets import DEFAULT_DATA_DIR
from docie_bench.platform.evals.runner import SUITES, run, to_json, to_markdown
from docie_bench.platform.evals.targets import EvalTargetError, HttpTarget, InProcessTarget


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m docie_bench.platform.evals",
        description="Score PII detection, anonymization, guardrails and parsing.",
    )
    parser.add_argument("--target", choices=("inprocess", "http"), default="inprocess")
    parser.add_argument("--base-url", help="Platform URL for --target http.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DOCIE_API_KEY"),
        help="X-API-Key for --target http (default: $DOCIE_API_KEY).",
    )
    parser.add_argument(
        "--model", help="Encoder deployment for the model layer of PII/guardrails (http)."
    )
    parser.add_argument("--parse-strategy", help="Parse strategy/backend (default: liteparse).")
    parser.add_argument(
        "--suite",
        action="append",
        choices=SUITES,
        help="Suite to run; repeat for several (default: all).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, help="Write the JSON report here.")
    parser.add_argument("--markdown", type=Path, help="Write the markdown tables here.")
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.target == "http":
        if not args.base_url:
            print("--base-url is required with --target http", file=sys.stderr)
            return 2
        target: HttpTarget | InProcessTarget = HttpTarget(
            args.base_url,
            api_key=args.api_key,
            model=args.model,
            parse_strategy=args.parse_strategy,
            timeout=args.timeout,
        )
    else:
        target = InProcessTarget(parse_strategy=args.parse_strategy or "liteparse")
    try:
        report = run(target, suites=args.suite or SUITES, data_dir=args.data_dir)
    except EvalTargetError as exc:
        print(f"evaluation aborted: {exc}", file=sys.stderr)
        return 1
    markdown = to_markdown(report)
    if args.out:
        args.out.write_text(to_json(report), encoding="utf-8", newline="\n")
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8", newline="\n")
    sys.stdout.buffer.write(markdown.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
