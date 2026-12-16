from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .analyze import analyze
from .pricing import UnknownModel
from .trace import load_trace


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cachewise", description="Find out why Claude prompt caching misses, and what it costs."
    )
    parser.add_argument("trace", help="JSONL file, one API call per line")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--min-hit-rate", type=float, metavar="0-1", help="exit 1 if the simulated hit rate is lower"
    )
    args = parser.parse_args(argv)
    try:
        report = analyze(load_trace(args.trace))
    except (OSError, ValueError, UnknownModel) as exc:
        print(f"cachewise: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) if args.json else report.to_text())
    if args.min_hit_rate is not None and report.hit_rate < args.min_hit_rate:
        print(f"hit rate {report.hit_rate:.0%} is below {args.min_hit_rate:.0%}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
