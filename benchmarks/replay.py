"""Replay selected research stages and save their measurements and verdicts."""

import argparse
import sys
from pathlib import Path

from amethyst import acceptance, verify
from amethyst.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=acceptance.ORDER, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for this run's report and stage JSON")
    parser.add_argument("--data", type=Path, help="local dataset directory, otherwise AMETHYST_DATA or ./data")
    parser.add_argument("--no-timing", action="store_true", help="run accuracy and reproduction checks only")
    args = parser.parse_args()

    try:
        bad = [name for name, valid in verify.preregistration_checks(ROOT).items() if not valid]
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if bad:
        parser.error("preregistration checksum mismatch: " + ", ".join(bad))
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    selected, _ = verify.replay(args.stages, args.out, data=args.data, timing=not args.no_timing)
    print(f"{args.out / 'summary.md'}: {acceptance.totals(selected)}", file=sys.stderr)
    return acceptance.exit_code(selected)


if __name__ == "__main__":
    raise SystemExit(main())
