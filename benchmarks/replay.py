"""Replay selected research stages and save their measurements and verdicts."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from amethyst import acceptance, datasets, verify
from amethyst.paths import ROOT
from amethyst.prereg import verify_preregistrations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=acceptance.ORDER, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for this run's report and stage JSON")
    parser.add_argument("--data", type=Path, help="local dataset directory, otherwise AMETHYST_DATA or ./data")
    parser.add_argument("--no-timing", action="store_true", help="run accuracy and reproduction checks only")
    args = parser.parse_args()

    bad = [name for name, valid in verify_preregistrations(ROOT).items() if not valid]
    if bad:
        parser.error("preregistration checksum mismatch: " + ", ".join(bad))
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    args.out.mkdir(parents=True)
    environment = verify.environment()
    request = {
        "stages": args.stages,
        "timing": not args.no_timing,
        "environment": environment,
        "data_directory": str(datasets.data_dir(args.data).resolve()),
        "reference_directory": str(acceptance.GOLDEN.parent.resolve()),
        "expected_sha256": sha256(acceptance.EXPECTED_PATH.read_bytes()).hexdigest(),
    }
    (args.out / "run.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    stages = args.out / "stages"
    selected, _ = acceptance.run(list(dict.fromkeys(args.stages)), data=args.data, timing=not args.no_timing, out_dir=stages)
    rows, efficiency, runs = acceptance.collect(stages)
    report = acceptance.report(rows, efficiency, environment, runs=runs)
    (args.out / "summary.md").write_text(report, encoding="utf-8")
    print(f"{args.out / 'summary.md'}: {acceptance.totals(selected)}", file=sys.stderr)
    return acceptance.exit_code(selected) or (2 if any(row.verdict == "NOT RUN" for row in selected) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
