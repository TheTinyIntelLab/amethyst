"""Build the as-of FAERS Signal inputs (C1–C4) from the local FDA quarterly and OnSIDES archives.

Writes data/faers/asof/asof_<table>_X.npy, <table>_meta.npz, the staged pair tables and asof_compare.json
(shape + sha256 against the research cache). Run scripts/fetch_faers.py first. Needs `amethyst[signal-build]`
(the signal extra plus torch); exits 2 without it.
"""

import argparse
import importlib.util
import sys
from pathlib import Path


def main():
    missing = [name for name in ("torch", "pandas", "pyarrow", "sklearn") if importlib.util.find_spec(name) is None]
    if missing:
        print(f"missing {', '.join(missing)}: install `amethyst[signal-build]`", file=sys.stderr)
        return 2
    from amethyst.tasks.faers_asof import TABLES, build_asof, compare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/faers"))
    parser.add_argument("--kb", type=Path, default=Path("data/realkb.json"))
    parser.add_argument("--tables", nargs="+", choices=tuple(TABLES), default=tuple(TABLES))
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if args.compare_only:
        compare(args.data / "asof")
    else:
        build_asof(args.data, args.kb, tables=args.tables)
    return 0


if __name__ == "__main__":
    sys.exit(main())
