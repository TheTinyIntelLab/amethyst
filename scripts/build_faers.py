"""Build KI-R2 case and evidence tables from local FDA and OnSIDES archives."""

import argparse
from pathlib import Path

from amethyst.tasks.faers_data import WINDOWS, OnSides, build_cases, build_pair_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/faers"))
    parser.add_argument(
        "--kb", type=Path, default=Path("data/realkb.json")
    )
    parser.add_argument("--split", choices=("all", *WINDOWS), default="all")
    parser.add_argument(
        "--historical-edit", action="store_true", help="attach the CONF-EDIT2 snapshot"
    )
    parser.add_argument("--rebuild-cases", action="store_true")
    args = parser.parse_args()
    onsides = OnSides.load(args.data / "onsides", args.kb)
    cases = args.data / "faers_cases_all.parquet"
    if args.rebuild_cases or not cases.is_file():
        cases = build_cases(args.data, onsides)
    splits = tuple(WINDOWS) if args.split == "all" else (args.split,)
    build_pair_tables(
        args.data, cases, onsides, splits, historical_edit=args.historical_edit
    )


if __name__ == "__main__":
    main()
