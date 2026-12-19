"""Same as `amethyst bench`; see `python benchmarks/run_benchmarks.py --help`."""

import sys

from amethyst.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["bench", *sys.argv[1:]]))
