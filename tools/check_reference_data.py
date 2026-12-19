"""Check an authorized copy of the research fixtures and golden arrays against the published checksums.

    python tools/check_reference_data.py [DIRECTORY]

DIRECTORY holds fixtures/ and golden/ and defaults to AMETHYST_REFERENCE_DATA. Run it before `amethyst verify --offline`
or `amethyst bench --tier offline`, which load those files without checking their identity. It only reads: nothing is
downloaded, generated or copied, and a matching checksum is not permission to share a file.

Exit 0: every listed file matches. Exit 1: a file differs. Exit 2: a file or the directory is missing.
"""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

PUBLISHED = Path(__file__).resolve().parents[1] / "benchmarks" / "references"


def expected(published=PUBLISHED):
    """{path below the reference directory: sha256}, from the two published manifests."""
    fixtures = json.loads((published / "fixtures.json").read_text(encoding="utf-8"))
    files = {f"fixtures/{name}.npz": entry["sha256"] for name, entry in fixtures.items()}
    for line in (published / "golden.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        files[f"golden/{name}"] = digest
    return files


def check(directory, files):
    """{path: "OK" | "MISMATCH" | "MISSING"}"""
    status = {}
    for name, digest in files.items():
        path = directory / name
        if not path.is_file():
            status[name] = "MISSING"
        else:
            status[name] = "OK" if sha256(path.read_bytes()).hexdigest() == digest else "MISMATCH"
    return status


def main(argv=None, published=PUBLISHED):
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    given = argv[0] if len(argv) == 1 else os.environ.get("AMETHYST_REFERENCE_DATA")
    if len(argv) > 1 or not given:
        print("usage: check_reference_data.py [DIRECTORY]  (or set AMETHYST_REFERENCE_DATA)", file=sys.stderr)
        return 2
    directory = Path(given).expanduser()
    if not directory.is_dir():
        print(f"not a directory: {directory}", file=sys.stderr)
        return 2
    status = check(directory, expected(published))
    for name, state in status.items():
        print(f"{state} {name}")
    print(f"{list(status.values()).count('OK')}/{len(status)} files match the published checksums")
    if "MISMATCH" in status.values():
        return 1
    return 2 if "MISSING" in status.values() else 0


if __name__ == "__main__":
    raise SystemExit(main())
