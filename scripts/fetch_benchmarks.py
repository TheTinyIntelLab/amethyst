"""Acquire publisher archives for the graph and TDC reproductions."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

OGB_URL = "https://snap.stanford.edu/ogb/data/linkproppred/ddi.zip"
COLLAB_URL = "https://snap.stanford.edu/ogb/data/linkproppred/collab.zip"
TDC_URL = "https://dataverse.harvard.edu/api/access/datafile/4426004?format=original"
TDC_SHA256 = "bd0005246cb6f1672333c28ad202112a8bf071ab65d847848715030308faf1f1"


def fetch(url, destination, expected_hash=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as temp:
        path = Path(temp.name)
    try:
        with urlopen(url, timeout=60) as source, path.open("wb") as output:
            copyfileobj(source, output)
        if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {destination.name}")
        with ZipFile(path) as archive:
            bad_entry = archive.testzip()
            if bad_entry:
                raise ValueError(f"corrupt zip entry {bad_entry}")
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("ddi", "tdc", "collab"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.benchmark == "ddi":
        fetch(OGB_URL, args.data / "ogbl-ddi.zip")
    elif args.benchmark == "collab":
        fetch(COLLAB_URL, args.data / "ogbl-collab.zip")
    else:
        folder = args.data / "tdc"
        path = folder / "admet_group.zip"
        fetch(TDC_URL, path, TDC_SHA256)
        with ZipFile(path) as archive:
            archive.extractall(folder)


if __name__ == "__main__":
    main()
