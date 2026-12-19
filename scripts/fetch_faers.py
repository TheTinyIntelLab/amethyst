"""Download public FDA quarterly and OnSIDES archives for KI-R2."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from subprocess import run
from urllib.request import urlopen
from zipfile import is_zipfile

FDA = "https://fis.fda.gov/content/Exports"
ONSIDES = "https://github.com/tatonetti-lab/onsides/releases/download"
QUARTERS = tuple(
    f"{year}q{quarter}" for year in range(2022, 2027) for quarter in range(1, 5)
)[:-1]
SNAPSHOTS = {
    "20230309": "2.0.0",
    "20231113": "2.0.0",
    "20240312": "2.0.0",
    "20240925": "2.1.0",
}


def download(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".zip":
        # curl uses the system trust store on Windows for FDA's certificate chain.
        run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--continue-at",
                "-",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        if not is_zipfile(partial):
            partial.unlink()
            raise ValueError(f"FDA did not return a valid ZIP for {path.name}")
    else:
        with urlopen(url, timeout=60) as source, partial.open("wb") as destination:
            copyfileobj(source, destination, length=1024 * 1024)
    partial.replace(path)
    print(path, path.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/faers"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--historical-edit", action="store_true", help="include the CONF-EDIT2 snapshot"
    )
    args = parser.parse_args()
    jobs = [
        (
            f"{FDA}/faers_ascii_{quarter}.zip",
            args.data / "quarterly" / f"faers_ascii_{quarter}.zip",
        )
        for quarter in QUARTERS
    ]
    for date, version in SNAPSHOTS.items():
        if date == "20240925" and not args.historical_edit:
            continue
        filename = f"onsides_v{version}_{date}.tar.gz"
        jobs.insert(
            0,
            (
                f"{ONSIDES}/v{version}-{date}/{filename}?download=1",
                args.data / "onsides" / filename,
            ),
        )
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(download, *job) for job in jobs]
        for entry in pending:
            entry.result()


if __name__ == "__main__":
    main()
