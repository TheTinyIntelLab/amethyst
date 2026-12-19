"""The smoke test behind `amethyst bench --suite install`: does the installed package work from outside its source tree?

It runs the installed package and its `amethyst` console script in fresh processes, from an empty directory, without
PYTHONPATH, on a five-edge graph of integer node IDs. It creates no environment, runs no installer, reads no dataset and
opens no network connection, so it checks the install you already have, not whether a clean install would succeed.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PACKAGE = Path(__file__).resolve().with_name("__init__.py")  # the copy that is running the benchmark
OPTIONAL = ("torch", "pandas", "sklearn", "rdkit")
EDGES = "0 1\n0 2\n1 2\n1 3\n2 4\n"
TIMEOUT = 120

PROBE = f"""
import json, sys
from importlib import metadata

try:
    dist = metadata.distribution("amethyst")
except metadata.PackageNotFoundError:
    print(json.dumps({{"installed": False}}))
    raise SystemExit
import amethyst
import amethyst.cli

script = next((str(dist.locate_file(f)) for f in dist.files or () if f.name in ("amethyst", "amethyst.exe")
               and f.parent.name.lower() in ("bin", "scripts")), None)
print(json.dumps({{"installed": True, "package": amethyst.__file__, "script": script,
                  "optional": [m for m in {OPTIONAL!r} if m in sys.modules]}}))
"""


class Unavailable(Exception):
    """The smoke test cannot run here; the message says what is missing."""


def _execute(args, cwd):
    """(exit code or None, stdout, stderr) of one process that can only import what is installed."""
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        done = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, "", str(error)
    return done.returncode, done.stdout, done.stderr


def _version(out):
    return None if out.startswith("amethyst ") else "did not print the version"


def _ranked(out):
    ranked = json.loads(out)["ranked"]
    return None if ranked and all(math.isfinite(score) for _, score in ranked) else "ranked no candidate with a finite score"


def _explained(out):
    got = json.loads(out)
    close = math.isclose(got["score"], got["sum_of_terms"], rel_tol=1e-5, abs_tol=1e-6)
    return None if close else f"score {got['score']} is not the sum of its terms {got['sum_of_terms']}"


def run(log=print):
    """Run the steps and return one record per step. Raises Unavailable if the running copy is not an installed one."""
    steps = []

    def record(step, command, code, begin, problem):
        steps.append({"step": step, "command": command, "exit": code, "expected": 0,
                      "status": "FAIL" if problem else "PASS", "seconds": time.perf_counter() - begin, "note": problem or ""})
        log(f"  {steps[-1]['status']} {step}" + (f": {problem}" if problem else ""))
        return not problem

    def failure(code, err):
        return None if code == 0 else f"exit {code}: {(err.strip().splitlines() or ['no output'])[-1]}"

    with tempfile.TemporaryDirectory() as empty:
        begin = time.perf_counter()
        code, out, err = _execute([sys.executable, "-c", PROBE], empty)
        probe = None if code != 0 else json.loads(out.strip().splitlines()[-1])
        if probe and not probe["installed"]:
            raise Unavailable("amethyst is not installed in this Python environment; run `python -m pip install .` "
                              "(or `-e .` in a checkout) first")
        if probe and not (PACKAGE.is_file() and os.path.samefile(probe["package"], PACKAGE)):
            raise Unavailable(f"this run uses {PACKAGE.parent}, but the installed package is {Path(probe['package']).parent}; "
                              "install the copy you want to test and run its `amethyst` command")
        if not record("import the installed package", "import amethyst, amethyst.cli", code, begin, failure(code, err)):
            return steps
        loaded = ", ".join(probe["optional"])
        record("core import loads no optional dependency", "import amethyst, amethyst.cli", code, begin,
               f"loaded {loaded}" if loaded else None)

        (Path(empty) / "edges.txt").write_text(EDGES, encoding="utf-8", newline="\n")
        graph = ["--edges", "edges.txt", "--head", "0", "--json"]
        for args, check in ((["--version"], _version), (["presets"], None), (["rank", *graph, "-k", "3"], _ranked),
                            (["explain", *graph, "--tail", "3"], _explained)):
            command = " ".join(["amethyst", *args])
            begin = time.perf_counter()
            if probe["script"] is None:
                code, out, problem = None, "", "no `amethyst` console script is recorded for this install"
            else:
                code, out, err = _execute([probe["script"], *args], empty)
                problem = failure(code, err)
            if not problem and check:
                try:
                    problem = check(out)
                except (ValueError, KeyError, TypeError) as error:
                    problem = f"unreadable output: {error!r}"
            record(f"amethyst {args[0]}", command, code, begin, problem)
    return steps
