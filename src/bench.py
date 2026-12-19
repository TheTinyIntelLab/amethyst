"""`amethyst bench`: accuracy, latency, memory, scaling and clean-install benchmarks in one run.

Every timing runs in its own child process with the thread variables set before NumPy loads (`amethyst.bench_cells`).
Scores come from the code the acceptance stages call; nothing here scores a link by itself. One run writes
environment.json, results.json, results.csv, summary.md and log.txt.
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from amethyst import __version__, acceptance, baselines
from amethyst.bench_cells import FIXTURE_FILE, FIXTURES, MARK, joint_bootstrap, offline_rows
from amethyst.efficiency import MIN_QUERIES
from amethyst.paths import IS_CHECKOUT, ROOT
from amethyst.presets import PRESETS

SUITES = ("accuracy", "latency", "memory", "scaling", "install")
TIERS = ("offline", "data", "full")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
BUSY_PERCENT = 10      # a machine busier than this before a timing run marks the run noisy
UNSTABLE_CV = 0.05     # repeats that vary more than this are flagged
WARMUP = 50
BASELINES = baselines.NAMES

# case -> (tier, presets). Every case also runs AA, RA and CN.
GRAPH_CASES = {
    "fixture-huri400": ("offline", ("default", "amethyst-ddi")),
    "fixture-mirtar250": ("offline", ("default", "bipartite-auroc", "bipartite-topk")),
    "fixture-typed": ("offline", ("typed-kg",)),
    "ogbl-ddi": ("data", ("amethyst-ddi", "default")),
    "huri": ("data", ("default",)),
    "twosides": ("data", ("default",)),
    "disgenet": ("data", ("default", "bipartite-auroc", "bipartite-topk")),
    "mirtar": ("data", ("default", "bipartite-auroc", "bipartite-topk")),
    "drugbank": ("data", ("default",)),
    "ogbl-biokg": ("data", ("typed-kg",)),
    "ogbl-collab": ("data", ("default",)),
}
TDC_CASES = {"tdc-herg": "herg", "tdc-cyp3a4_veith": "cyp3a4_veith"}
TDC_METHODS = ("ANA_q8", "ENS_rev4fp_q8", "MULTI_avg4_q8", "TINY4_ana_lwr_mapl_desc")
STAGE_TIER = {**dict.fromkeys(("ddi", "graphs", "biokg-slice", "biokg-full", "biokg-valid", "stab", "incremental",
                               "legacy", "biokg-legacy"), "data"),
              **dict.fromkeys(("tdc", "d1", "d2", "d3", "d4", "d5", "signal"), "full")}
STAGE_THREADS = {"tdc": 2, "signal": 8}  # the TDC locks were made with 2 threads; every other stage uses 1
REAL_SCALING = ("ogbl-ddi", "huri", "twosides")
LARGE_SCALING = "ogbl-collab"                           # one point: the largest graph, whole
FRACTIONS = (0.10, 0.25, 0.50, 1.0)
CHUNG_LU_N = (1000, 2000, 4000, 8000, 16000, 32000)     # at mean degree 10
CHUNG_LU_DEGREE = (5, 10, 20, 50, 100, 300)             # at 4,000 nodes
SCALING_METHODS = ("default", *BASELINES)
FIELDS = ("suite", "case", "method", "metric", "value", "low", "high", "unit", "threads", "expected", "diff", "tolerance",
          "verdict", "amended", "noisy", "source", "note")
LATENCY_METRICS = ("median_ms", "p95_ms", "p99_ms", "mean_ms", "min_ms", "cold_ms")


def included(tier, wanted):
    return TIERS.index(tier) <= TIERS.index(wanted)


# ---------------------------------------------------------------------------------------------- environment
def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _command(*args):
    try:
        done = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def busy_percent(seconds):
    """Total CPU use over `seconds`, or None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    return float(psutil.cpu_percent(interval=seconds))


def environment():
    versions = {}
    for name in ("numpy", "scipy", "torch", "scikit-learn", "pandas", "pyarrow", "rdkit", "ogb", "PyTDC", "psutil"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import psutil

        ram = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        ram = None
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except (KeyError, TypeError):
        blas = None
    status = _command("git", "status", "--porcelain") if IS_CHECKOUT else None
    return {"amethyst": __version__, "cpu": cpu_name(), "logical_cores": os.cpu_count(), "ram_gib": ram,
            "os": platform.platform(), "python": platform.python_version(), "packages": versions, "blas": blas,
            "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
            "power_plan": _command("powercfg", "/getactivescheme") if sys.platform == "win32" else None,
            "git_commit": _command("git", "rev-parse", "HEAD") if IS_CHECKOUT else None,
            "git_dirty": None if status is None else bool(status)}


# ---------------------------------------------------------------------------------------------- the run
class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out or Path("benchmarks/results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = str(Path(args.data or os.environ.get("AMETHYST_DATA", "data")).resolve())
        self.rows, self.cells, self.fits, self.offline, self.acceptance_rows, self.steps = [], [], [], [], [], []
        self.graphs, self.errors, self.loads, self.scratch = {}, [], {}, None
        self.log_file = (self.out / "log.txt").open("w", encoding="utf-8", newline="\n")
        self.threads = args.threads
        self.repeats = 1 if args.quick else args.repeats

    def log(self, text):
        line = f"{datetime.now(timezone.utc):%H:%M:%S} {text}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def add(self, suite, case, method, metric, value, unit="", low=None, high=None, threads=None, expected=None,
            tolerance=None, verdict="", amended="", source="", note=""):
        diff = None if value is None or expected is None else abs(value - expected)
        self.rows.append(dict(zip(FIELDS, (suite, case, method, metric, value, low, high, unit, threads, expected, diff,
                                           tolerance, verdict, amended, None, source, note))))

    def child(self, spec, threads=1):
        """Run one cell in a fresh process. Returns its result, or None after logging why it failed."""
        env = {**os.environ, **dict.fromkeys(THREAD_VARIABLES, str(threads)), "PYTHONIOENCODING": "utf-8"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH")]))
        pin = self.args.pin if threads == 1 and spec["cell"] in ("graph", "tdc", "signal") else None
        full = {"data": self.data, "seed": self.args.seed, "queries": MIN_QUERIES, "warmup": WARMUP, "threads": threads,
                "pin": pin, **spec}
        done = subprocess.run([sys.executable, "-m", "amethyst.bench_cells", json.dumps(full)], env=env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        got = None
        for line in done.stdout.splitlines():
            if line.startswith(MARK):
                got = json.loads(line[len(MARK):])
            else:
                self.log("    " + line)
        if got is not None and done.returncode == 0:
            return got
        reason = (done.stderr.strip().splitlines() or ["no output"])[-1]
        label = {k: v for k, v in spec.items() if k in ("cell", "case", "method", "stage", "task", "n", "degree", "fraction")}
        self.log(f"  FAILED {label}: exit {done.returncode}: {reason}")
        self.errors.append({"cell": label, "exit": done.returncode, "reason": reason})
        return None

    def check_idle(self, suite):
        """Sample the CPU load before or after a suite; `noisy` reads the samples."""
        busy = busy_percent(1 if self.args.quick else 10)
        self.loads.setdefault(suite, []).append(busy)
        self.log("idle check: psutil missing, cannot tell" if busy is None else f"idle check: CPU {busy:.1f}% busy")

    def noisy(self, suite):
        """True if something else used the CPU before or after the suite's timings, None if that is unknown."""
        loads = self.loads.get(suite, [])
        return None if not loads or None in loads else max(loads) > BUSY_PERCENT

    def graph_file(self, case):
        """Extract the graph once, so timing processes load only arrays (and their peak memory is the method's own)."""
        if case not in self.graphs:
            path = str(Path(self.scratch) / f"{case}.npz")
            self.graphs[case] = path if self.child({"cell": "prepare", "case": case, "file": path}) else None
        return self.graphs[case]

    # -------------------------------------------------------------------------------------- accuracy
    def accuracy(self):
        self.log("== accuracy")
        self.check_idle("accuracy")
        stages = self.out / "stages"
        golden = acceptance.run_golden(acceptance.Context(log=lambda *_: None, timing=False))
        acceptance.save_stage(stages, "golden", golden, [], 0.0)
        self.offline = offline_rows(self.args.quick)
        for r in (*self.offline, *golden):
            self.add_acceptance(r)
        self.acceptance_rows += golden
        if self.args.tier == "offline":
            scores = {name: [np.load(acceptance.GOLDEN / f"{stem}{part}.npy", allow_pickle=False) for part in ("pos", "neg")]
                      for name, stem in (("amethyst-ddi", "t28u_ddi_cosmix_a65_q10_k20_test"),
                                         ("legacy-ddi-jac8k20", "t21u_ddi_NEW_jac8k20_test"))}
            reps = 100 if self.args.quick else 1000
            self.add_joint({"reps": reps, "hits": joint_bootstrap(scores, self.args.seed, reps)}, "golden arrays")
        else:
            got = self.child({"cell": "joint"})
            if got:
                self.add_joint(got, "live scores")
        for stage in acceptance.ORDER:
            if stage not in STAGE_TIER or not included(STAGE_TIER[stage], self.args.tier):
                continue
            begin = time.perf_counter()
            got = self.child({"cell": "stage", "stage": stage, "out": str(stages)}, STAGE_THREADS.get(stage, 1))
            rows = [acceptance.Row(**r) for r in got["rows"]] if got else [
                acceptance.Row(item, "", "-", None, note="the stage crashed; see log.txt") for item in acceptance.STAGES[stage][0]]
            self.errors += [{"cell": {"cell": "stage", "stage": stage}, "exit": 0, "reason": note}
                            for note in (acceptance.crashed(rows) if got else [])]
            counts = {k: v for k, v in acceptance.totals(rows).items() if v}
            self.log(f"  {stage}: {counts} in {time.perf_counter() - begin:.0f} s")
            for r in rows:
                self.add_acceptance(r)
            self.acceptance_rows += rows

    def add_acceptance(self, r):
        self.add("accuracy", r.id, r.dataset, r.metric, r.got, expected=r.expected, tolerance=r.tol, verdict=r.verdict,
                 amended=acceptance.amended(r), source=r.source if r.id == "offline" else f"acceptance {r.id}", note=r.note)

    def add_joint(self, got, how):
        source = f"amethyst.bench_cells.joint_bootstrap, {got['reps']} draws, {how}"
        first = next(iter(got["hits"]))
        for name, e in got["hits"].items():
            self.add("accuracy", "ogbl-ddi", name, "Hits@20 joint bootstrap", e["value"], low=e["ci"][0], high=e["ci"][1],
                     verdict="INFO", source=source)
            if "first_minus_this" in e:
                d = e["first_minus_this"]
                self.add("accuracy", "ogbl-ddi", name, f"{first} minus this, joint bootstrap mean", d["mean"], low=d["ci"][0],
                         high=d["ci"][1], verdict="INFO", source=source)
                self.add("accuracy", "ogbl-ddi", name, f"{first} minus this, official negatives only", d["value"],
                         verdict="INFO", source=source, note="conditional on the fixed negatives; not evidence of a gain")

    # -------------------------------------------------------------------------------------- latency and memory
    def graph_methods(self):
        wanted = self.args.presets.split(",") if self.args.presets else None
        for case, (tier, presets) in GRAPH_CASES.items():
            if self.args.quick:
                wants = case == "fixture-huri400"
            elif tier == "offline":  # the fixtures are for machines without data
                wants = self.args.tier == "offline"
            else:
                wants = included(tier, self.args.tier)
            if wants:
                yield case, [p for p in presets if not wanted or p in wanted]

    def latency_memory(self, suites):
        self.log("== " + " and ".join(suites))
        self.check_idle("latency")
        for case, presets in self.graph_methods():
            if not self.graph_file(case):
                for method in (*presets, *BASELINES):
                    self.add("latency", case, method, "median_ms", None, verdict="NOT RUN", note=self.errors[-1]["reason"])
                continue
            for threads in self.threads:
                medians = {}
                for method in (*presets, *BASELINES):
                    runs = self.repeat({"cell": "graph", "case": case, "file": self.graphs[case], "method": method}, threads)
                    self.report_cell(suites, case, method, threads, runs, medians)
                for method, median in medians.items():
                    if "latency" in suites and "AA" in medians:
                        self.add("latency", self.label(case, threads), method, "time / AA", median / medians["AA"], "x",
                                 threads=threads, source="median_ms / AA median_ms")
        if included("full", self.args.tier) and not self.args.quick:
            for threads in self.threads:
                for case, task in TDC_CASES.items():
                    for method in TDC_METHODS:
                        runs = self.repeat({"cell": "tdc", "case": case, "task": task, "method": method}, threads)
                        self.report_cell(suites, case, method, threads, runs, {})
                runs = self.repeat({"cell": "signal", "case": "signal", "method": "GBM"}, threads)
                self.report_cell(suites, "signal", "GBM", threads, runs, {})
        self.check_idle("latency")

    @staticmethod
    def label(case, threads):
        return case if threads == 1 else f"{case} ({threads} threads)"

    def repeat(self, spec, threads):
        runs = [r for r in (self.child(spec, threads) for _ in range(self.repeats)) if r]
        for r in runs:
            self.cells.append({**{k: v for k, v in spec.items() if k != "file"}, "threads": threads, **r})
        return runs

    def report_cell(self, suites, case, method, threads, runs, medians):
        name = self.label(case, threads)
        if not runs:
            self.add("latency", name, method, "median_ms", None, threads=threads, verdict="NOT RUN",
                     note=self.errors[-1]["reason"])
            return
        values = np.array([r["median_ms"] for r in runs])
        medians[method] = float(np.median(values))
        cv = float(values.std(ddof=1) / values.mean()) if len(values) > 1 else 0.0
        note = f"{len(runs)} process(es), CV {cv:.1%}" + ("; UNSTABLE" if cv > UNSTABLE_CV else "")
        if "latency" in suites:
            source = f"amethyst.bench_cells, {runs[0]['queries']} queries after {WARMUP} warm-up"

            def put(metric, got, unit, note=""):
                self.add("latency", name, method, metric, float(np.median(got)), unit, min(got), max(got), threads,
                         source=source, note=note)
            for metric in LATENCY_METRICS:
                put(metric, [r[metric] for r in runs], "ms", note if metric == "median_ms" else "")
            put("build_s", [r["build_s"] for r in runs], "s")
            if "after_features" in runs[0]:
                put("median_ms after features", [r["after_features"]["median_ms"] for r in runs], "ms")
            if "batch_us_per_row" in runs[0]:
                put("batch_us_per_row", [r["batch_us_per_row"] for r in runs], "µs")
        if "memory" in suites and threads == self.threads[0]:
            first = runs[0]
            for key, value in first["memory"].items():
                self.add("memory", name, method, f"memory {key}", value, "bytes", source="memory_bytes()")
            for key in ("params", "pickle_bytes", "train_molecules"):
                if key in first:
                    self.add("memory", name, method, key, first[key], source="amethyst.bench_cells")
            for key, value in first["process"].items():
                if value is not None:
                    self.add("memory", name, method, f"process {key}", max(r["process"][key] for r in runs), "bytes",
                             source="resident bytes, psutil")
        self.log(f"  {name} {method}: median {medians[method]:.3f} ms, build {runs[0]['build_s']:.2f} s, "
                 f"memory {runs[0]['memory']['total'] / 1e6:.2f} MB; {note}")

    # -------------------------------------------------------------------------------------- scaling
    def scaling(self):
        self.log("== scaling")
        self.check_idle("scaling")
        curves = {}
        if included("data", self.args.tier) and not self.args.quick:
            for case in (*REAL_SCALING, LARGE_SCALING):
                if not self.graph_file(case):
                    self.add("scaling", case, "", "median_ms", None, verdict="NOT RUN", note=self.errors[-1]["reason"])
                elif case == LARGE_SCALING:
                    curves[f"{case}, whole", "nodes"] = [{"file": self.graphs[case], "label": f"{case} 100%"}]
                else:
                    curves[f"{case} by nodes", "nodes"] = [
                        {"file": self.graphs[case], "fraction": f, "label": f"{case} {f:.0%}"} for f in FRACTIONS]
        curves["Chung-Lu by nodes, mean degree 10", "nodes"] = [
            {"n": n, "degree": 10, "label": f"Chung-Lu n={n} d=10"} for n in ((500, 1000, 2000) if self.args.quick else CHUNG_LU_N)]
        if not self.args.quick:
            curves["Chung-Lu by mean degree, 4,000 nodes", "mean_degree"] = [
                {"n": 4000, "degree": d, "label": f"Chung-Lu n=4000 d={d}"} for d in CHUNG_LU_DEGREE]
        done = {}  # (label, method) -> result, so a point on two curves is measured once
        for (curve, x), cells in curves.items():
            for method in SCALING_METHODS:
                points = []
                for cell in cells:
                    key = cell["label"], method
                    if key not in done:
                        done[key] = self.child({"cell": "graph", "method": method, **cell})
                        if done[key]:
                            self.report_point(cell["label"], method, done[key])
                    if done[key]:
                        points.append(done[key])
                self.fit_curve(curve, x, method, points)
            self.log(f"  {curve}: done")
        self.check_idle("scaling")

    def report_point(self, label, method, got):
        self.cells.append({"cell": "scaling", "label": label, "method": method, **got})
        for metric, value, unit in (("median_ms", got["median_ms"], "ms"), ("build_s", got["build_s"], "s"),
                                    ("memory total", got["memory"]["total"], "bytes")):
            self.add("scaling", label, method, metric, value, unit, threads=1, source="amethyst.bench_cells",
                     note=f"nodes {got['nodes']}, mean degree {got['mean_degree']:.1f}")

    def fit_curve(self, curve, x, method, points):
        for metric in ("median_ms", "build_s", "memory"):
            y = [p["memory"]["total"] if metric == "memory" else p[metric] for p in points]
            distinct = len({p[x] for p in points})
            if (metric == "build_s" and method in BASELINES) or distinct < 3 or min(y) <= 0:
                continue
            slope, low, high = fit_exponent([p[x] for p in points], y, self.args.seed)
            self.fits.append(dict(curve=curve, x=x, method=method, metric=metric, exponent=slope, low=low, high=high,
                                  points=len(y)))
            self.add("scaling", curve, method, f"exponent of {metric} in {x}", slope, "", low, high, 1,
                     source="log-log least squares, 95% bootstrap over the points")

    # -------------------------------------------------------------------------------------- install
    def install(self):
        self.log("== install")
        script = ROOT / "benchmarks" / "install_smoke.py"
        if not IS_CHECKOUT or not script.is_file():
            self.add("install", "all", "", "exit code", None, verdict="NOT RUN", note="needs a source checkout")
            return
        report = (self.out / "install.json").resolve()
        report.unlink(missing_ok=True)
        done = subprocess.run([sys.executable, str(script), "--json", str(report)], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        for line in done.stdout.splitlines():
            self.log("    " + line)
        if not report.is_file():
            self.errors.append({"cell": "install", "exit": done.returncode, "reason": done.stderr[-500:]})
            return
        self.steps = json.loads(report.read_text(encoding="utf-8"))
        for step in self.steps:
            self.add("install", step["step"], step["venv"], "exit code", step["exit"], expected=step["expected"],
                     verdict=step["status"], source="benchmarks/install_smoke.py", note=f"{step['seconds']:.0f} s")

    # -------------------------------------------------------------------------------------- output
    def finish(self, env, seconds):
        for r in self.rows:
            if r["suite"] in ("latency", "memory", "scaling"):
                r["noisy"] = self.noisy("latency" if r["suite"] == "memory" else r["suite"])
        failed = [r for r in self.rows if r["verdict"] == "FAIL" and r["amended"] in ("", "FAIL")]
        code = 1 if failed or self.errors else 0
        with (self.out / "results.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
        options = {k: getattr(self.args, k) for k in ("suite", "tier", "threads", "repeats", "seed", "presets", "pin", "quick")}
        payload = {"options": options, "seconds": seconds, "cpu_busy_percent": self.loads,
                   "noisy": {suite: self.noisy(suite) for suite in self.loads}, "errors": self.errors, "rows": self.rows,
                   "fits": self.fits, "cells": self.cells, "install": self.steps}
        for name, value in (("environment", env), ("results", payload)):
            (self.out / f"{name}.json").write_text(json.dumps(value, indent=1, default=str) + "\n", encoding="utf-8",
                                                   newline="\n")
        (self.out / "summary.md").write_text(summary(self, env), encoding="utf-8", newline="\n")
        self.log(f"wrote {self.out} in {seconds:.0f} s; exit {code}")
        self.log_file.close()
        return code


def fit_exponent(x, y, seed, reps=2000):
    """Slope of log y on log x and its 95% interval from resampling the points."""
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(np.unique(x)) < 2:
        raise ValueError("a slope needs at least two different sizes")
    slope = float(np.polyfit(x, y, 1)[0])
    rng, slopes = np.random.default_rng(seed), []
    while len(slopes) < reps:
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1:
            slopes.append(np.polyfit(x[i], y[i], 1)[0])
    low, high = np.quantile(slopes, (0.025, 0.975))
    return slope, float(low), float(high)


# ---------------------------------------------------------------------------------------------- summary.md
def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows), ""]


def _number(value, digits=3):
    return "–" if value is None else f"{value:,.{digits}f}"


def _accuracy_summary(run, rows):
    lines = ["## Accuracy", ""]
    if run.acceptance_rows:
        unique, body = acceptance.distinct(run.acceptance_rows), []
        for label, part in (("distinct measurements", unique), ("rows", run.acceptance_rows), ("offline checks", run.offline)):
            for column, verdict in (("Strict", lambda r: r.verdict), ("Amended", acceptance.amended)):
                body.append([f"{len(part)} {label}", column, *acceptance.totals(part, verdict).values()])
        lines += _table(["Acceptance", "Column", *acceptance.VERDICTS], body)
    families = {}
    for r in rows:
        families.setdefault(r["case"], []).append(r)
    for family, part in families.items():
        lines += [f"### {family}", ""]
        lines += _table(["what", "metric", "expected", "got", "abs diff", "tolerance", "verdict", "amended", "why not run"], [
            [r["method"], r["metric"], acceptance.fmt(r["expected"], 6),
             acceptance.fmt(r["value"], 6) + (f" [{r['low']:.4f}, {r['high']:.4f}]" if r["low"] is not None else ""),
             "–" if r["diff"] is None else f"{r['diff']:.1e}",
             acceptance.fmt(r["tolerance"], 6), r["verdict"], r["amended"] if r["amended"] != r["verdict"] else "",
             r["note"] if r["verdict"] == "NOT RUN" else ""]
            for r in part])
    return lines


def _cell_summary(suite, rows):
    if suite == "latency":
        title = "Latency: one full score row per query; one molecule or one FAERS row for TDC and Signal"
        metrics = (*LATENCY_METRICS, "time / AA", "build_s")
    else:
        title = "Memory, MB: what the scorer reads, and the whole process"
        metrics = ("params", "memory total", "memory adjacency", "memory knn_index", "memory row_sums", "memory names",
                   "process loaded", "process build_peak", "process query_peak", "process lifetime_peak")
    cells, body = {}, []
    for r in rows:
        cells.setdefault((r["case"], r["method"]), {})[r["metric"]] = r
    for (case, method), got in cells.items():
        values = []
        for metric in metrics:
            value = got.get(metric, {}).get("value")
            if suite == "memory" and metric != "params" and value is not None:
                value /= 1e6
            values.append(_number(value, 0 if metric == "params" else 2 if suite == "memory" or metric == "time / AA" else 3))
        body.append([case, method, *values, "; ".join(r["note"] for r in got.values() if r["note"])])
    return [f"## {title}", "", *_table(["case", "method", *metrics, "note"], body)]


def _scaling_summary(run, rows):
    lines = []
    if run.fits:
        lines += ["## Scaling: fitted exponents", "", "time or memory ∝ x^exponent, least squares on logs; 95% interval from "
                  "resampling the few points, so it is rough.", ""]
        lines += _table(["curve", "x", "method", "metric", "exponent", "95% interval", "points"],
                        [[f["curve"], f["x"], f["method"], f["metric"], f"{f['exponent']:.2f}",
                          f"[{f['low']:.2f}, {f['high']:.2f}]", f["points"]] for f in run.fits])
    points = {}
    for r in rows:
        if r["verdict"] == "NOT RUN":
            lines += [f"{r['case']}: NOT RUN, {r['note']}", ""]
        elif not r["metric"].startswith("exponent"):
            points.setdefault((r["case"], r["method"]), {"note": r["note"]})[r["metric"]] = r["value"]
    lines += ["### Points", "", *_table(["graph", "method", "median ms", "build s", "memory MB", ""], [
        [case, method, _number(p.get("median_ms")), _number(p.get("build_s")), _number(p["memory total"] / 1e6, 2), p["note"]]
        for (case, method), p in points.items()])]
    return lines


def summary(run, env):
    by = {}
    for r in run.rows:
        by.setdefault(r["suite"], []).append(r)
    lines = ["# Amethyst benchmark", "", f"Amethyst {env['amethyst']}, commit {(env['git_commit'] or 'unknown')[:10]}"
             f"{' (uncommitted changes)' if env['git_dirty'] else ''}. {env['cpu']}, {env['ram_gib']} GiB RAM, {env['os']}, "
             f"Python {env['python']}, NumPy {env['packages']['numpy']}, SciPy {env['packages']['scipy']}. "
             f"Tier {run.args.tier}, threads {', '.join(map(str, run.threads))}, {run.repeats} repeat(s). Generated; do not edit.", ""]
    for suite in ("latency", "scaling"):
        if run.noisy(suite):
            lines += [f"**Noisy {suite} suite: another program was using the CPU. Do not quote its times.**", ""]
        elif suite in run.loads and run.noisy(suite) is None:
            lines += [f"**Unknown load during the {suite} suite (psutil is not installed). Do not quote its times.**", ""]
    for error in run.errors:
        lines.append(f"- NOT RUN {error['cell']}: {error['reason']}")
    if run.errors:
        lines.append("")
    if "accuracy" in by:
        lines += _accuracy_summary(run, by["accuracy"])
    for suite in ("latency", "memory"):
        if suite in by:
            lines += _cell_summary(suite, by[suite])
    if "scaling" in by:
        lines += _scaling_summary(run, by["scaling"])
    if run.steps:
        lines += ["## Clean install", "", *_table(["step", "venv", "command", "exit", "expected", "status", "seconds"], [
            [s["step"], s["venv"], f"`{s['command']}`", s["exit"], s["expected"], s["status"], f"{s['seconds']:.0f}"]
            for s in run.steps])]
    elif "install" in by:
        lines += ["## Clean install", "", f"NOT RUN: {by['install'][0]['note']}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- command line
def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def positive_list(text):
    return [positive(t) for t in text.split(",")]


def add_arguments(p):
    p.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    p.add_argument("--tier", choices=TIERS, default="offline",
                   help="offline: shipped fixtures; data: downloaded graphs too; full: TDC and Signal too")
    p.add_argument("--threads", type=positive_list, default="1", help="comma-separated thread counts, each in its own process (default 1)")
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--presets", help="comma-separated presets to time (default: all that fit each graph)")
    p.add_argument("--out", type=Path, help="default benchmarks/results/<UTC time>/")
    p.add_argument("--data", type=Path, help="data cache (default $AMETHYST_DATA or ./data)")
    p.add_argument("--pin", type=int, help="pin one-thread timing processes to this CPU (useful on hybrid CPUs)")
    p.add_argument("--quick", action="store_true", help="one small graph, one repeat")
    return p


def main(args):
    unknown = set((args.presets or "").split(",")) - set(PRESETS) - {""}
    if unknown:
        print(f"unknown preset(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    suites = SUITES if args.suite == "all" else (args.suite,)
    if args.suite == "all" and args.tier == "offline":
        suites = SUITES[:-1]  # the install suite downloads packages, so the offline tier leaves it out
    if "accuracy" in suites:
        if not IS_CHECKOUT:
            print("The archived accuracy suite runs from the source checkout. Use --suite scaling for a data-free benchmark.",
                  file=sys.stderr)
            return 2
        inputs = [FIXTURES / f"{name}.npz" for name in FIXTURE_FILE.values()]
        inputs.extend(acceptance.GOLDEN / f"{stem}{part}.npy"
                      for stem in ("t21u_ddi_NEW_jac8k20_test", "t28u_ddi_cosmix_a65_q10_k20_test") for part in ("pos", "neg"))
        missing = [path.name for path in inputs if not path.is_file()]
        if missing:
            print(f"Archived accuracy inputs missing: {', '.join(missing)}. Set AMETHYST_REFERENCE_DATA to the handoff's "
                  "reference directory. Use --suite scaling without archives, or benchmarks/replay.py for official data.", file=sys.stderr)
            return 2
    begin = time.perf_counter()
    run, env = Run(args), environment()
    run.log(f"amethyst bench: suites {', '.join(suites)}; tier {args.tier}; out {run.out}")
    with tempfile.TemporaryDirectory() as run.scratch:
        if "accuracy" in suites:
            run.accuracy()
        measured = [s for s in ("latency", "memory") if s in suites]
        if measured:
            run.latency_memory(measured)
        if "scaling" in suites:
            run.scaling()
        if "install" in suites:
            run.install()
    return run.finish(env, time.perf_counter() - begin)
