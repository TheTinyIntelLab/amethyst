"""Command-line entry point for Amethyst.

Core commands (numpy + scipy only): presets, explain, rank, verify --offline.
Commands that need an extra print "install amethyst[<extra>]" and exit 2 when it is missing (G17).
"""

import argparse
import importlib
import json
import sys
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np

from amethyst import __version__
from amethyst.paths import IS_CHECKOUT, ROOT
from amethyst.presets import PRESETS, TASK_PRESETS

EXTRAS = {
    "ogb": ("ogb", "torch"),
    "tdc": ("torch", "tdc", "rdkit", "sklearn", "pandas", "requests"),
    "signal": ("sklearn", "pandas", "pyarrow"),
    "legacy": ("torch", "pandas", "sklearn", "statsmodels"),
}


def missing_extra(extra):
    """Return an error string when a module of `extra` cannot be imported, else None."""
    for module in EXTRAS[extra]:
        try:
            importlib.import_module(module)
        except ImportError as error:
            return f"this command needs the [{extra}] extra ({module}: {error}). Install it with: pip install amethyst[{extra}]"
    return None


def _npz_array(archive, key):
    array = np.asarray(archive[key])
    if array.dtype.kind not in "biuf":
        raise ValueError(f"`{key}` must be numeric, got dtype {array.dtype}")
    return array


def _npz_count(archive, key):
    """A node count stored as a scalar or, in legacy archives, a singleton array such as [N] or [[N]]."""
    from amethyst.graph import _as_int

    array = _npz_array(archive, key)
    if array.size != 1:
        raise ValueError(f"`{key}` must hold one count, got shape {array.shape}")
    count = _as_int(array.item(), f"`{key}`")
    if count < 0:
        raise ValueError(f"`{key}` must be non-negative, got {count}")
    return count


def _load_npz(path, num_nodes, num_right):
    """(edges, num_nodes, num_right); counts already given take precedence over the archive's. A malformed archive
    raises ValueError."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("not an .npz archive")
        with archive:
            if "edges" not in archive:
                raise ValueError("the archive has no `edges` array")
            edges = _npz_array(archive, "edges")
            key = "NG" if "NG" in archive else "N"
            if num_nodes is None and key in archive:
                num_nodes = _npz_count(archive, key)
            if num_right is None and "ND" in archive:
                num_right = _npz_count(archive, "ND")
    except (ValueError, EOFError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error) as error:  # OSError: bad offsets
        raise ValueError(f"{path}: {error}") from None
    return edges, num_nodes, num_right


def load_graph(path, kind, num_nodes=None, num_right=None):
    """Edges from .npz (`edges`, plus N / NG,ND when present) or a headerless 2-column int text file (csv/tsv/space).

    A file that cannot be read, a malformed archive, a text file with any other number of columns, or a non-integer field,
    raises ValueError."""
    from amethyst.graph import Graph

    path = Path(path)
    if path.suffix == ".npz":
        edges, num_nodes, num_right = _load_npz(path, num_nodes, num_right)
    else:
        delimiter = "," if path.suffix == ".csv" else None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)  # numpy < 2 would read 1.5 as 1
                edges = np.loadtxt(path, dtype=np.int64, delimiter=delimiter, ndmin=2)
        except OSError as error:  # missing file, directory, permissions, bad compressed stream
            raise ValueError(f"{path}: {error}") from None
        except (ValueError, DeprecationWarning) as error:
            reason = str(error).split("; use `usecols`")[0]
            raise ValueError(f"{path}: expected two integer columns (head, tail) and no header: {reason}") from None
        if not edges.size:  # loadtxt gives (0, 1) for a file without data rows
            edges = edges.reshape(0, 2)
        elif edges.shape[1] != 2:
            raise ValueError(f"{path}: expected two integer columns (head, tail), got {edges.shape[1]}")
    if kind == "bi":
        return Graph.from_edges(edges, num_nodes, kind="bi", num_right=num_right)
    return Graph.from_edges(edges, num_nodes)


def parser():
    p = argparse.ArgumentParser(prog="amethyst", description="Analogy link prediction and benchmark verification")
    p.add_argument("--version", action="version", version=f"amethyst {__version__}")
    commands = p.add_subparsers(dest="command", required=True)

    commands.add_parser("presets", help="list the frozen presets (q, k, sim, eps, dtype, self_in_knn, sym)")

    for name, help_text in (("explain", "decompose one score into per-analogue contributions"),
                            ("rank", "top-k candidate tails for one head")):
        c = commands.add_parser(name, help=help_text)
        c.add_argument("--edges", type=Path, required=True, help=".npz with `edges`, or a headerless 2-column text file")
        c.add_argument("--kind", choices=("uni", "bi"), default="uni")
        c.add_argument("--num-nodes", type=int)
        c.add_argument("--num-right", type=int)
        c.add_argument("--preset", default="default", choices=sorted(PRESETS))
        c.add_argument("--head", type=int, required=True)
        if name == "explain":
            c.add_argument("--tail", type=int, required=True)
            c.add_argument("--top", type=int, default=10, help="supporting terms to show (0 or more)")
        else:
            c.add_argument("-k", type=int, default=20, help="candidates to return (0 or more)")
        c.add_argument("--json", action="store_true")

    verify = commands.add_parser("verify", help="offline checks, legacy records, or the live acceptance rerun",
                                 description="Checks a source checkout. Without --offline or --rerun: the offline checks, "
                                             "then the legacy records if present. Exit 1: a strict FAIL; 2: a requested "
                                             "check did not run.")
    mode = verify.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="preregistration digests + golden DDI arrays only")
    mode.add_argument("--rerun", action="store_true", help="recompute the §4 acceptance table from local data")
    verify.add_argument("--stages", nargs="+", help="with --rerun: acceptance stages to run (default: all, in spec order)")
    verify.add_argument("--data", type=Path, default=None, help="with --rerun: data cache (default $AMETHYST_DATA or ./data)")
    verify.add_argument("--no-timing", action="store_true", help="with --rerun: skip timing")

    ddi = commands.add_parser("ddi", aliases=["amethyst-ddi"], help="score the official ogbl-ddi split [ogb]")
    ddi.add_argument("--data", type=Path, default=None)
    ddi.add_argument("--preset", default="amethyst-ddi", choices=sorted(PRESETS))
    ddi.add_argument("--split", choices=("valid", "test"), default="valid")

    molecular = commands.add_parser("tdc", aliases=["amethyst-admet", "amethyst-tox"],
                                    help="run a frozen TDC recipe [tdc]")
    molecular.add_argument("--task", default="all")
    molecular.add_argument("--split", choices=("valid", "test"), default="valid")
    molecular.add_argument("--data", type=Path, default=Path("data/tdc"))
    molecular.add_argument("--extended-herg", action="store_true")
    molecular.add_argument("--threads", type=int, default=2)

    edit = commands.add_parser("edit-response", help="legacy: replay CONF-EDIT2 [legacy]")
    edit.add_argument("--data", type=Path, default=Path("data/faers"))
    edit.add_argument("--all-rules", action="store_true", help="include the replace and revise controls")
    edit.add_argument("--threads", type=int, default=8)
    signal = commands.add_parser("amethyst-signal", help="run the FAERS as-of acceptance checks [signal]")
    signal.add_argument("--data", type=Path, default=None, help="data cache containing faers/asof/")
    signal = commands.add_parser("faers", help="legacy: replay CONF-ANA3 [legacy]")
    signal.add_argument("--split", choices=("all", "kir3", "kir4"), default="kir4")
    signal.add_argument("--data", type=Path, default=Path("data/faers"))
    signal.add_argument("--kb", type=Path, default=Path("data/realkb.json"))
    signal.add_argument("--threads", type=int, default=4)
    prevalence = commands.add_parser("prevalence", help="legacy: FAERS prevalence sweep [legacy]")
    prevalence.add_argument("--data", type=Path, default=Path("data/faers"))
    prevalence.add_argument("--kb", type=Path, default=Path("data/realkb.json"))
    prevalence.add_argument("--threads", type=int, default=4)
    from amethyst.bench import add_arguments

    bench_help = "measure accuracy, latency, memory and scaling, and run the installed-package smoke test [bench]"
    add_arguments(commands.add_parser("bench", help=bench_help))
    collab = commands.add_parser("collab", help="ogbl-collab validation-only negative (D1) [ogb]")
    collab.add_argument("--data", type=Path, default=Path("data/ogbl-collab.zip"))
    return p


NEEDS = {"ddi": "ogb", "amethyst-ddi": "ogb", "collab": "ogb", "tdc": "tdc", "amethyst-admet": "tdc",
         "amethyst-tox": "tdc", "edit-response": "legacy", "faers": "legacy", "amethyst-signal": "signal",
         "prevalence": "legacy"}


def check_preregistrations(p):
    from amethyst.prereg import verify_preregistrations

    try:
        checks = verify_preregistrations(ROOT)
    except (FileNotFoundError, ValueError) as error:
        p.error(str(error))
    failed = [path for path, passed in checks.items() if not passed]
    if failed:
        p.error("preregistration checksum mismatch: " + ", ".join(failed))


def cmd_presets():
    print("LinkPredictor presets")
    for preset in PRESETS.values():
        print("  " + preset.describe())
    print("Task presets (not LinkPredictor presets):")
    for task in TASK_PRESETS.values():
        print(f"  {task.id:20} -> {task.entry_point}: {task.task}")
    return 0


def cmd_explain_rank(args):
    from amethyst.predictor import LinkPredictor

    lp = LinkPredictor(load_graph(args.edges, args.kind, args.num_nodes, args.num_right), args.preset)
    mem = lp.memory_bytes()
    if args.command == "rank":
        ranked = lp.rank(args.head, k=args.k)
        if args.json:
            print(json.dumps({"head": args.head, "ranked": ranked}))
        else:
            for i, s in ranked:
                print(f"{i}\t{s:.9g}")
        return 0
    e = lp.explain(args.head, args.tail, top=args.top)
    if args.json:
        print(json.dumps({"head": e.head, "tail": e.tail, "preset": e.preset, "score": e.score,
                          "sum_of_terms": e.total(), "terms": [t.__dict__ for t in e.terms],
                          "silent_analogues": len(e.considered_but_silent), "evidence": e.evidence}, default=float))
        return 0
    print(f"score({e.head}, {e.tail}) = {e.score:.9g}   preset {e.preset} ({e.dtype}), params 0, "
          f"inference memory {mem['total'] / 2**20:.2f} MiB")
    print(f"{'dir':5} {'analogue':>8} {'similarity':>11} {'weight':>11} {'edge':>4} {'contribution':>13}")
    for t in e.terms:
        print(f"{t.direction:5} {t.analogue:>8} {t.similarity:>11.6f} {t.weight:>11.4g} {t.has_edge:>4} "
              f"{t.contribution:>13.6g}" + ("  (self)" if t.is_self else ""))
    print(f"{len(e.considered_but_silent)} analogue(s) in the kNN set have no edge to the target (contribute 0)")
    for label, ev in e.evidence.items():
        print(f"{label}: raw positive weight {ev['w_plus']:.6g}  raw weight {ev['w_raw']:.6g}  "
              f"raw frequency {ev['f_raw']:.6g}  confidence {ev['c']:.6g}")
        print(f"{' ' * len(label)}  pooling denominator {ev['den']:.6g}  "
              f"pooled vote (positive weight / denominator) {ev['f']:.6g}")
    return 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # reports contain non-ASCII (Δ, ≤); Windows consoles default to cp1252
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            stream.reconfigure(errors="replace")
    p = parser()
    args = p.parse_args(argv)
    extra = NEEDS.get(args.command)
    if extra:
        problem = missing_extra(extra)
        if problem:
            print(problem, file=sys.stderr)
            return 2
    if getattr(args, "split", None) == "test" or args.command in ("edit-response", "faers", "amethyst-signal"):
        check_preregistrations(p)
    if args.command == "presets":
        return cmd_presets()
    if args.command in ("explain", "rank"):
        try:
            return cmd_explain_rank(args)
        except ValueError as error:
            p.error(str(error))
    if args.command == "bench":
        from amethyst.bench import main as bench

        return bench(args)
    if args.command == "verify":
        if args.rerun and not IS_CHECKOUT:
            p.error("--rerun writes its report into the repository; run it from a source checkout")
        from amethyst.verify import verify

        try:
            return verify(args, ROOT)
        except (FileNotFoundError, ValueError) as error:
            p.error(str(error))
    if args.command in ("ddi", "amethyst-ddi"):
        from amethyst.tasks import ddi

        try:
            print(json.dumps(ddi.evaluate(args.data, split=args.split, preset=args.preset), indent=2))
        except (FileNotFoundError, ValueError) as error:
            p.error(str(error))
        return 0
    if args.command == "edit-response":
        from amethyst.tasks import edit_response

        rules = ("hybrid", "replace", "revise") if args.all_rules else ("hybrid",)
        print(json.dumps(edit_response.evaluate(args.data, rules=rules, threads=args.threads), indent=2))
        return 0
    if args.command == "amethyst-signal":
        from amethyst.acceptance import Context, exit_code, report, run_signal

        rows = run_signal(Context(args.data))
        print(report(rows, title="FAERS as-of acceptance"))
        return 2 if all(row.verdict == "NOT RUN" for row in rows) else exit_code(rows)
    if args.command == "faers":
        from amethyst.tasks import faers

        splits = ("kir3", "kir4") if args.split == "all" else (args.split,)
        print(json.dumps(faers.evaluate(args.data, args.kb, splits=splits, threads=args.threads), indent=2))
        return 0
    if args.command == "prevalence":
        from amethyst.tasks import prevalence

        print(json.dumps(prevalence.evaluate(args.data, args.kb, threads=args.threads), indent=2))
        return 0
    if args.command == "collab":
        from amethyst.tasks import collab

        print(json.dumps(collab.evaluate(args.data), indent=2))
        return 0
    if args.command in ("tdc", "amethyst-admet", "amethyst-tox"):
        from amethyst.tasks import tdc
        from amethyst.tasks.tdc_recipes import RECIPES

        scope = tdc.TOX_TASKS if args.command == "amethyst-tox" else tuple(RECIPES)
        tasks = scope if args.task == "all" else (args.task,)
        if not set(tasks) <= set(scope):
            p.error(f"{args.command} supports {', '.join(scope)}")
        results = []
        for row in tdc.evaluate(args.data, tasks, split=args.split, extended_herg=args.extended_herg,
                                threads=args.threads):
            results.append(row)
            print(json.dumps(row), flush=True)
        if args.split == "test" and len(tasks) == len(RECIPES):
            mean_better, holm_wins = tdc.historical_counts(results)
            print(json.dumps({"conf_tdc2_mean_better": mean_better, "conf_tdc2_holm_wins": holm_wins}))
        return 0
    p.error(f"unknown command {args.command}")
