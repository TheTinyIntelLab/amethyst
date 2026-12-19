"""Replay the recorded ogbl-collab test Hits@50 of the `default` preset from the official archive.

Every run computes new predictions from the split files. No saved score array or research checkout is read. The recorded
point scores, bootstrap intervals and paired comparisons are in benchmarks/references/collab_default.json.
The test year was used during development, so a match is a replication on a reused test set.

    python -m pip install -e ".[ogb]"
    python scripts/fetch_benchmarks.py collab
    python tools/replay_collab_default.py --out benchmarks/results/collab-default.json

Exit 0: every recorded value matched. Exit 1: a value differs. Exit 2: an input is missing or is not the recorded file.
"""

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import scipy

from amethyst import Graph, LinkPredictor, analogy, baselines

RECIPE = Path(__file__).resolve().parents[1] / "benchmarks" / "references" / "collab_default.json"
METHODS = ("default", "AA", "RA", "CN", "Jaccard", "degree")  # the order fixes which negatives the joint bootstrap tracks
TOLERANCE = 1e-12
ALPHA = 0.05


def check_members(archive, expected):
    """Hash the split files before they are unpickled."""
    with ZipFile(archive) as z:
        for split, digest in expected.items():
            found = [name for name in z.namelist() if name.endswith(f"/split/time/{split}.pt")]
            if len(found) != 1:
                raise ValueError(f"{archive}: expected one {split} split file, found {len(found)}")
            if hashlib.sha256(z.read(found[0])).hexdigest() != digest:
                raise ValueError(f"{archive}: the {split} split file differs from the recorded SHA-256")


def baseline_pairs(matrix, name, pairs, block=64):
    """AA, RA, CN, Jaccard or degree product for each pair of an undirected graph, with the package's kernels."""
    heads, tails = pairs.T
    degree = analogy.degrees(matrix)
    if name == "degree":
        return degree[heads].astype(float) * np.asarray(matrix.sum(0)).ravel()[tails]
    weights = baselines._column_weights(matrix, "CN" if name == "Jaccard" else name)
    order = heads.argsort(kind="stable")
    rows, starts = np.unique(heads[order], return_index=True)
    starts = np.r_[starts, len(heads)]
    out = np.empty(len(pairs), dtype=np.float32)
    for first in range(0, len(rows), block):
        local = rows[first:first + block]
        at = order[starts[first]:starts[first + len(local)]]
        kernel = baselines._kernel_rows(matrix, local, weights, zero_diag=True, symmetric=True)
        out[at] = np.asarray(kernel[np.searchsorted(local, heads[at]), tails[at]]).ravel()
    return analogy.jaccard(out, degree[heads], degree[tails], outer=False) if name == "Jaccard" else out


def hits(pos, neg, k):
    """1 where a positive scores strictly above the k-th highest negative."""
    return (pos > np.partition(neg, len(neg) - k)[len(neg) - k]).astype(float)


def bootstrap(scores, k, reps, seed):
    """(joint, fixed-negative) Hits@k draws per method, paired over methods. Positives and negatives use separate random
    streams. Only the 40k highest negatives of each method can move its threshold, so the rest share one multinomial cell."""
    positives, size = len(next(iter(scores.values()))[0]), len(next(iter(scores.values()))[1])
    rng, negative_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    keep = min(size, 40 * k)
    order = {}
    for method, (_, neg) in scores.items():
        part = np.argpartition(neg, size - keep)[size - keep:]
        order[method] = part[np.argsort(-neg[part], kind="stable")]
    tracked = np.unique(np.concatenate(list(order.values())))
    probability = np.r_[np.full(len(tracked), 1 / size), (size - len(tracked)) / size]
    position = {m: np.searchsorted(tracked, o) for m, o in order.items()}
    fixed_hits = {m: hits(pos, neg, k) for m, (pos, neg) in scores.items()}
    joint = {m: np.empty(reps) for m in scores}
    fixed = {m: np.empty(reps) for m in scores}
    for i in range(reps):
        counts = np.bincount(rng.integers(0, positives, positives), minlength=positives)
        drawn = negative_rng.multinomial(size, probability)
        for method, (pos, neg) in scores.items():
            cut = np.searchsorted(np.cumsum(drawn[position[method]]), k)
            if cut >= keep:  # needs fewer than k draws from the top 40k negatives
                raise RuntimeError(f"{method}: bootstrap draw {i} fell below the tracked negatives")
            joint[method][i] = counts[pos > neg[order[method][cut]]].sum() / positives
            fixed[method][i] = (counts * fixed_hits[method]).sum() / positives
    return joint, fixed


def interval(draws, level=1 - ALPHA):
    low, high = np.quantile(draws, ((1 - level) / 2, 1 - (1 - level) / 2))
    return [float(low), float(high)]


def compare(points, draws, positives, delta):
    """default minus each control: Holm over the controls, two-sided sign-tail p, Bonferroni percentile bounds."""
    controls = [m for m in draws if m != "default"]
    paired = {m: draws["default"] - draws[m] for m in controls}
    raw = {m: min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)) for m, d in paired.items()}
    adjusted, running = {}, 0.0
    for i, method in enumerate(sorted(raw, key=raw.get)):
        running = max(running, min(1.0, raw[method] * (len(raw) - i)))
        adjusted[method] = running
    out = {}
    for method, d in paired.items():
        diff = points["default"] - points[method]
        needed = math.ceil(positives * ((1.96 + 0.8416) * float(np.std(d)) / abs(diff)) ** 2) if diff else math.inf
        low, high = interval(d)
        holm_low, holm_high = interval(d, 1 - ALPHA / len(paired))
        verdict = "UNDERPOWERED" if positives < needed else "TIE"
        if adjusted[method] < ALPHA and holm_high < 0:
            verdict = "LOSS"
        elif adjusted[method] < ALPHA and holm_low > 0 and diff >= delta and positives >= needed:
            verdict = "WIN"
        out[method] = dict(diff=diff, low=low, high=high, holm_low=holm_low, holm_high=holm_high, p=float(raw[method]),
                           p_holm=float(adjusted[method]), verdict=verdict,
                           n_needed_80=needed if math.isfinite(needed) else None)
    return out


def differences(expected, got, path=""):
    """[(path, expected, got)] for every recorded leaf the run did not reproduce."""
    if isinstance(expected, dict):
        return [d for k, v in expected.items() for d in differences(v, got.get(k), f"{path}.{k}" if path else k)]
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return [(path, expected, got)]
        return [d for i, v in enumerate(expected) for d in differences(v, got[i], f"{path}[{i}]")]
    if isinstance(expected, float):
        same = isinstance(got, (int, float)) and abs(got - expected) <= TOLERANCE
    else:
        same = got == expected
    return [] if same else [(path, expected, got)]


def measure(archive, settings):
    from amethyst.tasks import collab  # needs torch to read the split files

    matrix, pos, neg = collab.read_graph(archive, split="test")
    graph = Graph.from_edges(np.column_stack(matrix.nonzero()), matrix.shape[0])
    pairs = np.concatenate((pos, neg))
    scores = {}
    for method in METHODS:
        print(f"scoring {method}", file=sys.stderr, flush=True)
        if method == "default":
            values = LinkPredictor(graph, settings["preset"]).score(pairs)
        else:
            values = baseline_pairs(graph.matrix(), method, pairs)
        scores[method] = values[:len(pos)], values[len(pos):]
    k = settings["k"]
    points = {m: float(hits(p, n, k).mean()) for m, (p, n) in scores.items()}
    print("bootstrap", file=sys.stderr, flush=True)
    joint, fixed = bootstrap(scores, k, settings["reps"], settings["seed"])
    return {
        "n_positive": len(pos),
        "n_negative": len(neg),
        "repeat_positive_edges": int((np.asarray(graph.matrix()[pos[:, 0], pos[:, 1]]).ravel() > 0).sum()),
        "hits50": points,
        "joint_ci95": {m: interval(d) for m, d in joint.items()},
        "fixed_negative_ci95": {m: interval(d) for m, d in fixed.items()},
        "default_minus": compare(points, joint, len(pos), settings["delta"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=Path("data/ogbl-collab.zip"), help="official collab.zip from OGB")
    parser.add_argument("--out", type=Path, required=True, help="new JSON file for this run")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    try:
        check_members(args.archive, recipe["dataset"]["member_sha256"])
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(f"{error}. `python scripts/fetch_benchmarks.py collab` downloads the official archive and replaces "
                     "data/ogbl-collab.zip")
    try:
        import torch
    except ImportError as error:
        parser.error(f'{error}. Install the extra with `python -m pip install -e ".[ogb]"`')

    measured = measure(args.archive, recipe["settings"])
    changed = differences(recipe["expected"], measured)
    report = {
        "label": recipe["label"],
        "kind": "fresh predictions from the official split files",
        "member_sha256": recipe["dataset"]["member_sha256"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "torch": torch.__version__, "platform": platform.platform(), "processor": platform.processor()},
        "measured": measured,
        "mismatches": [{"value": path, "expected": e, "got": g} for path, e, g in changed],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    for path, expected, got in changed:
        print(f"MISMATCH {path}: recorded {expected}, got {got}", file=sys.stderr)
    print(f"default test Hits@50 {measured['hits50']['default']!r}: {len(changed)} recorded values differ. {args.out}")
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
