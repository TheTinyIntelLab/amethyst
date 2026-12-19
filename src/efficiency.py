"""Size and latency accounting (ENGINEERING_SPEC §6).

Timing = `time.perf_counter_ns()` on a warm process, median and p95 over ≥ 200 random query heads with degree > 0,
one full score row per query. Set OMP/MKL/OPENBLAS_NUM_THREADS=1 before importing numpy for 1-thread numbers.
A timer that returns 0 (or a negative interval) raises instead of printing a meaningless number.
"""

import os
import time

import numpy as np

MIN_QUERIES = 200


class TimerError(RuntimeError):
    pass


def thread_env():
    return {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def time_calls(fn, args_list, clock=time.perf_counter_ns):
    """Per-call wall time in ns. Raises TimerError on a zero or negative interval."""
    out = np.empty(len(args_list), dtype=np.int64)
    for i, args in enumerate(args_list):
        start = clock()
        fn(*args)
        elapsed = clock() - start
        if elapsed <= 0:
            raise TimerError(f"timer returned {elapsed} ns for one query; refusing to report it")
        out[i] = elapsed
    return out


def query_heads(lp, n=MIN_QUERIES, seed=0, relation=None, direction="tail"):
    return sample_heads(lp._channel(relation, direction).matrix, n, seed)


def sample_heads(matrix, n=MIN_QUERIES, seed=0):
    """`n` random rows of a CSR adjacency that have at least one link."""
    degree = np.diff(matrix.indptr)
    candidates = np.flatnonzero(degree > 0)
    if len(candidates) == 0:
        raise ValueError("no query heads with degree > 0")
    rng = np.random.default_rng(seed)
    return rng.choice(candidates, size=n, replace=len(candidates) < n)


def query_timing(lp, n=MIN_QUERIES, seed=0, relation=None, direction="tail", warmup=5, clock=time.perf_counter_ns,
                 scorer=None):
    """Median / p95 ms per query (one full score row per query) on `n` ≥ 200 random heads with degree > 0."""
    if n < MIN_QUERIES:
        raise ValueError(f"use at least {MIN_QUERIES} queries (got {n})")
    heads = query_heads(lp, n, seed, relation, direction)
    if scorer is None:
        def scorer(head):
            return lp.score_row(head, relation, direction)
    for head in heads[:warmup]:
        scorer(head)
    ns = time_calls(scorer, [(h,) for h in heads], clock)
    return dict(queries=int(n), median_ms=float(np.median(ns) / 1e6), p95_ms=float(np.percentile(ns, 95) / 1e6),
                threads=thread_env())


def size_report(lp):
    memory = lp.memory_bytes()
    return dict(params=lp.params, memory_bytes=memory["total"], memory_mib=memory["total"] / 2**20, detail=memory)
