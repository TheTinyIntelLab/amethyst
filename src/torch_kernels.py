"""Torch kernels for the molecular (TDC) and FAERS feature code. Needs torch ([tdc] / [legacy] extras).

The Jaccard / Tanimoto similarity comes from `amethyst.analogy.jaccard` (the single implementation). The
power + top-k helpers stay in torch here so the TDC and FAERS features keep the exact float32 arithmetic that
produced the locked per-seed numbers (torch's pow differs from numpy's by up to 1 ulp). Graph link prediction
does not use this module.

Deviation from ENGINEERING_SPEC §7 (one function builds CN/J/cos/S/W for every preset and task): the power, top-k and
pooling steps here are a second implementation, kept for the TDC / FAERS features only. Similarity itself still comes
from `amethyst.analogy.jaccard`. `tests/test_analogy.py::test_torch_kernels_match_analogy_on_fixture` checks that this
module and `amethyst.analogy` give the same scores on the shared uni_huri400 fixture to 1e-6 (measured max 4.8e-7,
docs/verification/diagnostics/T6_single_path.txt).

`property._Stacker._similarity` is not a third implementation: it picks `tanimoto` (which calls
`amethyst.analogy.jaccard`) for the fingerprint blocks and `cosine` below for the real-valued `erg` / `desc` blocks.
`cosine` itself is part of this deviation: `analogy.cosine_counts` is for binary rows only. Checked on the same fixture
by `test_property_similarity_matches_analogy_on_fixture`.
"""

import torch

from amethyst.analogy import jaccard


def tanimoto(A, B):
    return jaccard(A @ B.T, A.sum(1), B.sum(1))


def cosine(A, B, eps=1e-9):
    A = A / A.norm(dim=1, keepdim=True).clamp(min=eps)
    B = B / B.norm(dim=1, keepdim=True).clamp(min=eps)
    return (A @ B.T).clamp(min=0)


def diag0(S):
    S = S.clone()
    S.fill_diagonal_(0)
    return S


def knn_w(S, q, k):
    W = S.clamp(min=0) ** q
    if k and k < W.shape[1]:
        th = torch.topk(W, int(k), 1).values[:, -1:]
        W = W * (W >= th)
    return W


def weighted_mean(W, y):
    return (W @ y) / W.sum(1).clamp(min=1e-12)


def local_linear(S, W, y):
    x = S
    sw = W.sum(1)
    swx = (W * x).sum(1)
    swx2 = (W * x * x).sum(1)
    swy = W @ y
    swxy = (W * x) @ y
    det = sw * swx2 - swx * swx
    a = (swx2 * swy - swx * swxy) / det.clamp(min=1e-12)
    b = (sw * swxy - swx * swy) / det.clamp(min=1e-12)
    pred = a + b * 1.0
    mean = swy / sw.clamp(min=1e-12)
    return torch.where(det.abs() < 1e-8, mean, pred)


def pool_profiles(profiles, weights):
    return (weights @ profiles) / (weights.sum(1, keepdim=True) + 1e-9)


def analogy_compiler(profiles, q=8, k=20, *, symmetric=False):
    """Compile a binary profile matrix. Ties at the kNN threshold all contribute."""
    weights = knn_w(diag0(tanimoto(profiles, profiles)), q, k)
    frequency = pool_profiles(profiles, weights)
    return frequency + frequency.T if symmetric else frequency
