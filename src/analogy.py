"""The one analogy implementation (ENGINEERING_SPEC §1.1, §7 "single Jaccard path").

Every preset and task builds CN / Jaccard / cos / S / W here: unipartite, multiplex, bipartite and typed link
prediction (`amethyst.predictor`), and the Jaccard (Tanimoto) kernel that the TDC and FAERS feature code uses
(`jaccard`, which also accepts torch tensors). numpy + scipy only.

Math, for a left-node adjacency M (rows = the nodes whose analogues we search):

    d   = row degrees of M
    CN  = M Mᵀ                                  integer-valued, exact in float32
    J   = CN / max(d_i + d_j − CN, 1)
    cos = CN / max(sqrt(d_i d_j), 1)
    S   = J  |  0.35·J + 0.65·cos               (sim = "jaccard" | "cosmix")
    diag(S) = 0 unless self_in_knn
    W   = clamp(S, 0)^q, then per row keep W_ij ≥ (k-th largest of row i)   (ties kept; k ≥ ncols: no truncation)
    F   = (W M) / den,  den = ΣW_row + 1e-9 (eps "lock", float32)
                             max(ΣW_row, 1e-300) (eps "free", float64)
                             ΣW_row + 1 (pool "cw", float64)

Precision rules (§1.3): S is always computed in float32 (the locks did; CN and degrees are exact integers).
`dtype` sets W and, for eps "lock", the pooling precision. eps "free" and "cw" always pool in float64.
W = S^q is computed as float64 pow rounded to the W dtype. The locked torch code used a ~1-ulp vectorised
float32 pow for q ∉ {2, 3}; the two agree to ≤ 2e-6 relative (float32 noise under the §4.0 rule).

Every row of the kNN index is built by `knn_rows`, whether in a full build or an incremental update, so the
two paths give bit-identical rows (§3).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

COSMIX = (np.float32(0.35), np.float32(0.65))
LOCK_EPS = 1e-9
FREE_FLOOR = 1e-300
F32, F64 = np.dtype(np.float32), np.dtype(np.float64)
DENSE_LIMIT = 40_000_000  # use a dense GEMM for CN when rows x cols of the left adjacency fit this many cells
SPARSE_INDEX_WIDTH = 5_000
SPARSE_GATHER_WIDTH = 50_000
# Pooling accumulation (exact-tie rule). "float64": the pooled sums (numerator W·M, row sums ΣW and the division) are
# accumulated in float64 from the float32 weights and rounded once to the preset dtype, so the result no longer depends
# on summation order and ties that are exact in the locks stay exact (A9 MRR, A1/A4 score arrays). "preset": accumulate
# in the preset dtype (the v2 behaviour, float32 for the lock presets). Row sums are stored in the preset sum dtype.
POOL_ACCUMULATE = "float64"


# ----------------------------------------------------------------------------------------------- kernels
def jaccard(co, deg_rows, deg_cols, outer=True):
    """J = CN / max(d_i + d_j − CN, 1). Works for numpy arrays and torch tensors (same operation order).
    outer=True: co is a (rows × cols) block; outer=False: co, deg_rows, deg_cols are paired 1-D arrays."""
    denominator = (deg_rows[:, None] + deg_cols[None, :] if outer else deg_rows + deg_cols) - co
    denominator[denominator < 1] = 1
    return co / denominator


def cosine_counts(co, deg_rows, deg_cols, outer=True):
    """cos = CN / max(sqrt(d_i d_j), 1), float32 as locked."""
    denominator = np.sqrt(deg_rows[:, None] * deg_cols[None, :] if outer else deg_rows * deg_cols)
    denominator[denominator < 1] = 1
    return co / denominator


def binary_csr(rows, cols, shape, dtype=F32):
    """Canonical binary CSR: duplicates merged, data = 1, sorted indices, no explicit zeros."""
    rows = np.asarray(rows, dtype=np.int64).ravel()
    cols = np.asarray(cols, dtype=np.int64).ravel()
    matrix = sp.csr_matrix((np.ones(len(rows), dtype=dtype), (rows, cols)), shape=shape)
    return canonical(matrix, dtype)


def canonical(matrix, dtype=F32):
    matrix = sp.csr_matrix(matrix, dtype=dtype)
    matrix.sum_duplicates()
    matrix.data[:] = 1
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix.indices = matrix.indices.astype(np.int32, copy=False)
    matrix.indptr = matrix.indptr.astype(np.int64 if matrix.nnz >= 2**31 else np.int32, copy=False)
    return matrix


def degrees(matrix):
    """Row degrees as exact float32 counts."""
    return np.diff(matrix.indptr).astype(F32)


def cooccurrence(matrix, rows, dense=None):
    """CN rows = M[rows] Mᵀ as a dense float32 block. Integer-valued, so the dense and sparse paths agree exactly."""
    if dense is not None:
        return dense[rows] @ dense.T
    return np.asarray((matrix[rows] @ matrix.T).toarray(), dtype=F32)


def similarity_rows(matrix, rows, deg, sim="jaccard", self_in_knn=False, dense=None):
    """Dense float32 block S[rows, :] (left × left)."""
    rows = np.asarray(rows, dtype=np.int64)
    co = cooccurrence(matrix, rows, dense)
    deg_rows = deg[rows]
    if not self_in_knn:
        co[np.arange(len(rows)), rows] = 0  # the locked unipartite code zeroed CN's diagonal before J
    S = jaccard(co, deg_rows, deg)
    if sim == "cosmix":
        S = COSMIX[0] * S + COSMIX[1] * cosine_counts(co, deg_rows, deg)
    elif sim != "jaccard":
        raise ValueError(f"unknown similarity {sim!r}")
    if not self_in_knn:
        S[np.arange(len(rows)), rows] = 0
    return S.astype(F32, copy=False)


def power(S, q, dtype):
    """W = clamp(S, 0)^q in `dtype`: float64 pow, rounded to float32 for float32 presets."""
    base = np.maximum(S, 0).astype(F64)
    W = base * base if q == 2 else base ** q
    return W.astype(dtype, copy=False)


def truncate(W, k):
    """Keep W_ij ≥ the k-th largest value of row i (ties kept, so a row can hold more than k entries)."""
    ncols = W.shape[1]
    if k is None or k >= ncols:
        return W
    threshold = np.partition(W, ncols - k, axis=1)[:, ncols - k]
    return np.where(W >= threshold[:, None], W, 0).astype(W.dtype, copy=False)


def knn_rows(matrix, rows, deg, *, sim, q, k, self_in_knn, dtype, dense=None):
    """Dense kNN weight block W[rows, :]. The only function that builds index rows."""
    S = similarity_rows(matrix, rows, deg, sim, self_in_knn, dense)
    return truncate(power(S, q, dtype), k)


def sparse_knn_rows(matrix, transpose, rows, deg, config):
    """Build wide index rows from their nonzero overlaps. Implicit zeros contribute no weight."""
    common = (matrix[rows] @ transpose).tocsr()
    common.sort_indices()
    row_positions = np.repeat(np.arange(len(rows)), np.diff(common.indptr))
    head = rows[row_positions]
    columns = common.indices
    left, right = deg[head], deg[columns]
    similarities = jaccard(common.data, left, right, outer=False)
    if config.sim == "cosmix":
        similarities = COSMIX[0] * similarities + COSMIX[1] * cosine_counts(common.data, left, right, outer=False)
    if not config.self_in_knn:
        similarities[head == columns] = 0
    weights = power(similarities, config.q, config.w_dtype)
    k = config.k
    if k is not None:
        for pos in np.flatnonzero(np.diff(common.indptr) > k):
            lo, hi = common.indptr[pos:pos + 2]
            row = weights[lo:hi]
            threshold = np.partition(row, len(row) - k)[len(row) - k]
            row[row < threshold] = 0
    index = sp.csr_matrix((weights, columns.copy(), common.indptr.copy()), shape=common.shape)
    index.eliminate_zeros()
    return index


def row_sums(indptr, data, dtype):
    """Σ_j W_ij per row from CSR arrays. Each row's sum depends only on that row's entries (rebuild == incremental)."""
    store = dtype
    if POOL_ACCUMULATE == "float64":
        dtype = F64
    data = np.asarray(data, dtype=dtype)
    out = np.zeros(len(indptr) - 1, dtype=dtype)
    starts = np.asarray(indptr[:-1])
    nonempty = np.flatnonzero(np.diff(indptr) > 0)
    if len(nonempty):
        out[nonempty] = np.add.reduceat(data, starts[nonempty])
    return out.astype(store, copy=False)


# ----------------------------------------------------------------------------------------------- index
@dataclass
class KnnIndex:
    """Sparse kNN analogue index for one adjacency channel: W as CSR plus its row sums."""

    W: sp.csr_matrix
    rowsum: np.ndarray

    @property
    def nbytes(self):
        return self.W.data.nbytes + self.W.indices.nbytes + self.W.indptr.nbytes + self.rowsum.nbytes


def _block_size(ncols, budget=8_000_000):
    return max(1, min(4096, budget // max(ncols, 1)))


def dense_left(matrix):
    if matrix.shape[0] * matrix.shape[1] <= DENSE_LIMIT:
        return matrix.toarray().astype(F32, copy=False)
    return None


def build_rows(matrix, rows, deg, config, dense=None):
    """CSR rows of W for `rows` in the given order, built in bounded blocks."""
    n_left = matrix.shape[0]
    indptr = [0]
    indices, data = [], []
    wide = n_left >= SPARSE_INDEX_WIDTH
    transpose = matrix.T.tocsr() if wide else None
    step = 512 if wide else _block_size(n_left)
    for start in range(0, len(rows), step):
        block = rows[start:start + step]
        if wide:
            W = sparse_knn_rows(matrix, transpose, block, deg, config)
            counts, columns, values = np.diff(W.indptr), W.indices, W.data
        else:
            W = knn_rows(matrix, block, deg, sim=config.sim, q=config.q, k=config.k,
                         self_in_knn=config.self_in_knn, dtype=config.w_dtype, dense=dense)
            r, columns = np.nonzero(W)
            counts, values = np.bincount(r, minlength=len(block)), W[r, columns]
        indptr.extend((indptr[-1] + np.cumsum(counts)).tolist())
        indices.append(columns.astype(np.int32, copy=False))
        data.append(values)
    indices = np.concatenate(indices) if indices else np.zeros(0, np.int32)
    data = np.concatenate(data) if data else np.zeros(0, config.w_dtype)
    return np.asarray(indptr, dtype=np.int64), indices, data.astype(config.w_dtype, copy=False)


def build_index(matrix, config):
    """Full kNN index for a left adjacency."""
    n_left = matrix.shape[0]
    deg = degrees(matrix)
    dense = dense_left(matrix)
    indptr, indices, data = build_rows(matrix, np.arange(n_left), deg, config, dense)
    W = sp.csr_matrix((data, indices, indptr), shape=(n_left, n_left))
    return KnnIndex(W, row_sums(W.indptr, W.data, config.sum_dtype))


def replace_rows(index, matrix, rows, config):
    """Recompute index rows `rows` (sorted, unique) on the current adjacency; other rows are kept as they are."""
    n_left = matrix.shape[0]
    deg = degrees(matrix)
    old = index.W
    if old.shape[0] < n_left:  # new left nodes: empty rows, then recomputed below
        old = sp.vstack([old, sp.csr_matrix((n_left - old.shape[0], old.shape[1]), dtype=old.dtype)]).tocsr()
    if old.shape[1] < n_left:
        old = sp.csr_matrix((old.data, old.indices, old.indptr), shape=(n_left, n_left))
    rows = np.asarray(rows, dtype=np.int64)
    new_ptr, new_idx, new_dat = build_rows(matrix, rows, deg, config, None)
    lengths = np.diff(old.indptr).astype(np.int64)
    new_lengths = np.diff(new_ptr)
    lengths[rows] = new_lengths
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=config.w_dtype)
    replaced = np.zeros(n_left, dtype=bool)
    replaced[rows] = True
    position = {int(r): i for i, r in enumerate(rows)}
    for row in range(n_left):
        lo, hi = indptr[row], indptr[row + 1]
        if replaced[row]:
            i = position[row]
            indices[lo:hi] = new_idx[new_ptr[i]:new_ptr[i + 1]]
            data[lo:hi] = new_dat[new_ptr[i]:new_ptr[i + 1]]
        else:
            indices[lo:hi] = old.indices[old.indptr[row]:old.indptr[row + 1]]
            data[lo:hi] = old.data[old.indptr[row]:old.indptr[row + 1]]
    W = sp.csr_matrix((data, indices, indptr), shape=(n_left, n_left))
    return KnnIndex(W, row_sums(W.indptr, W.data, config.sum_dtype))


# ----------------------------------------------------------------------------------------------- pooling
def denominators(rowsum, config):
    if config.pool == "cw":
        return rowsum.astype(F64) + 1.0
    if config.eps == "free":
        return np.maximum(rowsum.astype(F64), FREE_FLOOR)
    if config.pool_dtype == F32 and POOL_ACCUMULATE == "preset":
        return rowsum.astype(F32) + np.float32(LOCK_EPS)
    return rowsum.astype(F64) + LOCK_EPS


def _finish(values, config):
    return values if POOL_ACCUMULATE == "preset" else values.astype(config.pool_dtype, copy=False)


def _float64_product(W, matrix, gather_limit=4_000_000):
    """Dense W M in float64. Small blocks (single score rows): expand each analogue's adjacency row and accumulate with
    np.bincount, which adds the products of every output cell in W's entry order, exactly as scipy's CSR product does,
    so both routes give bit-identical sums. Large blocks: cast and multiply (the cast is amortised over the block)."""
    counts = np.diff(matrix.indptr)[W.indices]
    total = int(counts.sum())
    if total > gather_limit:
        return (W.astype(F64) @ matrix.astype(F64)).toarray()
    n_rows, n_cols = W.shape[0], matrix.shape[1]
    offsets = np.repeat(matrix.indptr[W.indices] - (np.cumsum(counts) - counts), counts) + np.arange(total)
    cells = np.repeat(np.repeat(np.arange(n_rows), np.diff(W.indptr)), counts) * n_cols + matrix.indices[offsets]
    values = np.repeat(W.data.astype(F64), counts) * matrix.data[offsets].astype(F64)
    return np.bincount(cells, weights=values, minlength=n_rows * n_cols).reshape(n_rows, n_cols)


def pool_rows(index, matrix, rows, config):
    """F[rows, :] = (W[rows] M) / den[rows] as a dense block in the pooling dtype."""
    W = index.W[rows]
    if config.pool_dtype == F64 or POOL_ACCUMULATE == "float64":
        numerator = _float64_product(W, matrix)
    else:
        numerator = (W @ matrix).toarray()
    return _finish(numerator / denominators(index.rowsum[rows], config)[:, None], config)


def pool_column(index, matrix, col, config):
    """F[:, col] for every left node: (W M[:, col]) / den. Same accumulation order as `pool_rows`."""
    if config.pool_dtype == F64 or POOL_ACCUMULATE == "float64":
        # float64 W·column without casting all of W: only entries whose analogue carries evidence contribute, and
        # np.bincount adds them per row in entry order, as csr_matvec does (skipped terms are exact zeros)
        W = index.W
        evidence = matrix[:, [col]].tocoo()
        value = np.zeros(matrix.shape[0], dtype=F64)
        value[evidence.row] = evidence.data
        support = np.zeros(matrix.shape[0], dtype=bool)
        support[evidence.row[evidence.data != 0]] = True
        hit = np.flatnonzero(support[W.indices])
        rows = np.searchsorted(W.indptr, hit, side="right") - 1
        numerator = np.bincount(rows, weights=W.data[hit].astype(F64) * value[W.indices[hit]], minlength=W.shape[0])
        return _finish(numerator / denominators(index.rowsum, config), config)
    column = np.asarray(matrix[:, [col]].toarray()).ravel()
    if config.pool_dtype == F64:
        numerator = index.W.astype(F64) @ column.astype(F64)
    else:
        numerator = index.W @ column.astype(F32)
    return _finish(np.asarray(numerator).ravel() / denominators(index.rowsum, config), config)


def gather(index, matrix, rows, cols, config):
    """F[rows[i], cols[i]] for paired arrays, computed one F row per unique row (blocked)."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    out = np.empty(len(rows), dtype=config.pool_dtype)
    if len(rows) == 0:
        return out
    if matrix.shape[1] >= SPARSE_GATHER_WIDTH:
        evidence = matrix.T.tocsr()
        for start in range(0, len(rows), 2048):
            batch = slice(start, start + 2048)
            query = rows[batch]
            acc = F64 if POOL_ACCUMULATE == "float64" else config.pool_dtype
            weights = index.W[query].astype(acc, copy=False)
            numerator = np.asarray(weights.multiply(evidence[cols[batch]]).sum(axis=1)).ravel()
            out[batch] = numerator / denominators(index.rowsum[query], config)
        return out
    unique, inverse = np.unique(rows, return_inverse=True)
    step = _block_size(matrix.shape[1], 16_000_000)
    order = np.argsort(inverse, kind="stable")
    stops = np.searchsorted(inverse[order], np.arange(0, len(unique) + step, step))
    for start in range(0, len(unique), step):
        block = unique[start:start + step]
        F = pool_rows(index, matrix, block, config)
        lo, hi = stops[start // step:start // step + 2]
        batch = order[lo:hi]
        out[batch] = F[inverse[batch] - start, cols[batch]]
    return out
