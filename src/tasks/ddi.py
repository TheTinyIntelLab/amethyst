"""ogbl-ddi evaluation through LinkPredictor and the official Evaluator."""

from pathlib import Path

import numpy as np

from amethyst import datasets
from amethyst.efficiency import query_timing
from amethyst.graph import Graph
from amethyst.predictor import LinkPredictor


def load_split(path):
    """Read a trusted official zip or an equivalent NumPy split export."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)
    return datasets.ddi_split_raw(path)


def evaluate(data=None, *, split="valid", preset="amethyst-ddi"):
    """Score one split. A directory uses OGB's loader, and explicit file inputs use the documented fallback."""
    if data is not None and Path(data).suffix in (".zip", ".npz") and not Path(data).is_dir():
        arrays = load_split(data)
        n = max(int(a.max()) for key, a in arrays.items() if a.size and key in (
            "train", "valid", "valid_neg", "test", "test_neg",
        )) + 1
    else:
        arrays, n = datasets.ddi_split(data)

    model = LinkPredictor(Graph.from_edges(arrays["train"], n), preset)
    pos = model.score(arrays[split])
    neg = model.score(arrays[f"{split}_neg"])
    evaluator = datasets.ogb_evaluator("ddi")
    evaluator.K = 20
    hit_rate = evaluator.eval({"y_pred_pos": pos, "y_pred_neg": neg})["hits@20"]
    timing = query_timing(model)
    return {"dataset": "ogbl-ddi", "split": split, "preset": preset, "hits@20": float(hit_rate),
            "learned_params": model.params, "inference_memory_bytes": model.memory_bytes()["total"],
            "median_ms_per_query": timing["median_ms"], "p95_ms_per_query": timing["p95_ms"]}
