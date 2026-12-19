"""Frozen presets (ENGINEERING_SPEC §1.2). Values are the locked configs; do not edit them.

`LinkPredictor` presets are `Preset` objects in `PRESETS`. Overrides go through `Preset.override(**kw)` (keyword
only), which returns a new object; a preset's frozen dtype / eps changes only through an explicit override (§1.3).
`TASK_PRESETS` names the non-graph variants (`amethyst-tox`, `amethyst-admet`, `amethyst-signal`), which are
`PropertyPredictor` / `SignalModel` recipes, not LinkPredictor presets.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

KINDS = ("uni", "bi", "multiplex", "typed")
DTYPES = {"float32": np.dtype(np.float32), "float64": np.dtype(np.float64)}


@dataclass(frozen=True)
class Preset:
    id: str
    kinds: tuple            # graph kinds the preset is defined for
    sim: str                # "jaccard" | "cosmix" (0.35 J + 0.65 cos)
    q: int                  # W = S^q
    k: int | None           # kNN horizon; None = all (no truncation)
    pool: str               # "mean" | "cw" (NAL confidence-weighted w+/(w+1), kappa = 1)
    eps: str | None         # "lock" (+1e-9, float32) | "free" (float64, clamp 1e-300) | None for cw
    dtype: str              # "float32" | "float64": precision of W (and of pooling when eps = "lock")
    self_in_knn: bool       # True only for typed-kg presets (biokg lock semantics)
    sym: str                # "yes" (uni/multiplex: F + Fᵀ) | "same-type" (typed: symmetric same-type relations) | "no"
    locked_as: str          # where the config was locked
    note: str = ""

    # derived precision settings used by amethyst.analogy
    @property
    def w_dtype(self):
        return DTYPES[self.dtype]

    @property
    def pool_dtype(self):
        if self.pool == "cw" or self.eps == "free":
            return DTYPES["float64"]
        return DTYPES[self.dtype]

    @property
    def sum_dtype(self):
        return self.pool_dtype

    def override(self, **overrides):
        """Return a copy with keyword overrides. eps=0 means the "free" mode (§1.3), never a zero denominator."""
        allowed = {"sim", "q", "k", "dtype", "eps", "self_in_knn", "sym"}
        unknown = set(overrides) - allowed
        if unknown:
            raise TypeError(f"unknown override(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
        if not overrides:
            return self
        values = dict(overrides)
        if "eps" in values:
            eps = values["eps"]
            if eps in (0, 0.0, "free"):
                values["eps"] = "free"
            elif eps in (1e-9, "lock"):
                values["eps"] = "lock"
            else:
                raise ValueError("eps must be 1e-9 / 'lock' or 0 / 'free' (any other value has no locked meaning)")
            if self.pool == "cw":
                raise ValueError("the cw pool has no eps (its denominator is ΣW + 1)")
        if "dtype" in values:
            dtype = np.dtype(values["dtype"]).name if not isinstance(values["dtype"], str) else values["dtype"]
            if dtype not in DTYPES:
                raise ValueError(f"unsupported dtype {values['dtype']!r}; use float32 or float64")
            values["dtype"] = dtype
        if "sim" in values and values["sim"] not in ("jaccard", "cosmix"):
            raise ValueError("sim must be 'jaccard' or 'cosmix'")
        if "q" in values and (int(values["q"]) != values["q"] or values["q"] < 1):
            raise ValueError("q must be a positive integer")
        if "k" in values and values["k"] is not None and (int(values["k"]) != values["k"] or values["k"] < 1):
            raise ValueError("k must be a positive integer or None (all)")
        if "sym" in values and values["sym"] not in ("yes", "no", "same-type"):
            raise ValueError("sym must be 'yes', 'no' or 'same-type'")
        return replace(self, id=f"{self.id}+override", **values)

    def describe(self):
        k = "all" if self.k is None else self.k
        eps = {"lock": "lock(1e-9)", "free": "free", None: "-"}[self.eps]
        return (f"{self.id:20} kinds={','.join(self.kinds):15} sim={self.sim:7} q={self.q:<3} k={k!s:4} pool={self.pool:4} "
                f"eps={eps:10} dtype={self.dtype:7} self_in_knn={'yes' if self.self_in_knn else 'no':3} sym={self.sym}")


def _p(id, kinds, sim, q, k, pool, eps, dtype, self_in_knn, sym, locked_as, note=""):
    return Preset(id, tuple(kinds), sim, q, k, pool, eps, dtype, self_in_knn, sym, locked_as, note)


PRESETS = MappingProxyType({p.id: p for p in (
    _p("default", ("uni", "bi", "multiplex"), "jaccard", 2, 50, "mean", "lock", "float32", False, "yes",
       "CONF-DEFAULT (t35u)", "tuning-free default; sym applies to uni/multiplex (bi: n/a)"),
    _p("multiplex-default", ("multiplex",), "jaccard", 2, 50, "mean", "lock", "float32", False, "yes",
       "CONF-DEFAULT (t35u)", "= default on DrugBank-style multiplex graphs (spec §0 C3)"),
    _p("amethyst-ddi", ("uni",), "cosmix", 10, 20, "mean", "lock", "float32", False, "yes", "CONF-DDI4 (t28u)"),
    _p("legacy-ddi-jac8k20", ("uni",), "jaccard", 8, 20, "mean", "lock", "float32", False, "yes",
       "CONF-DDI2 (t21u)", "the offline golden A4 is this preset; reproduction only"),
    _p("bipartite-auroc", ("bi",), "jaccard", 2, None, "mean", "free", "float64", False, "no", "CONF-BIPFIX (t35u)"),
    _p("bipartite-topk", ("bi",), "jaccard", 2, None, "cw", None, "float64", False, "no", "CONF-CONFW (t36u)"),
    _p("typed-kg", ("typed",), "jaccard", 2, 50, "mean", "lock", "float32", True, "same-type",
       "CONF-ABLATE-BIOKG add_sym (t36u) + CONF-BIOKG-FULL (t39u)"),
    _p("legacy-huri", ("uni",), "jaccard", 4, 50, "mean", "lock", "float32", False, "yes", "CONF-HURI",
       "reproduction only"),
    _p("legacy-twosides", ("uni",), "jaccard", 8, 50, "mean", "lock", "float32", False, "yes", "CONF-TWOSIDES",
       "reproduction only"),
    _p("legacy-disgenet", ("bi",), "jaccard", 4, 50, "mean", "lock", "float32", False, "no", "CONF-DISGENET",
       "reproduction only"),
    _p("legacy-mirtar", ("bi",), "jaccard", 12, 10, "mean", "lock", "float32", False, "no", "CONF-MIRTAR",
       "reproduction only. Depends on eps: with J^12 the +1e-9 dominates tiny ΣW and acts as a confidence gate; "
       "eps-free (eps=0) test H@20 is 0.3019 vs the locked 0.4503"),
    _p("legacy-drugbank", ("multiplex",), "jaccard", 8, 50, "mean", "lock", "float32", False, "yes", "CONF-DRUGBANK",
       "reproduction only"),
    _p("legacy-biokg", ("typed",), "jaccard", 4, 50, "mean", "lock", "float32", True, "no", "CONF-BIOKG (t34u)",
       "reproduction only; no same-type symmetrisation"),
)})


@dataclass(frozen=True)
class TaskPreset:
    id: str
    name: str
    task: str
    entry_point: str


TASK_PRESETS = MappingProxyType({p.id: p for p in (
    TaskPreset("amethyst-tox", "Amethyst-Tox", "TDC hERG, AMES and DILI", "amethyst.PropertyPredictor"),
    TaskPreset("amethyst-admet", "Amethyst-ADMET", "TDC ADMET benchmark group (22 tasks)", "amethyst.PropertyPredictor"),
    TaskPreset("amethyst-signal", "Amethyst-Signal", "FAERS future-signal prediction (as-of build)",
               "amethyst.SignalModel"),
)})


def get_preset(preset):
    if isinstance(preset, Preset):
        return preset
    try:
        return PRESETS[preset]
    except KeyError:
        hint = f" ({preset!r} is a {TASK_PRESETS[preset].entry_point} recipe)" if preset in TASK_PRESETS else ""
        raise ValueError(f"unknown LinkPredictor preset {preset!r}{hint}; choose from {sorted(PRESETS)}") from None
