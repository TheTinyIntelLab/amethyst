"""Every preset's frozen parameters equal the ENGINEERING_SPEC §1.2 table (guards against silent drift)."""

import dataclasses

import pytest

import amethyst as am

# id: (kinds, sim, q, k, pool, eps, dtype, self_in_knn, sym)   — transcribed from §1.2
TABLE = {
    "default": (("uni", "bi", "multiplex"), "jaccard", 2, 50, "mean", "lock", "float32", False, "yes"),
    "multiplex-default": (("multiplex",), "jaccard", 2, 50, "mean", "lock", "float32", False, "yes"),
    "amethyst-ddi": (("uni",), "cosmix", 10, 20, "mean", "lock", "float32", False, "yes"),
    "legacy-ddi-jac8k20": (("uni",), "jaccard", 8, 20, "mean", "lock", "float32", False, "yes"),
    "bipartite-auroc": (("bi",), "jaccard", 2, None, "mean", "free", "float64", False, "no"),
    "bipartite-topk": (("bi",), "jaccard", 2, None, "cw", None, "float64", False, "no"),
    "typed-kg": (("typed",), "jaccard", 2, 50, "mean", "lock", "float32", True, "same-type"),
    "legacy-huri": (("uni",), "jaccard", 4, 50, "mean", "lock", "float32", False, "yes"),
    "legacy-twosides": (("uni",), "jaccard", 8, 50, "mean", "lock", "float32", False, "yes"),
    "legacy-disgenet": (("bi",), "jaccard", 4, 50, "mean", "lock", "float32", False, "no"),
    "legacy-mirtar": (("bi",), "jaccard", 12, 10, "mean", "lock", "float32", False, "no"),
    "legacy-drugbank": (("multiplex",), "jaccard", 8, 50, "mean", "lock", "float32", False, "yes"),
    "legacy-biokg": (("typed",), "jaccard", 4, 50, "mean", "lock", "float32", True, "no"),
}
FIELDS = ("kinds", "sim", "q", "k", "pool", "eps", "dtype", "self_in_knn", "sym")


def test_table_is_complete():
    assert set(am.PRESETS) == set(TABLE)


@pytest.mark.parametrize("preset_id", sorted(TABLE))
def test_frozen_values(preset_id):
    preset = am.PRESETS[preset_id]
    assert tuple(getattr(preset, f) for f in FIELDS) == TABLE[preset_id]
    with pytest.raises(dataclasses.FrozenInstanceError):
        preset.q = 99


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        am.PRESETS["default"] = am.PRESETS["amethyst-ddi"]


def test_derived_precision():
    assert am.PRESETS["bipartite-auroc"].pool_dtype.name == "float64"
    assert am.PRESETS["bipartite-topk"].pool_dtype.name == "float64"
    assert am.PRESETS["default"].pool_dtype.name == "float32"
    assert am.PRESETS["legacy-mirtar"].override(eps=0).pool_dtype.name == "float64"
    assert am.PRESETS["legacy-mirtar"].override(eps=0).w_dtype.name == "float32"
    assert "eps" in am.PRESETS["legacy-mirtar"].note  # the eps dependence is documented on the preset


def test_task_presets_are_not_link_presets():
    assert set(am.TASK_PRESETS) == {"amethyst-tox", "amethyst-admet", "amethyst-signal"}
    assert not set(am.TASK_PRESETS) & set(am.PRESETS)
