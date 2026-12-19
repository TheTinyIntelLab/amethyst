"""Amethyst: Non-Axiomatic Logic evidence compilers.

Core (numpy + scipy): `Graph`, `LinkPredictor`, `PRESETS`. 0 learned parameters; see `LinkPredictor.memory_bytes()`.
Optional, loaded on first use: `PropertyPredictor` (TDC, [tdc] extra), `SignalModel` (FAERS, [signal] extra),
and the legacy editable-KB strand (`amethyst.legacy`, `InterfaceRiskModel`; [legacy] extra).
"""

from amethyst.graph import Graph as Graph
from amethyst.predictor import Explanation as Explanation
from amethyst.predictor import LinkPredictor as LinkPredictor
from amethyst.presets import PRESETS as PRESETS
from amethyst.presets import TASK_PRESETS as TASK_PRESETS
from amethyst.presets import Preset as Preset

__version__ = "1.0.0rc1"
__all__ = ["PRESETS", "TASK_PRESETS", "Explanation", "Graph", "LinkPredictor", "Preset", "PropertyPredictor",
           "SignalModel", "EditableKB", "Hierarchy", "InterfaceRiskModel", "KB"]

_LAZY = {
    "PropertyPredictor": ("amethyst.property", "PropertyPredictor"),
    "SignalModel": ("amethyst.signal", "SignalModel"),
    "InterfaceRiskModel": ("amethyst.api", "InterfaceRiskModel"),
    "EditableKB": ("amethyst.edit", "EditableKB"),
    "KB": ("amethyst.kb", "KB"),
    "Hierarchy": ("amethyst.kb", "Hierarchy"),
}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        module, attr = _LAZY[name]
        return getattr(import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
