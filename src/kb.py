"""Hierarchical evidence knowledge base."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field


@dataclass
class Hierarchy:
    """parent[node] -> parent node (root has parent None). Entities are leaves 'e:<id>'."""

    parent: dict

    def chain(self, node):
        out = []
        while node is not None:
            out.append(node)
            node = self.parent.get(node)
        return out  # leaf ... root


@dataclass
class KB:
    """evidence[(node, effect)] = list of (source_name, w_plus, w). Nodes are hashable ids."""

    hierarchy: Hierarchy
    n_effects: int
    evidence: dict = field(default_factory=dict)

    def get(self, node, effect):
        return self.evidence.get((node, effect), [])

    def add(self, node, effect, source, w_plus, w):
        self.evidence.setdefault((node, effect), []).append(
            (source, float(w_plus), float(w))
        )

    def set(self, node, effect, sources):
        self.evidence[(node, effect)] = [(s, float(a), float(b)) for s, a, b in sources]

    def remove_source(self, node, effect, source):
        self.evidence[(node, effect)] = [
            x for x in self.get(node, effect) if x[0] != source
        ]

    def copy(self):
        return KB(self.hierarchy, self.n_effects, copy.deepcopy(self.evidence))

    def chain_evidence(self, entity, effect):
        """[(w+, w)] summed per level, root first ... entity last."""
        out = []
        for node in reversed(self.hierarchy.chain(entity)):
            s = self.get(node, effect)
            out.append((sum(x[1] for x in s), sum(x[2] for x in s), s))
        return out
