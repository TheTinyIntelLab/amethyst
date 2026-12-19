"""Editable knowledge with incremental token recompilation."""

from __future__ import annotations

from .compilers import compile_tokens
from .kb import KB


class EditableKB:
    def __init__(self, kb, entities, compiler="hier_c", **kw):
        self.kb = kb.copy()
        self.entities = list(entities)
        self.compiler = compiler
        self.kw = kw
        self.index = {e: i for i, e in enumerate(self.entities)}
        self._snap = []
        self.table = compile_tokens(self.kb, self.entities, compiler, **kw)
        # descendants map for incremental recompilation
        self.desc = {}
        for ent in self.entities:
            for node in kb.hierarchy.chain(ent):
                self.desc.setdefault(node, []).append(ent)

    def snapshot(self):
        self._snap.append((self.kb.copy(), self.table.copy()))

    def rollback(self):
        self.kb, self.table = self._snap.pop()

    def set_evidence(self, node, effect, sources):
        ents = self.desc.get(node, [])
        key = node, effect
        entry = [
            (source, float(positive), float(weight))
            for source, positive, weight in sources
        ]
        if ents:
            # Compile against the changed entry before publishing it. A failing
            # custom compiler leaves both the live KB and cached tokens intact.
            candidate = KB(
                self.kb.hierarchy, self.kb.n_effects, self.kb.evidence.copy()
            )
            candidate.evidence[key] = entry
            rows = compile_tokens(candidate, ents, self.compiler, **self.kw)
            self.table[[self.index[entity] for entity in ents]] = rows
        self.kb.evidence[key] = entry
        return ents

    def add_evidence(self, node, effect, source, w_plus, w):
        return self.set_evidence(
            node, effect, [*self.kb.get(node, effect), (source, w_plus, w)]
        )

    def remove_source(self, node, effect, source):
        return self.set_evidence(
            node,
            effect,
            (entry for entry in self.kb.get(node, effect) if entry[0] != source),
        )
