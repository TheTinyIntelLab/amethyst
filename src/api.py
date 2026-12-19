"""High-level API for a risk model with editable knowledge."""

from __future__ import annotations

import pickle
from importlib.util import find_spec

import numpy as np
import torch
import torch.nn.functional as F

from .edit import EditableKB
from .model import KnowledgeInterface, batch_tokens, fit_interface, predict_proba


class InterfaceRiskModel:
    def __init__(
        self,
        kb,
        entities,
        compiler="hier_c",
        maxd=3,
        hidden=128,
        monotone=False,
        n_ens=1,
        psi_hidden=None,
        agg="sum",
        maxpool=False,
        **compiler_kw,
    ):
        self.ekb = EditableKB(kb, entities, compiler, **compiler_kw)
        self.maxd = maxd
        self.hidden, self.monotone, self.n_ens = hidden, monotone, n_ens
        self.psi_hidden = psi_hidden or max(4, hidden // 2)
        self.agg = agg
        self.maxpool = maxpool
        self.models = []

    # --- knowledge ---
    @property
    def table(self):
        return self.ekb.table

    def index(self, ents):
        return [
            [
                self.ekb.index[e] if not isinstance(e, (int, np.integer)) else int(e)
                for e in s
            ]
            for s in ents
        ]

    def add_evidence(self, node, effect, source, w_plus, w):
        return self.ekb.add_evidence(node, effect, source, w_plus, w)

    def set_evidence(self, node, effect, sources):
        return self.ekb.set_evidence(node, effect, sources)

    def remove_source(self, node, effect, source):
        return self.ekb.remove_source(node, effect, source)

    def snapshot(self):
        self.ekb.snapshot()

    def rollback(self):
        self.ekb.rollback()

    # --- learning ---
    def fit(
        self, X, ents, y, X_val, ents_val, y_val, extra_worlds=(), epochs=60, seed=0
    ):
        """extra_worlds: iterable of (token_table, X, entity_index_lists, y) from simulators (simulator pretraining)."""
        T, M = batch_tokens(self.table, self.index(ents), self.maxd)
        Tv, Mv = batch_tokens(self.table, self.index(ents_val), self.maxd)
        Xs, Ts, Ms, ys = [X], [T], [M], [y]
        for tab, Xw, dl, yw in extra_worlds:
            Tw, Mw = batch_tokens(tab, dl, self.maxd)
            Xs.append(Xw)
            Ts.append(Tw)
            Ms.append(Mw)
            ys.append(yw)
        X, T, M, y = (np.concatenate(a) for a in (Xs, Ts, Ms, ys))
        self.models = []
        for k in range(self.n_ens):
            torch.manual_seed(seed * 100 + k)
            m = KnowledgeInterface(
                X.shape[1],
                T.shape[2],
                T.shape[3],
                hidden=self.hidden,
                psi_hidden=self.psi_hidden,
                monotone=self.monotone,
                agg=self.agg,
                maxpool=self.maxpool,
            )
            self.models.append(
                fit_interface(
                    m,
                    X,
                    T,
                    M,
                    y,
                    X_val,
                    Tv,
                    Mv,
                    y_val,
                    epochs=epochs,
                    seed=seed * 100 + k,
                )
            )
        return self

    def n_params(self):
        return sum(
            p.numel() for m in self.models for p in m.parameters() if p.requires_grad
        )

    def predict_proba(self, X, ents, return_std=False):
        T, M = batch_tokens(self.table, self.index(ents), self.maxd)
        P = np.stack([predict_proba(m, X, T, M) for m in self.models])
        return (P.mean(0), P.std(0)) if return_std else P.mean(0)

    @torch.no_grad()
    def explain(self, x, ents):
        """Decompose the mean member logit into base, entity scores and pooling."""
        active = list(ents)[: self.maxd]
        table, mask = batch_tokens(self.table, self.index([active]), self.maxd)
        patient = torch.as_tensor(np.asarray(x)[None], dtype=torch.float32)
        tokens = torch.as_tensor(table)
        mask = torch.as_tensor(mask)
        base_logits, contributions, adjustments = [], [], []
        for model in self.models:
            effects = model.entity_effects(tokens)
            masked = effects * mask[..., None]
            summed = masked.sum(1)
            sensitivity = F.softplus(model.a(patient))
            base_logits.append(model.g(patient).item())
            contributions.append(
                (sensitivity[:, None, :] * masked)[0, : len(active)].numpy()
            )
            adjustments.append(
                (sensitivity * (model.pool(effects, mask, summed) - summed))[0].numpy()
            )
        base = float(np.mean(base_logits))
        adjustment = np.mean(adjustments, axis=0)
        contribution = np.mean(contributions, axis=0)
        by_entity = {}
        for entity, values in zip(active, contribution):
            if entity in by_entity:
                by_entity[entity] += values
            else:
                by_entity[entity] = values.copy()
        return dict(
            base_logit=base,
            contributions={
                entity: values.tolist() for entity, values in by_entity.items()
            },
            saturation_adjustment=adjustment.tolist(),
            logit=base + float(contribution.sum()) + float(adjustment.sum()),
        )

    # --- persistence ---
    def save(self, path):
        checkpoint = dict(
            kb=self.ekb.kb,
            entities=self.ekb.entities,
            compiler=self.ekb.compiler,
            kw=self.ekb.kw,
            maxd=self.maxd,
            hidden=self.hidden,
            monotone=self.monotone,
            n_ens=self.n_ens,
            psi_hidden=self.psi_hidden,
            agg=self.agg,
            maxpool=self.maxpool,
            n_feat=self.models[0].g[0].in_features,
            tok_dim=self.table.shape[2],
            E=self.table.shape[1],
            states=[m.state_dict() for m in self.models],
        )
        with open(path, "wb") as stream:
            pickle.dump(checkpoint, stream)

    @classmethod
    def load(cls, path):
        """Load a trusted Amethyst checkpoint with optional NGTA-KI compatibility."""
        if find_spec("amethyst.legacy") is not None:
            from amethyst.legacy import install_ngta_ki_alias

            install_ngta_ki_alias()  # Old pickles name ngta_ki.<module> classes.
        with open(path, "rb") as stream:
            d = pickle.load(stream)
        self = cls(
            d["kb"],
            d["entities"],
            d["compiler"],
            d["maxd"],
            d["hidden"],
            d["monotone"],
            d["n_ens"],
            d.get("psi_hidden", 64),
            d.get("agg", "sum"),
            d.get("maxpool", False),
            **d["kw"],
        )
        for s in d["states"]:
            m = KnowledgeInterface(
                d["n_feat"],
                d["E"],
                d["tok_dim"],
                hidden=d["hidden"],
                psi_hidden=d.get("psi_hidden", 64),
                monotone=d["monotone"],
                agg=d.get("agg", "sum"),
                maxpool=d.get("maxpool", False),
            )
            m.load_state_dict(s)
            m.eval()
            self.models.append(m)
        return self
