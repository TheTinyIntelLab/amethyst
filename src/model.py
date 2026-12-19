"""Knowledge interface model.

logit(x, S) = g(x) + sum_{entity in S} sum_e softplus(a_e(x)) * psi_e(token[entity, e])
- g: patient-only MLP; a_e: patient-specific effect sensitivity (>=0); psi_e: per-effect token reader (shared MLP + effect id).
- Optional monotone psi in the value channel (non-negative weights on logit(value) path).
- Tokens are looked up from a token table compiled from the (possibly edited) KB at inference time, so
  edits change predictions only for patients exposed to affected entities (exact locality) and are
  removed by reverting the KB.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class KnowledgeInterface(nn.Module):
    def __init__(
        self,
        n_feat,
        n_effects,
        tok_dim=3,
        hidden=128,
        psi_hidden=64,
        monotone=False,
        agg="sum",
        J=4,
        cross=0,
        vaff=False,
        maxpool=False,
        pair=False,
    ):
        super().__init__()
        self.E = n_effects
        self.monotone = monotone
        self.agg = agg
        self.cross = cross
        self.vaff = vaff
        self.maxpool = maxpool
        self.pair = pair
        if pair:  # tiny pairwise-interaction term: with f(sum) this spans sum_{d<d'} psi_d psi_d' (synergy/antagonism); E params
            self.pw = nn.Parameter(torch.zeros(n_effects))
        # dual pooling: add a per-effect weighted max over the patient's drugs (noisy-OR / order-statistic
        # mechanisms); still exactly local
        if maxpool:
            self.mx_w = nn.Parameter(torch.zeros(n_effects))
        if vaff:  # per-effect affine recalibration of the value channel before psi (2E params)
            self.v_a = nn.Parameter(torch.ones(n_effects))
            self.v_b = nn.Parameter(torch.zeros(n_effects))
        if cross:  # small joint head over [patient features, aggregated knowledge f(k)] (feature crosses); still exactly local
            self.h = nn.Sequential(
                nn.Linear(n_feat + n_effects, cross), nn.GELU(), nn.Linear(cross, 1)
            )
        if (
            agg in ("sat", "satmono")
        ):  # per-effect learned nonlinearity of the summed drug evidence: f_e(k) = c_e k + sum_j a_ej tanh(b_ej k + g_ej)
            self.sat_c = nn.Parameter(torch.ones(n_effects))
            self.sat_a = nn.Parameter(torch.zeros(n_effects, J))
            self.sat_b = nn.Parameter(torch.randn(n_effects, J) * 0.5)
            self.sat_g = nn.Parameter(torch.randn(n_effects, J) * 0.5)
        self.g = nn.Sequential(
            nn.Linear(n_feat, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.a = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, n_effects)
        )
        self.psi = nn.Sequential(
            nn.Linear(tok_dim + n_effects, psi_hidden),
            nn.GELU(),
            nn.Linear(psi_hidden, psi_hidden),
            nn.GELU(),
            nn.Linear(psi_hidden, 1),
        )
        if monotone:  # psi = sum_j softplus(amp_j(conf, e)) * sigmoid(softplus(w_j) * v + off_j(conf, e)): monotone non-decreasing in v
            J = 16
            self.mono_w = nn.Parameter(torch.randn(J) * 0.3)
            self.mono_ctx = nn.Sequential(
                nn.Linear(tok_dim - 1 + n_effects, psi_hidden),
                nn.GELU(),
                nn.Linear(psi_hidden, 2 * J + 1),
            )

    def entity_effects(self, tok):
        """Read the effect tokens before applying exposure masks and aggregation."""
        B, D, E, _ = tok.shape
        eoh = torch.eye(E, device=tok.device).expand(B, D, E, E)
        if self.vaff:
            tok = torch.cat(
                [tok[..., :1] * self.v_a[:, None] + self.v_b[:, None], tok[..., 1:]], -1
            )
        if self.monotone:  # value (log-odds) enters with a non-negative per-effect slope; psi reads confidence channels only
            ctx = self.mono_ctx(torch.cat([tok[..., 1:], eoh], -1))
            J = self.mono_w.numel()
            amp, off, bias = F.softplus(ctx[..., :J]), ctx[..., J : 2 * J], ctx[..., -1]
            k = (amp * torch.sigmoid(F.softplus(self.mono_w) * tok[..., :1] + off)).sum(
                -1
            ) + bias
        else:
            k = self.psi(torch.cat([tok, eoh], -1)).squeeze(-1)  # (B,D,E)
        return k

    def pool(self, effects, mask, summed):
        pooled = self.aggregate(summed)
        if self.pair:
            pooled = pooled + self.pw * ((effects**2) * mask[..., None]).sum(1)
        if self.maxpool:
            pooled = pooled + self.mx_w * torch.where(
                mask[..., None] > 0, effects, torch.full_like(effects, -1e4)
            ).max(1).values.clamp(min=-1e3) * (mask.sum(1, keepdim=True) > 0)
        return pooled

    def forward(self, x, tok, mask):
        """x (B,F); tok (B,D,E,C) tokens of exposed entities; mask (B,D) 1 if slot used."""
        effects = self.entity_effects(tok)
        k = self.pool(effects, mask, (effects * mask[..., None]).sum(1))
        out = self.g(x).squeeze(-1) + (F.softplus(self.a(x)) * k).sum(1)
        if self.cross:
            out = out + self.h(torch.cat([x, k], -1)).squeeze(-1)
        return out

    def aggregate(self, k):
        if self.agg == "sat":
            return self.sat_c * k + (
                self.sat_a * torch.tanh(self.sat_b * k[..., None] + self.sat_g)
            ).sum(-1)
        if self.agg == "satmono":  # monotone non-decreasing saturating map
            return F.softplus(self.sat_c) * k + (
                F.softplus(self.sat_a)
                * torch.tanh(F.softplus(self.sat_b) * k[..., None] + self.sat_g)
            ).sum(-1)
        return k


def batch_tokens(table, ent_lists, maxd):
    """table (N_ent,E,C) -> (B,maxd,E,C), mask (B,maxd)."""
    B = len(ent_lists)
    E, C = table.shape[1:]
    T = np.zeros((B, maxd, E, C), np.float32)
    M = np.zeros((B, maxd), np.float32)
    for i, ents in enumerate(ent_lists):
        for j, d in enumerate(ents[:maxd]):
            T[i, j] = table[d]
            M[i, j] = 1
    return T, M


def fit_interface(
    model,
    X,
    T,
    M,
    y,
    Xv=None,
    Tv=None,
    Mv=None,
    yv=None,
    epochs=60,
    lr=2e-3,
    bs=512,
    patience=10,
    wd=1e-4,
    seed=0,
    verbose=False,
):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr, weight_decay=wd
    )
    X, T, M, y = (torch.as_tensor(a, dtype=torch.float32) for a in (X, T, M, y))
    best, state, bad = 1e9, None, 0
    if Xv is not None:
        Xv, Tv, Mv, yv = (
            torch.as_tensor(a, dtype=torch.float32) for a in (Xv, Tv, Mv, yv)
        )
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y))
        for b in range(0, len(y), bs):
            j = perm[b : b + bs]
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(X[j], T[j], M[j]), y[j]).backward()
            opt.step()
        if Xv is None:
            continue
        model.eval()
        with torch.no_grad():
            v = F.binary_cross_entropy_with_logits(model(Xv, Tv, Mv), yv).item()
        if verbose:
            print(ep, round(v, 5))
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, T, M):
    inputs = (torch.as_tensor(a, dtype=torch.float32) for a in (X, T, M))
    return torch.sigmoid(model(*inputs)).numpy()
