"""Compilers: KB evidence chain -> per-(entity, effect) token (value, c_own, c_parent).

hier_c : hierarchical-Bayes posterior mean (prior = parent mean, concentration kappa), confidence channels =
         own-level evidence w/(w+1) and parent-level evidence w/(w+1).
nal_sym: Non-Axiomatic Logic (Wang, NAL 2nd ed.) truth values: per level revision of own evidence with a
         *symmetric* deduction from the parent (c' = c * max(f,1-f) * c_tax; negation route + choice),
         f = w+/w, c = w/(w+k). Value channel = f (or expectation e). Same confidence channels (NAL c of the
         own-level and parent-level judgments). Optional per-source testimony cap (c <= c_src) -- a NAL
         deduction through 'source is reliable <1, c_src>'.
bayes  : Beta posterior at the most specific level with evidence.
Token channels are returned in log-odds space for the value (see `encode`).
"""

from __future__ import annotations

import numpy as np


def _w2c(w, k=1.0):
    return w / (w + k) if w > 0 else 0.0


def hier_c(chain, kappa=2.0, **_):
    m = 0.5
    for wp, w, _s in chain:
        if w > 0:
            m = (wp + kappa * m) / (w + kappa)
    return m, _w2c(chain[-1][1]), _w2c(chain[-2][1]) if len(chain) > 1 else 0.0


def nal_sym(chain, k=1.0, c_tax=0.9, value="f", c_src=None, **_):
    f, c = 0.5, 0.0
    for wp, w, srcs in chain:
        # own evidence at this level (revision of sources; optional testimony cap per source)
        ow_p, ow = 0.0, 0.0
        for _n, sp, sw in srcs:
            if sw <= 0:
                continue
            cap = c_src.get(_n) if isinstance(c_src, dict) else c_src
            if (
                cap is not None
            ):  # cap confidence of each source at c_src  <=> cap its evidence weight
                wmax = k * cap / (1 - cap)
                scale = min(1.0, wmax / sw)
                sp, sw = sp * scale, sw * scale
            ow_p += sp
            ow += sw
        # symmetric deduction from parent belief (f, c)
        if c > 0:
            dc = c * max(f, 1 - f) * c_tax
            dw = k * dc / (1 - dc)
        else:
            dw = 0.0
        tot = ow + dw
        if tot > 0:
            f = (ow_p + f * dw) / tot
            c = tot / (tot + k)
    # final instance deduction (entity is an instance of its own node)
    c = c * max(f, 1 - f) * c_tax if c > 0 else 0.0
    v = f if value == "f" else c * (f - 0.5) + 0.5
    return v, _w2c(chain[-1][1], k), _w2c(chain[-2][1], k) if len(chain) > 1 else 0.0


def bayes(chain, **_):
    for wp, w, _s in reversed(chain):
        if w > 0:
            return (
                (wp + 1) / (w + 2),
                _w2c(chain[-1][1]),
                _w2c(chain[-2][1]) if len(chain) > 1 else 0.0,
            )
    return 0.5, 0.0, 0.0


def _src_channels(chain, sources, k=1.0):
    own = chain[-1][2]
    return [_w2c(sum(x[2] for x in own if x[0] == s), k) for s in sources]


def hier_prov(chain, kappa=2.0, sources=("label", "verified"), **_):
    """hier_c value + provenance channels: own-level confidence per source type, then parent confidence."""
    m, _, c_par = hier_c(chain, kappa)
    return (m, *_src_channels(chain, sources), c_par)


def nal_prov(chain, k=1.0, c_tax=0.9, c_src=None, sources=("label", "verified"), **_):
    """NAL_sym value with per-source testimony caps (c_src dict) + the same provenance channels."""
    f, _, c_par = nal_sym(chain, k, c_tax, c_src=c_src)
    return (f, *_src_channels(chain, sources, k), c_par)


def _supersede(
    srcs, z0=3.0, lam=0.05, rho=0.1, trusted=("trial", "edit", "verified"), rep=1
):
    """Pool a level's sources in insertion (time) order. When a newer TRUSTED source conflicts with the evidence pooled so far
    (two-proportion z > z0), the older evidence is treated as outdated: its weight is multiplied by k = min(lam, rho*sw/W) (temporal
    discount, cf. NAL projection of old judgments). Untrusted sources (registry, case reports, ...) only ever pool.
    rep=2 requires replication: the first conflicting trusted source is pooled normally and held pending; the old evidence is only
    discounted when a second trusted source conflicts with it in the same direction."""
    P = W = 0.0
    pend = None  # pend = (P_old, W_old, sign, P_pend, W_pend)
    for name, sp, sw in srcs:
        if sw <= 0:
            continue
        if W > 0 and str(name).startswith(trusted):
            Po, Wo = (pend[0], pend[1]) if pend else (P, W)
            pb = (Po + sp) / (Wo + sw)
            se = np.sqrt(max(pb * (1 - pb), 1e-4) * (1 / Wo + 1 / sw))
            zz = (sp / sw - Po / Wo) / se
            if abs(zz) > z0:
                if rep <= 1:
                    k = min(lam, rho * sw / W)
                    P, W = P * k, W * k
                elif pend and np.sign(zz) == pend[2]:
                    k = min(lam, rho * (sw + pend[4]) / Wo)
                    P, W = Po * k + pend[3], Wo * k + pend[4]
                    pend = None
                elif pend is None:
                    pend = (P, W, np.sign(zz), sp, sw)
                    P += sp
                    W += sw
                    continue
        if pend:
            pend = (
                (pend[0], pend[1], pend[2], pend[3] + sp, pend[4] + sw)
                if str(name).startswith(trusted)
                else (pend[0] + sp, pend[1] + sw, *pend[2:])
            )
        P += sp
        W += sw
    return P, W


def hier_rc(chain, kappa=2.0, z0=3.0, lam=0.05, rho=0.1, rep=1, **_):
    """hier_c with recency-aware supersession of conflicting older evidence (see _supersede). Same channels as hier_c."""
    lv = [(*_supersede(s, z0, lam, rho, rep=rep), s) for _, _, s in chain]
    return hier_c(lv, kappa)


COMPILERS = {
    "hier_rc": hier_rc,
    "hier_c": hier_c,
    "nal_sym": nal_sym,
    "bayes": bayes,
    "hier_prov": hier_prov,
    "nal_prov": nal_prov,
}


def encode(v, *channels, eps=1e-3):
    v = min(max(v, eps), 1 - eps)
    return [np.log(v / (1 - v)), *channels]


def compile_tokens(kb, entities, compiler="hier_c", **kw):
    """-> array (len(entities), n_effects, C) of encoded tokens [logit(value), confidence channels...]."""
    fn = COMPILERS[compiler] if isinstance(compiler, str) else compiler
    rows = [
        [encode(*fn(kb.chain_evidence(ent, e), **kw)) for e in range(kb.n_effects)]
        for ent in entities
    ]
    return np.asarray(rows, np.float32)


def compile_nal_ind(kb, entities, k=1.0, c_tax=0.9, k0=9.0, **_):
    """EXPLORATORY. NAL deduction whose inheritance premise is itself learned by induction from the KB ('label departures').
    nal_sym uses a constant confidence c_tax for 'child inherits parent's property'. Here, for each node N and effect, the
    inheritance statement's frequency is the evidence-weighted agreement of N's OTHER children (leave-one-out) with N's belief,
    revised with a prior of k0 units of full agreement; the deduction confidence becomes c_tax * f_inh.
    Children that depart from their class (exceptions) weaken deduction to siblings. Output channels as nal_sym."""
    H = kb.hierarchy
    ch = {}
    for n, p in H.parent.items():
        if p is not None:
            ch.setdefault(p, []).append(n)

    def own(n, e):
        s = kb.get(n, e)
        return sum(x[1] for x in s), sum(x[2] for x in s)

    memo = {}

    def belief(
        n, e
    ):  # NAL (f, c) of node n after revision of deduced (from parent) and own evidence
        if (n, e) in memo:
            return memo[(n, e)]
        p = H.parent.get(n)
        f, c = (0.5, 0.0) if p is None else belief(p, e)
        dw = 0.0
        if c > 0:
            sib = [own(x, e) for x in ch.get(p, []) if x != n]
            sib = [(a / b, min(b, 20.0)) for a, b in sib if b > 0]
            fi = (sum(w * (1 - abs(fs - f)) for fs, w in sib) + k0) / (
                sum(w for _, w in sib) + k0
            )
            dc = c * max(f, 1 - f) * c_tax * fi
            dw = k * dc / (1 - dc)
        op, ow = own(n, e)
        tot = ow + dw
        out = ((op + f * dw) / tot, tot / (tot + k)) if tot > 0 else (f, c)
        memo[(n, e)] = out
        return out

    rows = []
    for ent in entities:
        r_ = []
        for e in range(kb.n_effects):
            f, c = belief(ent, e)
            cv = kb.chain_evidence(ent, e)
            r_.append(
                encode(
                    f, _w2c(cv[-1][1], k), _w2c(cv[-2][1], k) if len(cv) > 1 else 0.0
                )
            )
        rows.append(r_)
    return np.asarray(rows, np.float32)
