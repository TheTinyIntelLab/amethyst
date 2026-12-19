"""`PropertyPredictor`: the Amethyst-ADMET / Amethyst-Tox molecular property recipes (needs the [tdc] extra).

Per-task SELECT (spec §1.2, §4.2):
  * CONF-TDC2 recipes (t22u, locked): ANA_q8, ENS_rev4fp_q8, MULTI_avg4_q8 (0 learned parameters) and
    TINY4_ana_lwr_mapl_desc (a 5-parameter logistic / ridge reader over 4 analogy features).
  * CONF-TDC3 adopted stackers (t28u, Holm-confirmed): caco2_wang -> TINYbig (12 params),
    lipophilicity_astrazeneca -> TINYbig (12), solubility_aqsoldb -> TINY6ap (7).
  * ld50_zhu stays ANA_q8 (0 params): TINY4 (0.596) and TINYbig (0.581) are both worse than ANA (0.568 MAE).
    t28u_tdc_confirmed_select.json lists TINYbig for ld50; the locked rule "LD50 = ANA_q8" wins.

The CONF-TDC2 methods run through `amethyst.molecular.MolecularReader` (unchanged from v0.1, bit-faithful to the
lock). The CONF-TDC3 stackers follow the locked t28u scripts tdc_feats.py `featmat_lean` + tdc_methods.py `predict`.
"""

import numpy as np

from amethyst.tasks.tdc_recipes import RECIPES

TDC3_COLUMNS = {
    "TINY6ap": [("ana", "morgan"), ("lwr", "morgan"), ("anamix", ("morgan", "avalon", "erg")), ("ana", "desc"),
                ("ana", "cmorgan"), ("ana", "ap")],
    "TINYbig": [("ana", "morgan"), ("lwr", "morgan"), ("ana", "maccs"), ("ana", "avalon"), ("ana", "cmorgan"),
                ("ana", "fcfp"), ("ana", "ap"), ("ana", "tt"), ("ana", "rdk"), ("ana", "erg"), ("ana", "desc")],
}
# Candidates that were tested in CONF-TDC3 but not adopted; kept only so acceptance B7 can re-run that test.
TDC3_COLUMNS["TINY6ft"] = TDC3_COLUMNS["TINY6ap"][:4] + [("ana", "fcfp"), ("ana", "tt")]
TDC3_COLUMNS["TINY8"] = TDC3_COLUMNS["TINY6ap"][:4] + [("ana", "cmorgan"), ("ana", "ap"), ("ana", "fcfp"), ("ana", "tt")]
TDC3_PARAMS = {"TINY6ap": 7, "TINY6ft": 7, "TINY8": 9, "TINYbig": 12}
CONF_TDC3_ADOPTED = {"caco2_wang": "TINYbig", "lipophilicity_astrazeneca": "TINYbig", "solubility_aqsoldb": "TINY6ap"}
# Changed candidates in locked t28u_conftdc3_test.jsonl order, which also fixes the B7 bootstrap stream.
CONF_TDC3_CANDIDATES = {
    "caco2_wang": "TINYbig",
    "hia_hou": "TINY8",
    "bioavailability_ma": "TINY6ft",
    "lipophilicity_astrazeneca": "TINYbig",
    "solubility_aqsoldb": "TINY6ap",
    "ppbr_az": "TINY8",
    "cyp2c9_veith": "TINYbig",
    "cyp2d6_veith": "TINYbig",
    "cyp3a4_veith": "TINY8",
    "clearance_microsome_az": "TINY8",
    "ld50_zhu": "TINYbig",
    "ames": "TINYbig",
    "dili": "TINY6ft",
}

# CONF-TDC2 SELECT with LD50 forced to ANA_q8, then the three CONF-TDC3 adoptions.
ADMET_SELECT = {task: recipe[1] for task, recipe in RECIPES.items()}
ADMET_SELECT["ld50_zhu"] = "ANA_q8"
ADMET_SELECT.update(CONF_TDC3_ADOPTED)
TOX_TASKS = ("herg", "ames", "dili")
METRIC = {task: recipe[0] for task, recipe in RECIPES.items()}


def _extra_fingerprints(smiles, keys):
    """cmorgan (count Morgan r2), fcfp, ap, tt, rdk: 2048-wide float32, as t28u tdc_feats.featset."""
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator as G

    gens = {"cmorgan": (G.GetMorganGenerator(radius=2, fpSize=2048), True),
            "fcfp": (G.GetMorganGenerator(radius=2, fpSize=2048,
                                          atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()), False),
            "ap": (G.GetAtomPairGenerator(fpSize=2048), False),
            "tt": (G.GetTopologicalTorsionGenerator(fpSize=2048), False),
            "rdk": (G.GetRDKitFPGenerator(fpSize=2048), False)}
    out = {k: np.zeros((len(smiles), 2048), np.float32) for k in keys}
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text) if text is not None else None
        if mol is None:
            continue
        for k in keys:
            gen, count = gens[k]
            out[k][i] = gen.GetCountFingerprintAsNumPy(mol) if count else gen.GetFingerprintAsNumPy(mol)
    return {k: torch.from_numpy(v) for k, v in out.items()}


def featurize(smiles, method):
    """All fingerprint blocks `method` reads, as float32 torch tensors keyed by name."""
    from amethyst import molecular

    if method in TDC3_COLUMNS:
        base = molecular.fingerprint(smiles, (molecular.ENSEMBLE, molecular.TINY4))  # morgan avalon maccs erg desc
        keys = {key for spec in TDC3_COLUMNS[method] for key in ((spec[1],) if isinstance(spec[1], str) else spec[1])}
        extra = _extra_fingerprints(smiles, sorted(keys & {"cmorgan", "fcfp", "ap", "tt", "rdk"}))
        return {**base, **extra}
    return molecular.fingerprint(smiles, (method,))


class _Stacker:
    """CONF-TDC3 TINY stacker: analogy features per column (q=8, all neighbours) -> StandardScaler + LR / Ridge."""

    def __init__(self, method, train, labels, classification):
        from amethyst.readers import fit_reader

        self.columns = TDC3_COLUMNS[method]
        self.train = train
        self.labels = labels
        self.classification = classification
        desc = train["desc"]
        self.desc_mean, self.desc_std = desc.mean(0), desc.std(0).clamp(min=1e-6)
        features = self.features(train, leave_self_out=True)
        y = labels.numpy()
        self.reader = fit_reader(features, (y > 0.5).astype(int) if classification else y,
                                 classification=classification)

    def _similarity(self, query, key):
        from amethyst.torch_kernels import cosine, tanimoto

        if key == "desc":
            return cosine((query["desc"] - self.desc_mean) / self.desc_std,
                          (self.train["desc"] - self.desc_mean) / self.desc_std)
        return (cosine if key == "erg" else tanimoto)(query[key], self.train[key])

    def features(self, query, leave_self_out=False):
        from amethyst.torch_kernels import diag0, knn_w, local_linear, weighted_mean

        feats = []
        for kind, key in self.columns:
            if kind == "anamix":
                S = sum(self._similarity(query, k) for k in key) / len(key)
            else:
                S = self._similarity(query, key)
            if leave_self_out:
                S = diag0(S)
            W = knn_w(S, 8, 10**9)
            feats.append((local_linear(S, W, self.labels) if kind == "lwr" else weighted_mean(W, self.labels)).numpy())
            del S, W
        return np.stack(feats, 1)

    def predict(self, query):
        from amethyst.readers import predict_reader

        return predict_reader(self.reader, self.features(query), classification=self.classification)

    @property
    def learned_parameters(self):
        est = self.reader.steps[-1][1]
        return int(est.coef_.size + np.size(est.intercept_))

    @property
    def inference_bytes(self):
        size = sum(t.nbytes for t in self.train.values()) + self.labels.nbytes
        size += self.desc_mean.nbytes + self.desc_std.nbytes
        scaler, est = (step for _, step in self.reader.steps)
        size += sum(np.asarray(v).nbytes for v in (scaler.mean_, scaler.var_, scaler.scale_, est.coef_, est.intercept_))
        return int(size)


class PropertyPredictor:
    """Molecular property prediction by analogy over fingerprint similarity (Amethyst-ADMET / Amethyst-Tox).

        pp = PropertyPredictor("amethyst-admet", task="caco2_wang").fit(train_smiles, train_y)
        pred = pp.predict(test_smiles)

    `params` is the number of learned parameters (0 for ANA / ENS / MULTI, 5 for TINY4, 7 / 12 for the TDC3 stackers)
    and is always reported next to `memory_bytes()`.
    """

    def __init__(self, preset="amethyst-admet", task=None, method=None, classification=None, *, q=8):
        if preset not in ("amethyst-admet", "amethyst-tox"):
            raise ValueError(f"unknown PropertyPredictor preset {preset!r}; choose amethyst-admet or amethyst-tox")
        if preset == "amethyst-tox" and task is not None and task not in TOX_TASKS:
            raise ValueError(f"amethyst-tox covers {TOX_TASKS}; use amethyst-admet for {task!r}")
        if method is None:
            if task not in ADMET_SELECT:
                raise ValueError(f"task must be one of the 22 TDC ADMET tasks (got {task!r}) or pass method=")
            method = ADMET_SELECT[task]
        self.preset, self.task, self.method = preset, task, method
        self.q = q
        metric = METRIC.get(task)
        self.classification = (metric in ("auroc", "auprc")) if classification is None else bool(classification)
        self.model = None

    def fit(self, smiles, y):
        return self.fit_features(featurize(list(smiles), self.method), y)

    def predict(self, smiles):
        return self.predict_features(featurize(list(smiles), self.method))

    def fit_features(self, train, y):
        """Fit on precomputed `featurize()` blocks (rows = training molecules)."""
        import torch

        from amethyst import molecular

        labels = torch.from_numpy(np.asarray(y, dtype=np.float32))
        if self.method in TDC3_COLUMNS:
            self.model = _Stacker(self.method, train, labels, self.classification)
        else:
            self.model = molecular.MolecularReader(self.method, train, labels, classification=self.classification,
                                                   q=self.q)
        return self

    def predict_features(self, query):
        if self.model is None:
            raise RuntimeError("call fit() first")
        return np.asarray(self.model.predict(query))

    @property
    def params(self):
        if self.model is not None:
            return int(self.model.learned_parameters)
        return TDC3_PARAMS.get(self.method, 5 if self.method == "TINY4_ana_lwr_mapl_desc" else 0)

    def memory_bytes(self):
        return {"total": int(self.model.inference_bytes) if self.model is not None else 0}

    def __repr__(self):
        return f"PropertyPredictor(preset={self.preset!r}, task={self.task!r}, method={self.method!r}, params={self.params})"
