"""Molecular fingerprints and frozen ADMET evidence recipes."""

from time import process_time_ns

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import (
    Descriptors,
    MACCSkeys,
    rdFingerprintGenerator,
    rdMolDescriptors,
    rdReducedGraphs,
)

from amethyst.readers import fit_reader, predict_reader
from amethyst.torch_kernels import cosine, knn_w, local_linear, tanimoto, weighted_mean

ANA = "ANA_q8"
ENSEMBLE = "ENS_rev4fp_q8"
MULTI = "MULTI_avg4_q8"
TINY4 = "TINY4_ana_lwr_mapl_desc"
LEGACY_READER = "ANA+R"
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
POWERS = (1, 2, 4, 8, 16, 32)
DESCRIPTORS = (
    "MolWt",
    "MolLogP",
    "MolMR",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "NumAliphaticRings",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumValenceElectrons",
    "NumHeteroatoms",
    "BertzCT",
    "BalabanJ",
    "Chi0v",
    "Chi1v",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "HallKierAlpha",
    "LabuteASA",
    "Ipc",
    "qed",
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
    "NumSaturatedRings",
    "NumAromaticHeterocycles",
    "NumAromaticCarbocycles",
    "NHOHCount",
    "NOCount",
    "NumSpiroAtoms",
    "NumBridgeheadAtoms",
)


def fingerprint(smiles, methods):
    needed = {"morgan"}
    if any(method in (ENSEMBLE, MULTI, TINY4) for method in methods):
        needed.update(("avalon", "erg"))
    if any(method in (ENSEMBLE, MULTI) for method in methods):
        needed.add("maccs")
    if TINY4 in methods:
        needed.add("desc")
    descriptors = [
        getattr(Descriptors, name, None) or getattr(rdMolDescriptors, name, None)
        for name in DESCRIPTORS
    ]
    descriptors = [fn for fn in descriptors if fn is not None]
    widths = {
        "morgan": 2048,
        "avalon": 512,
        "maccs": 167,
        "erg": 315,
        "desc": len(descriptors),
    }
    arrays = {
        key: np.zeros((len(smiles), widths[key]), np.float32)
        for key in widths
        if key in needed
    }
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text) if text is not None else None
        if mol is None:
            continue
        arrays["morgan"][i] = MORGAN.GetFingerprintAsNumPy(mol)
        if "avalon" in needed:
            DataStructs.ConvertToNumpyArray(
                pyAvalonTools.GetAvalonFP(mol, nBits=512), arrays["avalon"][i]
            )
        if "maccs" in needed:
            DataStructs.ConvertToNumpyArray(
                MACCSkeys.GenMACCSKeys(mol), arrays["maccs"][i]
            )
        if "erg" in needed:
            try:
                values = np.asarray(
                    rdReducedGraphs.GetErGFingerprint(mol), dtype=np.float32
                )[:315]
                arrays["erg"][i, : values.size] = values
            except Exception:
                # Retain the locked recipe's zero vector on RDKit failure.
                pass
        if "desc" in needed:
            for j, fn in enumerate(descriptors):
                try:
                    value = fn(mol)
                    if value is not None and np.isfinite(value):
                        arrays["desc"][i, j] = value
                except Exception:
                    pass
    if "desc" in needed:
        np.nan_to_num(arrays["desc"], copy=False, nan=0, posinf=0, neginf=0)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


class MolecularReader:
    """Keep the training fingerprints and labels used by the inference recipe."""

    def __init__(self, method, train, labels, *, classification, q=8):
        keys = {
            ANA: ("morgan",),
            LEGACY_READER: ("morgan",),
            ENSEMBLE: ("morgan", "avalon", "maccs", "erg"),
            MULTI: ("morgan", "avalon", "maccs", "erg"),
            TINY4: ("morgan", "avalon", "erg", "desc"),
        }[method]
        self.train = {key: train[key] for key in keys}
        self.labels = labels
        self.method = method
        self.classification = classification
        self.q = q
        self.reader = None
        if method == TINY4:
            descriptors = self.train["desc"]
            self.descriptor_mean = descriptors.mean(0)
            self.descriptor_std = descriptors.std(0).clamp(min=1e-6)
            self.train["desc"] = (
                descriptors - self.descriptor_mean
            ) / self.descriptor_std
        if method in (TINY4, LEGACY_READER):
            train_features = self.features(train, leave_self_out=True)
            self.reader = fit_reader(
                train_features, labels.numpy(), classification=classification
            )

    @property
    def learned_parameters(self):
        if self.reader is None:
            return 0
        estimator = self.reader.steps[-1][1]
        return estimator.coef_.size + np.size(estimator.intercept_)

    @property
    def inference_bytes(self):
        tensors = [*self.train.values(), self.labels]
        if self.method == TINY4:
            tensors.extend((self.descriptor_mean, self.descriptor_std))
        size = sum(tensor.nbytes for tensor in tensors)
        if self.reader is not None:
            scaler, estimator = (step for _, step in self.reader.steps)
            size += sum(
                np.asarray(value).nbytes
                for value in (
                    scaler.mean_,
                    scaler.var_,
                    scaler.scale_,
                    estimator.coef_,
                    estimator.intercept_,
                )
            )
            if self.classification:
                size += estimator.classes_.nbytes
        return size

    def features(self, query, *, leave_self_out=False):
        outputs = []
        n = len(query["morgan"])
        for start in range(0, n, 512):
            stop = min(start + 512, n)
            sim = {}
            for key, train in self.train.items():
                batch = query[key][start:stop]
                if key == "desc":
                    batch = (batch - self.descriptor_mean) / self.descriptor_std
                matrix = (
                    cosine(batch, train)
                    if key in ("desc", "erg")
                    else tanimoto(batch, train)
                )
                if leave_self_out:
                    rows = torch.arange(stop - start)
                    matrix[rows, rows + start] = 0
                sim[key] = matrix
            sm = sim["morgan"]
            if self.method == ANA:
                output = weighted_mean(knn_w(sm, self.q, None), self.labels)
            elif self.method == ENSEMBLE:
                output = torch.stack(
                    [
                        weighted_mean(knn_w(sim[key], 8, None), self.labels)
                        for key in ("morgan", "avalon", "maccs", "erg")
                    ]
                ).mean(0)
            elif self.method == MULTI:
                average = (sm + sim["avalon"] + sim["maccs"] + sim["erg"]) / 4.0
                output = weighted_mean(knn_w(average, 8, None), self.labels)
            elif self.method == TINY4:
                weights = knn_w(sm, 8, None)
                average = (sm + sim["avalon"] + sim["erg"]) / 3.0
                output = torch.stack(
                    [
                        weighted_mean(weights, self.labels),
                        local_linear(sm, weights, self.labels),
                        weighted_mean(knn_w(average, 8, None), self.labels),
                        weighted_mean(knn_w(sim["desc"], 8, None), self.labels),
                    ],
                    1,
                )
            else:
                weights = [sm**q for q in POWERS]
                output = torch.stack(
                    [
                        *[weighted_mean(w, self.labels) for w in weights],
                        *[torch.log1p(w.sum(1)) for w in weights],
                        sm.max(1).values,
                    ],
                    1,
                )
            outputs.append(output.numpy())
        return np.concatenate(outputs)

    def predict(self, query):
        features = self.features(query)
        if self.reader is None:
            return features
        return predict_reader(self.reader, features, classification=self.classification)

    def timed_prediction(self, query):
        # Accumulate enough process CPU time to resolve Windows clock granularity.
        start = process_time_ns()
        prediction = self.predict(query)
        elapsed = process_time_ns() - start
        count = 1
        while elapsed < 50_000_000:
            self.predict(query)
            count += 1
            elapsed = process_time_ns() - start
        return prediction, elapsed / (count * len(prediction))
