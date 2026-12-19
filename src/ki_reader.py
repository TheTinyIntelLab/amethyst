"""Fit and batch a fixed seed ensemble of KI token readers."""

import numpy as np
import torch

from amethyst.model import KnowledgeInterface, fit_interface


def fit_ensemble(features, tokens, labels, valid, seeds):
    x = torch.as_tensor(features, dtype=torch.float32)
    t = torch.as_tensor(tokens, dtype=torch.float32)[:, None, None, :]
    y = torch.as_tensor(labels, dtype=torch.float32)
    train = ~valid
    training = (x[train], t[train], torch.ones(int(train.sum()), 1), y[train])
    validation = (x[valid], t[valid], torch.ones(int(valid.sum()), 1), y[valid])
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = KnowledgeInterface(
            5, 1, tok_dim=t.shape[-1], hidden=16, psi_hidden=16, agg="sat"
        )
        fit_interface(
            model,
            *training,
            *validation,
            epochs=15,
            lr=3e-3,
            bs=4096,
            patience=3,
            seed=seed,
        )
        models.append(model)
    return models


@torch.no_grad()
def predict_ensemble(models, features, tokens):
    output = np.empty(len(features), np.float32)
    for start in range(0, len(output), 65536):
        batch = slice(start, start + 65536)
        x = torch.as_tensor(features[batch], dtype=torch.float32)
        t = torch.as_tensor(tokens[batch], dtype=torch.float32)[:, None, None, :]
        mask = torch.ones(len(x), 1)
        predictions = [torch.sigmoid(model(x, t, mask)).numpy() for model in models]
        output[batch] = np.mean(predictions, axis=0)
    return output
