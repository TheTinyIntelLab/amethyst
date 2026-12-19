"""NAL operators over binary evidence profiles."""

from dataclasses import dataclass

import numpy as np
import torch

from amethyst.torch_kernels import diag0, knn_w, tanimoto

OPERATORS = ("analogy", "induction", "deduction", "abduction", "exemplification")


@dataclass
class OperatorBank:
    profiles: np.ndarray
    effects: np.ndarray
    weights: tuple[np.ndarray, np.ndarray]
    values: dict[str, np.ndarray]

    @classmethod
    def compile(cls, profiles, effects, *, q=8, k=25):
        matrix = torch.from_numpy(profiles)
        similarity = diag0(tanimoto(matrix, matrix))
        wq = knn_w(similarity, q, k)
        w2q = knn_w(similarity, 2 * q, k)
        evidence = wq @ matrix
        evidence2 = w2q @ matrix
        horizon = wq.sum(1, keepdim=True) + 1e-9
        values = {
            "analogy": (evidence / horizon).numpy(),
            "induction": (evidence2 / (evidence + 1e-9)).numpy(),
            "deduction": (evidence2 / horizon).numpy(),
            "abduction": (evidence / (evidence + 1)).numpy(),
            "exemplification": np.log1p(evidence).numpy(),
        }
        return cls(profiles, effects, (wq.numpy(), w2q.numpy()), values)

    def lookup(self, drugs, effects, names=OPERATORS):
        columns = np.searchsorted(self.effects, effects)
        inside = columns < len(self.effects)
        inside[inside] = self.effects[columns[inside]] == effects[inside]
        result = np.zeros((len(drugs), len(names)), np.float32)
        for index, name in enumerate(names):
            result[inside, index] = self.values[name][drugs[inside], columns[inside]]
            if name != "exemplification":
                channel = np.clip(result[:, index], 0, 1)
                result[:, index] = np.log((channel + 1e-4) / (1 - channel + 1e-4))
        return result

    def inference_bytes(self, names=OPERATORS):
        count = 1 if names == ("analogy",) else 2
        return (
            self.profiles.nbytes
            + self.effects.nbytes
            + sum(weights.nbytes for weights in self.weights[:count])
            + sum(self.values[name].nbytes for name in names)
        )
