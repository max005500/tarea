"""GRU that predicts a nonnegative scintillation index from temporal event bins."""

import torch
from torch import nn

from shebrnn.domain.scintillation import FEATURES


class ScintillationGRU(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("hidden_size debe ser un entero positivo.")
        self.gru = nn.GRU(len(FEATURES), hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, features, lengths):
        if features.ndim != 3 or features.shape[2] != len(FEATURES):
            raise ValueError("features debe tener forma [B, T, 7].")
        if lengths.shape != (features.shape[0],) or ((lengths < 1) | (lengths > features.shape[1])).any():
            raise ValueError("Longitudes incompatibles con features.")
        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu().long(), batch_first=True, enforce_sorted=False)
        _, state = self.gru(packed)
        return torch.nn.functional.softplus(self.head(state[-1])).squeeze(-1)
