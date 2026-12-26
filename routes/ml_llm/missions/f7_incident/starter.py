"""Offline validation hit 99%. Production is guessing at 50%, and batching changes predictions. Three leakage bugs."""
import torch
import torch.nn as nn


def scale_columns(x, n_train):
    """x: (b, rows, feats) -> (b, rows, feats). Standardise every column using training rows only, clip to +-5."""
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True) + 1e-6
    return ((x - mean) / std).clamp(-5, 5)


def table_mask(n_train, n_rows, device=None):
    """Returns bool mask (n_rows, n_rows), True = may attend. Every row reads training rows; each test row also reads itself only."""
    return torch.ones(n_rows, n_rows, dtype=torch.bool, device=device)


class TableModel(nn.Module):
    """One token per row. encoder(x, mask) is a transformer without positions."""

    def __init__(self, encoder, feats, dim, classes=2):
        super().__init__()
        self.encoder, self.classes = encoder, classes
        self.features = nn.Linear(feats, dim)
        self.label = nn.Embedding(classes + 1, dim)  # extra entry = unknown
        self.head = nn.Linear(dim, classes)

    def forward(self, x, y, n_train):
        """x (b, rows, feats), y (b, rows). Returns logits for the test rows, (b, rows - n_train, classes)."""
        known = y.clone()
        known[:, n_train:] = self.classes
        h = self.features(scale_columns(x, n_train)) + self.label(y)
        h = self.encoder(h, table_mask(n_train, x.shape[1], x.device))
        return self.head(h[:, n_train:])
