import torch
import torch.nn as nn


def scale_columns(x, n_train):
    """x: (b, rows, feats) -> (b, rows, feats).
    Standardise each column using ONLY the training rows x[:, :n_train]:
    mean = x[:, :n_train].mean(dim=1, keepdim=True),
    std  = x[:, :n_train].std(dim=1, keepdim=True) + 1e-6  (unbiased=True default),
    then clamp ((x - mean) / std) to [-5, 5]."""
    # TODO 1: fit mean/std on x[:, :n_train] only, apply to all rows, clamp(-5, 5)
    raise NotImplementedError


def table_mask(n_train, n_rows, device=None):
    """Return bool mask (n_rows, n_rows) where True = may attend.
    2x2 block form:
      - all rows attend to training columns [:n_train]
      - test rows also attend to themselves (diagonal), never to other test rows."""
    # TODO 2: zeros bool (n_rows, n_rows) on device, set [:, :n_train] = True, OR with torch.eye
    raise NotImplementedError


class TableModel(nn.Module):
    """One token per row: Linear(z_i) + Embed(known_i).
    encoder(x, mask) is a transformer without positions, so shuffling training rows changes nothing."""

    def __init__(self, encoder, feats, dim, classes=2):
        super().__init__()
        self.encoder, self.classes = encoder, classes
        self.features = nn.Linear(feats, dim)
        self.label = nn.Embedding(classes + 1, dim)  # index `classes` means "unknown"
        self.head = nn.Linear(dim, classes)

    def forward(self, x, y, n_train):
        """x: (b, rows, feats), y: (b, rows) -> test logits (b, rows - n_train, classes)."""
        # TODO 3: y holds test labels too — clone y into `known`, set known[:, n_train:] = self.classes,
        #         and embed `known` instead of `y` so test labels never reach the encoder.
        h = self.features(scale_columns(x, n_train)) + self.label(y)
        h = self.encoder(h, table_mask(n_train, x.shape[1], x.device))
        return self.head(h[:, n_train:])
