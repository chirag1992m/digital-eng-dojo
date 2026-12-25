import torch
import torch.nn as nn


def scale_columns(x, n_train):
    """x (b, rows, feats). Standardise every column with the mean and std of the TRAINING rows only, clip to +-5."""
    # TODO 1
    raise NotImplementedError


def table_mask(n_train, n_rows, device=None):
    """(n_rows, n_rows), True = may attend. Every row reads the training rows. A test row also reads itself, no other test row."""
    # TODO 2
    raise NotImplementedError


class TableModel(nn.Module):
    """One token per row. encoder(x, mask) is a transformer without positions, so the order of the rows cannot matter."""

    def __init__(self, encoder, feats, dim, classes=2):
        super().__init__()
        self.encoder, self.classes = encoder, classes
        self.features = nn.Linear(feats, dim)
        self.label = nn.Embedding(classes + 1, dim)  # the extra entry means "unknown"
        self.head = nn.Linear(dim, classes)

    def forward(self, x, y, n_train):
        """x (b, rows, feats), y (b, rows). Returns logits for the test rows, (b, rows - n_train, classes)."""
        # TODO 3: y holds the test labels too. They must not reach the encoder.
        h = self.features(scale_columns(x, n_train)) + self.label(y)
        h = self.encoder(h, table_mask(n_train, x.shape[1], x.device))
        return self.head(h[:, n_train:])
