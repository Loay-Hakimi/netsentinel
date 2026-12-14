"""A small PyTorch MLP classifier with a scikit-learn-style interface.

Kept deliberately compact and CPU-friendly (trains in a couple of minutes on
NSL-KDD without a GPU), while still being a genuine neural network: two hidden
layers, ReLU, dropout, class-weighted cross-entropy to cope with the severe
class imbalance (U2R has only tens of samples), and fixed seeds for
reproducibility.

Exposes ``fit`` / ``predict`` / ``predict_proba`` so the rest of the codebase
treats it exactly like the classical baselines.
"""

from __future__ import annotations

import numpy as np

try:  # torch is optional at import time so the classical pipeline still runs.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only when torch is absent
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch is not installed. Install it with "
            "`pip install torch --index-url https://download.pytorch.org/whl/cpu` "
            "or train only the classical models (random_forest, xgboost)."
        )


if TORCH_AVAILABLE:

    class _MLP(nn.Module):
        def __init__(self, in_dim: int, num_classes: int, hidden=(128, 64), dropout=0.2):
            super().__init__()
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, num_classes))
            self.net = nn.Sequential(*layers)

        def forward(self, x):  # noqa: D102
            return self.net(x)


class MLPClassifier:
    """scikit-learn-style wrapper around a PyTorch MLP."""

    def __init__(
        self,
        epochs: int = 15,
        batch_size: int = 512,
        lr: float = 1e-3,
        hidden: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
        class_weighted: bool = True,
        seed: int = 42,
        verbose: bool = False,
    ):
        _require_torch()
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden = hidden
        self.dropout = dropout
        self.class_weighted = class_weighted
        self.seed = seed
        self.verbose = verbose
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: _MLP | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MLPClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.classes_ = np.unique(y)
        num_classes = int(self.classes_.max()) + 1
        in_dim = x.shape[1]
        self._model = _MLP(in_dim, num_classes, self.hidden, self.dropout).to(self.device)

        weight = None
        if self.class_weighted:
            counts = np.bincount(y, minlength=num_classes).astype(np.float64)
            inv = np.where(counts > 0, counts.sum() / (num_classes * counts), 0.0)
            weight = torch.tensor(inv, dtype=torch.float32, device=self.device)

        criterion = nn.CrossEntropyLoss(weight=weight)
        optim = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        ds = TensorDataset(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            total = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optim.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                optim.step()
                total += loss.item() * len(xb)
            if self.verbose:
                print(f"  epoch {epoch + 1}/{self.epochs}  loss={total / len(ds):.4f}")
        return self

    def _logits(self, x: np.ndarray) -> "torch.Tensor":
        assert self._model is not None, "call fit() first"
        self._model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.batch_size):
                xb = torch.tensor(x[i : i + self.batch_size], dtype=torch.float32).to(self.device)
                out.append(self._model(xb).cpu())
        return torch.cat(out, dim=0)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.softmax(self._logits(x), dim=1).numpy()

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._logits(x).argmax(dim=1).numpy()
