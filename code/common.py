"""Shared paths, data loading and feature encoding for UNSW-NB15."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# The official release swaps the file names: "testing-set" holds the 175,341
# training records and "training-set" the 82,332 test records. We store them
# under their correct roles (see data/README.md for hashes).
FILES = {"train": DATA / "UNSW_NB15_train_175341.csv", "test": DATA / "UNSW_NB15_test_82332.csv"}

CAT = ["proto", "service", "state"]
DROP = ["id", "label", "attack_cat"]
# Features the three attacker actions can change.
MUTABLE = ["dur", "spkts", "sbytes", "rate", "sload", "dload", "smean", "sinpkt"]


def load_split(split: str) -> pd.DataFrame:
    """Read one split of UNSW-NB15 with clean column names."""
    df = pd.read_csv(FILES[split], encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


class Encoder:
    """log1p + standardisation for numeric features, one-hot for categorical ones.

    Fitted on training data only. The numeric part is also available as a
    differentiable torch function so attacks can work in raw (physical) units.
    """

    def fit(self, df: pd.DataFrame):
        """Learn the scaling and the category lists from the training records."""
        self.num = [c for c in df.columns if c not in CAT + DROP]
        logx = np.log1p(df[self.num].clip(lower=0).to_numpy(np.float64))
        self.mu, self.sd = logx.mean(0), logx.std(0) + 1e-6
        self.cats = {c: sorted(df[c].astype(str).unique()) for c in CAT}
        z = (logx - self.mu) / self.sd
        self.zmin, self.zmax = z.min(0), z.max(0)
        self.idx = {c: i for i, c in enumerate(self.num)}
        return self

    def raw(self, df):
        """Numeric features as a tensor, before encoding."""
        return torch.tensor(df[self.num].clip(lower=0).to_numpy(np.float64), dtype=torch.float32)

    def onehot(self, df):
        """One-hot encoding of the categorical features."""
        blocks = []
        for c in CAT:
            v = df[c].astype(str).to_numpy()
            blocks.append(np.stack([(v == k) for k in self.cats[c]], 1))
        return torch.tensor(np.concatenate(blocks, 1), dtype=torch.float32)

    def z(self, raw: torch.Tensor) -> torch.Tensor:
        """Encode raw features: log1p, then standardise."""
        mu = torch.as_tensor(self.mu, dtype=raw.dtype, device=raw.device)
        sd = torch.as_tensor(self.sd, dtype=raw.dtype, device=raw.device)
        return (torch.log1p(raw.clamp(min=0)) - mu) / sd

    def unz(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse of z: encoded features back to raw values."""
        mu = torch.as_tensor(self.mu, dtype=z.dtype, device=z.device)
        sd = torch.as_tensor(self.sd, dtype=z.dtype, device=z.device)
        return torch.expm1(z * sd + mu).clamp(min=0)

    @property
    def mutable_idx(self):
        """Column positions of the eight features that the actions change."""
        return [self.idx[c] for c in MUTABLE]
