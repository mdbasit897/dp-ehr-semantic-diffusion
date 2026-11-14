"""Turn the cleaned table into model inputs and back.

Two encodings of the diagnosis columns, everything else identical:

  onehot    diag_1..3 are ordinary categorical columns (multinomial diffusion
            over ~600-700 classes each)
  semantic  each diag column becomes `dim` continuous columns - the public
            text embedding of the code - and is decoded back to the nearest
            code in the full public ICD-9 list

Scalers and category lists are fitted on the training split and are NOT
privatised (stated as a limitation in the paper; prior work does the same).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from codes.decode import CodeBook
from common import DIAG_COLS, NUM_COLS, TARGET, load_meta


class TableCodec:
    def __init__(self, encoding="onehot", emb_dim=16, seed=0):
        assert encoding in ("onehot", "semantic")
        self.encoding, self.emb_dim, self.seed = encoding, emb_dim, seed
        meta = load_meta()
        self.columns = meta["columns"]
        self.num_cols = list(NUM_COLS)
        cats = meta["cat_cols"] + [TARGET]
        self.cat_cols = [c for c in cats if not (encoding == "semantic" and c in DIAG_COLS)]
        self.codebook = CodeBook(emb_dim) if encoding == "semantic" else None

    # ------------------------------------------------------------------ fit
    def fit(self, train):
        n = len(train)
        self.qt = QuantileTransformer(
            output_distribution="normal", n_quantiles=max(min(n // 30, 1000), 10),
            subsample=int(1e9), random_state=self.seed)
        x = train[self.num_cols].to_numpy(np.float64)
        # TabDDPM-style tiny jitter so heavily tied integer columns stay invertible
        rng = np.random.default_rng(self.seed)
        self.qt.fit(x + 1e-3 * rng.standard_normal(x.shape))
        self.num_min, self.num_max = x.min(0), x.max(0)
        self.categories = {c: np.sort(train[c].unique()) for c in self.cat_cols}
        self.num_classes = np.array([len(self.categories[c]) for c in self.cat_cols])
        return self

    @property
    def n_num(self):
        return len(self.num_cols) + (len(DIAG_COLS) * self.emb_dim if self.codebook else 0)

    def x0_bounds(self):
        """Public per-column range of the continuous model inputs."""
        from scipy.stats import norm
        b = float(norm.ppf(1 - 1e-7))          # sklearn's clip for output_distribution="normal"
        lo, hi = [-b] * len(self.num_cols), [b] * len(self.num_cols)
        if self.codebook:
            e_lo, e_hi = self.codebook.emb.min(0).tolist(), self.codebook.emb.max(0).tolist()
            lo += e_lo * len(DIAG_COLS)
            hi += e_hi * len(DIAG_COLS)
        return np.array(lo), np.array(hi)

    # ------------------------------------------------------------ transform
    def transform(self, df):
        """-> float32 array [numeric | (semantic code vectors) | categorical indices]."""
        parts = [self.qt.transform(df[self.num_cols].to_numpy(np.float64))]
        if self.codebook:
            parts += [self.codebook.encode(df[c].to_numpy()) for c in DIAG_COLS]
        cat = np.stack([np.searchsorted(self.categories[c], df[c].to_numpy())
                        for c in self.cat_cols], axis=1)
        return np.concatenate(parts + [cat], axis=1).astype(np.float32)

    def inverse(self, x):
        """Model output -> DataFrame in the original column space."""
        x = np.asarray(x)
        k = len(self.num_cols)
        num = self.qt.inverse_transform(x[:, :k].astype(np.float64))
        num = np.clip(np.rint(num), self.num_min, self.num_max).astype(int)
        out = {c: num[:, i] for i, c in enumerate(self.num_cols)}
        if self.codebook:
            for j, c in enumerate(DIAG_COLS):
                s = k + j * self.emb_dim
                out[c] = self.codebook.decode(x[:, s:s + self.emb_dim])
        cat = np.rint(x[:, self.n_num:]).astype(int)
        for i, c in enumerate(self.cat_cols):
            out[c] = self.categories[c][np.clip(cat[:, i], 0, len(self.categories[c]) - 1)]
        return pd.DataFrame(out)[self.columns]
