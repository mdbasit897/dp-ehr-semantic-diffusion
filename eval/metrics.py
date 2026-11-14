"""Fidelity, utility and distance metrics, all in the original column space.

Every model is scored on its decoded synthetic table, so one-hot and semantic
models are judged on the same footing.
"""
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from common import DIAG_COLS, NUM_COLS, TARGET, load_meta

TOP_K_CODES = 50


def _cols():
    meta = load_meta()
    return list(NUM_COLS), meta["cat_cols"] + [TARGET]


# ------------------------------------------------------------------ fidelity
def tvd(a, b):
    p = pd.Series(a).value_counts(normalize=True)
    q = pd.Series(b).value_counts(normalize=True)
    idx = p.index.union(q.index)
    return 0.5 * float((p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())


def marginals(real, syn):
    num, cat = _cols()
    ks = {c: float(ks_2samp(real[c], syn[c]).statistic) for c in num}
    tv = {c: tvd(real[c], syn[c]) for c in cat}
    return dict(ks_mean=float(np.mean(list(ks.values()))),
                tvd_mean=float(np.mean(list(tv.values()))),
                ks_tvd_mean=float(np.mean(list(ks.values()) + list(tv.values()))),
                per_column={**ks, **tv})


def code_tvd(real, syn, col, k=TOP_K_CODES):
    """TVD over the k most frequent real codes of `col` plus one 'other' bin."""
    top = real[col].value_counts().index[:k]
    p = real[col].where(real[col].isin(top), "__other__")
    q = syn[col].where(syn[col].isin(top), "__other__")
    return tvd(p, q)


def _association_matrix(df, num, cat):
    """Pearson (num-num), correlation ratio (num-cat), Cramer's V (cat-cat)."""
    cols = num + cat
    m = np.eye(len(cols))
    x = df[num].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m[:len(num), :len(num)] = np.nan_to_num(np.corrcoef(x, rowvar=False))
    np.fill_diagonal(m, 1.0)
    codes = {c: pd.factorize(df[c])[0] for c in cat}
    n = len(df)
    for j, c in enumerate(cat):
        g, k = codes[c], codes[c].max() + 1
        cnt = np.bincount(g, minlength=k).astype(float)
        for i in range(len(num)):                      # correlation ratio eta
            v = x[:, i]
            means = np.bincount(g, weights=v, minlength=k) / cnt
            tot = ((v - v.mean()) ** 2).sum()
            eta = np.sqrt((cnt * (means - v.mean()) ** 2).sum() / tot) if tot > 0 else 0.0
            m[i, len(num) + j] = m[len(num) + j, i] = eta
        for j2 in range(j + 1, len(cat)):              # Cramer's V
            g2 = codes[cat[j2]]
            k2 = g2.max() + 1
            if min(k, k2) < 2:
                v_ = 0.0
            else:
                tab = np.bincount(g * k2 + g2, minlength=k * k2).reshape(k, k2).astype(float)
                exp = np.outer(tab.sum(1), tab.sum(0)) / n
                chi2 = ((tab - exp) ** 2 / np.where(exp > 0, exp, 1)).sum()
                v_ = np.sqrt(chi2 / (n * (min(k, k2) - 1)))
            m[len(num) + j, len(num) + j2] = m[len(num) + j2, len(num) + j] = v_
    return m


def correlation_difference(real, syn):
    num, cat = _cols()
    a, b = _association_matrix(real, num, cat), _association_matrix(syn, num, cat)
    off = ~np.eye(len(a), dtype=bool)
    return float(np.abs(a - b)[off].mean())


# ------------------------------------------------------------------- utility
def _xgb_features(frames):
    """Ordinal-encode categoricals with one shared, sorted category list."""
    num, cat = _cols()
    cat = [c for c in cat if c != TARGET]
    out = [f[num].astype(float).reset_index(drop=True) for f in frames]
    for c in cat:
        levels = np.unique(np.concatenate([f[c].to_numpy(str) for f in frames]))
        for o, f in zip(out, frames):
            o[c] = np.searchsorted(levels, f[c].to_numpy(str))
    return out


def tstr_auroc(train_like, test, threads=4):
    """Train XGBoost (fixed settings) on `train_like`, test on the real test split."""
    from xgboost import XGBClassifier
    y = train_like[TARGET].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return dict(auroc=0.5, degenerate_target=True, positive_rate=float(y.mean()))
    xtr, xte = _xgb_features([train_like, test])
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist", n_jobs=threads,
                        random_state=0, eval_metric="logloss")
    clf.fit(xtr, y)
    p = clf.predict_proba(xte)[:, 1]
    return dict(auroc=float(roc_auc_score(test[TARGET].astype(int), p)),
                degenerate_target=False, positive_rate=float(y.mean()))


# ------------------------------------------------------------------ distance
class GowerSpace:
    """Gower distance: range-scaled L1 on numeric columns + mismatch count on
    categorical columns, divided by the number of columns."""

    def __init__(self, reference):
        self.num, self.cat = _cols()
        x = reference[self.num].to_numpy(float)
        self.lo, self.rng = x.min(0), np.maximum(x.max(0) - x.min(0), 1e-9)
        self.levels = {c: {} for c in self.cat}

    def _encode(self, df):
        num = torch.tensor((df[self.num].to_numpy(float) - self.lo) / self.rng, dtype=torch.float32)
        idx = []
        for c in self.cat:
            lv = self.levels[c]
            col = df[c].to_numpy(str)
            for v in np.unique(col):
                lv.setdefault(v, len(lv))
            idx.append(np.fromiter((lv[v] for v in col), dtype=np.int64, count=len(col)))
        return num, torch.tensor(np.stack(idx, 1))

    def _onehot(self, idx):
        sizes = [len(self.levels[c]) for c in self.cat]
        off = torch.tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]))
        oh = torch.zeros(len(idx), int(sum(sizes)))
        oh.scatter_(1, idx + off, 1.0)
        return oh

    def nearest(self, queries, base, chunk=2048):
        """Distance from every row of `queries` to its nearest row of `base`."""
        qn, qi = self._encode(queries)
        bn, bi = self._encode(base)
        boh = self._onehot(bi).T.contiguous()
        d_cols = len(self.num) + len(self.cat)
        out = []
        for s in range(0, len(qn), chunk):
            match = self._onehot(qi[s:s + chunk]) @ boh
            d = torch.cdist(qn[s:s + chunk], bn, p=1) + (len(self.cat) - match)
            out.append((d.min(1).values / d_cols).numpy())
        return np.concatenate(out)


def evaluate(syn, train, test, threads=4):
    """All non-attack metrics for one synthetic table."""
    m = marginals(train, syn)
    out = dict(ks_mean=m["ks_mean"], tvd_mean=m["tvd_mean"], ks_tvd_mean=m["ks_tvd_mean"],
               corr_diff=correlation_difference(train, syn),
               code_tvd=code_tvd(train, syn, "diag_1"))
    for c in DIAG_COLS:
        out[f"code_tvd_{c}"] = code_tvd(train, syn, c)
        out[f"full_tvd_{c}"] = m["per_column"][c]
        out[f"n_distinct_{c}"] = int(syn[c].nunique())
        out[f"pct_codes_unseen_in_train_{c}"] = float((~syn[c].isin(train[c].unique())).mean() * 100)
    u = tstr_auroc(syn, test, threads)
    out.update(auroc=u["auroc"], auroc_degenerate_target=u["degenerate_target"],
               syn_positive_rate=u["positive_rate"])
    dcr = GowerSpace(train).nearest(syn, train)
    out.update(dcr_median=float(np.median(dcr)), dcr_p05=float(np.quantile(dcr, 0.05)),
               dcr_exact_copies_pct=float((dcr < 1e-9).mean() * 100))
    out["per_column"] = m["per_column"]
    return out
