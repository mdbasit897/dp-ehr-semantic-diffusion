"""Classic and DP baselines through synthcity (matrix rows 1-3).

All baselines see the diagnosis codes as ordinary categorical (one-hot) columns.
Epoch counts are reduced from synthcity's defaults so that a run finishes in
about an hour on CPU; the values are written to each run's config.json.
"""
import numpy as np
import pandas as pd

from common import NUM_COLS, load_meta

SETTINGS = {
    "ctgan":   dict(n_iter=150, batch_size=500),
    "tvae":    dict(n_iter=150, batch_size=500),
    "dpgan":   dict(n_iter=30, batch_size=500, dp_max_grad_norm=1.0),
    "pategan": dict(n_iter=30, batch_size=500),
}


def fit_sample(model, train, n, seed, eps=None, delta=None, overrides=None):
    import torch
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader

    kw = dict(SETTINGS[model], random_state=seed, device=torch.device("cpu"))
    kw.update(overrides or {})
    if model in ("dpgan", "pategan"):
        assert eps is not None, f"{model} needs a finite epsilon"
        kw.update(epsilon=float(eps), delta=delta)
    if model in ("ctgan", "dpgan", "tvae"):
        kw.update(patience=10_000)          # fixed budget, no early stopping
    plugin = Plugins().get(model, **kw)

    meta = load_meta()
    df = train.copy()
    for c in NUM_COLS:
        df[c] = df[c].astype(float)
    plugin.fit(GenericDataLoader(df, target_column=meta["target"]))
    syn = plugin.generate(count=n, random_state=seed).dataframe()

    syn = syn[train.columns].copy()
    for c in NUM_COLS:
        lo, hi = train[c].min(), train[c].max()
        syn[c] = np.clip(np.rint(pd.to_numeric(syn[c])), lo, hi).astype(int)
    for c in syn.columns:
        if c not in NUM_COLS:
            syn[c] = syn[c].astype(str)
    info = dict(synthcity_settings={k: v for k, v in kw.items() if k != "device"})
    if model in ("dpgan", "pategan"):
        info.update(epsilon_target=float(eps), delta=delta,
                    note="privacy accounting is synthcity's own (Opacus / PATE moments)")
    return syn.reset_index(drop=True), info
