"""Prepare Diabetes 130-US: patient-level dedup, cleaning, fixed splits.

    python -m data.prepare

Writes data/processed/{train,test,holdout}.csv, split_indices.json, meta.json.
Implements the "Data preparation" section of the pilot plan.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (DIAG_COLS, MISSING, NUM_COLS, PROCESSED, RAW_DIABETES, RAW_ICD9,  # noqa: E402
                    TARGET, category_of, code_to_key, key_to_code)

SPLIT_SEED = 0


def public_code_keys():
    """Keys of the public vocabulary (kept in sync with codes/embed_icd9.py)."""
    from codes.embed_icd9 import build_vocabulary, read_cms
    return set(build_vocabulary(read_cms(RAW_ICD9))["key"])


def main():
    df = pd.read_csv(RAW_DIABETES, dtype=str, keep_default_na=False)
    n_raw = len(df)

    # 1. first encounter of each patient -> one patient never sits in two splits
    df["encounter_id"] = df["encounter_id"].astype(int)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df.reset_index(drop=True)

    # 2. "?" -> its own category
    df = df.replace({"?": MISSING, "": MISSING})

    # 3. target: readmitted within 30 days
    df[TARGET] = (df[TARGET] == "<30").astype(int).astype(str)

    # 4. diagnosis codes -> canonical form. A code that is finer than the
    #    public vocabulary (only 365.44 in this dataset) is truncated to its
    #    3-character category, for *both* encodings.
    vocab = public_code_keys()
    n_truncated = 0
    for c in DIAG_COLS:
        keys = df[c].map(code_to_key)
        bad = ~keys.isin(vocab)
        n_truncated += int(bad.sum())
        keys = keys.where(~bad, keys.map(category_of))
        still_bad = ~keys.isin(vocab)
        assert not still_bad.any(), f"codes outside the public ICD-9 list: {keys[still_bad].unique()}"
        df[c] = keys.map(key_to_code)

    for c in NUM_COLS:
        df[c] = df[c].astype(int)

    # 5. fixed 50 / 25 / 25 split, stratified on the target, seed 0
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.5, random_state=SPLIT_SEED, stratify=df[TARGET])
    te, ho = train_test_split(rest, test_size=0.5, random_state=SPLIT_SEED, stratify=df[TARGET].iloc[rest])

    # 6. drop IDs, weight, and columns with a single value in the training split
    ids = df[["encounter_id", "patient_nbr"]].copy()
    df = df.drop(columns=["encounter_id", "patient_nbr", "weight"])
    constant = [c for c in df.columns if df[c].iloc[tr].nunique() <= 1]
    df = df.drop(columns=constant)

    cat_cols = [c for c in df.columns if c not in NUM_COLS + [TARGET]]
    columns = NUM_COLS + cat_cols + [TARGET]
    df = df[columns]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, ix in [("train", tr), ("test", te), ("holdout", ho)]:
        df.iloc[ix].to_csv(PROCESSED / f"{name}.csv", index=False)
    (PROCESSED / "split_indices.json").write_text(json.dumps({
        "seed": SPLIT_SEED,
        "note": "values are encounter_id of the first encounter of each patient",
        "train": ids["encounter_id"].iloc[tr].tolist(),
        "test": ids["encounter_id"].iloc[te].tolist(),
        "holdout": ids["encounter_id"].iloc[ho].tolist(),
    }))
    meta = {
        "n_raw_encounters": n_raw,
        "n_patients": len(df),
        "n_train": len(tr), "n_test": len(te), "n_holdout": len(ho),
        "positive_rate_train": float((df[TARGET].iloc[tr] == "1").mean()),
        "columns": columns, "num_cols": NUM_COLS, "cat_cols": cat_cols, "target": TARGET,
        "dropped_constant_in_train": constant,
        "n_diag_values_truncated_to_category": n_truncated,
        "diag_cardinality_train": {c: int(df[c].iloc[tr].nunique()) for c in DIAG_COLS},
        "diag_cardinality_all": {c: int(df[c].nunique()) for c in DIAG_COLS},
    }
    (PROCESSED / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("columns", "cat_cols")}, indent=2))


if __name__ == "__main__":
    main()
