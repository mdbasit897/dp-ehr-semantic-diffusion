"""Semantic code embeddings (C1-lite): public ICD-9 descriptions -> vectors.

    python -m codes.embed_icd9            # builds dims 8, 16, 32

Everything here uses *public* information only: the CMS ICD-9-CM v32
description file and a public sentence-embedding model. No patient data is
read, so the encoding costs no privacy budget.

Vocabulary (what a generated vector can be decoded to)
------------------------------------------------------
Diabetes 130-US records diagnoses as 3-character ICD-9 categories ("428",
"V57", "E909"), except the diabetes block 250, which keeps its 4th/5th digit
("250.8", "250.83"). That format is part of the dataset's public
documentation, so the vocabulary is the *whole* public list at that
granularity - every category in ICD-9-CM, plus every code under 250 - and not
the subset of codes that happens to occur in the private data.

  * a code with its own CMS entry      -> embedding of its description
  * a category / sub-category without  -> mean embedding of all CMS codes
    its own entry (e.g. 428, 250.8)       under it (plan step 2)
  * "Missing"                          -> embedding of a fixed sentence
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CODE_ARTIFACTS, MISSING, RAW_ICD9, category_of, key_to_code  # noqa: E402

MODEL_NAME = "BAAI/bge-small-en-v1.5"
FINE_CATEGORIES = ("250",)          # categories the dataset keeps at full detail
MISSING_TEXT = "Diagnosis not recorded"
DIMS = (8, 16, 32)


def read_cms(path=RAW_ICD9):
    """CMS file: code (no decimal point), whitespace, long description; latin-1."""
    rows = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.rstrip()
            if line:
                key, desc = line.split(None, 1)
                rows.append((key.upper(), desc.strip()))
    cms = pd.DataFrame(rows, columns=["key", "description"])
    assert cms["key"].is_unique
    return cms


def build_vocabulary(cms):
    """One row per decodable code: key, display code, children (CMS row ids), label."""
    keys = cms["key"].to_numpy()
    pos = {k: i for i, k in enumerate(keys)}
    by_cat = {}
    for i, k in enumerate(keys):
        by_cat.setdefault(category_of(k), []).append(i)

    def entry(key, members):
        if key in pos:                      # the code has its own description
            return dict(key=key, children=[pos[key]], exact=True,
                        description=cms["description"].iat[pos[key]])
        first = cms["description"].iat[members[0]]
        return dict(key=key, children=members, exact=False,
                    description=f"[mean of {len(members)} codes] {first}")

    vocab = []
    for cat, members in by_cat.items():
        vocab.append(entry(cat, members))
        if cat in FINE_CATEGORIES:
            subs = {}
            for i in members:
                if len(keys[i]) > 3:
                    subs.setdefault(keys[i][:4], []).append(i)
            for sub, sub_members in subs.items():
                if sub != cat:
                    vocab.append(entry(sub, sub_members))
            vocab += [entry(keys[i], [i]) for i in members if len(keys[i]) == 5]
    v = pd.DataFrame(vocab).drop_duplicates("key").sort_values("key").reset_index(drop=True)
    v = pd.concat([v, pd.DataFrame([dict(key=MISSING, children=[], exact=True,
                                         description=MISSING_TEXT)])], ignore_index=True)
    v["code"] = v["key"].map(key_to_code)
    return v


def embed_texts(texts, threads=None):
    import torch
    from sentence_transformers import SentenceTransformer
    if threads:
        torch.set_num_threads(threads)
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return model.encode(list(texts), batch_size=256, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=list(DIMS))
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    from sklearn.decomposition import PCA

    CODE_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cms = read_cms()
    vocab = build_vocabulary(cms)

    cache = CODE_ARTIFACTS / "cms_bge_small.npy"
    if cache.exists():
        raw = np.load(cache)
    else:
        raw = embed_texts(list(cms["description"]) + [MISSING_TEXT], args.threads)
        np.save(cache, raw)
    cms_emb, missing_emb = raw[:-1], raw[-1]

    full = np.stack([missing_emb if k == MISSING else cms_emb[ch].mean(0)
                     for k, ch in zip(vocab["key"], vocab["children"])])
    full /= np.linalg.norm(full, axis=1, keepdims=True)
    is_code = (vocab["key"] != MISSING).to_numpy()

    report = {"model": MODEL_NAME, "n_cms_codes": len(cms), "n_vocab": len(vocab),
              "n_vocab_exact_description": int(vocab["exact"].sum()), "dims": {}}
    for d in args.dims:
        pca = PCA(n_components=d, random_state=0).fit(full[is_code])   # public code list only
        z = pca.transform(full)
        mu, sd = z[is_code].mean(0), z[is_code].std(0)
        z = (z - mu) / sd
        np.savez(CODE_ARTIFACTS / f"icd9_vocab_d{d}.npz",
                 keys=vocab["key"].to_numpy(str), codes=vocab["code"].to_numpy(str),
                 descriptions=vocab["description"].to_numpy(str), emb=z.astype(np.float32))
        report["dims"][d] = {"explained_variance": float(pca.explained_variance_ratio_.sum())}
        print(f"d={d}: vocab {z.shape}, PCA variance kept {pca.explained_variance_ratio_.sum():.3f}")
    vocab.drop(columns="children").to_csv(CODE_ARTIFACTS / "icd9_vocab.csv", index=False)
    (CODE_ARTIFACTS / "embed_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
