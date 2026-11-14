"""Encode ICD-9 codes as vectors and decode vectors to the nearest public code.

    python -m codes.decode          # round-trip test (plan: target >= 99 %)

Decoding searches the full public vocabulary built by codes/embed_icd9.py, not
the codes seen in the private data, so it reveals nothing private.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CODE_ARTIFACTS, DIAG_COLS  # noqa: E402


class CodeBook:
    def __init__(self, dim=16):
        z = np.load(CODE_ARTIFACTS / f"icd9_vocab_d{dim}.npz")
        self.dim = dim
        self.codes = z["codes"].astype(str)
        self.emb = z["emb"].astype(np.float32)
        self._index = {c: i for i, c in enumerate(self.codes)}
        self._sq = (self.emb ** 2).sum(1)

    def encode(self, codes):
        return self.emb[[self._index[c] for c in codes]]

    def decode_index(self, x, chunk=8192):
        x = np.asarray(x, dtype=np.float32)
        out = np.empty(len(x), dtype=np.int64)
        for s in range(0, len(x), chunk):
            xs = x[s:s + chunk]
            out[s:s + chunk] = (self._sq[None, :] - 2.0 * xs @ self.emb.T).argmin(1)
        return out

    def decode(self, x):
        return self.codes[self.decode_index(x)]


def roundtrip(dim, noise=0.0, seed=0):
    """% of codes recovered after encode -> (+ noise) -> nearest-neighbour decode."""
    from common import load_split
    cb = CodeBook(dim)
    rng = np.random.default_rng(seed)

    def rate(codes):
        x = cb.encode(codes)
        if noise:
            x = x + noise * rng.standard_normal(x.shape).astype(np.float32)
        return float((cb.decode(x) == np.asarray(codes)).mean() * 100)

    train = load_split("train")
    out = {"vocab_codes": rate(cb.codes)}
    for c in DIAG_COLS:
        out[f"train_rows_{c}"] = rate(train[c].to_numpy())
    out["train_unique_codes"] = rate(np.unique(train[DIAG_COLS].to_numpy().ravel()))
    return out


def main():
    report = {}
    for dim in (8, 16, 32):
        if not (CODE_ARTIFACTS / f"icd9_vocab_d{dim}.npz").exists():
            continue
        report[dim] = {f"noise_{s}": roundtrip(dim, s) for s in (0.0, 0.1, 0.25, 0.5)}
        r = report[dim]["noise_0.0"]
        print(f"d={dim:>2}: exact round trip  vocab {r['vocab_codes']:.2f}%  "
              f"train rows diag_1 {r['train_rows_diag_1']:.2f}%  "
              f"| with noise sd 0.25: {report[dim]['noise_0.25']['train_rows_diag_1']:.1f}%")
    (CODE_ARTIFACTS / "roundtrip.json").write_text(json.dumps(report, indent=2))
    worst = min(v for d in report.values() for v in d["noise_0.0"].values())
    print(f"worst exact round-trip rate: {worst:.2f}%  ->  {'PASS' if worst >= 99 else 'FAIL'} (target >= 99%)")


if __name__ == "__main__":
    main()
