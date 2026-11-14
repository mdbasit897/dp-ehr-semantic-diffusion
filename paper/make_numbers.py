"""Every number quoted in the manuscript text, generated from the run outputs.

    python -m paper.make_numbers      # -> paper/out/numbers.tex

The manuscript never types a result by hand: it uses \\R{group}{eps}{metric} for
results and \\N{name} for facts about data, code and settings. Both macros stop
LaTeX with an error if a key was not generated here, so a missing or invented
number cannot slip into the PDF. Refuses to run unless all planned runs exist
(paper/guard.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CODE_ARTIFACTS, DIAG_COLS, PROCESSED, RESULTS, TARGET, load_meta, load_split  # noqa: E402
from paper.guard import require_complete  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "numbers.tex"
GROUP = {("ctgan", "onehot"): "ctgan", ("tvae", "onehot"): "tvae", ("dpgan", "onehot"): "dpgan",
         ("tabddpm", "onehot"): "onehot", ("tabddpm", "semantic"): "semantic"}
METRICS = ["ks_tvd_mean", "ks_mean", "tvd_mean", "corr_diff", "code_tvd", "auroc", "mia_auc",
           "dcr_median", "dcr_exact_copies_pct", "syn_positive_rate", "n_distinct_diag_1",
           "pct_codes_unseen_in_train_diag_1", "epsilon_spent"]


def f3(x):
    return f"{x:.3f}"


def intc(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def main():
    expected = require_complete()
    lines, N, R = [], {}, {}

    # ------------------------------------------------------------ data facts
    meta = load_meta()
    tr = load_split("train")
    N.update(nRaw=intc(meta["n_raw_encounters"]), nPatients=intc(meta["n_patients"]),
             nTrain=intc(meta["n_train"]), nTest=intc(meta["n_test"]), nHoldout=intc(meta["n_holdout"]),
             posRate=f"{100 * meta['positive_rate_train']:.1f}",
             nNum=str(len(meta["num_cols"])), nCat=str(len(meta["cat_cols"])),
             nCatOther=str(len(meta["cat_cols"]) - len(DIAG_COLS)),
             nCols=str(len(meta["columns"])), nDropped=str(len(meta["dropped_constant_in_train"])),
             diagMin=str(min(meta["diag_cardinality_train"].values())),
             diagMax=str(max(meta["diag_cardinality_train"].values())),
             nDistinctDiagOneReal=str(tr["diag_1"].nunique()),
             deltaInv=intc(meta["n_train"]))
    # ------------------------------------------------------------ code book
    emb = json.loads((CODE_ARTIFACTS / "embed_report.json").read_text())
    voc = pd.read_csv(CODE_ARTIFACTS / "icd9_vocab.csv", dtype=str, keep_default_na=False)
    codes = voc[voc["key"] != "Missing"]
    N.update(nCMS=intc(emb["n_cms_codes"]), nVocab=intc(emb["n_vocab"]), nVocabCodes=intc(len(codes)),
             nVocabExact=intc((codes["exact"] == "True").sum()),
             nVocabMean=intc((codes["exact"] == "False").sum()),
             pcaVarEight=f"{100 * emb['dims']['8']['explained_variance']:.1f}",
             pcaVarSixteen=f"{100 * emb['dims']['16']['explained_variance']:.1f}",
             pcaVarThirtyTwo=f"{100 * emb['dims']['32']['explained_variance']:.1f}")
    rt = json.loads((CODE_ARTIFACTS / "roundtrip.json").read_text())
    worst = min(v for d in rt.values() for v in d["noise_0.0"].values())
    N["roundTrip"] = f"{worst:.1f}"
    # ------------------------------------------------------------ model / DP settings (from configs)
    cfgs = {p.parent.name: json.loads(p.read_text()) for p in RESULTS.glob("tabddpm-*/config.json")}
    one = cfgs["tabddpm-onehot-epsinf-s0"]
    sem = cfgs["tabddpm-semantic-epsinf-s0"]
    s = one["settings"]
    N.update(dinOneHot=intc(one["d_in"]), dinSem=intc(sem["d_in"]),
             dinRatio=f"{one['d_in'] / sem['d_in']:.1f}",
             diagOneHotDims=intc(one["d_in"] - one["n_numeric_inputs"] - (sem["d_in"] - sem["n_numeric_inputs"])),
             catDimsSem=intc(sem["d_in"] - sem["n_numeric_inputs"]),
             gaussSem=str(sem["n_numeric_inputs"]),
             paramsOneHot=intc(one["n_parameters"]), paramsSem=intc(sem["n_parameters"]),
             layers="--".join(str(x) for x in s["d_layers"]), T=intc(s["num_timesteps"]),
             steps=intc(s["steps"]), batch=intc(s["batch_size"]), lr=f"{s['lr']:g}",
             epochs=str(s["epochs"]), clip=f"{s['max_grad_norm']:g}")
    dp = {k: v for k, v in cfgs.items() if v.get("epsilon")}
    q = {round(v["sample_rate"], 12) for v in dp.values()}
    steps = {v["dp_steps"] for v in dp.values()}
    assert len(q) == 1 and len(steps) == 1, (q, steps)
    q = q.pop()
    nb = round(1 / q)
    assert abs(q - 1 / nb) < 1e-12
    N.update(qInv=str(nb), dpSteps=str(steps.pop()), expBatch=f"{q * meta['n_train']:.0f}".replace(",", ""))
    for e, name in [(1.0, "One"), (8.0, "Eight")]:
        sig = {v["noise_multiplier"] for v in dp.values() if v["epsilon"] == e}
        spent = {v["epsilon_spent"] for v in dp.values() if v["epsilon"] == e}
        assert len(sig) == 1 and len(spent) == 1
        N[f"sigma{name}"] = f"{sig.pop():.2f}"
        N[f"epsSpent{name}"] = f"{spent.pop():.2f}"
    # ------------------------------------------------------------ results
    real = json.loads((RESULTS / "real-baseline" / "metrics.json").read_text())
    N.update(torAUROC=f3(real["train_on_real_auroc"]), dcrReal=f3(real["dcr_test_to_train_median"]))
    for k in ["ks_tvd_mean", "corr_diff", "code_tvd"]:
        R[("real", "inf", k, "mean")] = f3(real["real_test_vs_train"][k])
    runs = []
    for rid in expected:
        m = json.loads((RESULTS / rid / "metrics.json").read_text())
        m["group"] = GROUP[(m["model"], m["encoding"])]
        m["eps"] = "inf" if str(m["epsilon"]) == "inf" else f"{float(m['epsilon']):g}"
        m["d"] = m.get("emb_dim") or 16
        runs.append(m)
    df = pd.DataFrame(runs)
    for (g, e, d), grp in df.groupby(["group", "eps", "d"]):
        tag = g if d == 16 else f"{g}d{d}"
        for k in METRICS:
            if k not in grp or grp[k].isna().any():
                continue
            v = grp[k].astype(float).to_numpy()
            if k in ("syn_positive_rate",):
                v = 100 * v
            fmt = (lambda x: f"{x:,.1f}".replace(",", "{,}")) if k in (
                "syn_positive_rate", "pct_codes_unseen_in_train_diag_1", "dcr_exact_copies_pct",
                "n_distinct_diag_1") else f3
            R[(tag, e, k, "mean")] = fmt(v.mean())
            if len(v) > 1:
                R[(tag, e, k, "sd")] = fmt(v.std(ddof=1))
            R[(tag, e, k, "n")] = str(len(v))
    main = df[df["d"] == 16]
    N.update(miaMin=f3(main.groupby(["group", "eps"])["mia_auc"].mean().min()),
             miaMax=f3(main.groupby(["group", "eps"])["mia_auc"].mean().max()),
             embDim=str(sem["emb_dim"]), nTrunc=str(meta["n_diag_values_truncated_to_category"]),
             nRuns=str(len(expected)), nSeeds=str(int(main.groupby(["group", "eps"]).size().max())))
    # share of rows covered by the 12 most frequent real diag_1 codes (Fig. 3)
    top = list(tr["diag_1"].value_counts().index[:12])
    N["topShareReal"] = f"{100 * tr['diag_1'].isin(top).mean():.1f}"
    dt = {c: str for c in meta["cat_cols"] + [TARGET]}
    for g in ["onehot", "semantic"]:
        for e in ["inf", "8", "1"]:
            sh = []
            for sd in range(3):
                rid = f"tabddpm-{g}-eps{e}-s{sd}"
                syn = pd.read_csv(RESULTS / rid / "synthetic.csv", dtype=dt, keep_default_na=False)
                sh.append(100 * syn["diag_1"].isin(top).mean())
            R[(g, e, "top12_share", "mean")] = f"{np.mean(sh):.1f}"
            R[(g, e, "top12_share", "sd")] = f"{np.std(sh, ddof=1):.1f}"

    # ------------------------------------------------------------ write
    lines = ["% AUTO-GENERATED by paper/make_numbers.py from results/, data/ and codes/. Do not edit.",
             r"\makeatletter",
             r"\newcommand{\N}[1]{\@ifundefined{N@#1}{\errmessage{Missing generated number N:#1}}{\@nameuse{N@#1}}}",
             r"\newcommand{\R}[4][mean]{\@ifundefined{R@#2@#3@#4@#1}{\errmessage{Missing generated result #2:#3:#4:#1}}{\@nameuse{R@#2@#3@#4@#1}}}",
             r"\newcommand{\RS}[3]{\R{#1}{#2}{#3}\ensuremath{\,\pm\,}\R[sd]{#1}{#2}{#3}}"]
    for k, v in sorted(N.items()):
        lines.append(rf"\@namedef{{N@{k}}}{{{v}}}")
    for (g, e, k, stat), v in sorted(R.items()):
        lines.append(rf"\@namedef{{R@{g}@{e}@{k}@{stat}}}{{{v}}}")
    lines.append(r"\makeatother")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT}: "
          f"{len(N)} facts, {len(R)} result values")


if __name__ == "__main__":
    main()
