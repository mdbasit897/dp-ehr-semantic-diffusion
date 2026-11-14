"""results/ -> summary CSV, LaTeX + Markdown tables, privacy-utility figure, verdict.

    python -m paper.make_tables

Outputs (paper/out/):
    runs.csv              one line per run
    summary.csv           mean and sd over seeds
    table_main.tex/.md    Table I  - models x metrics, grouped by epsilon
    table_ablation.tex/.md Table II - embedding size at epsilon = 8
    fig_privacy_utility.pdf/.png   Fig. 2
    verdict.md            row 7 vs row 5 with the plan's tie rule
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, RESULTS  # noqa: E402

OUT = REPO / "paper" / "out"

# metric key -> (column header, higher is better?)
METRICS = {
    "ks_tvd_mean": ("KS/TVD", False),
    "corr_diff": ("Corr. diff.", False),
    "code_tvd": ("Code TVD", False),
    "auroc": ("AUROC", True),
    "mia_auc": ("MIA AUC", None),          # best = closest to 0.5
}
EXTRA = ["ks_mean", "tvd_mean", "dcr_median", "dcr_exact_copies_pct", "epsilon_spent",
         "full_tvd_diag_1", "pct_codes_unseen_in_train_diag_1", "syn_positive_rate", "train_seconds"]
NAMES = {
    ("ctgan", "onehot"): "CTGAN",
    ("tvae", "onehot"): "TVAE",
    ("dpgan", "onehot"): "DP-GAN",
    ("pategan", "onehot"): "PATE-GAN",
    ("tabddpm", "onehot"): "TabDDPM (one-hot)",
    ("tabddpm", "semantic"): "Ours (semantic codes)",
}
ORDER = list(NAMES.values())
EPS_ORDER = ["inf", 8.0, 3.0, 1.0]
UP, DOWN = r"$\uparrow$", r"$\downarrow$"


def load_runs():
    rows = []
    for f in sorted(RESULTS.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if "model" not in m or "smoke" in m.get("run_id", ""):
            continue
        m.pop("per_column", None)
        m["method"] = NAMES[(m["model"], m["encoding"])]
        m["emb_dim"] = m.get("emb_dim") or 0
        m["epsilon"] = str(m["epsilon"]) if m["epsilon"] == "inf" else str(float(m["epsilon"]))
        rows.append(m)
    return pd.DataFrame(rows)


def eps_label(e, tex=False):
    if e == "inf":
        return r"$\infty$" if tex else "∞"
    return f"{float(e):g}"


def fmt(mean, sd, n):
    return f"{mean:.3f}" if n < 2 else f"{mean:.3f} ± {sd:.3f}"


def summarise(runs):
    keys = list(METRICS) + [k for k in EXTRA if k in runs]
    g = runs.groupby(["epsilon", "method", "emb_dim"], dropna=False)
    s = g[keys].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_seeds"] = g.size()
    return s.reset_index()


def best_in_group(block, key, higher):
    v = block[f"{key}_mean"]
    if higher is None:
        return (v - 0.5).abs().idxmin()
    return v.idxmax() if higher else v.idxmin()


def main_table(summary, real):
    main = summary[summary["emb_dim"].isin([0, 16])]
    md = ["| ε | Model | " + " | ".join(f"{h} {'↑' if hi else '↓' if hi is False else '→0.5'}"
                                         for h, hi in METRICS.values()) + " | seeds |",
          "|---|---|" + "---|" * (len(METRICS) + 1)]
    tex = [r"\begin{tabular}{ll" + "c" * len(METRICS) + "}", r"\toprule",
           r"$\varepsilon$ & Model & " + " & ".join(
               h + " " + (UP if hi else DOWN if hi is False else "")
               for h, hi in METRICS.values()) + r" \\", r"\midrule"]
    for e in EPS_ORDER:
        block = main[main["epsilon"].astype(str) == str(e)]
        if block.empty:
            continue
        block = block.set_index("method").reindex([m for m in ORDER if m in set(block["method"])])
        best = {k: best_in_group(block, k, hi) for k, (_, hi) in METRICS.items()}
        for i, (name, r) in enumerate(block.iterrows()):
            cells_md, cells_tex = [], []
            for k in METRICS:
                c = fmt(r[f"{k}_mean"], r[f"{k}_std"], r["n_seeds"])
                cells_md.append(f"**{c}**" if best[k] == name else c)
                ct = c.replace("±", r"$\pm$")
                cells_tex.append(r"\textbf{" + ct + "}" if best[k] == name else ct)
            md.append(f"| {eps_label(e)} | {name} | " + " | ".join(cells_md) + f" | {int(r['n_seeds'])} |")
            tex.append((eps_label(e, True) if i == 0 else "") + f" & {name} & " + " & ".join(cells_tex) + r" \\")
        tex.append(r"\midrule")
    ref = real["real_test_vs_train"]
    md.append(f"| – | Real data (test split vs. train) | {ref['ks_tvd_mean']:.3f} | {ref['corr_diff']:.3f} | "
              f"{ref['code_tvd']:.3f} | {real['train_on_real_auroc']:.3f} | – | – |")
    tex.append(f"-- & Real data & {ref['ks_tvd_mean']:.3f} & {ref['corr_diff']:.3f} & {ref['code_tvd']:.3f} & "
               f"{real['train_on_real_auroc']:.3f} & -- " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(md), "\n".join(tex)


def ablation_table(summary):
    ab = summary[(summary["method"] == NAMES[("tabddpm", "semantic")])
                 & (summary["epsilon"].astype(str) == "8.0")].sort_values("emb_dim")
    # means only: the d = 16 row repeats Table I (semantic codes, eps = 8), where its SD is shown
    md = ["| Embedding size | " + " | ".join(h for h, _ in METRICS.values()) + " | seeds |",
          "|---|" + "---|" * (len(METRICS) + 1)]
    tex = [r"\begin{tabular}{c" + "c" * len(METRICS) + "c}", r"\toprule",
           "$d$ & " + " & ".join(h for h, _ in METRICS.values()) + r" & Seeds \\", r"\midrule"]
    for _, r in ab.iterrows():
        cells = [f"{r[f'{k}_mean']:.3f}" for k in METRICS]
        md.append(f"| {int(r['emb_dim'])} | " + " | ".join(cells) + f" | {int(r['n_seeds'])} |")
        tex.append(f"{int(r['emb_dim'])} & " + " & ".join(cells) + f" & {int(r['n_seeds'])}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(md), "\n".join(tex)


def verdict(summary, real):
    """Row 7 vs row 5 at the same epsilon. Tie = difference below one sd (plan rule)."""
    main = summary[summary["emb_dim"].isin([0, 16])]
    lines = ["# Row 7 (ours + DP) vs. row 5 (one-hot + DP), same ε", "",
             "Tie rule from the plan: two numbers that differ by less than one standard "
             "deviation (the larger of the two) are a tie. No significance is claimed with 3 seeds.", "",
             "| ε | Metric | One-hot | Ours | Outcome |", "|---|---|---|---|---|"]
    score = {}
    for e in EPS_ORDER:
        b = main[main["epsilon"].astype(str) == str(e)].set_index("method")
        a, o = NAMES[("tabddpm", "onehot")], NAMES[("tabddpm", "semantic")]
        if a not in b.index or o not in b.index:
            continue
        for k, (h, hi) in METRICS.items():
            x, y = b.loc[a, f"{k}_mean"], b.loc[o, f"{k}_mean"]
            sd = np.nanmax([b.loc[a, f"{k}_std"], b.loc[o, f"{k}_std"], 0.0])
            dx, dy = (abs(x - 0.5), abs(y - 0.5)) if hi is None else (x, y)
            if abs(dx - dy) < sd:
                res = "tie"
            else:
                ours_better = dy > dx if hi else dy < dx
                res = "ours better" if ours_better else "one-hot better"
            score.setdefault(eps_label(e), {})[k] = res
            lines.append(f"| {eps_label(e)} | {h} | {x:.3f} | {y:.3f} | {res} |")
    lines.append("")
    for e, r in score.items():
        if e == "∞":
            continue
        wins = r["auroc"] == "ours better" and r["ks_tvd_mean"] != "one-hot better" \
            and r["code_tvd"] != "one-hot better" and r["mia_auc"] != "one-hot better"
        lines.append(f"- ε = {e}: the claim (better utility and fidelity, privacy not worse) "
                     f"**{'holds' if wins else 'does not hold'}**.")
    lines.append(f"\nTrain-on-real AUROC (ceiling): {real['train_on_real_auroc']:.3f}")
    return "\n".join(lines)


def main():
    from paper.guard import require_complete, verify_tables, write_provenance
    expected = require_complete()                  # stops here, writing nothing, if any run is missing
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    got = set(runs["run_id"])
    if got != set(expected):
        raise SystemExit(f"REFUSING: results/ holds runs outside the plan or misses some: "
                         f"extra={sorted(got - set(expected))} missing={sorted(set(expected) - got)}")
    real = json.loads((RESULTS / "real-baseline" / "metrics.json").read_text())
    runs.to_csv(OUT / "runs.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(OUT / "summary.csv", index=False)
    md, tex = main_table(summary, real)
    (OUT / "table_main.md").write_text(md + "\n")
    (OUT / "table_main.tex").write_text(tex + "\n")
    amd, atex = ablation_table(summary)
    (OUT / "table_ablation.md").write_text(amd + "\n")
    (OUT / "table_ablation.tex").write_text(atex + "\n")
    v = verdict(summary, real)
    (OUT / "verdict.md").write_text(v + "\n")
    from paper import figures                       # IEEE-styled Figs. 2-3 (Fig. 1 is TikZ: paper/fig_framework.tex)
    with figures.plt.rc_context(figures.RC):
        figures.fig_privacy_utility()
        figures.fig_code_frequency()
    n_cells = verify_tables(OUT, list(METRICS), NAMES)   # recompute every cell from metrics.json
    write_provenance(OUT, sorted(got), {"table_cells_verified": n_cells, "mismatches": 0})
    print(f"{len(runs)} runs\n\n{md}\n\n{amd}\n\n{v}\n\n"
          f"VERIFIED: {n_cells} table cells recomputed from results/*/metrics.json, 0 mismatches. "
          f"Hashes in paper/out/provenance.json")


if __name__ == "__main__":
    main()
