"""Paper figures, sized and styled for an IEEE two-column conference paper.

    python -m paper.figures            # all figures -> paper/out/
    python -m paper.figures --only 1   # just Fig. 1

Fig. 1  is TikZ: paper/fig_framework.tex (build with tectonic, see README)
Fig. 2  fig_privacy_utility.pdf   AUROC and code TVD vs epsilon             (one column, 88.9 mm)
Fig. 3  fig_code_frequency.pdf    top diag_1 codes: real vs synthetic       (one column, 88.9 mm)

IEEE: vector PDF (fonts embedded as Type 42), one column 88.9 mm, two columns
182 mm. Text is 7-8 pt Helvetica-like (Nimbus Sans), maths in STIX, as in Fig. 1.
Colour is never the only cue: series also differ by marker, line style or
hatching, so the figures survive black-and-white printing.
Error bars are +/- 1 standard deviation over the seeds (n = 3), as in the tables.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DIAG_COLS, REPO, RESULTS, TARGET, load_meta, load_split  # noqa: E402

OUT = REPO / "paper" / "out"
MM = 1 / 25.4
COL, FULL = 88.9 * MM, 182.0 * MM

# house palette (scientific-figure-making): blue = proposed, red = contrast/baseline, grey = real
C = {"onehot": "#B64342", "ours": "#0F4D92", "real": "#767676", "ink": "#272727",
     "muted": "#4D4D4D", "grid": "#E6E6E6"}
SERIES = {  # key -> label, colour, marker, linestyle, hatch
    "onehot": ("TabDDPM, one-hot codes", C["onehot"], "o", "-", "////"),
    "ours": ("Ours, semantic codes", C["ours"], "s", "--", ""),
}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink"], "axes.linewidth": 0.6,
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote paper/out/{name}.pdf (+ .png preview)")


def _runs():
    rows = []
    for f in sorted(RESULTS.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if "model" in m and m["model"] == "tabddpm" and not m.get("emb_dim") in (8, 32):
            m["eps"] = "inf" if str(m["epsilon"]) == "inf" else float(m["epsilon"])
            m["key"] = "onehot" if m["encoding"] == "onehot" else "ours"
            rows.append(m)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- Fig. 2
def fig_privacy_utility():
    runs = _runs()
    if runs.empty:
        print("Fig. 2 skipped: no TabDDPM results yet")
        return
    real = json.loads((RESULTS / "real-baseline" / "metrics.json").read_text())
    order = [e for e in [1.0, 3.0, 8.0, "inf"] if (runs["eps"].astype(str) == str(e)).any()]
    xpos = {str(e): i for i, e in enumerate(order)}
    lab = [r"$\infty$" if e == "inf" else f"{e:g}" for e in order]

    fig, axes = plt.subplots(1, 2, figsize=(COL, 50 * MM), layout="constrained")
    panels = [("auroc", "(a) TSTR AUROC ↑"), ("code_tvd", "(b) diag_1 code TVD ↓")]
    for ax, (key, title) in zip(axes, panels):
        for s, (label, color, marker, ls, _) in SERIES.items():
            d = runs[runs["key"] == s]
            if d.empty:
                continue
            g = d.groupby(d["eps"].astype(str))[key].agg(["mean", "std", "count"])
            g = g.reindex([str(e) for e in order]).dropna(subset=["mean"])
            off = -0.06 if s == "onehot" else 0.06          # small dodge so bars don't overlap
            ax.errorbar([xpos[k] + off for k in g.index], g["mean"], yerr=g["std"].fillna(0),
                        color=color, marker=marker, ms=4, lw=1.2, ls=ls, capsize=2,
                        elinewidth=0.8, mec="white", mew=0.5, label=label)
        if key == "auroc":
            ax.axhline(real["train_on_real_auroc"], color=C["muted"], ls=":", lw=0.9)
            ax.text(len(order) - 1 + 0.15, real["train_on_real_auroc"] + 0.004, "train on real",
                    ha="right", va="bottom", fontsize=6.5, color=C["muted"])
            ax.axhline(0.5, color=C["grid"], lw=0.8, zorder=0)
            ax.text(len(order) - 1 + 0.15, 0.497, "chance", ha="right", va="top", fontsize=6.5, color=C["muted"])
        ax.set_xticks(range(len(order)), lab)
        ax.set_xlim(-0.35, len(order) - 0.65)
        ax.set_xlabel(r"Privacy budget $\varepsilon$")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=C["grid"], lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.45, max(0.66, axes[0].get_ylim()[1]))
    axes[1].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, handlelength=2.6)
    _save(fig, "fig_privacy_utility")


# ----------------------------------------------------------------- Fig. 3
def fig_code_frequency(top=12, eps_list=("inf", 8.0)):
    train = load_split("train")
    real = train["diag_1"].value_counts(normalize=True)
    codes = list(real.index[:top])
    runs = _runs()
    if runs.empty:
        print("Fig. 3 skipped: no TabDDPM results yet")
        return
    meta = load_meta()
    dt = {c: str for c in meta["cat_cols"] + [TARGET]}

    def freq(row):
        s = pd.read_csv(RESULTS / row["run_id"] / "synthetic.csv", dtype=dt, keep_default_na=False)
        return s["diag_1"].value_counts(normalize=True).reindex(codes, fill_value=0.0)

    eps_list = [e for e in eps_list if (runs["eps"].astype(str) == str(e)).any()]
    fig, axes = plt.subplots(len(eps_list), 1, figsize=(COL, (33 * len(eps_list) + 14) * MM),
                             layout="constrained", sharex=True, squeeze=False)
    x = np.arange(len(codes))
    w = 0.27
    for ax, e in zip(axes[:, 0], eps_list):
        ax.bar(x - w, real[codes] * 100, w, color=C["real"], label="Real (train)", lw=0)
        for i, (s, (label, color, _, _, hatch)) in enumerate(SERIES.items()):
            d = runs[(runs["key"] == s) & (runs["eps"].astype(str) == str(e))]
            if d.empty:
                continue
            f = np.stack([freq(r) for _, r in d.iterrows()]) * 100
            ax.bar(x + i * w, f.mean(0), w, yerr=f.std(0) if len(f) > 1 else None,
                   color=color if not hatch else "white", edgecolor=color, hatch=hatch, lw=0.6,
                   error_kw=dict(lw=0.6, capsize=1.2, ecolor=C["ink"]), label=label)
        name = r"no DP ($\varepsilon=\infty$)" if e == "inf" else rf"DP-SGD, $\varepsilon={e:g}$"
        ax.set_title(name, loc="left")
        ax.set_ylabel("Share of rows (%)")
        ax.grid(axis="y", color=C["grid"], lw=0.5)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xticks(x, codes, rotation=0)
    axes[-1, 0].set_xlabel(f"Top-{top} primary diagnosis codes (diag_1) in the training data")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=6.5,
               handlelength=1.6, columnspacing=1.0)
    _save(fig, "fig_code_frequency")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, choices=[2, 3])
    args = ap.parse_args()
    from paper.guard import require_complete
    require_complete()                              # never draw from incomplete results
    with plt.rc_context(RC):
        if args.only in (None, 2):
            fig_privacy_utility()
        if args.only in (None, 3):
            fig_code_frequency()


if __name__ == "__main__":
    main()
