"""Audit main.tex against the run outputs, the code and the cited sources.

    cd dp-ehr-semantic-diffusion && python paper/manuscript/verification/audit_manuscript.py

1. Every comparative statement in the text, re-derived from results/*/metrics.json.
2. Every number typed literally in main.tex (outside the generated macros), listed with
   the place in the code / data / source that it comes from.
3. Citations: every \\cite key defined, every bib entry cited, no undefined references.
4. Text overlap with the cited works (8-word shingles), as a plagiarism self-check.
Exit code 1 if anything fails.
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
    _mean = lambda xs: float(np.mean(xs))
    _sd = lambda xs: float(np.std(xs, ddof=1))
except ImportError:
    import statistics
    _mean = lambda xs: float(statistics.mean(xs))
    _sd = lambda xs: float(statistics.stdev(xs)) if len(xs) > 1 else 0.0

ROOT = Path(__file__).resolve().parents[3]           # dp-ehr-semantic-diffusion/
MS = ROOT / "paper" / "manuscript"
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


# ------------------------------------------------------------------ 1. claims
G = defaultdict(list)
for f in glob.glob(str(ROOT / "results" / "*" / "metrics.json")):
    m = json.load(open(f))
    if "model" not in m:
        continue
    name = {"ctgan": "ctgan", "tvae": "tvae", "dpgan": "dpgan"}.get(m["model"], m["encoding"])
    e = "inf" if str(m["epsilon"]) == "inf" else f"{float(m['epsilon']):g}"
    G[(name, e, m.get("emb_dim") or 16)].append(m)
mean = lambda g, e, k, d=16: _mean([m[k] for m in G[(g, e, d)]])
sd = lambda g, e, k, d=16: _sd([m[k] for m in G[(g, e, d)]])
LOW = ["ks_tvd_mean", "corr_diff", "code_tvd"]


def better(a, b, e, k):            # plan tie rule: tie if |diff| < max SD
    x, y = mean(a, e, k), mean(b, e, k)
    if k == "mia_auc":
        x, y = abs(x - .5), abs(y - .5)
    if abs(x - y) < max(sd(a, e, k), sd(b, e, k)):
        return "tie"
    good = (x > y) if k == "auroc" else (x < y)
    return a if good else b


print("== 1. statements in the text vs. results/")
inf_models = ["ctgan", "tvae", "onehot", "semantic"]
for k in LOW + ["auroc"]:
    vals = {g: mean(g, "inf", k) for g in inf_models}
    best = (max if k == "auroc" else min)(vals, key=vals.get)
    check(best == "onehot", f"no DP: one-hot best on {k}")
    second = sorted(vals, key=vals.get, reverse=(k == "auroc"))[1]
    check(second == "semantic", f"no DP: semantic second on {k}")
    for b in ["ctgan", "tvae"]:
        check(better("semantic", b, "inf", k) == "semantic", f"no DP: semantic ahead of {b} on {k}")
check(better("onehot", "semantic", "8", "auroc") == "tie", "eps=8: AUROC one-hot vs semantic is a tie")
for e in ["1", "8", "inf"]:
    for k in ["ks_tvd_mean", "code_tvd"]:
        check(better("onehot", "semantic", e, k) == "onehot", f"eps={e}: one-hot better on {k} (marginal/code fidelity)")
for k in ["ks_tvd_mean", "code_tvd", "auroc"]:
    check(better("onehot", "semantic", "1", k) == "onehot", f"eps=1: one-hot better on {k}")
check(better("onehot", "semantic", "1", "corr_diff") == "semantic", "eps=1: correlation difference favours semantic")
check(better("onehot", "semantic", "1", "mia_auc") == "tie", "eps=1: attack AUC tied")
check(mean("onehot", "1", "auroc") > mean("onehot", "8", "auroc"), "one-hot AUROC eps=1 > eps=8")
miam = {(g, e): mean(g, e, "mia_auc") for (g, e, d) in G if d == 16}
check(max(miam, key=miam.get) == ("onehot", "inf"), "highest mean MIA AUC = non-private one-hot")
real = json.load(open(ROOT / "results" / "real-baseline" / "metrics.json"))
check(mean("onehot", "inf", "dcr_median") < real["dcr_test_to_train_median"], "one-hot (no DP) DCR below real test DCR")
dp_dcr = [m["dcr_median"] for (g, e, d), ms in G.items() if e != "inf" for m in ms]
check(min(dp_dcr) > real["dcr_test_to_train_median"], "every DP run has DCR above real test DCR")
check(all(m["pct_codes_unseen_in_train_diag_1"] == 0 for (g, e, d), ms in G.items() if g == "onehot" for m in ms),
      "one-hot never emits codes unseen in training")
for k in ["ks_tvd_mean", "code_tvd", "ks_mean", "pct_codes_unseen_in_train_diag_1"]:
    check(mean("semantic", "8", k, 8) < mean("semantic", "8", k, 16) < mean("semantic", "8", k, 32),
          f"ablation: d=8 < d=16 < d=32 on {k}")
check(all(mean("onehot", "8", k) < mean("semantic", "8", k, d) for d in (8, 32) for k in ["ks_tvd_mean", "code_tvd"]),
      "ablation: every d remains worse than one-hot at eps=8")
check(all(mean("dpgan", e, "ks_tvd_mean") > 0.8 for e in ["1", "8"]), "DP-GAN KS/TVD > 0.8 at both budgets (did not learn)")

# ------------------------------------------------------------------ 2. literal numbers
print("\n== 2. numbers typed literally in main.tex (must each have a source)")
SOURCES = {
    "1": "eps value / 'Prop. 2.1' / seed count of ablation", "2": "Prop. 2.1 (Dwork-Roth)", "3": "seeds (also \\N{nSeeds})",
    "8": "eps value; d=8 ablation (scripts/run_matrix.py)", "16": "d=16 (codes/embed_icd9.py DIMS, config emb_dim)",
    "32": "d=32 ablation (scripts/run_matrix.py) / CMS version 32 (data file name)", "50": "TOP_K_CODES=50 (eval/metrics.py) / 50/25/25 split (data/prepare.py)",
    "25": "50/25/25 split (data/prepare.py)", "0": "seed 0 (data/prepare.py SPLIT_SEED) / 0.5 chance AUC / 'zero'", "0.5": "chance-level AUC (definition)",
    "12": "top-12 codes in Fig. 3 (paper/figures.py)", "30": "30-day readmission (prepare.py: readmitted=='<30') / DP-GAN n_iter=30",
    "150": "CTGAN/TVAE n_iter=150 (train/synthcity_models.py)", "300": "XGBoost n_estimators=300 (eval/metrics.py)",
    "4": "XGBoost max_depth=4 (eval/metrics.py) / four-character E-code categories (common.category_of)",
    "0.05": "XGBoost learning_rate=0.05 (eval/metrics.py)", "5{,}000": "N_PER_SIDE=5000 (eval/mia.py)",
    "384": "bge-small-en-v1.5 output dim (codes/artifacts/cms_bge_small.npy shape)", "10^{-30}": "index_to_log_onehot clamp(min=1e-30) (tab_ddpm/utils.py)",
    "1999": "Diabetes 130-US period (UCI page; Strack et al.)", "2008": "Diabetes 130-US period (UCI page; Strack et al.)",
    "130": "130 US hospitals (UCI page; Strack et al.)", "250": "ICD-9 diabetes category (data)", "0.2.12": "synthcity version (pip list in dp-ehr-semantic-diffusion env)",
    "1285": "inside \\N macro context (E dims)", "2.1": "Proposition 2.1 in Dwork & Roth (verified in full text)",
    "9": "part of the name 'ICD-9' / 'ICD-9-CM'", "5": "part of the model name 'bge-small-en-v1.5'",
    "10": "log 10^{-30}: clamp(min=1e-30) in tab_ddpm/utils.py",
}
body = (MS / "main.tex").read_text()
body = body.split(r"\begin{document}", 1)[1]
body = re.sub(r"%.*", "", body)
body = re.sub(r"\\(N|R|RS|ref|label|cite|input|includegraphics|bibliography\w*|bstctlcite|url)\b(\[[^\]]*\])?(\{[^{}]*\})+", " ", body)
body = re.sub(r"\\(begin|end)\{[^}]*\}|\\setlength\{[^}]*\}\{[^}]*\}|\\(sub)?section\*?|tabcolsep|\d+pt", " ", body)
nums = re.findall(r"(?<![A-Za-z\\])(\d+(?:\{,\}\d+)?(?:\.\d+)*)(?![A-Za-z])", body)
unknown = sorted({n for n in nums if n not in SOURCES and not re.fullmatch(r"\^\{-30\}", n)})
for n in sorted(set(nums), key=lambda x: (len(x), x)):
    print(f"   {n:<10} -> {SOURCES.get(n, '??? NO SOURCE')}")
unknown = [n for n in set(nums) if n not in SOURCES]
check(not unknown, f"every literal number has a recorded source (unsourced: {unknown})")

# ------------------------------------------------------------------ 3. citations
print("\n== 3. citations")
tex = (MS / "main.tex").read_text()
cited = set(k.strip() for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", tex) for k in grp.split(","))
bib = (MS / "refs.bib").read_text()
defined = set(re.findall(r"@\w+\{(\w+),", bib)) - {"IEEEexample"}
check(cited <= defined, f"all cited keys defined (missing: {sorted(cited - defined)})")
check(defined <= cited, f"all bib entries cited (uncited: {sorted(defined - cited)})")
log_path = MS / "build" / "main.log"
if log_path.exists():
    log = log_path.read_text(errors="ignore")
    check(not re.search(r"(Citation|Reference) `[^']*' .*undefined", log), "no undefined citations/references in the LaTeX log")

# ------------------------------------------------------------------ 4. overlap with sources
print("\n== 4. text overlap with cited works (8-word shingles)")
def words(t):
    return re.findall(r"[a-z]+", t.lower())
prose = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})*|\$[^$]*\$|[{}]", " ", tex.split(r"\begin{document}", 1)[1])
w = words(prose)
mine = {" ".join(w[i:i + 8]) for i in range(len(w) - 7)}
hits = {}
for f in glob.glob(str(MS / "verification" / "fulltext" / "*.txt")):
    sw = words(open(f, errors="ignore").read())
    theirs = {" ".join(sw[i:i + 8]) for i in range(len(sw) - 7)}
    common = mine & theirs
    if common:
        hits[Path(f).stem] = sorted(common)
for k, v in hits.items():
    print(f"   {k}: {len(v)} shared 8-word sequences: {v[:3]}")
check(sum(len(v) for v in hits.values()) == 0, "no 8-word sequence copied from any cited work")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
