# Semantic or One-Hot? Encoding Diagnosis Codes for Differentially Private Diffusion-Based Synthetic EHR

> **Anonymous Code & Artifact Repository (Double-Blind Review)**
> Complete source code, public ICD-9-CM codebook artifacts, patient-level split indices, experimental outputs across all 32 training runs + real-data baseline, and automated verification scripts accompanying the manuscript *"Semantic or One-Hot? Encoding Diagnosis Codes for Differentially Private Diffusion-Based Synthetic EHR"*.

---

## 🔬 Overview

Synthetic electronic health records (EHR) trained with differentially private stochastic gradient descent (**DP-SGD**) must contend with high-cardinality clinical codes. In the **Diabetes 130-US** cohort (`71,518` unique patients, `35,759` training rows), the three ICD-9 diagnosis columns (`diag_1`, `diag_2`, `diag_3`) contain `625` to `661` distinct codes each, expanding a one-hot representation to `1,917` of the `2,146` denoiser inputs (`3,574,498` parameters).

This repository tests whether replacing one-hot diagnosis blocks with compact continuous vectors derived solely from **public ICD-9-CM text descriptions** (`14,567` CMS v32 descriptions embedded with `BAAI/bge-small-en-v1.5` and projected via public-vocabulary PCA to $d=16$ dimensions, shrinking the input to `277` dimensions and `2,376,469` parameters at **zero privacy cost**) improves tabular diffusion (**TabDDPM**) under DP-SGD at $\varepsilon \in \{1, 8, \infty\}$.

### Key Findings

- **Without DP ($\varepsilon = \infty$):** Both TabDDPM encodings (`one-hot` and `semantic`) outperform **CTGAN** and **TVAE** across all fidelity and utility metrics.
- **Under DP-SGD ($\varepsilon \in \{1, 8\}$):** One-hot multinomial diffusion preserves marginal and diagnosis-code distributions substantially better than semantic code embeddings (`Code TVD` at $\varepsilon=8$: **`0.036 ± 0.000`** for one-hot vs. **`0.632 ± 0.004`** for semantic; `KS/TVD`: **`0.025 ± 0.001`** vs. **`0.114 ± 0.004`**), while downstream TSTR AUROC drops near chance for both (**`0.510 ± 0.008`** vs. **`0.505 ± 0.019`**).
- **Mechanistic Diagnosis:** Multinomial one-hot diffusion maintains an explicit probability over every observed code. By contrast, predicting continuous code vectors eliminates the wide per-category output layer along with its frequency prior; under DP noise, parameter-free nearest-neighbor decoding over the full `1,285`-code public vocabulary scatters noisy vectors into the Voronoi cells of rare or unused codes (**`49.0%`** of synthetic rows at $\varepsilon=8$ and **`64.0%`** at $\varepsilon=1$ receive a primary diagnosis unseen in training).

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    accTitle: Public Semantic Codebook and DP-SGD TabDDPM Pipeline
    accDescr: Four-stage pipeline showing public ICD-9 codebook construction, row encoding, DP-SGD diffusion training, and post-processing nearest-neighbor decoding.

    subgraph s1["1. Public Code Book (Zero Privacy Cost)"]
        cms["📄 CMS ICD-9-CM v32<br/>14,567 descriptions"] --> bge["🧠 bge-small-en-v1.5<br/>384-d L2-normalized"]
        bge --> pca["📐 Public-Vocab PCA<br/>E in R^(1285 x d), d in {8,16,32}<br/>(codes/embed_icd9.py)"]
    end

    subgraph s2["2. Row Encoding (train/encoding.py)"]
        ehr["🏥 Diabetes 130-US<br/>35,759 train patients"] --> enc["🔢 Quantile Map Q(x_num)<br/>+ Code Lookup e_c1..c3<br/>+ One-Hot x_cat (d_in = 277)"]
    end

    subgraph s3["3. Private Diffusion (train/tabddpm.py)"]
        enc --> dp["🔒 TabDDPM + Opacus DP-SGD<br/>MLP 512-1024-1024-512<br/>T=1000, q=1/9, C=1, delta=1/n"]
    end

    subgraph s4["4. Post-Processing & Audit"]
        dp --> dec["🎯 Nearest-Code Decode<br/>argmin_v ||z_hat - e_v||_2<br/>(codes/decode.py)"]
        dec --> ev["📊 Fidelity, TSTR & MIA<br/>(eval/metrics.py, eval/mia.py)"]
    end

    pca --> enc
    pca --> dec
```

---

## 📂 Repository Structure & Code-to-Output Mapping

Every script in this repository maps deterministically to precomputed output artifacts included in the directory tree and verified by SHA-256 hashes in [`paper/out/provenance.json`](paper/out/provenance.json):

| Module / Script | Role | Corresponding Output Files Included |
| :--- | :--- | :--- |
| [`common.py`](common.py) | Shared paths, column definitions, canonical ICD-9 formatting, run IDs | — |
| [`codes/embed_icd9.py`](codes/embed_icd9.py) | Embeds `14,567` public CMS ICD-9-CM v32 descriptions via `bge-small-en-v1.5` and fits PCA ($d \in \{8,16,32\}$) on the `1,284` public codes | [`codes/artifacts/embed_report.json`](codes/artifacts/embed_report.json)<br/>[`codes/artifacts/icd9_vocab.csv`](codes/artifacts/icd9_vocab.csv)<br/>`codes/artifacts/icd9_vocab_d{8,16,32}.npz` |
| [`codes/decode.py`](codes/decode.py) | Nearest-neighbor codebook lookup and noiseless/noisy round-trip recovery tests (`100.0%` exact recovery) | [`codes/artifacts/roundtrip.json`](codes/artifacts/roundtrip.json) |
| [`data/prepare.py`](data/prepare.py) | Patient-level deduplication (`71,518` patients), cleaning (`41` columns), and stratified `50/25/25` split (`seed = 0`) | [`data/processed/meta.json`](data/processed/meta.json)<br/>[`data/processed/split_indices.json`](data/processed/split_indices.json)<br/>`data/processed/{train,test,holdout}.csv` |
| [`tab_ddpm/`](tab_ddpm/) | Vendored MIT TabDDPM Gaussian-multinomial diffusion & MLP denoiser with numerical stability patches | — |
| [`train/encoding.py`](train/encoding.py) | Reversible table $\leftrightarrow$ tensor encoder (`onehot` with $d_{\text{in}}=2{,}146$ vs. `semantic` with $d_{\text{in}}=277$) | — |
| [`train/tabddpm.py`](train/tabddpm.py) | Non-private (`AdamW`, `10,000` steps) and Opacus DP-SGD (`Adam`, `50` epochs = `450` steps, Rényi DP accountant) training & sampling | `results/tabddpm-*/{config.json,train_log.csv,synthetic.csv}` |
| [`train/synthcity_models.py`](train/synthcity_models.py) | `synthcity 0.2.12` wrappers for `CTGAN` (`150` epochs), `TVAE` (`150` epochs), and `DP-GAN` (`30` epochs, $C=1.0$) | `results/{ctgan,tvae,dpgan}-*/{config.json,synthetic.csv}` |
| [`train/run.py`](train/run.py) | Unified CLI entry point for training, sampling, and evaluating any configuration or the real-data baseline | `results/<run-id>/metrics.json`<br/>[`results/real-baseline/metrics.json`](results/real-baseline/metrics.json) |
| [`eval/metrics.py`](eval/metrics.py) | Marginal `KS/TVD`, pairwise `Corr. diff.`, top-50 `Code TVD`, XGBoost `TSTR AUROC`, and Gower `DCR` | `results/*/metrics.json` |
| [`eval/mia.py`](eval/mia.py) | Distance-based Membership Inference Attack (`5,000` train members vs. `5,000` hold-out non-members using Gower distance) | `results/*/metrics.json` (`mia_auc`) |
| [`paper/guard.py`](paper/guard.py) | Completeness guard (`33 / 33` required runs), table cell recomputation check, and SHA-256 provenance generator | [`paper/out/provenance.json`](paper/out/provenance.json) |
| [`paper/make_tables.py`](paper/make_tables.py) | Aggregates `results/*/metrics.json` into CSV summaries, LaTeX/Markdown Tables I–II, Figures 2–3, and hypothesis verdict | [`paper/out/runs.csv`](paper/out/runs.csv), [`paper/out/summary.csv`](paper/out/summary.csv)<br/>[`paper/out/table_main.md`](paper/out/table_main.md), [`paper/out/table_ablation.md`](paper/out/table_ablation.md)<br/>[`paper/out/verdict.md`](paper/out/verdict.md) |
| [`paper/make_numbers.py`](paper/make_numbers.py) | Generates all LaTeX macros (`\N{...}`, `\R{...}`, `\RS{...}`) directly from `results/`, `data/`, and `codes/` | [`paper/out/numbers.tex`](paper/out/numbers.tex) |
| [`paper/figures.py`](paper/figures.py) | Generates publication vector PDFs and PNG previews for Figure 2 and Figure 3 | `paper/out/fig_privacy_utility.{pdf,png}`<br/>`paper/out/fig_code_frequency.{pdf,png}` |
| [`paper/fig_framework.tex`](paper/fig_framework.tex) | Standalone TikZ source for Figure 1 (pipeline diagram) | `paper/out/fig_framework.{pdf,png}` |
| [`paper/manuscript/verification/`](paper/manuscript/verification/) | Automated manuscript claim audit, literal-number source audit, bibliography check (`31` refs), and 8-word shingle overlap check | [`paper/manuscript/verification/audit_manuscript.py`](paper/manuscript/verification/audit_manuscript.py)<br/>[`paper/manuscript/verification/reference_audit.md`](paper/manuscript/verification/reference_audit.md) |

---

## ⚙️ Environment Setup

```bash
conda create -n dp-ehr python=3.10 -y
conda activate dp-ehr
pip install -r requirements.txt
```

To compile the TikZ framework diagram ([`paper/fig_framework.tex`](paper/fig_framework.tex)) or the LaTeX manuscript ([`paper/manuscript/main.tex`](paper/manuscript/main.tex)), install `tectonic`:

```bash
conda create -n texenv -c conda-forge tectonic poppler -y
```

---

## ⚡ Quick Verification (No Retraining Required, < 10 Seconds)

Because all `33` run outputs (`32` synthetic model runs + `real-baseline`), precomputed public ICD-9 codebooks, and patient split files are included in this repository, you can verify every number, table cell, figure, and manuscript claim immediately:

```bash
# 1. Verify that all 32 experiment matrix runs + real-baseline are complete (33 / 33)
python -m paper.guard

# 2. Verify 100.0% noiseless round-trip recovery of the public ICD-9 codebooks (d = 8, 16, 32)
python -m codes.decode

# 3. Recompute Table I, Table II, summary CSVs, Figures 2-3, and verify 0 cell mismatches
python -m paper.make_tables

# 4. Regenerate all manuscript number macros (\N, \R, \RS) from the raw outputs
python -m paper.make_numbers

# 5. Run the automated manuscript & citation audit (verifies 39 comparative claims,
#    all literal numbers, 31 bibliography entries, and 0 copied 8-word shingles)
python paper/manuscript/verification/audit_manuscript.py
```

---

## 🔁 Full Reproduction from Raw Public Datasets

### 1. Download Public Source Data

Both source datasets are publicly available without credentials or data-use agreements:

1. **Diabetes 130-US Hospitals for Years 1999–2008** (UCI Machine Learning Repository, DOI: [`10.24432/C5230J`](https://doi.org/10.24432/C5230J))
2. **CMS ICD-9-CM Version 32 Master Descriptions** (U.S. Centers for Medicare & Medicaid Services, `CMS32_DESC_LONG_DX.txt`)

Place the two raw files under a directory and point `PILOT_DATA_ROOT` to it (default: `~/Datasets/Semantic_Code_Embeddings`):

```text
$PILOT_DATA_ROOT/
├── diabetes+130-us+hospitals+for+years+1999-2008/
│   └── diabetic_data.csv
└── ICD-9-CM-v32-master-descriptions/
    └── CMS32_DESC_LONG_DX.txt
```

### 2. Rebuild Codebooks, Splits, and All 33 Runs

```bash
# Step 1: Build public ICD-9 vocabulary (1,285 entries) and PCA codebooks (d = 8, 16, 32)
python -m codes.embed_icd9

# Step 2: Deduplicate patients (71,518) and create stratified 50/25/25 splits (seed 0)
python -m data.prepare

# Step 3: Verify codebook round-trip accuracy (>= 99% required; achieves 100.0%)
python -m codes.decode

# Step 4: Compute real-data baseline (train-on-real AUROC ceiling & real test-vs-train floor)
python -m train.run --real-baseline

# Step 5: Run the full 32-run experimental matrix (skips already-completed runs in results/)
python scripts/run_matrix.py

# Step 6: Rebuild all tables, figures, number macros, and provenance hashes
python -m paper.make_tables
python -m paper.make_numbers
bash paper/manuscript/sync.sh
```

To run a single configuration manually:

```bash
python -m train.run --model tabddpm --encoding semantic --eps 8 --seed 0
python -m train.run --model tabddpm --encoding onehot   --eps 8 --seed 0
```

---

## 📊 Experimental Matrix & Verified Results

### Table I: Main Results (`mean ± SD` over 3 seeds, $d=16$)

| $\varepsilon$ | Model | KS/TVD ↓ | Corr. diff. ↓ | Code TVD ↓ | AUROC ↑ | MIA AUC (→0.5) | Seeds |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\infty$ | CTGAN | 0.109 ± 0.014 | 0.024 ± 0.001 | 0.560 ± 0.012 | 0.584 ± 0.012 | **0.500 ± 0.002** | 3 |
| $\infty$ | TVAE | 0.103 ± 0.012 | 0.025 ± 0.001 | 0.547 ± 0.003 | 0.586 ± 0.005 | 0.501 ± 0.002 | 3 |
| $\infty$ | **TabDDPM (one-hot)** | **0.014 ± 0.000** | **0.012 ± 0.000** | **0.060 ± 0.004** | **0.612 ± 0.007** | 0.513 ± 0.003 | 3 |
| $\infty$ | **Ours (semantic codes)** | 0.032 ± 0.001 | 0.018 ± 0.000 | 0.118 ± 0.009 | 0.599 ± 0.009 | 0.504 ± 0.002 | 3 |
| 8 | DP-GAN | 0.877 ± 0.026 | 0.067 ± 0.017 | 0.708 ± 0.000 | **0.513 ± 0.031** | **0.500 ± 0.008** | 3 |
| 8 | **TabDDPM (one-hot)** | **0.025 ± 0.001** | **0.038 ± 0.001** | **0.036 ± 0.000** | 0.510 ± 0.008 | 0.504 ± 0.003 | 3 |
| 8 | **Ours (semantic codes)** | 0.114 ± 0.004 | 0.041 ± 0.002 | 0.632 ± 0.004 | 0.505 ± 0.019 | 0.503 ± 0.001 | 3 |
| 1 | DP-GAN | 0.892 ± 0.016 | 0.056 ± 0.005 | 0.708 ± 0.000 | 0.508 ± 0.021 | **0.501 ± 0.004** | 3 |
| 1 | **TabDDPM (one-hot)** | **0.090 ± 0.003** | 0.043 ± 0.000 | **0.245 ± 0.007** | **0.530 ± 0.010** | 0.505 ± 0.002 | 3 |
| 1 | **Ours (semantic codes)** | 0.156 ± 0.004 | **0.042 ± 0.000** | 0.665 ± 0.001 | 0.513 ± 0.011 | 0.504 ± 0.001 | 3 |
| – | *Real data (test vs. train)* | *0.008* | *0.012* | *0.025* | *0.644* | – | – |

### Table II: Codebook Dimension Ablation ($d \in \{8, 16, 32\}$ at $\varepsilon = 8$)

| Embedding dim $d$ | PCA Variance Kept | KS/TVD ↓ | Corr. diff. ↓ | Code TVD ↓ | Unseen `diag_1` (%) | AUROC ↑ | MIA AUC | Seeds |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 34.5% | 0.068 | 0.035 | 0.576 | 28.5% | 0.523 | 0.505 | 1 |
| 16 | 47.3% | 0.114 | 0.041 | 0.632 | 49.0% | 0.505 | 0.503 | 3 |
| 32 | 61.6% | 0.129 | 0.042 | 0.658 | 54.4% | 0.509 | 0.503 | 1 |

---

## 🛠️ Numerical & Architectural Patches to TabDDPM

To train TabDDPM stably on wide clinical tables (~`2,000` one-hot dimensions) and under DP-SGD gradient clipping/noise, three controlled modifications were applied identically to both encodings:

1. **Exact Per-Field `sliced_logsumexp` ([`tab_ddpm/utils.py`](tab_ddpm/utils.py)):** Replaces the original cumulative-sum difference (`log_sub_exp`) over concatenated one-hot blocks, which suffered catastrophic float32 cancellation (`-inf` / `NaN`) on wide categorical tables, with an exact per-field `torch.logsumexp`.
2. **Unit-Scale Categorical Denoiser Input ([`train/tabddpm.py`](train/tabddpm.py), `CategoricalInputScaling`):** The original TabDDPM passes categorical states to the MLP as log-probabilities (`0` for active, $\log 10^{-30} \approx -69.08$ for inactive), drowning out the `8` numeric inputs when ~`2,000` categorical indicators are present. Passing `.exp()` (`1` / `0`) into the MLP restores balanced gradients while keeping the multinomial diffusion math in log-space.
3. **Public-Range $\hat{\mathbf{x}}_0^G$ Clipping ([`train/tabddpm.py`](train/tabddpm.py), `_install_x0_clip`):** Clips the denoiser's predicted clean continuous vector $\hat{\mathbf{x}}_0^G$ at each reverse step to known public bounds ($\pm 5.2$ for the standard normal quantile transform and the columnwise min/max of the public codebook $\mathbf{E}$), preventing trajectory divergence under heavy DP noise.

---

## 📜 License

This project is released under the [MIT License](LICENSE). The vendored `tab_ddpm/` directory is adapted from [Yura52/tabular-dl-tabddpm](https://github.com/Yura52/tabular-dl-tabddpm) under its [MIT License](tab_ddpm/LICENSE.md).
