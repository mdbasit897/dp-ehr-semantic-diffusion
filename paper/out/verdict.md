# Row 7 (ours + DP) vs. row 5 (one-hot + DP), same ε

Tie rule from the plan: two numbers that differ by less than one standard deviation (the larger of the two) are a tie. No significance is claimed with 3 seeds.

| ε | Metric | One-hot | Ours | Outcome |
|---|---|---|---|---|
| ∞ | KS/TVD | 0.014 | 0.032 | one-hot better |
| ∞ | Corr. diff. | 0.012 | 0.018 | one-hot better |
| ∞ | Code TVD | 0.060 | 0.118 | one-hot better |
| ∞ | AUROC | 0.612 | 0.599 | one-hot better |
| ∞ | MIA AUC | 0.513 | 0.504 | ours better |
| 8 | KS/TVD | 0.025 | 0.114 | one-hot better |
| 8 | Corr. diff. | 0.038 | 0.041 | one-hot better |
| 8 | Code TVD | 0.036 | 0.632 | one-hot better |
| 8 | AUROC | 0.510 | 0.505 | tie |
| 8 | MIA AUC | 0.504 | 0.503 | tie |
| 1 | KS/TVD | 0.090 | 0.156 | one-hot better |
| 1 | Corr. diff. | 0.043 | 0.042 | ours better |
| 1 | Code TVD | 0.245 | 0.665 | one-hot better |
| 1 | AUROC | 0.530 | 0.513 | one-hot better |
| 1 | MIA AUC | 0.505 | 0.504 | tie |

- ε = 8: the claim (better utility and fidelity, privacy not worse) **does not hold**.
- ε = 1: the claim (better utility and fidelity, privacy not worse) **does not hold**.

Train-on-real AUROC (ceiling): 0.644
