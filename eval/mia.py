"""Distance-based membership inference attack.

5,000 random training rows (members) and 5,000 attacker hold-out rows
(non-members). Each row is scored by its negative Gower distance to the
nearest synthetic row: closer means "more likely a member". The attack's
ROC-AUC is reported; 0.5 means no measurable leak.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from eval.metrics import GowerSpace

N_PER_SIDE = 5000
ATTACK_SEED = 0          # the same members / non-members for every model


def attack_sets(train, holdout):
    rng = np.random.default_rng(ATTACK_SEED)
    members = train.iloc[rng.choice(len(train), N_PER_SIDE, replace=False)]
    non_members = holdout.iloc[rng.choice(len(holdout), N_PER_SIDE, replace=False)]
    return members, non_members


def membership_auc(syn, train, holdout):
    members, non_members = attack_sets(train, holdout)
    space = GowerSpace(train)
    d_in = space.nearest(members, syn)
    d_out = space.nearest(non_members, syn)
    y = np.r_[np.ones(len(d_in)), np.zeros(len(d_out))]
    auc = float(roc_auc_score(y, -np.r_[d_in, d_out]))
    return dict(mia_auc=auc, mia_member_median_dist=float(np.median(d_in)),
                mia_nonmember_median_dist=float(np.median(d_out)))
