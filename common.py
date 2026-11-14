"""Shared paths, column lists and small helpers for the pilot.

Paths can be overridden with environment variables so the repository runs on
any machine:

    PILOT_DATA_ROOT   folder holding the two raw downloads (see README)
    PILOT_RESULTS     where run folders are written (default: ./results)
"""
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent

DATA_ROOT = Path(os.environ.get(
    "PILOT_DATA_ROOT",
    Path.home() / "Datasets" / "Semantic_Code_Embeddings"))
RAW_DIABETES = DATA_ROOT / "diabetes+130-us+hospitals+for+years+1999-2008" / "diabetic_data.csv"
RAW_ICD9 = DATA_ROOT / "ICD-9-CM-v32-master-descriptions" / "CMS32_DESC_LONG_DX.txt"

PROCESSED = REPO / "data" / "processed"          # git-ignored, rebuilt by data/prepare.py
CODE_ARTIFACTS = REPO / "codes" / "artifacts"    # git-ignored, rebuilt by codes/embed_icd9.py
RESULTS = Path(os.environ.get("PILOT_RESULTS", REPO / "results"))

TARGET = "readmitted"
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
NUM_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
MISSING = "Missing"


def load_meta():
    return json.loads((PROCESSED / "meta.json").read_text())


def load_split(name):
    """name in {'train', 'test', 'holdout'}; every non-numeric column is a string."""
    import pandas as pd
    meta = load_meta()
    dtypes = {c: str for c in meta["cat_cols"] + [TARGET]}
    df = pd.read_csv(PROCESSED / f"{name}.csv", dtype=dtypes, keep_default_na=False)
    return df[meta["columns"]]


# --------------------------------------------------------------------------
# ICD-9 code formats
#   dataset form : "250.83", "428", "V57", "E909", "8" (leading zeros dropped)
#   key form     : "25083",  "428", "V57", "E909", "008"   (CMS file format)
# --------------------------------------------------------------------------
def code_to_key(code):
    """Dataset form -> CMS key form. Returns MISSING for '?'/empty."""
    c = str(code).strip().upper()
    if c in ("", "?", "NAN", "NONE", MISSING.upper()):
        return MISSING
    if c[0] in "VE":
        return c.replace(".", "")
    head, _, tail = c.partition(".")
    return head.zfill(3) + tail


def key_to_code(key):
    """CMS key form -> canonical display form with a decimal point."""
    if key == MISSING:
        return MISSING
    n = 4 if key.startswith("E") else 3
    return key if len(key) <= n else f"{key[:n]}.{key[n:]}"


def category_of(key):
    """3-character ICD-9 category of a key (4 characters for E codes)."""
    if key == MISSING:
        return MISSING
    return key[:4] if key.startswith("E") else key[:3]


def run_id(model, encoding, eps, seed, emb_dim=16, tag=""):
    e = "inf" if eps is None else re.sub(r"\.0$", "", f"{eps}")
    rid = f"{model}-{encoding}-eps{e}-s{seed}"
    if encoding == "semantic" and emb_dim != 16:
        rid += f"-d{emb_dim}"
    return rid + (f"-{tag}" if tag else "")
