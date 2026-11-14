"""Integrity guard for everything written to paper/out/.

Rules (from the author, 13 Nov 2026):
  * No table, figure, number or caption is produced from incomplete results.
  * Every reported value must be recomputable from results/<run-id>/ with zero deviation.

    python -m paper.guard            # report completeness, write nothing

`require_complete()` is called first by paper/make_tables.py and paper/figures.py and
stops them (writing nothing) unless every planned run of rows 1-8 and the real-data
baseline has finished. `verify_tables()` recomputes every cell of the generated tables
from the metrics files and fails on any mismatch. `write_provenance()` records SHA-256
hashes of every input so each number can be traced to the exact file it came from.
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO, RESULTS, run_id  # noqa: E402

PAPER_ROWS = [1, 2, 3, 4, 5, 6, 7, 8]


def expected_runs(rows=PAPER_ROWS):
    spec = importlib.util.spec_from_file_location("run_matrix", REPO / "scripts" / "run_matrix.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    out = []
    for _, _, kw in rm.matrix(set(rows)):
        eps = None if kw["eps"] == "inf" else float(kw["eps"])
        out.append(run_id(kw["model"], kw["encoding"], eps, kw["seed"], kw["emb_dim"]))
    return out


def status(rows=PAPER_ROWS):
    exp = expected_runs(rows)
    missing = [r for r in exp if not (RESULTS / r / "metrics.json").exists()]
    if not (RESULTS / "real-baseline" / "metrics.json").exists():
        missing.append("real-baseline")
    return exp, missing


def require_complete(rows=PAPER_ROWS):
    exp, missing = status(rows)
    if missing:
        raise SystemExit(
            f"REFUSING to build paper outputs: {len(missing)} of {len(exp) + 1} required runs are not "
            f"finished.\nNothing was written. Missing:\n  " + "\n  ".join(missing))
    return exp


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_provenance(out_dir, run_ids, extra=None):
    files = {}
    for rid in list(run_ids) + ["real-baseline"]:
        for name in ("metrics.json", "config.json", "synthetic.csv"):
            p = RESULTS / rid / name
            if p.exists():
                files[f"{rid}/{name}"] = _sha(p)
    rel_res = str(RESULTS.relative_to(REPO)) if RESULTS.is_relative_to(REPO) else "results"
    prov = {"built_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "results_dir": rel_res, "n_runs": len(run_ids), "sha256": files}
    prov.update(extra or {})
    (Path(out_dir) / "provenance.json").write_text(json.dumps(prov, indent=2))


def verify_tables(out_dir, metrics, names):
    """Recompute every cell of table_main.md / table_ablation.md from metrics.json.

    metrics: ordered metric keys of the table columns; names: (model, encoding) -> label.
    Returns the number of cells checked; raises SystemExit on any mismatch.
    """
    groups = {}
    for f in RESULTS.glob("*/metrics.json"):
        m = json.loads(f.read_text())
        if "model" not in m:
            continue
        e = "∞" if str(m["epsilon"]) == "inf" else f"{float(m['epsilon']):g}"
        d = m.get("emb_dim") or 16
        groups.setdefault((e, names[(m["model"], m["encoding"])], d), []).append(m)

    def cell(ms, k):
        x = np.array([m[k] for m in ms], dtype=float)
        return f"{x.mean():.3f}" if len(x) < 2 else f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"

    bad, checked = [], 0
    for line in (Path(out_dir) / "table_main.md").read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| ε") or line.startswith("| –"):
            continue
        c = [x.strip().strip("*") for x in line.strip().strip("|").split("|")]
        ms = groups.get((c[0], c[1], 16), [])
        if len(ms) != int(c[-1]):
            bad.append(f"main {c[0]} {c[1]}: seeds in table {c[-1]} vs files {len(ms)}")
        for k, v in zip(metrics, c[2:2 + len(metrics)]):
            checked += 1
            if cell(ms, k) != v:
                bad.append(f"main {c[0]} {c[1]} {k}: table {v} vs files {cell(ms, k)}")
    abl = Path(out_dir) / "table_ablation.md"
    for line in abl.read_text().splitlines() if abl.exists() else []:
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if not c[0].isdigit():
            continue
        ms = groups.get(("8", names[("tabddpm", "semantic")], int(c[0])), [])
        if len(ms) != int(c[-1]):
            bad.append(f"ablation d={c[0]}: seeds in table {c[-1]} vs files {len(ms)}")
        for k, v in zip(metrics, c[1:1 + len(metrics)]):
            checked += 1
            mean = f"{np.mean([m[k] for m in ms]):.3f}"
            if mean != v:
                bad.append(f"ablation d={c[0]} {k}: table {v} vs files {mean}")
    if bad:
        raise SystemExit("VERIFICATION FAILED - tables do not match results/:\n  " + "\n  ".join(bad))
    return checked


if __name__ == "__main__":
    exp, missing = status()
    print(f"{len(exp) + 1 - len(missing)} / {len(exp) + 1} required runs finished")
    for m in missing:
        print("  missing:", m)
