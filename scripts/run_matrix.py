"""Launch the experiment matrix of the pilot plan, several runs in parallel.

    python scripts/run_matrix.py                     # rows 1-8 (the paper)
    python scripts/run_matrix.py --rows 9            # optional eps = 3 runs
    python scripts/run_matrix.py --rows 4 5 6 7 --dry-run
    python scripts/run_matrix.py --cpu-budget 16     # small machine: fewer at once

Finished runs are skipped, so the command can be re-issued after a failure.
Logs go to results/logs/<run-id>.log.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import RESULTS, run_id  # noqa: E402

SEEDS = (0, 1, 2)
DP_EPS = (1, 8)


def matrix(rows, dp_baseline="dpgan"):
    """-> list of (row, threads, argv). Longest jobs first."""
    jobs = []

    def add(row, threads, model, encoding="onehot", eps="inf", seed=0, emb_dim=16):
        if row in rows:
            jobs.append((row, threads, dict(model=model, encoding=encoding, eps=eps,
                                            seed=seed, emb_dim=emb_dim)))
    for s in SEEDS:
        add(4, 16, "tabddpm", "onehot", "inf", s)                   # diffusion baseline
    for s in SEEDS:
        add(6, 8, "tabddpm", "semantic", "inf", s)                 # ours, no DP
    for s in SEEDS:
        for e in DP_EPS:
            add(5, 8, "tabddpm", "onehot", e, s)                    # main comparison
            add(7, 8, "tabddpm", "semantic", e, s)                  # ours + DP
    for d in (8, 32):                                               # d = 16 is row 7, seed 0
        add(8, 8, "tabddpm", "semantic", 8, 0, d)
    for s in SEEDS:
        add(1, 4, "ctgan", seed=s)
        add(2, 4, "tvae", seed=s)
        for e in DP_EPS:
            add(3, 4, dp_baseline, eps=e, seed=s)
        add(9, 8, "tabddpm", "onehot", 3, s)                        # optional
        add(9, 8, "tabddpm", "semantic", 3, s)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--cpu-budget", type=int, default=max(os.cpu_count() - 16, 8))
    ap.add_argument("--dp-baseline", default="dpgan", choices=["dpgan", "pategan"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logs = RESULTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = []
    for row, threads, kw in matrix(set(args.rows), args.dp_baseline):
        eps = None if kw["eps"] == "inf" else float(kw["eps"])
        rid = run_id(kw["model"], kw["encoding"], eps, kw["seed"], kw["emb_dim"])
        if (RESULTS / rid / "metrics.json").exists():
            continue
        threads = min(threads, args.cpu_budget)
        cmd = [sys.executable, "-m", "train.run", "--model", kw["model"], "--encoding", kw["encoding"],
               "--eps", str(kw["eps"]), "--seed", str(kw["seed"]), "--emb-dim", str(kw["emb_dim"]),
               "--threads", str(threads)]
        pending.append((row, threads, rid, cmd))
    print(f"{len(pending)} runs to do, CPU budget {args.cpu_budget}")
    if args.dry_run:
        for row, threads, rid, cmd in pending:
            print(f"  row {row}  {threads:>2} threads  {rid}")
        return

    running, failed, used = [], [], 0
    while pending or running:
        for job in list(pending):
            row, threads, rid, cmd = job
            if used + threads <= args.cpu_budget:
                f = open(logs / f"{rid}.log", "w")
                p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
                running.append((p, f, threads, rid, time.time()))
                pending.remove(job)
                used += threads
                print(f"[start] row {row}  {rid}", flush=True)
        time.sleep(5)
        for item in list(running):
            p, f, threads, rid, t0 = item
            if p.poll() is not None:
                f.close()
                running.remove(item)
                used -= threads
                ok = p.returncode == 0 and (RESULTS / rid / "metrics.json").exists()
                if not ok:
                    failed.append(rid)
                print(f"[{'ok' if ok else 'FAILED'}] {rid}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"all done; {len(failed)} failed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
