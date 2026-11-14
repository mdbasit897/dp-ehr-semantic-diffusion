"""One-screen progress table of every run that has a log.

    python scripts/progress.py
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS  # noqa: E402

TQDM = re.compile(r"(\d+)/(\d+) \[[0-9:]+<([0-9:?]+)")


def last_line(text, key):
    lines = [l for l in text.splitlines() if key in l]
    return lines[-1] if lines else ""


def status(log):
    rid = log.stem
    done = RESULTS / rid / "metrics.json"
    if done.exists():
        m = json.loads(done.read_text())
        return rid, "done", f"AUROC {m.get('auroc', float('nan')):.3f}  MIA {m.get('mia_auc', float('nan')):.3f}" \
            + (f"  eps {m['epsilon_spent']:.2f}" if m.get("epsilon_spent") else "")
    text = log.read_text(errors="ignore").replace("\r", "\n")
    if "Traceback" in text:
        return rid, "ERROR", last_line(text, "Error")[-90:]
    age = (time.time() - log.stat().st_mtime) / 60
    line = last_line(text, "step=")
    if line:
        f = dict(re.findall(r"(\w+)=([\w.+\-]+)", line))
        prog = f"epoch {f['epoch']}" if "epoch" in f else f"step {f.get('step')}"
        return rid, "running", f"{prog}  loss {f.get('loss')}  {float(f.get('sec', 0)) / 60:.0f} min"
    t = TQDM.findall(text)
    if t:
        a, b, eta = t[-1]
        return rid, "running", f"epoch {a}/{b}  eta {eta}"
    return rid, "running", f"starting / sampling (log idle {age:.0f} min)"


def main():
    logs = sorted(p for p in (RESULTS / "logs").glob("*.log"))
    rows = [status(p) for p in logs]
    n_done = sum(r[1] == "done" for r in rows)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"   {n_done}/{len(rows)} done\n")
    for rid, st, info in rows:
        print(f"{rid:<36} {st:<8} {info}")


if __name__ == "__main__":
    main()
