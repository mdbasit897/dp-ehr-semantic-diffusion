"""One entry point for every run in the experiment matrix.

    python -m train.run --model tabddpm --encoding semantic --eps 8 --seed 0
    python -m train.run --model ctgan --seed 1
    python -m train.run --real-baseline          # train-on-real ceiling + reference rows

Each run writes results/<run-id>/{synthetic.csv, metrics.json, config.json,
train_log.csv}. Tables are then built by paper/make_tables.py, never by hand.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabddpm", "ctgan", "tvae", "dpgan", "pategan"], default="tabddpm")
    ap.add_argument("--encoding", choices=["onehot", "semantic"], default="onehot")
    ap.add_argument("--eps", default="inf", help="privacy budget; 'inf' = no DP")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override a training setting, e.g. --set steps=500 epochs=2")
    ap.add_argument("--n-train", type=int, default=0, help="debug: use only the first N training rows")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="re-score an existing synthetic.csv")
    ap.add_argument("--resample", action="store_true",
                    help="tabddpm: load results/<run-id>/model.pt, sample again with current settings, re-score")
    ap.add_argument("--real-baseline", action="store_true")
    return ap.parse_args()


def main():
    args = parse()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import numpy as np
    import pandas as pd
    import torch
    from common import RESULTS, TARGET, load_meta, load_split, run_id
    from eval.metrics import evaluate
    from eval.mia import membership_auc

    torch.set_num_threads(args.threads)
    train, test, holdout = load_split("train"), load_split("test"), load_split("holdout")
    meta = load_meta()

    def read_syn(path):
        dt = {c: str for c in meta["cat_cols"] + [TARGET]}
        return pd.read_csv(path, dtype=dt, keep_default_na=False)[meta["columns"]]

    def score(syn):
        m = evaluate(syn, train, test, args.threads)
        m.update(membership_auc(syn, train, holdout))
        return m

    # ---------------------------------------------------------- real baseline
    if args.real_baseline:
        out = RESULTS / "real-baseline"
        out.mkdir(parents=True, exist_ok=True)
        from eval.metrics import GowerSpace, tstr_auroc
        ref = evaluate(test, train, test, args.threads)       # real test vs real train: noise floor
        ref.pop("auroc")
        res = dict(
            train_on_real_auroc=tstr_auroc(train, test, args.threads)["auroc"],
            dcr_test_to_train_median=float(np.median(GowerSpace(train).nearest(test, train))),
            real_test_vs_train=ref, n_train=len(train), delta=1.0 / len(train))
        (out / "metrics.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "real_test_vs_train"}, indent=2))
        return

    eps = None if args.eps in ("inf", "none", "None") else float(args.eps)
    if args.model != "tabddpm":
        args.encoding = "onehot"
    rid = run_id(args.model, args.encoding, eps, args.seed, args.emb_dim, args.tag)
    out = RESULTS / rid
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        syn = read_syn(out / "synthetic.csv")
        res = json.loads((out / "metrics.json").read_text())
        res.update(score(syn))
        (out / "metrics.json").write_text(json.dumps(res, indent=2))
        return
    if args.resample:
        from train import tabddpm
        from train.encoding import TableCodec
        old_cfg = json.loads((out / "config.json").read_text())
        cfg = dict(tabddpm.DEFAULTS, **{k: v for k, v in old_cfg["settings"].items() if k in tabddpm.DEFAULTS})
        cfg.update({k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)})
        train_fit = train.iloc[:old_cfg["n_train"]]
        codec = TableCodec(args.encoding, args.emb_dim, seed=args.seed).fit(train_fit)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        denoiser, diffusion = tabddpm.build(codec, cfg, device)
        diffusion._denoise_fn.load_state_dict(torch.load(out / "model.pt", map_location=device))
        syn = codec.inverse(tabddpm.sample(diffusion, len(train), cfg, args.seed))
        syn.to_csv(out / "synthetic.csv", index=False)
        res = json.loads((out / "metrics.json").read_text())
        res.update(score(read_syn(out / "synthetic.csv")), resampled_with=cfg)
        (out / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
        print(f"[resampled] {rid}  " + "  ".join(f"{k}={res[k]:.4f}" for k in
              ["ks_tvd_mean", "corr_diff", "code_tvd", "auroc", "mia_auc", "syn_positive_rate"]))
        return
    if (out / "metrics.json").exists() and not args.force:
        print(f"[skip] {rid} already done")
        return

    if args.n_train:
        train_fit = train.iloc[:args.n_train]
    else:
        train_fit = train
    n, delta = len(train_fit), 1.0 / len(train_fit)
    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    config = dict(run_id=rid, model=args.model, encoding=args.encoding, epsilon=eps,
                  seed=args.seed, n_train=n, delta=delta if eps else None, threads=args.threads)
    log_rows = []

    def log(row):
        log_rows.append(row)
        print(f"[{rid}] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in row.items()), flush=True)

    if args.model == "tabddpm":
        from train import tabddpm
        from train.encoding import TableCodec
        cfg = dict(tabddpm.DEFAULTS, **overrides)
        codec = TableCodec(args.encoding, args.emb_dim, seed=args.seed).fit(train_fit)
        x = codec.transform(train_fit)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        denoiser, diffusion = tabddpm.build(codec, cfg, device)
        config.update(settings=cfg, emb_dim=args.emb_dim if args.encoding == "semantic" else None,
                      n_numeric_inputs=codec.n_num, n_categorical_columns=len(codec.cat_cols),
                      d_in=int(codec.n_num + codec.num_classes.sum()),
                      n_parameters=sum(p.numel() for p in denoiser.parameters()), device=str(device))
        if eps is None:
            info = tabddpm.train_nondp(diffusion, denoiser, x, cfg, device, log)
        else:
            info = tabddpm.train_dp(diffusion, denoiser, x, cfg, device, log, eps, delta)
        t_train = time.time() - t0
        torch.save(diffusion._denoise_fn.state_dict(), out / "model.pt")   # for re-sampling / debugging
        raw = tabddpm.sample(diffusion, len(train), cfg, args.seed)
        syn = codec.inverse(raw)
    else:
        from train.synthcity_models import fit_sample
        syn, info = fit_sample(args.model, train_fit, len(train), args.seed, eps, delta, overrides)
        t_train = time.time() - t0
    config.update(info)
    t_total = time.time() - t0

    syn.to_csv(out / "synthetic.csv", index=False)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    if log_rows:
        pd.DataFrame(log_rows).to_csv(out / "train_log.csv", index=False)

    res = dict(run_id=rid, model=args.model, encoding=args.encoding,
               epsilon=eps if eps else "inf", seed=args.seed,
               emb_dim=args.emb_dim if args.encoding == "semantic" else None,
               epsilon_spent=info.get("epsilon_spent"), delta=delta if eps else None,
               train_seconds=t_train, train_and_sample_seconds=t_total)
    res.update(score(read_syn(out / "synthetic.csv")))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    show = ["ks_tvd_mean", "corr_diff", "code_tvd", "auroc", "dcr_median", "mia_auc", "epsilon_spent"]
    print(f"[done] {rid}  " + "  ".join(f"{k}={res[k]:.4f}" for k in show if res.get(k) is not None)
          + f"  ({t_total / 60:.1f} min)")


if __name__ == "__main__":
    main()
