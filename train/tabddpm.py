"""TabDDPM training (with or without DP-SGD) and sampling, on CPU or GPU.

The diffusion and the MLP denoiser are the original TabDDPM code (vendored in
tab_ddpm/). The model is unconditional: the target is one more categorical
column, so no label distribution has to be released outside DP.
"""
import time

import numpy as np
import torch

from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion

DEFAULTS = dict(
    d_layers=[512, 1024, 1024, 512], dropout=0.0, num_timesteps=1000,
    lr=2e-3, weight_decay=0.0, batch_size=4096,
    steps=10000,              # non-DP (~1,150 epochs at batch 4,096)
    epochs=50, max_grad_norm=1.0, max_physical_batch=512,   # DP
    sample_batch=8192,
    cat_input="onehot",
    clip_x0=True,             # clip predicted x0 to the (public) data range during sampling       # how categorical columns enter the denoiser: "onehot" (0/1) or "log" (original)
)


class CategoricalInputScaling(torch.nn.Module):
    """Feed categorical columns to the denoiser as one-hot 0/1 instead of log-one-hot.

    The original TabDDPM passes log-probabilities, i.e. 0 for the active class
    and log(1e-30) = -69 for every other class. With ~2,000 one-hot dimensions
    (three ICD-9 columns) that block outweighs the numeric inputs by ~1000:1 at
    the first layer, the Gaussian loss never drops below ~1.0 (= predicting zero
    noise), and the reverse process diverges to the column min/max. exp() maps
    the same information to 0/1. The diffusion itself is unchanged.
    """

    def __init__(self, inner, n_num):
        super().__init__()
        self.inner, self.n_num = inner, n_num

    def forward(self, x, timesteps, **kw):
        x = torch.cat([x[:, :self.n_num], x[:, self.n_num:].exp()], dim=1)
        return self.inner(x, timesteps, **kw)


def build(codec, cfg, device):
    d_in = codec.n_num + int(codec.num_classes.sum())
    denoiser = MLPDiffusion(d_in=d_in, num_classes=0, is_y_cond=False,
                            rtdl_params=dict(d_layers=list(cfg["d_layers"]), dropout=cfg["dropout"]))
    if cfg.get("cat_input", "onehot") == "onehot":
        denoiser = CategoricalInputScaling(denoiser, codec.n_num)
    diffusion = GaussianMultinomialDiffusion(
        num_classes=codec.num_classes, num_numerical_features=codec.n_num,
        denoise_fn=denoiser, num_timesteps=cfg["num_timesteps"],
        gaussian_loss_type="mse", scheduler="cosine", device=device)
    diffusion.x0_lo = diffusion.x0_hi = None
    if cfg.get("clip_x0", True):
        lo, hi = codec.x0_bounds()
        diffusion.x0_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        diffusion.x0_hi = torch.tensor(hi, dtype=torch.float32, device=device)
    return denoiser.to(device), diffusion.to(device)


def _loss(diffusion, xb):
    loss_multi, loss_gauss = diffusion.mixed_loss(xb, {})
    return loss_multi + loss_gauss, loss_multi.item(), loss_gauss.item()


def train_nondp(diffusion, denoiser, x, cfg, device, log):
    opt = torch.optim.AdamW(denoiser.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x = torch.from_numpy(x).to(device)
    n, bs, steps = len(x), cfg["batch_size"], cfg["steps"]
    perm, ptr, t0 = torch.randperm(n, device=device), 0, time.time()
    diffusion.train()
    for step in range(1, steps + 1):
        if ptr + bs > n:
            perm, ptr = torch.randperm(n, device=device), 0
        xb = x[perm[ptr:ptr + bs]]
        ptr += bs
        for g in opt.param_groups:                      # linear anneal, as in TabDDPM
            g["lr"] = cfg["lr"] * (1 - (step - 1) / steps)
        opt.zero_grad(set_to_none=True)
        loss, lm, lg = _loss(diffusion, xb)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == steps:
            log(dict(step=step, mloss=lm, gloss=lg, loss=lm + lg, sec=time.time() - t0))
    return {}


def train_dp(diffusion, denoiser, x, cfg, device, log, eps, delta):
    from opacus import PrivacyEngine
    from opacus.utils.batch_memory_manager import BatchMemoryManager
    from opacus.validators import ModuleValidator

    errors = ModuleValidator.validate(denoiser, strict=False)
    if errors:                                          # plan: swap unsupported layers
        denoiser = ModuleValidator.fix(denoiser).to(device)
    opt = torch.optim.Adam(denoiser.parameters(), lr=cfg["lr"])
    data = torch.utils.data.TensorDataset(torch.from_numpy(x))
    loader = torch.utils.data.DataLoader(data, batch_size=cfg["batch_size"], shuffle=True)
    engine = PrivacyEngine(accountant="rdp")
    private_model, opt, loader = engine.make_private_with_epsilon(
        module=denoiser, optimizer=opt, data_loader=loader,      # -> Poisson sampling
        epochs=cfg["epochs"], target_epsilon=eps, target_delta=delta,
        max_grad_norm=cfg["max_grad_norm"])
    diffusion._denoise_fn = private_model
    noise_multiplier = float(opt.noise_multiplier)

    diffusion.train()
    step, t0 = 0, time.time()
    total = cfg["epochs"] * len(loader)
    for epoch in range(1, cfg["epochs"] + 1):
        with BatchMemoryManager(data_loader=loader, optimizer=opt,
                                max_physical_batch_size=cfg["max_physical_batch"]) as mem_loader:
            for (xb,) in mem_loader:
                if len(xb) == 0:
                    continue
                opt.zero_grad(set_to_none=True)
                loss, lm, lg = _loss(diffusion, xb.to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss in epoch {epoch}")
                loss.backward()
                opt.step()
                if not opt._is_last_step_skipped:
                    step += 1
                    for g in opt.param_groups:
                        g["lr"] = cfg["lr"] * max(1 - step / total, 0.0)
        log(dict(step=step, epoch=epoch, mloss=lm, gloss=lg, loss=lm + lg,
                 eps=engine.get_epsilon(delta), sec=time.time() - t0))

    diffusion._denoise_fn = private_model._module       # plain module for sampling
    private_model.disable_hooks()
    return dict(epsilon_spent=float(engine.get_epsilon(delta)), delta=delta,
                noise_multiplier=noise_multiplier, max_grad_norm=cfg["max_grad_norm"],
                sample_rate=float(loader.sample_rate) if hasattr(loader, "sample_rate") else cfg["batch_size"] / len(x),
                dp_steps=step, epochs=cfg["epochs"], accountant="rdp",
                opacus_fixed_layers=len(errors))


@torch.no_grad()
def sample(diffusion, n, cfg, seed=0):
    torch.manual_seed(seed + 10_000)
    diffusion.eval()
    out, got, tries = [], 0, 0
    while got < n:
        b = min(cfg["sample_batch"], n - got)
        s, _ = diffusion.sample(b, None)
        s = s[~torch.isnan(s).any(1)].numpy()
        out.append(s)
        got += len(s)
        tries += 1
        if tries > 4 * (n // cfg["sample_batch"] + 2):
            raise FloatingPointError("sampling keeps producing NaN rows")
    return np.concatenate(out)[:n]
