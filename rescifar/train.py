"""Training exactly as in the paper (section 4.2), with data augmentation done on the GPU.

  SGD, momentum 0.9, weight decay 1e-4, batch 128, learning rate 0.1, divided by 10 at 32k and 48k
  iterations, stopped at 64k iterations (≈164 epochs). Augmentation: pad 4 pixels, random 32x32 crop,
  random horizontal flip. Per-pixel mean subtraction (here: per-channel mean/std normalisation).

The paper trains on 45k images and validates on 5k for some analyses but reports test error after
training on all 50k; we do the latter.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import build

ROOT = Path(__file__).resolve().parents[1]


def load_cifar(device):
    import torchvision
    d = ROOT / "data"
    tr = torchvision.datasets.CIFAR10(d, train=True, download=True)
    te = torchvision.datasets.CIFAR10(d, train=False, download=True)
    f = lambda ds: (torch.tensor(ds.data).permute(0, 3, 1, 2).contiguous().to(device),     # uint8 N×3×32×32
                    torch.tensor(ds.targets).to(device))
    return f(tr), f(te)


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def normalise(x_uint8):
    x = x_uint8.float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x_uint8, gen):
    """Pad 4, random 32x32 crop, random horizontal flip — for a whole batch at once on the GPU."""
    n = len(x_uint8)
    xp = F.pad(x_uint8, (4, 4, 4, 4))
    i = torch.randint(0, 9, (n,), device=x_uint8.device, generator=gen)
    j = torch.randint(0, 9, (n,), device=x_uint8.device, generator=gen)
    rows = (i.view(n, 1) + torch.arange(32, device=x_uint8.device)).view(n, 1, 32, 1)
    cols = (j.view(n, 1) + torch.arange(32, device=x_uint8.device)).view(n, 1, 1, 32)
    out = xp[torch.arange(n, device=x_uint8.device).view(n, 1, 1, 1), torch.arange(3, device=x_uint8.device).view(1, 3, 1, 1), rows, cols]
    flip = torch.rand(n, device=x_uint8.device, generator=gen) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


@torch.no_grad()
def error(model, X, y, batch=1000):
    model.eval()
    wrong = 0
    for s in range(0, len(X), batch):
        with torch.autocast("cuda", dtype=torch.float16, enabled=X.is_cuda):
            wrong += (model(normalise(X[s:s + batch]).contiguous(memory_format=torch.channels_last)).argmax(1) != y[s:s + batch]).sum().item()
    return wrong / len(X)


def lr_at(it, base=0.1, milestones=(32_000, 48_000)):
    return base * (0.1 ** sum(it >= m for m in milestones))


def train(name, iters=64_000, batch=128, seed=0, log=print, ckpt_dir: Path | None = None, data=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    (Xtr, ytr), (Xte, yte) = data or load_cifar(dev)
    model = build(name).to(dev).to(memory_format=torch.channels_last)
    # weight decay on every parameter, BatchNorm included, as in the original Caffe/Torch setups
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    ms = (iters // 2, iters * 3 // 4)
    curve, it, t0, start_it = [], 0, time.time(), 0
    ck = ckpt_dir / f"{name}_s{seed}.pt" if ckpt_dir else None
    if ck and ck.exists():                      # resume after an interruption
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        gen.set_state(st["gen"].cpu()); curve, start_it = st["curve"], st["it"]
        log(f"  resumed {name} at iteration {start_it}")
    it = start_it
    steps_per_epoch = len(Xtr) // batch
    while it < iters:
        model.train()
        perm = torch.randperm(len(Xtr), device=dev, generator=gen)
        tr_wrong, seen = 0, 0
        for s in range(0, steps_per_epoch * batch, batch):
            if it >= iters:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(it, milestones=ms)
            idx = perm[s:s + batch]
            x = normalise(augment(Xtr[idx], gen)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = model(x)
                loss = F.cross_entropy(out, ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tr_wrong += (out.argmax(1) != ytr[idx]).sum().item(); seen += len(idx)
            it += 1
        te_err = error(model, Xte, yte)
        curve.append({"iter": it, "train_err": round(tr_wrong / seen, 4), "test_err": round(te_err, 4)})
        if len(curve) % 10 == 0 or it >= iters:
            log(f"  {name} iter {it:>6}  train err {tr_wrong / seen:.3f}  test err {te_err:.4f}  {time.time() - t0:6.0f}s")
            if ck:
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "gen": gen.get_state(), "curve": curve, "it": it}, ck)
    return model, {"name": name, "seed": seed, "iters": iters, "curve": curve, "test_err": curve[-1]["test_err"],
                   "minutes": round((time.time() - t0) / 60, 1)}
