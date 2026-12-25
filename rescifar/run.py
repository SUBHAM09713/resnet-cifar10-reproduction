"""Train the four networks of the paper's CIFAR-10 experiment that fit a laptop, and compare with Table 6.

  python -m rescifar.run          # ~4-5 h on an RTX 3050; resumable (checkpoints every 10 epochs)
  SMOKE=1 python -m rescifar.run  # 300 iterations per model
"""
from __future__ import annotations

import json
import os
import time

import torch

from .model import build, n_params
from .train import ROOT, load_cifar, train

SMOKE = os.environ.get("SMOKE") == "1"
MODELS = ["resnet20", "plain20", "resnet56", "plain56"]
# He et al. 2015, Table 6 (test error %, CIFAR-10) and parameter counts
PAPER = {"resnet20": {"error": 8.75, "params_M": 0.27}, "resnet56": {"error": 6.97, "params_M": 0.85}}
RES = ROOT / "results"


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    data = load_cifar("cuda" if torch.cuda.is_available() else "cpu")
    out = {"iters": 300 if SMOKE else 64_000, "models": {}}
    for name in MODELS:
        f = RES / f"{name}{'_smoke' if SMOKE else ''}.json"
        if f.exists():
            r = json.loads(f.read_text())
        else:
            _, r = train(name, iters=out["iters"], log=lambda m: print(m, flush=True),
                         ckpt_dir=None if SMOKE else RES / "ckpt", data=data)
            f.write_text(json.dumps(r))
        r["params"] = n_params(build(name))
        out["models"][name] = r
        print(f"{name}: test error {100 * r['test_err']:.2f}%  ({r['params'] / 1e6:.2f} M params, {r['minutes']} min)", flush=True)
    out["paper"] = PAPER
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (RES / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(out, indent=1))
    from .plots import make_all
    make_all(out, ROOT / "assets")


if __name__ == "__main__":
    main()
