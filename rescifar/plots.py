from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {"plain20": ("#e0832f", "--"), "plain56": ("#c0392b", "--"), "resnet20": ("#2f6fdd", "-"), "resnet56": ("#1a3f8f", "-")}


def curves(out, path):
    """Like Figure 6 of the paper: thin = training error, bold = test error."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fam in zip(axes, ["plain", "resnet"]):
        for name, r in out["models"].items():
            if not name.startswith(fam):
                continue
            c, ls = STYLE[name]
            it = [p["iter"] / 1000 for p in r["curve"]]
            ax.plot(it, [100 * p["train_err"] for p in r["curve"]], color=c, lw=0.8, alpha=0.7)
            ax.plot(it, [100 * p["test_err"] for p in r["curve"]], color=c, lw=2, label=f"{name} (test {100 * r['test_err']:.2f}%)")
        ax.set_title("plain networks" if fam == "plain" else "residual networks", fontsize=10)
        ax.set_xlabel("iterations (thousands)"); ax.set_ylim(0, 20); ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("error (%)  —  thin: training, bold: test")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def make_all(out, outdir: Path):
    outdir.mkdir(exist_ok=True)
    curves(out, outdir / "error_curves.png")
