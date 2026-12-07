"""Perturb intermediate feature maps instead of the input.

For each model (checkpoint chosen with the clean validation set) we add Gaussian noise,
scaled to each layer's own activation std (x + sigma * std(x) * N(0,1)), at the early,
middle or late feature maps, or at the penultimate embedding, and measure clean test accuracy.
A small drop means the network is robust to disturbances at that depth.
Output: results/feature_perturbation.csv and results/figures/feature_perturbation.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
from analyze import ARCHS, DATASETS, NICE
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAPS = ["feat_early", "feat_mid", "feat_late", "embedding"]
SIGMAS = [0.5, 1.0]
N = 2000


def acc_with_noise(ds, m, ep, x, y, taps, sigma):
    model = MODELS[m]()
    model.load_weights(ROOT / "checkpoints" / f"{ds}_{m}" / f"ep{ep:02d}.weights.h5")
    for t in taps:
        model.get_layer(t).sigma = sigma     # set before the first predict() traces the graph
    return float((model.predict(x, batch_size=500, verbose=0).argmax(1) == y).mean())


def main():
    if "--plot_only" in sys.argv:
        return plot(pd.read_csv(RES / "feature_perturbation.csv"))
    summ = pd.read_csv(RES / "summary.csv")
    rows = []
    for ds in DATASETS:
        x, y = data.load(ds, n_test=N)["test_clean"]
        for m in ARCHS:
            ep = int(summ[(summ.dataset == ds) & (summ.model == m) &
                          (summ.val_setting == "clean")].selected_epoch.values[0])
            base = acc_with_noise(ds, m, ep, x, y, [], 0.0)
            for sigma in SIGMAS:
                for where in TAPS + ["all"]:
                    taps = TAPS if where == "all" else [where]
                    a = acc_with_noise(ds, m, ep, x, y, taps, sigma)
                    rows.append({"dataset": ds, "model": m, "sigma": sigma, "layer": where,
                                 "acc": a, "clean_acc": base, "drop": base - a})
            print("done", ds, m, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "feature_perturbation.csv", index=False)
    plot(df)


def plot(df):

    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    labels = ["early", "middle", "late", "embedding", "all"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        sub = df[(df.dataset == ds) & (df.sigma == 1.0)]
        w = 0.16
        for k, layer in enumerate(TAPS + ["all"]):
            v = [sub[(sub.model == m) & (sub.layer == layer)]["drop"].values[0] for m in ARCHS]
            ax.bar(np.arange(len(ARCHS)) + (k - 2) * w, v, w - 0.02, color=cols[k], label=labels[k])
        ax.set_xticks(range(len(ARCHS)), [NICE[m] for m in ARCHS])
        ax.set_title(f"{NICE[ds]}: accuracy drop from feature noise (sigma = 1)")
        ax.set_ylabel("Drop in clean test accuracy")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(title="noise added at", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "feature_perturbation.png", dpi=150)


if __name__ == "__main__":
    main()
