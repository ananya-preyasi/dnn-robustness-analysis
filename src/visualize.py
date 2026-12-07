"""Figures for the report and the interview demo (saved to results/figures/).

  accuracy_clean_vs_corrupted.png  - test accuracy per model / validation setting
  per_family_accuracy.png          - which kinds of corruption hurt which models
  validation_curves_<ds>.png       - clean vs corrupted validation accuracy per epoch,
                                     with the epoch each setting selects
  subset_selection.png             - how many corruption types the validation set needs
  feature_maps_<ds>_<model>.png    - early/mid feature maps, clean vs corrupted, per setting
  tsne_<ds>.png                    - t-SNE of the penultimate layer, per model and setting
"""
import json
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

import data
from analyze import ARCHS, DATASETS, NICE, curve, early_stop, load_logs
from corruptions import FAMILIES
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# validated categorical palette (fixed order), text inks
C = {"clean": "#257de0", "corrupt_all": "#f47230", "corrupt_subset": "#00b894"}
INK, INK2 = "#191919", "#666666"
LAB = {"clean": "Clean val", "corrupt_all": "Corrupted val (all 15)",
       "corrupt_subset": "Corrupted val (subset)"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                     "axes.titleweight": "bold", "axes.grid": True, "grid.color": "#eeeeee",
                     "axes.axisbelow": True})


def accuracy_bars(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey="row")
    w = 0.26
    for i, ds in enumerate(DATASETS):
        for j, col in enumerate(["test_clean_acc", "test_corrupt_acc"]):
            ax = axes[i, j]
            sub = df[df.dataset == ds]
            for k, s in enumerate(C):
                v = [sub[(sub.model == m) & (sub.val_setting == s)][col].values[0] for m in ARCHS]
                b = ax.bar(np.arange(len(ARCHS)) + (k - 1) * w, v, w - 0.03, color=C[s], label=LAB[s])
                ax.bar_label(b, fmt="%.2f", fontsize=7, color=INK2, padding=1)
            ax.set_xticks(range(len(ARCHS)), [NICE[m] for m in ARCHS])
            ax.set_title(f"{NICE[ds]}: {'clean' if j == 0 else 'corrupted'} test set")
            ax.set_ylabel("Accuracy" if j == 0 else "")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Test accuracy for each validation setting", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "accuracy_clean_vs_corrupted.png", dpi=150)
    plt.close(fig)


def family_heatmap(per):
    p = per[per.val_setting == "clean"].groupby(["dataset", "model", "family"]).acc.mean()
    fams = list(FAMILIES)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, ds in zip(axes, DATASETS):
        M = np.array([[p[(ds, m, f)] for f in fams] for m in ARCHS])
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for a in range(len(ARCHS)):
            for b in range(len(fams)):
                ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center",
                        color="white" if M[a, b] > 0.6 else INK, fontsize=9)
        ax.set_xticks(range(len(fams)), fams)
        ax.set_yticks(range(len(ARCHS)), [NICE[m] for m in ARCHS])
        ax.grid(False)
        ax.set_title(f"{NICE[ds]}: accuracy by corruption family")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Test accuracy")
    fig.savefig(FIG / "per_family_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def validation_curves(logs, subset):
    for ds in DATASETS:
        fig, axes = plt.subplots(1, len(ARCHS), figsize=(15, 3.4), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, m in zip(axes, ARCHS):
            log = logs[(ds, m)]
            ep = np.arange(1, len(log["epochs"]) + 1)
            for s, kw in [("clean", {}), ("corrupt_all", {}),
                          ("corrupt_subset", {"subset": subset})]:
                y = curve(log, s, **kw)
                ax.plot(ep, y, color=C[s], lw=2, label=LAB[s])
                sel = early_stop(y)
                ax.plot(sel, y[sel - 1], "o", ms=9, color=C[s], mec="white", mew=2)
            ax.plot(ep, [e["train_acc"] for e in log["epochs"]], color="#999999", lw=1.5,
                    ls="--", label="Train")
            ax.set_title(NICE[m])
            ax.set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{NICE[ds]}: validation accuracy per epoch (dots = epoch each setting picks)",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / f"validation_curves_{ds}.png", dpi=150)
        plt.close(fig)


def subset_plot(sub_df, k_best):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(sub_df.k, sub_df.mean_spearman_vs_all15, "-o", color=C["clean"], lw=2, ms=6)
    ax.axvline(k_best, color=INK2, ls=":", lw=1)
    for _, r in sub_df.head(k_best).iterrows():
        ax.annotate(r.added, (r.k, r.mean_spearman_vs_all15), textcoords="offset points",
                    xytext=(4, -12 if r.k % 2 else 8), fontsize=8, color=INK2)
    ax.set_xlabel("Number of corruption types in the validation set")
    ax.set_ylabel("Agreement with all 15\n(mean Spearman rho)")
    ax.set_title("How many corruption types does the validation set need?")
    fig.tight_layout()
    fig.savefig(FIG / "subset_selection.png", dpi=150)
    plt.close(fig)


def _load(ds, m, ep):
    model = MODELS[m]()
    model.load_weights(ROOT / "checkpoints" / f"{ds}_{m}" / f"ep{ep:02d}.weights.h5")
    return model


def _as_grid(f):
    """Feature tensor -> (H, W, C). ViT tokens (64, D) become an 8x8 grid."""
    if f.ndim == 2:
        s = int(np.sqrt(f.shape[0]))
        f = f.reshape(s, s, -1)
    return f


def feature_maps(ds, m, eps, d, idx=7, n_ch=4):
    x_clean = d["test_clean"][0][idx:idx + 1]
    x_corr = d["test_corrupt"][0][idx:idx + 1]
    ctype = d["test_types"][idx]
    settings = list(eps)
    fig, axes = plt.subplots(len(settings) * 2, 1 + 2 * n_ch,
                             figsize=(2 * (1 + 2 * n_ch) * 0.75, len(settings) * 2 * 1.6))
    for si, s in enumerate(settings):
        model = _load(ds, m, eps[s])
        tap = keras.Model(model.input, [model.get_layer("feat_early").output,
                                        model.get_layer("feat_mid").output])
        for ri, (x, name) in enumerate([(x_clean, "clean"), (x_corr, ctype)]):
            row = si * 2 + ri
            early, mid = [_as_grid(a[0]) for a in tap.predict(x, verbose=0)]
            axes[row, 0].imshow(x[0])
            axes[row, 0].set_ylabel(f"{LAB[s]}\nepoch {eps[s]}\n{name}", fontsize=7)
            order_e = np.argsort(-early.var((0, 1)))[:n_ch]   # most active channels
            order_m = np.argsort(-mid.var((0, 1)))[:n_ch]
            for c in range(n_ch):
                axes[row, 1 + c].imshow(early[..., order_e[c]], cmap="viridis")
                axes[row, 1 + n_ch + c].imshow(mid[..., order_m[c]], cmap="viridis")
        if si == 0:
            axes[0, 1].set_title("early-layer maps", loc="left", fontsize=9)
            axes[0, 1 + n_ch].set_title("middle-layer maps", loc="left", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"{NICE[ds]} / {NICE[m]}: feature maps, clean vs corrupted input",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"feature_maps_{ds}_{m}.png", dpi=130)
    plt.close(fig)


def tsne_grid(ds, eps_all, d, n=1000):
    names = data.CLASS_NAMES[ds]
    xc, y = d["test_clean"][0][:n], d["test_clean"][1][:n]
    xx = d["test_corrupt"][0][:n]
    settings = ["clean", "corrupt_all", "corrupt_subset"]
    fig, axes = plt.subplots(len(ARCHS), 6, figsize=(18, 3 * len(ARCHS)), squeeze=False)
    sil_rows = []
    cmap = plt.get_cmap("tab10")
    cache = {}
    for i, m in enumerate(ARCHS):
        for j, s in enumerate(settings):
            ep = eps_all[(ds, m)][s]
            if (m, ep) not in cache:   # same epoch selected -> identical embedding
                model = _load(ds, m, ep)
                emb = keras.Model(model.input, model.get_layer("embedding").output)
                E = np.concatenate([emb.predict(xc, verbose=0), emb.predict(xx, verbose=0)])
                Z = TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(E)
                cache[(m, ep)] = (E, Z)
            E, Z = cache[(m, ep)]
            for k, (part, title) in enumerate([(slice(0, n), "clean test"),
                                               (slice(n, 2 * n), "corrupted test")]):
                ax = axes[i, 2 * j + k]
                ax.scatter(Z[part, 0], Z[part, 1], c=[cmap(v) for v in y], s=4, lw=0)
                sil = silhouette_score(E[part], y)
                ax.set_title(f"{NICE[m]} | {LAB[s]} (ep {ep})\n{title}, silhouette {sil:.2f}",
                             fontsize=8)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                sil_rows.append({"dataset": ds, "model": m, "val_setting": s, "epoch": ep,
                                 "test_set": title, "silhouette": sil})
    handles = [plt.Line2D([], [], marker="o", ls="", color=cmap(c), label=names[c]) for c in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=10, frameon=False)
    fig.suptitle(f"{NICE[ds]}: t-SNE of the penultimate layer (1,000 test images, same images clean and corrupted)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / f"tsne_{ds}.png", dpi=120)
    plt.close(fig)
    return sil_rows


def main():
    logs = load_logs()
    df = pd.read_csv(RES / "summary.csv")
    per = pd.read_csv(RES / "per_corruption.csv")
    sub_df = pd.read_csv(RES / "subset_selection.csv")
    opt = json.loads((RES / "optimised_subset.json").read_text())
    accuracy_bars(df)
    family_heatmap(per)
    validation_curves(logs, opt["subset"])
    subset_plot(sub_df, opt["k"])
    eps_all = {(r.dataset, r.model): {} for r in df.itertuples()}
    for r in df.itertuples():
        eps_all[(r.dataset, r.model)][r.val_setting] = r.selected_epoch
    sil = []
    for ds in DATASETS:
        d = data.load(ds)
        for m in ARCHS:
            feature_maps(ds, m, eps_all[(ds, m)], d)
        sil += tsne_grid(ds, eps_all, d)
        print("figures done for", ds)
    pd.DataFrame(sil).to_csv(RES / "tsne_silhouette.csv", index=False)


if __name__ == "__main__":
    main()
