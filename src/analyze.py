"""Turn the training logs into the project's results.

1. Optimise the corruption subset for the validation set (validation data only):
   greedily add corruption types until the subset's accuracy curve ranks checkpoints the
   same way the full 15-corruption validation set does (mean Spearman rho over all runs).
2. For each validation setting, apply early stopping (patience 3, restore best) and pick a
   checkpoint:  clean | corrupted (all 15) | corrupted (optimised subset)
3. Evaluate every selected checkpoint on the clean and the corrupted TEST sets.
4. Also: what fraction of the validation set needs to be corrupted (0, 25, 50, 75, 100%)?

Outputs go to results/ (CSV + RESULTS.md).
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import data
from corruptions import CORRUPTIONS, FAMILY_OF
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATASETS = ["cifar10", "fmnist"]
ARCHS = ["vgg", "resnet", "convnext", "vit"]
NICE = {"vgg": "VGG", "resnet": "ResNet", "convnext": "ConvNeXt", "vit": "ViT",
        "cifar10": "CIFAR-10", "fmnist": "Fashion-MNIST"}
PATIENCE = 3


def load_logs():
    logs = {}
    for ds, m in product(DATASETS, ARCHS):
        f = RES / "raw" / f"{ds}_{m}_log.json"
        if f.exists():
            logs[(ds, m)] = json.loads(f.read_text())
    return logs


def curve(log, setting, subset=None, frac=None):
    """Validation score per epoch for one validation setting."""
    E = log["epochs"]
    if setting == "clean":
        return np.array([e["val_clean_acc"] for e in E])
    if setting == "corrupt_all":
        return np.array([e["val_corrupt_acc"] for e in E])
    if setting == "corrupt_subset":
        return np.array([np.mean([e["val_corrupt_per_type"][c] for c in subset]) for e in E])
    if setting == "mix":      # expected accuracy if a fraction `frac` of val images is corrupted
        return np.array([(1 - frac) * e["val_clean_acc"] + frac * e["val_corrupt_acc"] for e in E])
    raise ValueError(setting)


def early_stop(scores, patience=PATIENCE):
    """Epoch (1-based) Keras EarlyStopping(patience, restore_best_weights=True) would return."""
    best, best_ep, wait = -1, 0, 0
    for i, s in enumerate(scores):
        if s > best:
            best, best_ep, wait = s, i + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_ep


def greedy_subset(logs):
    """Forward selection of corruption types; returns the path [(k, subset, mean_rho)]."""
    chosen, path = [], []
    remaining = list(CORRUPTIONS)
    while remaining:
        best = None
        for c in remaining:
            rhos = []
            for log in logs.values():
                full = curve(log, "corrupt_all")
                sub = curve(log, "corrupt_subset", subset=chosen + [c])
                r = spearmanr(full, sub).correlation
                rhos.append(0.0 if np.isnan(r) else r)
            if best is None or np.mean(rhos) > best[1]:
                best = (c, float(np.mean(rhos)))
        chosen.append(best[0])
        remaining.remove(best[0])
        path.append((len(chosen), list(chosen), best[1]))
    return path


class TestEvaluator:
    """Loads checkpoints and caches test predictions per (dataset, model, epoch)."""

    def __init__(self):
        self.cache, self.data = {}, {}

    def preds(self, ds, m, ep):
        key = (ds, m, ep)
        if key not in self.cache:
            if ds not in self.data:
                self.data[ds] = data.load(ds)
            d = self.data[ds]
            model = MODELS[m]()
            model.load_weights(ROOT / "checkpoints" / f"{ds}_{m}" / f"ep{ep:02d}.weights.h5")
            pc = model.predict(d["test_clean"][0], batch_size=512, verbose=0).argmax(1)
            px = model.predict(d["test_corrupt"][0], batch_size=512, verbose=0).argmax(1)
            self.cache[key] = (pc, px)
        return self.cache[key]

    def scores(self, ds, m, ep):
        pc, px = self.preds(ds, m, ep)
        d = self.data[ds]
        y, t = d["test_clean"][1], d["test_types"]
        per = {c: float((px[t == c] == y[t == c]).mean()) for c in CORRUPTIONS}
        return float((pc == y).mean()), float((px == y).mean()), per


def main():
    logs = load_logs()
    print(f"{len(logs)} runs found")

    # ---- 1. optimise the corruption subset (validation only) -------------------------
    path = greedy_subset(logs)
    sub_df = pd.DataFrame([{"k": k, "added": s[-1], "family": FAMILY_OF[s[-1]],
                            "mean_spearman_vs_all15": r} for k, s, r in path])
    sub_df.to_csv(RES / "subset_selection.csv", index=False)
    # smallest subset whose ranking agrees with the full set at rho >= 0.95 (else best k<=5)
    ok = [p for p in path if p[2] >= 0.95]
    k_best, subset, rho = ok[0] if ok else max(path[:5], key=lambda p: p[2])
    print(f"optimised subset (k={k_best}, rho={rho:.3f}): {subset}")
    (RES / "optimised_subset.json").write_text(json.dumps(
        {"k": k_best, "subset": subset, "mean_spearman": rho}, indent=1))

    # ---- 2+3. select checkpoints per setting, evaluate on test ---------------------
    ev = TestEvaluator()
    rows, per_rows = [], []
    settings = {"clean": {}, "corrupt_all": {}, "corrupt_subset": {"subset": subset}}
    for (ds, m), log in logs.items():
        for s, kw in settings.items():
            ep = early_stop(curve(log, s, **kw))
            ca, xa, per = ev.scores(ds, m, ep)
            rows.append({"dataset": ds, "model": m, "val_setting": s, "selected_epoch": ep,
                         "test_clean_acc": ca, "test_corrupt_acc": xa,
                         "relative_robustness": xa / ca})
            per_rows += [{"dataset": ds, "model": m, "val_setting": s, "corruption": c,
                          "family": FAMILY_OF[c], "acc": a} for c, a in per.items()]
        print(f"done {ds}/{m}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "summary.csv", index=False)
    pd.DataFrame(per_rows).to_csv(RES / "per_corruption.csv", index=False)

    # ---- 4. fraction of the validation set that is corrupted -----------------------
    frac_rows = []
    for (ds, m), log in logs.items():
        for frac in [0, 0.25, 0.5, 0.75, 1.0]:
            ep = early_stop(curve(log, "mix", frac=frac))
            ca, xa, _ = ev.scores(ds, m, ep)
            frac_rows.append({"dataset": ds, "model": m, "corrupted_fraction": frac,
                              "selected_epoch": ep, "test_clean_acc": ca, "test_corrupt_acc": xa})
    pd.DataFrame(frac_rows).to_csv(RES / "corruption_fraction.csv", index=False)

    write_markdown(df, sub_df, pd.DataFrame(frac_rows), subset, rho, logs)


def write_markdown(df, sub_df, frac_df, subset, rho, logs):
    L = ["# Results\n",
         "All numbers are real outputs of `run_all.sh` (compact models, 8,000 training images, "
         "10 epochs, CPU). Accuracy is on the full 10,000-image test sets; the corrupted test "
         "set applies one of the 15 corruptions (severity 2) to each test image.\n"]
    lab = {"clean": "Clean val", "corrupt_all": "Corrupted val (all 15)",
           "corrupt_subset": f"Corrupted val (subset of {len(subset)})"}
    for ds in DATASETS:
        sub = df[df.dataset == ds]
        if sub.empty:
            continue
        L.append(f"\n## {NICE[ds]}\n")
        L.append("| Model | Validation set | Epoch picked | Clean test acc | Corrupted test acc | Corrupted / clean |")
        L.append("|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            L.append(f"| {NICE[r.model]} | {lab[r.val_setting]} | {r.selected_epoch} | "
                     f"{r.test_clean_acc:.3f} | {r.test_corrupt_acc:.3f} | {r.relative_robustness:.2f} |")
    L.append(f"\n## Optimised corruption subset\n\nGreedy selection (validation data only) "
             f"picked **{', '.join(subset)}** (mean Spearman rho = {rho:.2f} with the full "
             f"15-corruption ranking of checkpoints). Full path in `subset_selection.csv`.\n")
    L.append("| k | added corruption | family | mean rho vs all 15 |\n|---|---|---|---|")
    for _, r in sub_df.head(8).iterrows():
        L.append(f"| {r.k} | {r.added} | {r.family} | {r.mean_spearman_vs_all15:.3f} |")
    g = frac_df.groupby(["dataset", "corrupted_fraction"])[["test_clean_acc", "test_corrupt_acc"]].mean()
    L.append("\n## How much of the validation set should be corrupted? (mean over 4 models)\n")
    L.append("| Dataset | Corrupted fraction | Clean test acc | Corrupted test acc |\n|---|---|---|---|")
    for (ds, f), r in g.iterrows():
        L.append(f"| {NICE[ds]} | {f:.2f} | {r.test_clean_acc:.3f} | {r.test_corrupt_acc:.3f} |")
    (RES / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
