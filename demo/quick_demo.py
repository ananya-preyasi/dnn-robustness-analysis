"""No-browser fallback demo. Corrupts a few test images, prints the predictions of the
clean-validation and corrupted-validation checkpoints, and saves demo_output.png.

    python demo/quick_demo.py --dataset cifar10 --model resnet --corruption fog --severity 3
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from corruptions import CORRUPTIONS, corrupt  # noqa: E402
from data import CLASS_NAMES  # noqa: E402
from models import MODELS  # noqa: E402

A = ROOT / "demo" / "assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "fmnist"])
    ap.add_argument("--model", default="resnet", choices=list(MODELS))
    ap.add_argument("--corruption", default="gaussian_noise", choices=CORRUPTIONS)
    ap.add_argument("--severity", type=int, default=2)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    d = np.load(A / f"{a.dataset}_samples.npz")
    x, y = d["x"][: a.n], d["y"][: a.n]
    np.random.seed(0)
    xc = np.stack([np.clip(corrupt(i, corruption_name=a.corruption, severity=a.severity), 0, 255)
                   .astype(np.uint8)[:32, :32] for i in x])
    names = CLASS_NAMES[a.dataset]
    meta = json.loads((A / "checkpoints.json").read_text())[a.dataset][a.model]

    fig, axes = plt.subplots(2, a.n, figsize=(2.2 * a.n, 5))
    for setting in ("clean", "corrupt_all"):
        m = MODELS[a.model]()
        m.load_weights(A / "weights" / f"{a.dataset}_{a.model}_ep{meta[setting]:02d}.weights.h5")
        pc, px = m.predict(x, verbose=0), m.predict(xc, verbose=0)
        print(f"\n== {a.model} selected with {setting} validation (epoch {meta[setting]}) ==")
        print(f"clean accuracy on these {a.n}: {(pc.argmax(1) == y).mean():.0%} | "
              f"{a.corruption} s{a.severity}: {(px.argmax(1) == y).mean():.0%}")
        for i in range(a.n):
            print(f"  true {names[y[i]]:<12} clean -> {names[pc[i].argmax()]:<12} ({pc[i].max():.0%})"
                  f"   corrupted -> {names[px[i].argmax()]:<12} ({px[i].max():.0%})")
        if setting == "clean":
            for i in range(a.n):
                axes[0, i].imshow(x[i]); axes[0, i].set_title(f"{names[pc[i].argmax()]} {pc[i].max():.0%}", fontsize=8)
                axes[1, i].imshow(xc[i]); axes[1, i].set_title(f"{names[px[i].argmax()]} {px[i].max():.0%}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{a.model} on {a.dataset}: clean (top) vs {a.corruption} severity {a.severity} (bottom)")
    fig.tight_layout()
    fig.savefig("demo_output.png", dpi=120)
    print("\nsaved demo_output.png")


if __name__ == "__main__":
    main()
