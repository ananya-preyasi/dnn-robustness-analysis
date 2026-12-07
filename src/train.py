"""Train one architecture on one dataset and record everything the analysis needs.

Design (why the three validation settings share one training run)
-----------------------------------------------------------------
In this project the training data is ALWAYS clean; only the validation set changes
(clean vs corrupted vs an optimised subset of corruptions). The validation set's job is model
selection: early stopping / choosing the checkpoint we deploy. With a fixed seed and a fixed
learning-rate schedule, training with different validation sets produces the *same weight
trajectory*; only the epoch that gets selected differs. So we train once, save a checkpoint
every epoch, score every checkpoint on every validation set, and then apply early stopping
(patience 3, restore best) separately for each validation setting. This is exactly what
three separate `model.fit(..., callbacks=[EarlyStopping(...)])` runs would do, for 1/3 of the
compute.

Usage: python src/train.py --dataset cifar10 --model resnet --epochs 10 --n_train 8000
"""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np

import data
from corruptions import CORRUPTIONS
from models import MODELS

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "fmnist"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    keras.utils.set_random_seed(data.SEED)
    d = data.load(args.dataset, n_train=args.n_train, n_val=args.n_val)
    xtr, ytr = d["train"]
    xvc, yv = d["val_clean"]
    xvx, _ = d["val_corrupt"]
    vtypes = d["val_types"]

    model = MODELS[args.model]()
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    ckdir = ROOT / "checkpoints" / f"{args.dataset}_{args.model}"
    ckdir.mkdir(parents=True, exist_ok=True)

    log = {"args": vars(args), "params": model.count_params(), "epochs": []}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        h = model.fit(xtr, ytr, batch_size=args.batch, epochs=1, verbose=0, shuffle=True)
        pc = model.predict(xvc, batch_size=512, verbose=0).argmax(1)
        px = model.predict(xvx, batch_size=512, verbose=0).argmax(1)
        per_type = {c: float((px[vtypes == c] == yv[vtypes == c]).mean()) for c in CORRUPTIONS}
        rec = {"epoch": ep,
               "train_acc": float(h.history["accuracy"][0]),
               "train_loss": float(h.history["loss"][0]),
               "val_clean_acc": float((pc == yv).mean()),
               "val_corrupt_acc": float((px == yv).mean()),
               "val_corrupt_per_type": per_type}
        log["epochs"].append(rec)
        model.save_weights(ckdir / f"ep{ep:02d}.weights.h5")
        print(f"[{args.dataset}/{args.model}] ep {ep:2d} train {rec['train_acc']:.3f} "
              f"val_clean {rec['val_clean_acc']:.3f} val_corrupt {rec['val_corrupt_acc']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    log["train_seconds"] = time.time() - t0
    out = ROOT / "results" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.dataset}_{args.model}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
