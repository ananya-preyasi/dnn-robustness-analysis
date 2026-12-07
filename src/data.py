"""Datasets, fixed train/validation split, and the clean/corrupted validation & test sets.

* CIFAR-10 (32x32 RGB) and Fashion-MNIST (28x28 grey, padded to 32x32 and repeated to 3
  channels so every architecture and every corruption works unchanged).
* No official validation set exists, so 20% of the training set is held out ONCE with a fixed
  seed and cached, so it is identical across every experiment (so comparisons are fair).
* Corrupted sets are generated once and cached in data/ as .npz files.
"""
from pathlib import Path

import numpy as np
from tensorflow import keras

from corruptions import CORRUPTIONS, corrupt_batch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"
SEED = 42
SEVERITY = 2

CLASS_NAMES = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"],
    "fmnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
}


def _load_raw(name):
    if name == "cifar10":
        (xtr, ytr), (xte, yte) = keras.datasets.cifar10.load_data()
    elif name == "fmnist":
        (xtr, ytr), (xte, yte) = keras.datasets.fashion_mnist.load_data()
        pad = lambda x: np.repeat(np.pad(x, ((0, 0), (2, 2), (2, 2)))[..., None], 3, -1)
        xtr, xte = pad(xtr), pad(xte)
    else:
        raise ValueError(name)
    return xtr, ytr.ravel(), xte, yte.ravel()


def load(name, n_train=None, n_val=None, n_test=None):
    """Return a dict with uint8 images and int labels for every split we use.

    keys: train, val_clean, val_corrupt (+ val_corruption_type), test_clean,
          test_corrupt (+ test_corruption_type)
    """
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{name}_sets.npz"
    if not f.exists():
        xtr, ytr, xte, yte = _load_raw(name)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(xtr))
        n_v = int(0.2 * len(xtr))                       # 20% held-out validation split
        v_idx, t_idx = perm[:n_v], perm[n_v:]
        xv, yv = xtr[v_idx], ytr[v_idx]
        # Every validation image gets ONE corruption type, drawn uniformly from the 15
        # (balanced), at severity 2. Keeping the type lets us later score any subset.
        v_types = np.array(CORRUPTIONS)[np.arange(len(xv)) % len(CORRUPTIONS)]
        rng.shuffle(v_types)
        print(f"[{name}] corrupting {len(xv)} validation images ...")
        xv_c = corrupt_batch(xv, v_types, SEVERITY, seed=1)
        # Corrupted test set: the same balanced scheme with a different seed.
        te_types = np.array(CORRUPTIONS)[np.arange(len(xte)) % len(CORRUPTIONS)]
        rng.shuffle(te_types)
        print(f"[{name}] corrupting {len(xte)} test images ...")
        xte_c = corrupt_batch(xte, te_types, SEVERITY, seed=10**6)
        np.savez_compressed(f, x_train=xtr[t_idx], y_train=ytr[t_idx],
                            x_val=xv, y_val=yv, x_val_c=xv_c, val_types=v_types,
                            x_test=xte, y_test=yte, x_test_c=xte_c, test_types=te_types)
    d = np.load(f, allow_pickle=False)
    cut = lambda a, n: a if n is None else a[:n]
    return {
        "train": (cut(d["x_train"], n_train), cut(d["y_train"], n_train)),
        "val_clean": (cut(d["x_val"], n_val), cut(d["y_val"], n_val)),
        "val_corrupt": (cut(d["x_val_c"], n_val), cut(d["y_val"], n_val)),
        "val_types": cut(d["val_types"], n_val),
        "test_clean": (cut(d["x_test"], n_test), cut(d["y_test"], n_test)),
        "test_corrupt": (cut(d["x_test_c"], n_test), cut(d["y_test"], n_test)),
        "test_types": cut(d["test_types"], n_test),
    }
