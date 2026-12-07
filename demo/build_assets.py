"""Package what the demo needs into demo/assets (run after src/analyze.py):
selected checkpoints for the clean / corrupted validation settings + 200 test images per dataset."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402

A = ROOT / "demo" / "assets"
(A / "weights").mkdir(parents=True, exist_ok=True)
summ = pd.read_csv(ROOT / "results" / "summary.csv")
meta = {}
for r in summ.itertuples():
    if r.val_setting not in ("clean", "corrupt_all"):
        continue
    meta.setdefault(r.dataset, {}).setdefault(r.model, {})[r.val_setting] = int(r.selected_epoch)
    src = ROOT / "checkpoints" / f"{r.dataset}_{r.model}" / f"ep{r.selected_epoch:02d}.weights.h5"
    shutil.copy(src, A / "weights" / f"{r.dataset}_{r.model}_ep{r.selected_epoch:02d}.weights.h5")
(A / "checkpoints.json").write_text(json.dumps(meta, indent=1))
for ds in ("cifar10", "fmnist"):
    x, y = data.load(ds, n_test=200)["test_clean"]
    np.savez_compressed(A / f"{ds}_samples.npz", x=x, y=y)
print("assets written:", sorted(p.name for p in (A / "weights").iterdir()))
