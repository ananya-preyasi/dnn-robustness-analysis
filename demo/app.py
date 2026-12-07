"""Interactive interview demo.

    streamlit run demo/app.py

Pick a dataset, an architecture and a test image, apply any of the 15 corruptions at any
severity, and watch how the prediction, the confidence and the feature maps change. The app
compares the checkpoint selected with a CLEAN validation set against the one selected with a
CORRUPTED validation set. Precomputed result figures are on the second tab.
Runs fully offline from demo/assets (no dataset download, no training).
"""
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import keras  # noqa: E402
from corruptions import CORRUPTIONS, FAMILY_OF, corrupt  # noqa: E402
from data import CLASS_NAMES  # noqa: E402
from models import MODELS  # noqa: E402

ASSETS = ROOT / "demo" / "assets"
FIG = ROOT / "results" / "figures"
NICE = {"vgg": "VGG", "resnet": "ResNet", "convnext": "ConvNeXt", "vit": "ViT",
        "cifar10": "CIFAR-10", "fmnist": "Fashion-MNIST"}
SETTINGS = {"clean": "Clean validation", "corrupt_all": "Corrupted validation"}

st.set_page_config(page_title="DNN robustness demo", layout="wide")


@st.cache_resource
def load_model(ds, m, setting):
    meta = json.loads((ASSETS / "checkpoints.json").read_text())
    ep = meta[ds][m][setting]
    model = MODELS[m]()
    model.load_weights(ASSETS / "weights" / f"{ds}_{m}_ep{ep:02d}.weights.h5")
    taps = keras.Model(model.input, [model.get_layer("feat_early").output,
                                     model.get_layer("feat_mid").output])
    return model, taps, ep


@st.cache_data
def samples(ds):
    d = np.load(ASSETS / f"{ds}_samples.npz")
    return d["x"], d["y"]


def grid(f):
    if f.ndim == 2:                       # ViT tokens -> 8x8 grid
        s = int(np.sqrt(f.shape[0]))
        f = f.reshape(s, s, -1)
    return f


def norm(a):
    a = a - a.min()
    return a / (a.max() + 1e-8)


st.title("How robust are deep networks to corrupted images?")
st.caption("Compact VGG, ResNet, ConvNeXt and ViT trained on clean data. "
           "Validation set used for model selection: clean vs corrupted.")

tab1, tab2 = st.tabs(["Live demo", "Results"])
with st.sidebar:
    ds = st.selectbox("Dataset", ["cifar10", "fmnist"], format_func=NICE.get)
    m = st.selectbox("Model", ["vgg", "resnet", "convnext", "vit"], format_func=NICE.get)
    X, Y = samples(ds)
    idx = st.slider("Test image", 0, len(X) - 1, 3)
    corr = st.selectbox("Corruption", ["none"] + CORRUPTIONS,
                        index=1 + CORRUPTIONS.index("gaussian_noise"))
    sev = st.slider("Severity", 1, 5, 2)

with tab1:
    x = X[idx]
    if corr == "none":
        xc = x
    else:
        np.random.seed(idx)
        xc = np.clip(corrupt(x, corruption_name=corr, severity=sev), 0, 255).astype(np.uint8)[:32, :32]
    names = CLASS_NAMES[ds]
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.image(x, caption=f"Original (true: {names[Y[idx]]})", width=200)
    c2.image(xc, caption=f"{corr} (family: {FAMILY_OF.get(corr, '-')}), severity {sev}"
             if corr != "none" else "No corruption", width=200)
    with c3:
        for s, label in SETTINGS.items():
            model, taps, ep = load_model(ds, m, s)
            p_clean = model.predict(x[None], verbose=0)[0]
            p_corr = model.predict(xc[None], verbose=0)[0]
            ok = lambda p: "✅" if p.argmax() == Y[idx] else "❌"
            st.markdown(f"**{label}** (checkpoint from epoch {ep})")
            st.write(f"Original → **{names[p_clean.argmax()]}** ({p_clean.max():.0%}) {ok(p_clean)}  \n"
                     f"Corrupted → **{names[p_corr.argmax()]}** ({p_corr.max():.0%}) {ok(p_corr)}")
            top = np.argsort(-p_corr)[:3]
            st.bar_chart({names[t]: float(p_corr[t]) for t in top}, horizontal=True, height=140)

    st.subheader("What the network 'sees': feature maps")
    model, taps, _ = load_model(ds, m, "clean")
    outs_clean = [grid(a[0]) for a in taps.predict(x[None], verbose=0)]
    outs_corr = [grid(a[0]) for a in taps.predict(xc[None], verbose=0)]
    for name, li in [("Early layer", 0), ("Middle layer", 1)]:
        ch = np.argsort(-outs_clean[li].var((0, 1)))[:6]
        st.caption(f"{name}: top 6 channels, original (top row) vs corrupted (bottom row)")
        cols = st.columns(6)
        for k, c in enumerate(ch):
            cols[k].image(norm(outs_clean[li][..., c]), width="stretch", clamp=True)
            cols[k].image(norm(outs_corr[li][..., c]), width="stretch", clamp=True)

with tab2:
    for f, cap in [("accuracy_clean_vs_corrupted.png", "Clean vs corrupted test accuracy"),
                   ("per_family_accuracy.png", "Which corruption families hurt most"),
                   (f"validation_curves_{ds}.png", "Which epoch each validation set picks"),
                   ("subset_selection.png", "How many corruption types the validation set needs"),
                   (f"tsne_{ds}.png", "t-SNE of learned features"),
                   ("feature_perturbation.png", "Noise injected inside the network")]:
        if (FIG / f).exists():
            st.subheader(cap)
            st.image(str(FIG / f), width="stretch")
