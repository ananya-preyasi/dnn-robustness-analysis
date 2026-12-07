# Robustness Analysis of Deep Neural Networks

How much does a deep network's accuracy fall when test images are noisy, blurred, foggy or
compressed, and does it help to **select the model with a corrupted validation set** instead of
a clean one?

This repo benchmarks compact versions of **VGG, ResNet, ConvNeXt and ViT** on **CIFAR-10** and
**Fashion-MNIST**, evaluates them on clean and corrupted test sets (15 corruption types from
[`imagecorruptions`](https://github.com/bethgelab/imagecorruptions)), and visualises what changes
inside the network with **feature maps** and **t-SNE**, at a scale that trains on a laptop CPU.

> **Scope, stated honestly.** Models are compact re-implementations (0.3M–0.9M parameters)
> trained from scratch for 10 epochs on 8,000 training images per dataset, so absolute
> accuracies are well below published full-size numbers. **ImageNet-100 is not included**
> (too large for the compute budget). Every number below is produced by the code in this repo.

## Problem

Models are usually trained, tuned and tested on clean data, but real inputs are messy:
sensor noise, motion blur, fog, JPEG artefacts. This project asks:

1. Train each architecture with a **clean** validation set, and again with a **corrupted**
   validation set (training data always clean).
2. **How much corruption** does the validation set need: all 15 types, or a smaller subset
   (severity fixed at 2)?
3. What if we perturb the **intermediate feature maps** instead of the input:
   which layers matter for robustness?
4. For every setting: report **clean and corrupted test accuracy**, and **visualise the change in
   the decision boundary** (feature maps, t-SNE).

## Approach

| Step | What we do |
|---|---|
| Data | CIFAR-10 (32×32 RGB) and Fashion-MNIST (28×28 grey, padded to 32×32, 3 channels). 20% of the training set is held out **once** (fixed seed) as validation, so it is identical across experiments. |
| Corruptions | 15 types in 4 families (noise, blur, weather, digital), severity 2. Each validation / test image gets one corruption type, balanced across types. |
| Models | Compact VGG (plain 3×3 conv stacks), ResNet (skip connections), ConvNeXt (patchify stem, 7×7 depthwise conv, LayerNorm, inverted-bottleneck MLP), ViT (4×4 patches, 6 transformer blocks). Same named "tap" layers in all four for analysis. |
| Training | Adam (1e-3), batch 128, 10 epochs, clean training data, checkpoint saved every epoch. |
| Validation settings | **Clean**, **corrupted (all 15)**, **corrupted (optimised subset)**. Each setting applies early stopping (patience 3, restore best) on its own validation accuracy to pick the checkpoint. Because the training data and seed are the same, the weight trajectory is identical across settings; only the selected checkpoint differs, so we train once and select three times (same result as three `EarlyStopping` runs, 1/3 of the compute). |
| Subset optimisation | Greedy forward selection of corruption types, using validation data only: add the type that makes the subset rank checkpoints most like the full 15-type set (mean Spearman ρ across all runs). Stop at the smallest subset with ρ ≥ 0.95. We also test the corrupted *fraction* of the validation set (0–100%). |
| Evaluation | Accuracy on the full clean test set (10,000 images) and its corrupted copy; per-corruption and per-family breakdown. |
| Visualisation | Feature maps (early and middle layers, clean vs corrupted input) and t-SNE of the penultimate layer with silhouette scores, for every model and setting. |
| Feature perturbation | Gaussian noise (scaled to each layer's activation std) injected at early / middle / late feature maps or the embedding, at test time. |

## Key findings

1. **Corruption hurts every model badly.** Mean test accuracy across all 8 runs fell from
   **0.68 (clean) to 0.41 (corrupted)**. Fog and contrast were the most damaging corruptions on
   both datasets.
2. **A corrupted validation set picks a different checkpoint in 6 of 8 runs**, most often an
   earlier one: corrupted-validation accuracy peaks before clean accuracy does. On average this
   gave **+1.4 points corrupted accuracy for −2.3 points clean accuracy**. On Fashion-MNIST it
   improved corrupted accuracy for all four models (best: ResNet 0.378 → 0.417, ConvNeXt
   0.426 → 0.464); on CIFAR-10 the effect was mixed.
3. **You don't need all 15 corruptions.** A greedy search on validation data found a
   **5-type subset** (motion blur, shot noise, glass blur, frost, impulse noise) that ranks
   checkpoints like the full set (Spearman ρ = 0.96), at one-third of the cost. Corrupting about
   half of the validation images was enough on Fashion-MNIST.
4. **Representations collapse under corruption.** On Fashion-MNIST, t-SNE silhouette scores of the
   penultimate layer fall from 0.26–0.33 (clean) to about −0.07–0.08 (corrupted).
5. **Early layers are the fragile part.** Noise injected into early feature maps costs CNNs up to
   35 points of accuracy; the same noise in late feature maps costs ≤ 1.3 points. ViT and
   ConvNeXt were much less sensitive to early-layer noise than VGG and ResNet.

Full tables: [`results/RESULTS.md`](results/RESULTS.md).

![Test accuracy](results/figures/accuracy_clean_vs_corrupted.png)
![Validation curves](results/figures/validation_curves_fmnist.png)
![t-SNE](results/figures/tsne_fmnist.png)

| More figures | |
|---|---|
| Accuracy by corruption family | [`per_family_accuracy.png`](results/figures/per_family_accuracy.png) |
| Corruption subset search | [`subset_selection.png`](results/figures/subset_selection.png) |
| Feature maps (per model) | [`results/figures/feature_maps_*.png`](results/figures) |
| t-SNE, CIFAR-10 | [`tsne_cifar10.png`](results/figures/tsne_cifar10.png) |
| Noise inside the network | [`feature_perturbation.png`](results/figures/feature_perturbation.png) |

## Demo

`streamlit run demo/app.py`: choose a dataset, model, test image, corruption and severity, and
compare the predictions of the clean-validation and corrupted-validation checkpoints, plus the
feature maps for the clean and corrupted image. It runs offline from `demo/assets/`.

## Repository layout

```
├── src/
│   ├── data.py                  # datasets, fixed 80/20 split, cached corrupted val/test sets
│   ├── corruptions.py           # 15 corruptions (imagecorruptions + numpy2/skimage patches)
│   ├── models.py                # compact VGG / ResNet / ConvNeXt / ViT with named tap layers
│   ├── train.py                 # trains one model, logs val accuracy per epoch & corruption
│   ├── analyze.py               # subset optimisation, early stopping per setting, test eval
│   ├── visualize.py             # all figures (accuracy, curves, feature maps, t-SNE)
│   └── feature_perturbation.py  # noise inside the network
├── demo/
│   ├── app.py                   # Streamlit demo (runs offline from demo/assets)
│   ├── quick_demo.py            # no-browser fallback: prints predictions, saves a figure
│   ├── build_assets.py          # packages selected checkpoints + sample images
│   └── assets/                  # trained weights and 200 test images per dataset
├── results/                     # CSVs, RESULTS.md and figures/ (all generated)
├── run_all.sh                   # reproduce everything (~35 min on a 4-core CPU)
└── requirements.txt
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Demo only (no training, no downloads)
streamlit run demo/app.py
python demo/quick_demo.py --dataset cifar10 --model resnet --corruption fog

# Reproduce all results from scratch
./run_all.sh
```

## Limitations and next steps

- Compact models and short training: rankings between architectures may change at full scale
  (ViT in particular needs far more data or pre-training).
- ImageNet-100 not run. Next step: the same pipeline with ImageNet-pretrained backbones
  fine-tuned on ImageNet-100, on a GPU.
- Validation only selects the checkpoint here. Corrupted data would likely matter much more if it
  were also used in **training** (augmentation such as AugMix) or for hyperparameter tuning.
- One seed per run; repeating with several seeds would give error bars.

## References

- Hendrycks & Dietterich (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR.
- Michaelis et al. (2019). *Benchmarking Robustness in Object Detection* (`imagecorruptions` library).
- Simonyan & Zisserman (2015) VGG; He et al. (2016) ResNet; Liu et al. (2022) ConvNeXt; Dosovitskiy et al. (2021) ViT.
- van der Maaten & Hinton (2008). *Visualizing Data using t-SNE.*
- Code was written with help from an AI assistant (Claude); every design choice is documented in the code comments.
