# Results

All numbers are real outputs of `run_all.sh` (compact models, 8,000 training images, 10 epochs, CPU). Accuracy is on the full 10,000-image test sets; the corrupted test set applies one of the 15 corruptions (severity 2) to each test image.


## CIFAR-10

| Model | Validation set | Epoch picked | Clean test acc | Corrupted test acc | Corrupted / clean |
|---|---|---|---|---|---|
| VGG | Clean val | 9 | 0.624 | 0.341 | 0.55 |
| VGG | Corrupted val (all 15) | 9 | 0.624 | 0.341 | 0.55 |
| VGG | Corrupted val (subset of 5) | 6 | 0.582 | 0.337 | 0.58 |
| ResNet | Clean val | 7 | 0.546 | 0.290 | 0.53 |
| ResNet | Corrupted val (all 15) | 2 | 0.447 | 0.299 | 0.67 |
| ResNet | Corrupted val (subset of 5) | 2 | 0.447 | 0.299 | 0.67 |
| ConvNeXt | Clean val | 9 | 0.500 | 0.405 | 0.81 |
| ConvNeXt | Corrupted val (all 15) | 9 | 0.500 | 0.405 | 0.81 |
| ConvNeXt | Corrupted val (subset of 5) | 9 | 0.500 | 0.405 | 0.81 |
| ViT | Clean val | 9 | 0.400 | 0.327 | 0.82 |
| ViT | Corrupted val (all 15) | 10 | 0.385 | 0.321 | 0.83 |
| ViT | Corrupted val (subset of 5) | 9 | 0.400 | 0.327 | 0.82 |

## Fashion-MNIST

| Model | Validation set | Epoch picked | Clean test acc | Corrupted test acc | Corrupted / clean |
|---|---|---|---|---|---|
| VGG | Clean val | 5 | 0.881 | 0.619 | 0.70 |
| VGG | Corrupted val (all 15) | 6 | 0.875 | 0.646 | 0.74 |
| VGG | Corrupted val (subset of 5) | 6 | 0.875 | 0.646 | 0.74 |
| ResNet | Clean val | 3 | 0.819 | 0.378 | 0.46 |
| ResNet | Corrupted val (all 15) | 1 | 0.768 | 0.417 | 0.54 |
| ResNet | Corrupted val (subset of 5) | 1 | 0.768 | 0.417 | 0.54 |
| ConvNeXt | Clean val | 10 | 0.836 | 0.426 | 0.51 |
| ConvNeXt | Corrupted val (all 15) | 7 | 0.830 | 0.464 | 0.56 |
| ConvNeXt | Corrupted val (subset of 5) | 7 | 0.830 | 0.464 | 0.56 |
| ViT | Clean val | 9 | 0.804 | 0.453 | 0.56 |
| ViT | Corrupted val (all 15) | 6 | 0.798 | 0.460 | 0.58 |
| ViT | Corrupted val (subset of 5) | 6 | 0.798 | 0.460 | 0.58 |

## Optimised corruption subset

Greedy selection (validation data only) picked **motion_blur, shot_noise, glass_blur, frost, impulse_noise** (mean Spearman rho = 0.96 with the full 15-corruption ranking of checkpoints). Full path in `subset_selection.csv`.

| k | added corruption | family | mean rho vs all 15 |
|---|---|---|---|
| 1 | motion_blur | blur | 0.739 |
| 2 | shot_noise | noise | 0.914 |
| 3 | glass_blur | blur | 0.927 |
| 4 | frost | weather | 0.927 |
| 5 | impulse_noise | noise | 0.961 |
| 6 | zoom_blur | blur | 0.971 |
| 7 | fog | weather | 0.976 |
| 8 | gaussian_noise | noise | 0.979 |

## How much of the validation set should be corrupted? (mean over 4 models)

| Dataset | Corrupted fraction | Clean test acc | Corrupted test acc |
|---|---|---|---|
| CIFAR-10 | 0.00 | 0.517 | 0.341 |
| CIFAR-10 | 0.25 | 0.517 | 0.341 |
| CIFAR-10 | 0.50 | 0.517 | 0.341 |
| CIFAR-10 | 0.75 | 0.493 | 0.343 |
| CIFAR-10 | 1.00 | 0.489 | 0.341 |
| Fashion-MNIST | 0.00 | 0.835 | 0.469 |
| Fashion-MNIST | 0.25 | 0.836 | 0.480 |
| Fashion-MNIST | 0.50 | 0.835 | 0.491 |
| Fashion-MNIST | 0.75 | 0.820 | 0.498 |
| Fashion-MNIST | 1.00 | 0.818 | 0.497 |

## Noise injected into intermediate feature maps (sigma = 1, clean test, 2,000 images)

Drop in clean test accuracy when Gaussian noise (scaled to each layer's activation std) is added
at one depth. Full table (also sigma = 0.5) in `feature_perturbation.csv`.

| Dataset | Model | Clean acc | Early | Middle | Late | Embedding | All |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | VGG | 0.625 | 0.135 | 0.046 | 0.013 | 0.106 | 0.280 |
| CIFAR-10 | ResNet | 0.556 | 0.167 | 0.061 | 0.003 | 0.054 | 0.261 |
| CIFAR-10 | ConvNeXt | 0.495 | 0.012 | 0.011 | 0.003 | 0.049 | 0.127 |
| CIFAR-10 | ViT | 0.390 | -0.002 | 0.004 | 0.007 | 0.087 | 0.087 |
| Fashion-MNIST | VGG | 0.888 | 0.045 | 0.023 | 0.009 | 0.088 | 0.249 |
| Fashion-MNIST | ResNet | 0.822 | 0.347 | 0.050 | 0.002 | 0.026 | 0.388 |
| Fashion-MNIST | ConvNeXt | 0.840 | 0.079 | 0.021 | -0.001 | 0.017 | 0.202 |
| Fashion-MNIST | ViT | 0.809 | 0.061 | 0.003 | -0.001 | 0.034 | 0.107 |
