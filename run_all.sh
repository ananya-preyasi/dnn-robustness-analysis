#!/usr/bin/env bash
# Train every (dataset, model) pair, then run the analysis. ~30 min on a 4-core CPU.
set -e
cd "$(dirname "$0")"
export TF_CPP_MIN_LOG_LEVEL=3
for ds in cifar10 fmnist; do
  for m in vgg resnet convnext vit; do
    python src/train.py --dataset $ds --model $m --epochs 10 --n_train 8000
  done
done
python src/analyze.py
python src/visualize.py
python src/feature_perturbation.py
