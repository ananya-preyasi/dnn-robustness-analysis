"""Compact versions of VGG, ResNet, ConvNeXt and ViT for 32x32 inputs (Keras 3).

They keep each family's defining idea but are small enough to train on a CPU in minutes:
  * VGG      - stacks of plain 3x3 convolutions + max-pooling
  * ResNet   - residual (skip) connections around pairs of 3x3 convolutions
  * ConvNeXt - patchify stem, 7x7 depthwise conv, LayerNorm, inverted-bottleneck MLP (GELU)
  * ViT      - 4x4 patches -> tokens, multi-head self-attention transformer encoder

Every model exposes the same named tap points so the analysis code is model-agnostic:
  feat_early / feat_mid / feat_late : intermediate feature maps (for visualisation and
                                      for the feature-perturbation experiment)
  embedding                          : penultimate representation (for t-SNE)
Each tap point is a `FeatureNoise` layer: identity by default; at test time we can set its
`sigma` to add Gaussian noise to that layer's activations (feature-perturbation experiment).
"""
import keras
import numpy as np
from keras import layers, ops


@keras.saving.register_keras_serializable()
class FeatureNoise(layers.Layer):
    """Identity layer that can add noise scaled to the feature std: x + sigma*std(x)*N(0,1)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sigma = 0.0

    def call(self, x):
        if self.sigma == 0.0:
            return x
        std = ops.std(x)
        return x + self.sigma * std * keras.random.normal(ops.shape(x))


def _preprocess(inp):
    return layers.Rescaling(1.0 / 255)(inp)


def vgg(num_classes=10):
    inp = layers.Input((32, 32, 3))
    x = _preprocess(inp)

    def block(x, f):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
        return layers.MaxPooling2D()(x)

    x = FeatureNoise(name="feat_early")(block(x, 32))     # 16x16x32
    x = FeatureNoise(name="feat_mid")(block(x, 64))       # 8x8x64
    x = FeatureNoise(name="feat_late")(block(x, 128))     # 4x4x128
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = FeatureNoise(name="embedding")(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(num_classes, activation="softmax")(x), name="VGG")


def resnet(num_classes=10):
    inp = layers.Input((32, 32, 3))
    x = _preprocess(inp)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.ReLU()(layers.BatchNormalization(momentum=0.9)(x))

    def res_block(x, f, stride):
        sc = x
        y = layers.Conv2D(f, 3, strides=stride, padding="same", use_bias=False)(x)
        y = layers.ReLU()(layers.BatchNormalization(momentum=0.9)(y))
        y = layers.Conv2D(f, 3, padding="same", use_bias=False)(y)
        y = layers.BatchNormalization(momentum=0.9)(y)
        if stride != 1 or sc.shape[-1] != f:
            sc = layers.BatchNormalization(momentum=0.9)(layers.Conv2D(f, 1, strides=stride, use_bias=False)(sc))
        return layers.ReLU()(layers.Add()([y, sc]))        # the skip connection

    x = FeatureNoise(name="feat_early")(res_block(x, 32, 1))    # 32x32x32
    x = FeatureNoise(name="feat_mid")(res_block(x, 64, 2))      # 16x16x64
    x = FeatureNoise(name="feat_late")(res_block(x, 128, 2))    # 8x8x128
    x = layers.GlobalAveragePooling2D()(x)
    x = FeatureNoise(name="embedding")(x)
    return keras.Model(inp, layers.Dense(num_classes, activation="softmax")(x), name="ResNet")


def convnext(num_classes=10, dims=(48, 96, 192), depths=(2, 2, 2)):
    inp = layers.Input((32, 32, 3))
    x = _preprocess(inp)
    x = layers.Conv2D(dims[0], 2, strides=2)(x)            # "patchify" stem -> 16x16
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    def cnx_block(x, d):
        y = layers.DepthwiseConv2D(7, padding="same")(x)   # large-kernel depthwise conv
        y = layers.LayerNormalization(epsilon=1e-6)(y)
        y = layers.Dense(4 * d, activation="gelu")(y)      # inverted bottleneck (4x)
        y = layers.Dense(d)(y)
        return layers.Add()([x, y])

    taps = ["feat_early", "feat_mid", "feat_late"]
    for i, (d, n) in enumerate(zip(dims, depths)):
        if i > 0:                                           # downsample between stages
            x = layers.LayerNormalization(epsilon=1e-6)(x)
            x = layers.Conv2D(d, 2, strides=2)(x)
        for _ in range(n):
            x = cnx_block(x, d)
        x = FeatureNoise(name=taps[i])(x)                   # 16x16, 8x8, 4x4
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = FeatureNoise(name="embedding")(x)
    return keras.Model(inp, layers.Dense(num_classes, activation="softmax")(x), name="ConvNeXt")


@keras.saving.register_keras_serializable()
class AddPositionEmbedding(layers.Layer):
    def build(self, shape):
        self.pos = self.add_weight(shape=(1, shape[1], shape[2]), initializer="random_normal")

    def call(self, x):
        return x + self.pos


def vit(num_classes=10, patch=4, dim=128, depth=6, heads=4, mlp=256):
    inp = layers.Input((32, 32, 3))
    x = _preprocess(inp)
    x = layers.Conv2D(dim, patch, strides=patch)(x)        # 8x8 grid of patch embeddings
    x = layers.Reshape((-1, dim))(x)                        # 64 tokens
    x = AddPositionEmbedding()(x)

    def encoder(x):
        y = layers.LayerNormalization(epsilon=1e-6)(x)
        y = layers.MultiHeadAttention(heads, dim // heads)(y, y)   # self-attention
        x = layers.Add()([x, y])
        y = layers.LayerNormalization(epsilon=1e-6)(x)
        y = layers.Dense(mlp, activation="gelu")(y)
        y = layers.Dense(dim)(y)
        return layers.Add()([x, y])

    taps = {1: "feat_early", depth // 2: "feat_mid", depth: "feat_late"}
    for i in range(1, depth + 1):
        x = encoder(x)
        if i in taps:
            x = FeatureNoise(name=taps[i])(x)              # (64 tokens, dim)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = FeatureNoise(name="embedding")(x)
    return keras.Model(inp, layers.Dense(num_classes, activation="softmax")(x), name="ViT")


MODELS = {"vgg": vgg, "resnet": resnet, "convnext": convnext, "vit": vit}
