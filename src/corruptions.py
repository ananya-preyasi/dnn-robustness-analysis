"""Image corruptions from the `imagecorruptions` library (Hendrycks & Dietterich, 2019;
Michaelis et al., 2019), with two small compatibility patches for NumPy 2 / scikit-image >= 0.19.

The 15 standard corruptions are grouped into 4 families:
  noise:   gaussian_noise, shot_noise, impulse_noise
  blur:    defocus_blur, glass_blur, motion_blur, zoom_blur
  weather: snow, frost, fog, brightness
  digital: contrast, elastic_transform, pixelate, jpeg_compression
"""
import warnings
from multiprocessing import Pool

import numpy as np

# --- compatibility patches (library was written for older numpy / skimage) -------------
if not hasattr(np, "float_"):
    np.float_ = np.float64
warnings.filterwarnings("ignore")
import imagecorruptions.corruptions as _c  # noqa: E402
from skimage.filters import gaussian as _sk_gaussian  # noqa: E402


def _gaussian(img, sigma, multichannel=None, **kw):
    if multichannel:
        kw["channel_axis"] = -1
    return _sk_gaussian(img, sigma=sigma, **kw)


_c.gaussian = _gaussian
from imagecorruptions import corrupt, get_corruption_names  # noqa: E402

CORRUPTIONS = get_corruption_names()  # the 15 standard corruptions
FAMILIES = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
FAMILY_OF = {c: f for f, cs in FAMILIES.items() for c in cs}


def _one(args):
    img, name, sev, seed = args
    np.random.seed(seed)  # several corruptions use np.random internally
    out = corrupt(img, corruption_name=name, severity=sev)
    return np.clip(out, 0, 255).astype(np.uint8)[: img.shape[0], : img.shape[1]]


def corrupt_batch(X, names, severity=2, seed=0, workers=4):
    """Corrupt each image X[i] (uint8, HxWx3) with corruption names[i]."""
    jobs = [(X[i], names[i], severity, seed + i) for i in range(len(X))]
    with Pool(workers) as p:
        out = p.map(_one, jobs, chunksize=64)
    return np.stack(out)
