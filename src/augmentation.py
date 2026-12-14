"""Random data augmentations, applied to training crops only.

Order used in GlacierTrainDataset (see data.py):
    1. augment_geometric  on the raw crop + label
    2. add_speckle        on the raw crop (before normalization)
    3. normalize_image    (preprocessing.py)
    4. augment_intensity  on the normalized crop (after normalization,
                          otherwise the per-image normalization would cancel it)

All functions take a numpy Generator ``rng`` so that the randomness is
controlled by the caller.
"""
import numpy as np


def augment_geometric(img, lab, rng):
    """Random 90-degree rotation and horizontal flip, applied identically to
    the image and its label (glacier orientation is arbitrary across scenes).
    Rotation + horizontal flip together cover all 8 flips/rotations."""
    k = rng.integers(4)
    img, lab = np.rot90(img, k), np.rot90(lab, k)
    if rng.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def add_speckle(img, rng, p=0.3, looks_range=(4, 16)):
    """Multiplicative Gamma noise (mean 1) on the raw intensities, mimicking
    the different speckle levels of the sensors. Fewer looks = stronger
    speckle. Returns a float32 image in raw intensity units."""
    img = img.astype(np.float32)
    if rng.random() < p:
        looks = rng.uniform(*looks_range)
        img = img * rng.gamma(looks, 1 / looks, size=img.shape).astype(np.float32)
    return img


def augment_intensity(x, rng, p=0.5, contrast=(0.8, 1.25), offset=0.25):
    """Random contrast/offset on an already normalized crop, to make the
    model robust to the residual brightness differences between sensors."""
    if rng.random() < p:
        x = x * rng.uniform(*contrast) + rng.uniform(-offset, offset)
    return x
