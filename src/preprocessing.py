"""Preprocessing of the CaFFe SAR images and labels.

Deterministic steps, applied identically to train, validation and test data:
    - Load the raw SAR images (load_image)
    - Convert the raw label values to class indices (load_label)
    - Normalize the images per image (image_stats, normalize_image)
"""
import numpy as np
from PIL import Image

# Label encoding: raw PNG value -> class index (NA is kept as a class, I saw that in the paper CaFFe)
LABEL_VALUES = (0, 64, 127, 254)
CLASS_NAMES = ("NA", "rock", "glacier", "ocean")
GLACIER_CLASS = CLASS_NAMES.index("glacier")
NUM_CLASSES = len(CLASS_NAMES)
SENSORS = ["ENVISAT", "ERS", "PALSAR", "RSAT", "S1", "TSX"]   # TDX has no class of its own - we set TSX==TDX and assume they produce similar outputs

# Table to convert raw PNG values to class indices (0..3).
# Unexpected values are mapped to 255.
# _LUT[0] = 0 : NA, _LUT[64] = 1 : rock, _LUT[127] = 2 : glacier, _LUT[254] = 3 : ocean
_LUT = np.full(256, 255, dtype=np.uint8)  # 255 = unexpected value
for _i, _v in enumerate(LABEL_VALUES):
    _LUT[_v] = _i


# --------------------------------------------------------------------------- loading
def load_image(path):
    """Raw SAR image as uint8 array (H, W)."""
    return np.array(Image.open(path).convert("L"))


def load_label(path):
    """Label as class indices 0..3 (uint8, H x W)."""
    lab = _LUT[np.array(Image.open(path))]
    if (lab == 255).any():
        raise ValueError(f"Unexpected label value in {path}")
    return lab


# --------------------------------------------------------------------------- normalization
def image_stats(img):
    """Mean and std of the non-zero pixels of a full SAR image."""
    vals = img[img > 0] if (img > 0).any() else img.ravel()
    vals = vals.astype(np.float32)
    return float(vals.mean()), float(vals.std())


def normalize_image(img, stats=None, eps=1e-8, clip=5.0):
    """Per-image standardization of a SAR image.

    Mean and std are computed on non-zero pixels only: zero pixels are SAR
    no-data/shadow and would otherwise bias the statistics (their share varies
    from ~2% to ~22% depending on the sensor). Zero pixels are still normalized
    with the same statistics, so they map to the minimum value of the image
    (around -1 in practice) and the model can still use them as an NA cue.
    Values are clipped to [-clip, clip] to limit the influence of very bright
    scatterers.

    Per-image (rather than global) statistics reduce the brightness offsets
    between sensors (mean intensity ranges from ~49 for TDX to ~89 for RSAT).
    Labels are never used, so the same function applies at test time.

    ``stats`` = (mean, std) of the *full* image; pass it when normalizing a
    crop so that crops are normalized consistently with the full image.
    """
    mean, std = image_stats(img) if stats is None else stats
    x = (img.astype(np.float32) - mean) / (std + eps)
    return np.clip(x, -clip, clip)
