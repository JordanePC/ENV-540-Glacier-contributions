"""Dataset handling for the CaFFe glacier segmentation dataset.

Expected layout (see README):
    data/sar_images/{train,test}/<stem>.png
    data/zones/{train,test}/<stem>_zones.png
    data/area_masks/test/<glacier>_area_mask.png

File stems follow ``Glacier_Date_Sensor_Resolution_Quality_Orbit``,
e.g. ``COL_2011-06-18_TDX_20_1_024``.

Contents:
    - build_metadata: one row per image (glacier, date, sensor, paths); TDX is merged into TSX
    - load_area_mask: valid-area mask of a test glacier (where the glacier area is measured)
    - split_train_val_test: leave-glacier-out validation split; the first year (365 days)
      of each test glacier is removed from the test set and optionally added to training
    - GlacierTrainDataset (random or mixed crops, augmented), GlacierEvalDataset (full images)
    - class_frequencies, sensor_frequencies: weights of the segmentation and sensor losses

Preprocessing (loading, label encoding, normalization) is in preprocessing.py,
data augmentation in augmentation.py.
"""
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from PIL import Image

from augmentation import add_speckle, augment_geometric, augment_intensity
from preprocessing import (CLASS_NAMES, GLACIER_CLASS, NUM_CLASSES, SENSORS,
                           image_stats, load_image, load_label, normalize_image)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PIXEL_AREA_KM2 = 20 * 20 / 1e6  # 20 m resolution


TRAIN_GLACIERS = ("Crane", "DBE", "JAC", "Jorum", "SI")
TEST_GLACIERS = ("COL", "Mapple")


# --------------------------------------------------------------------------- metadata
def build_metadata(data_dir=DATA_DIR, convert_TDX2TSX: bool = True):
    """
    One row per image: split, glacier, date, sensor, quality and file paths.
    Optionally allow to convert TDX to TSX - this should be justifiable, as even though they are different satellites, 
    they have very similar SAR characteristics (NOTE: We do this because TDX only appears in the test glacier)
    """
    data_dir = Path(data_dir)
    rows = []
    for split in ("train", "test"):
        for p in sorted((data_dir / "sar_images" / split).glob("*.png")):
            glacier, date, sensor, res, quality, orbit = p.stem.split("_")
            if convert_TDX2TSX and sensor == "TDX":
                sensor ="TSX"
            rows.append(dict(
                stem=p.stem, split=split, glacier=glacier, date=pd.to_datetime(date),
                sensor=sensor, sensor_id=SENSORS.index(sensor), resolution_m=int(res),
                quality=int(quality), orbit=orbit, img_path=p,
                label_path=data_dir / "zones" / split / f"{p.stem}_zones.png",
            ))
    return pd.DataFrame(rows)


def load_area_mask(glacier, data_dir=DATA_DIR):
    """Boolean valid-area mask for a test glacier (True = area is measured)."""
    return np.array(Image.open(Path(data_dir) / "area_masks" / "test" / f"{glacier}_area_mask.png")) > 0


# --------------------------------------------------------------------------- splits
def split_train_val_test(meta, val_glaciers=("Jorum",),
                         include_first_year=False):
    """
    Split metadata into train, validation and test sets.

    Validation:
        Selected glaciers from the original training split.

    Training:
        Remaining original training glaciers.
        Optionally includes first-year images from test glaciers.

    Test:
        Only test images acquired after the first year of each glacier (independent of the first_year flag!).
    """
    # Original train and test data (train includes val)
    train = meta[meta.split == "train"].copy()
    test = meta[meta.split == "test"].copy()

    # Identify first-year test images
    first = test.groupby("glacier").date.transform("min")
    test["first_year"] = test.date < first + pd.Timedelta(days=365)

    # Separate first-year and remaining test images
    test_first_year = test[test.first_year].copy()
    test = test[~test.first_year].copy()

    # Leave-glacier-out validation split
    is_val = train.glacier.isin(val_glaciers)
    val = train[is_val].copy()
    train = train[~is_val].copy()

    # If flagged - include first year of the testset into the training data
    if include_first_year:
        train = pd.concat([train, test_first_year], ignore_index=True)

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# --------------------------------------------------------------------------- datasets
class _InMemory:
    """Loads all images/labels of a metadata table once, as uint8 arrays."""

    def __init__(self, meta):
        self.meta = meta.reset_index(drop=True)
        self.images = [load_image(p) for p in self.meta.img_path]
        self.labels = [load_label(p) for p in self.meta.label_path]
        self.stats = [image_stats(im) for im in self.images]

    def _item_info(self, i):
        r = self.meta.iloc[i]
        return dict(index=i, sensor_id=int(r.sensor_id))


class GlacierTrainDataset(_InMemory):
    """Random or mixed crops for training.

    Each epoch draws ``samples_per_image`` random crops of size ``crop_size``
    from every image (images are 382-1492 px, too large and too variable to be
    batched whole). Crops are padded with zeros (= NA in the label) if the
    image is smaller than the crop.

    ``crop_strategy='mixed'`` assigns successive dataset slots to random,
    random, rock, boundary (50/25/25 when the length is divisible by four).
    Boundary means glacier/rock or glacier/ocean, never NA. Each image still
    supplies exactly ``samples_per_image`` crops. Missing targets fall back
    to random crops. Up to ``crop_attempts`` candidates are tried to meet
    ``min_valid_fraction``; otherwise the most valid candidate is returned.
    Fractions refer to crop types, not resulting pixel class proportions.

    Returns ``(image [1, H, W] float32, label [H, W] int64, sensor_id int)``.

    Randomness is drawn from torch's RNG, so it is reproducible with
    ``torch.manual_seed`` and differs between DataLoader workers.
    """

    def __init__(self, meta, crop_size=256, samples_per_image=8, augment=True,
                 crop_strategy="random", min_valid_fraction=0.8, crop_attempts=20):
        if crop_strategy not in ("random", "mixed"):
            raise ValueError("crop_strategy must be 'random' or 'mixed'")
        if crop_size < 1 or samples_per_image < 1 or crop_attempts < 1:
            raise ValueError("crop_size, samples_per_image and crop_attempts must be positive")
        if not 0 <= min_valid_fraction <= 1:
            raise ValueError("min_valid_fraction must be between 0 and 1")
        super().__init__(meta)
        self.crop_size = crop_size
        self.samples_per_image = samples_per_image
        self.do_augment = augment
        self.crop_strategy = crop_strategy
        self.min_valid_fraction = min_valid_fraction
        self.crop_attempts = crop_attempts
        self._target_cache = {}

    def __len__(self):
        return len(self.images) * self.samples_per_image

    def _random_crop(self, img, lab, rng):
        c = self.crop_size
        H, W = img.shape
        if H < c or W < c:
            ph, pw = max(c - H, 0), max(c - W, 0)
            img = np.pad(img, ((0, ph), (0, pw)))
            lab = np.pad(lab, ((0, ph), (0, pw)))  # 0 = NA
            H, W = img.shape
        y, x = rng.integers(H - c + 1), rng.integers(W - c + 1)
        return img[y:y + c, x:x + c], lab[y:y + c, x:x + c]

    def _target_pixels(self, i):
        """Cache bounded pools of rock and boundary anchors per image."""
        if i not in self._target_cache:
            lab = self.labels[i]
            rock = CLASS_NAMES.index("rock")
            ocean = CLASS_NAMES.index("ocean")
            boundary = np.zeros(lab.shape, dtype=bool)
            # Mark both sides of each 4-connected glacier/rock-or-ocean edge.
            for left_slice, right_slice in (
                ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ):
                left, right = lab[left_slice], lab[right_slice]
                edge = (((left == GLACIER_CLASS) & np.isin(right, (rock, ocean))) |
                        ((right == GLACIER_CLASS) & np.isin(left, (rock, ocean))))
                boundary[left_slice] |= edge
                boundary[right_slice] |= edge
            pools = {}
            for name, mask in (("rock", lab == rock), ("boundary", boundary)):
                pixels = np.flatnonzero(mask)
                # Deterministic spatial coverage without storing millions of indices.
                if len(pixels) > 4096:
                    pixels = pixels[np.linspace(0, len(pixels) - 1, 4096, dtype=int)]
                pools[name] = pixels
            self._target_cache[i] = pools
        return self._target_cache[i]

    def _mixed_crop(self, i, kind, rng):
        img, lab = self.images[i], self.labels[i]
        original_width = lab.shape[1]
        c = self.crop_size
        anchors = self._target_pixels(i).get(kind, ()) if kind != "random" else ()
        ph, pw = max(c - lab.shape[0], 0), max(c - lab.shape[1], 0)
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw)))
            lab = np.pad(lab, ((0, ph), (0, pw)))
        best, best_fraction = None, -1
        for _ in range(self.crop_attempts):
            if len(anchors):
                y, x = divmod(int(anchors[rng.integers(len(anchors))]), original_width)
                # Jitter the anchor within the central half to retain context.
                low, high = c // 4, max(c // 4 + 1, c - c // 4)
                y = int(np.clip(y - rng.integers(low, high), 0, lab.shape[0] - c))
                x = int(np.clip(x - rng.integers(low, high), 0, lab.shape[1] - c))
                pair = img[y:y + c, x:x + c], lab[y:y + c, x:x + c]
            else:
                pair = self._random_crop(img, lab, rng)
            fraction = np.count_nonzero(pair[1]) / pair[1].size
            if fraction > best_fraction:
                best, best_fraction = pair, fraction
            if fraction >= self.min_valid_fraction:
                return pair
        return best

    def __getitem__(self, idx):
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        i = idx // self.samples_per_image  # image index (irrespective of the crop)
        if self.crop_strategy == "mixed":
            kind = ("random", "random", "rock", "boundary")[idx % 4]
            img, lab = self._mixed_crop(i, kind, rng)
        else:
            img, lab = self._random_crop(self.images[i], self.labels[i], rng)
        if self.do_augment:
            img, lab = augment_geometric(img, lab, rng)
            img = add_speckle(img, rng)
        x = normalize_image(img, stats=self.stats[i])
        if self.do_augment:
            x = augment_intensity(x, rng)
        return (torch.from_numpy(np.ascontiguousarray(x))[None],
                torch.from_numpy(lab.astype(np.int64)),
                self.meta.sensor_id.iat[i])


class GlacierEvalDataset(_InMemory):
    """Full images for validation/test (no augmentation, batch_size=1 since
    images have different sizes). Prediction on full images is done with a
    sliding window at inference time.

    Returns ``(image [1, H, W] float32, label [H, W] int64, info dict)``.
    """

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = normalize_image(self.images[i], stats=self.stats[i])
        return (torch.from_numpy(x)[None],
                torch.from_numpy(self.labels[i].astype(np.int64)),
                self._item_info(i))


def class_frequencies(dataset):
    """Pixel frequency of each class over a dataset's full images
    (useful for class weights in the loss)."""
    counts = sum(np.bincount(l.ravel(), minlength=NUM_CLASSES) for l in dataset.labels)
    return counts / counts.sum()


def sensor_frequencies(dataset):
    """Frequency of images from each sensor in a dataset."""
    counts = (
        dataset.meta["sensor_id"]
        .value_counts()
        .reindex(range(len(SENSORS)), fill_value=0)
        .sort_index()
    )
    frequencies = counts / counts.sum()
    return frequencies