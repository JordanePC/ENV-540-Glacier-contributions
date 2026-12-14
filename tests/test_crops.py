"""Run with: python -m unittest discover -s tests"""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import GlacierTrainDataset


class CropTests(unittest.TestCase):
    def dataset(self, label, size=16):
        # Isolate sampling from disk loading, augmentation and normalization.
        ds = GlacierTrainDataset.__new__(GlacierTrainDataset)
        ds.images = [label.copy()]
        ds.labels = [label]
        ds.crop_size = size
        ds.samples_per_image = 4
        ds.min_valid_fraction = 0.8
        ds.crop_attempts = 20
        ds._target_cache = {}
        return ds

    def test_targeted_crops_keep_pairs_aligned_and_targets_present(self):
        label = np.full((64, 64), 2, dtype=np.uint8)
        label[:, :24] = 1
        ds = self.dataset(label)
        for kind in ("rock", "boundary"):
            for seed in range(20):
                image, mask = ds._mixed_crop(0, kind, np.random.default_rng(seed))
                np.testing.assert_array_equal(image, mask)
                self.assertEqual(mask.shape, (16, 16))
                self.assertTrue((mask == 1).any())
                if kind == "boundary":
                    self.assertTrue((mask == 2).any())

    def test_boundaries_exclude_na_and_rock_ocean_edges(self):
        label = np.tile(np.repeat([0, 1, 3], 16), (48, 1)).astype(np.uint8)
        ds = self.dataset(label)
        self.assertEqual(len(ds._target_pixels(0)["boundary"]), 0)

    def test_missing_targets_and_small_images_fall_back_with_padding(self):
        ds = self.dataset(np.full((8, 10), 2, dtype=np.uint8))
        for kind in ("random", "rock", "boundary"):
            image, mask = ds._mixed_crop(0, kind, np.random.default_rng(0))
            self.assertEqual(mask.shape, (16, 16))
            self.assertEqual(np.count_nonzero(mask), 80)
            np.testing.assert_array_equal(image, mask)

    def test_validity_filter_and_seed_reproducibility(self):
        label = np.zeros((64, 64), dtype=np.uint8)
        label[:, :32] = 1
        ds = self.dataset(label)
        first = ds._mixed_crop(0, "rock", np.random.default_rng(7))
        second = ds._mixed_crop(0, "rock", np.random.default_rng(7))
        self.assertGreaterEqual(np.count_nonzero(first[1]) / first[1].size, 0.8)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(len(ds), 4)


if __name__ == "__main__":
    unittest.main()
