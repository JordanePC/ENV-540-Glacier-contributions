"""Sanity tests for the data split, the metrics and the temporal rock methods.

Run with: python -m unittest discover -s tests
"""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import DATA_DIR, build_metadata, split_train_val_test  # noqa: E402
from metrics import class_metrics, iou_from_confusion, summarize  # noqa: E402
from temporal_rock import NA, ROCK, rock_given_valid, set_rock  # noqa: E402


class SplitTests(unittest.TestCase):
    @unittest.skipUnless((DATA_DIR / "sar_images").is_dir(), "dataset not available")
    def test_split_is_disjoint_and_first_year_is_excluded_from_test(self):
        meta = build_metadata(DATA_DIR)
        for include in (False, True):
            train, val, test = split_train_val_test(meta, ["Jorum"], include_first_year=include)
            stems = [set(d.stem) for d in (train, val, test)]
            self.assertFalse(stems[0] & stems[1] or stems[0] & stems[2] or stems[1] & stems[2])
            self.assertEqual(set(val.glacier), {"Jorum"})
            self.assertEqual(set(test.glacier), {"COL", "Mapple"})
            first = meta.groupby("glacier").date.min()
            # every test image is acquired at least 365 days after the first acquisition
            self.assertTrue((test.date >= test.glacier.map(first) + pd.Timedelta(days=365)).all())
            fy_in_train = train[train.glacier.isin(["COL", "Mapple"])]
            self.assertEqual(len(fy_in_train) > 0, include)
            self.assertTrue((fy_in_train.date < fy_in_train.glacier.map(first) + pd.Timedelta(days=365)).all())


class TemporalRockTests(unittest.TestCase):
    def test_set_rock_keeps_na_and_glacier_ocean_ratio(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(4), size=(5, 7)).transpose(2, 0, 1)  # [C, H, W]
        target = rng.random((5, 7))
        out = set_rock(p, target)
        np.testing.assert_allclose(out.sum(0), 1, atol=1e-9)
        np.testing.assert_allclose(out[NA], p[NA])
        np.testing.assert_allclose(rock_given_valid(out), target, atol=1e-9)
        np.testing.assert_allclose(out[2] / out[3], p[2] / p[3], rtol=1e-6)

    def test_forbidding_rock_on_a_certain_rock_pixel_does_not_produce_na(self):
        p = np.zeros((4, 1, 1))
        p[ROCK] = 1.0  # model fully certain of rock, all other probabilities 0
        out = set_rock(p, np.zeros((1, 1)))
        self.assertNotEqual(int(out.argmax(0)[0, 0]), NA)
        self.assertNotEqual(int(out.argmax(0)[0, 0]), ROCK)


class MetricsTests(unittest.TestCase):
    def test_class_metrics_on_a_hand_computed_matrix(self):
        cm = np.array([[50, 10], [5, 35]])  # rows = true, columns = predicted
        m = class_metrics(cm)
        np.testing.assert_allclose(m["precision"], [50 / 55, 35 / 45])
        np.testing.assert_allclose(m["recall"], [50 / 60, 35 / 40])
        np.testing.assert_allclose(m["f1"], [100 / 115, 70 / 85])
        self.assertAlmostEqual(m["overall_accuracy"], 0.85)
        self.assertAlmostEqual(m["average_accuracy"], (50 / 60 + 35 / 40) / 2)
        chance = (55 * 60 + 45 * 40) / 100 ** 2
        self.assertAlmostEqual(m["kappa"], (0.85 - chance) / (1 - chance))

    def test_f1_is_dice_and_summarize_is_consistent(self):
        rng = np.random.default_rng(0)
        cms = [rng.integers(0, 100, size=(4, 4)) for _ in range(3)]
        s = summarize(cms)
        iou = iou_from_confusion(np.sum(cms, 0))[2]
        self.assertAlmostEqual(s["glacier_f1"], 2 * iou / (1 + iou))
        self.assertAlmostEqual(s["accuracy"], class_metrics(np.sum(cms, 0))["overall_accuracy"])
        self.assertAlmostEqual(class_metrics(np.diag([5, 3, 2, 7]))["kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
