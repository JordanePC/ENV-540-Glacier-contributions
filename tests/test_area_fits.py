import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.plots import plot_area_fits


class AreaFitTests(unittest.TestCase):
    def test_report_seeds_must_cover_the_same_scenes_in_any_order(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plot_area_fits, "RUNS", Path(tmp)):
            def write(seed, stems, areas):
                folder = Path(tmp) / f"model_s{seed}"
                folder.mkdir(exist_ok=True)
                pd.DataFrame(dict(stem=stems, first_year=False, date="2019-01-01",
                                  glacier="COL", sensor="S1", area_true_km2=1,
                                  area_pred_raw=areas)).to_csv(folder / "temporal_per_image.csv", index=False)

            write(0, ["a", "b"], [1, 10])
            write(1, ["b", "a"], [20, 2])
            with self.assertRaises(FileNotFoundError):
                plot_area_fits.load("model", "raw")
            write(2, ["a", "b"], [3, 30])
            result = plot_area_fits.load("model", "raw")
            self.assertEqual(result.set_index("stem").pred.to_dict(), {"a": 2, "b": 20})
            write(2, ["a", "c"], [3, 30])
            with self.assertRaises(ValueError):
                plot_area_fits.load("model", "raw")
