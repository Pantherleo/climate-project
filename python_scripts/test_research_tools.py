"""Small protocol tests for the baseline; no machine learning packages required."""
import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from baseline_forecast import evaluate, load_daily, metrics


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.daily = [(date(2020, 1, 1) + timedelta(days=i), float(i), 24) for i in range(20)]

    def test_predictions_do_not_use_current_or_future_target(self):
        _, original = evaluate(self.daily)
        changed = list(self.daily)
        changed[16] = (changed[16][0], 10000.0, 24)
        _, perturbed = evaluate(changed)
        for key in ("train_mean", "persistence", "trailing_7_observations"):
            self.assertEqual(original[0][key], perturbed[0][key])
        self.assertEqual(perturbed[1]["persistence"], 10000.0)
        self.assertEqual(original[1]["train_mean"], perturbed[1]["train_mean"])

    def test_exact_metrics_and_constant_target(self):
        self.assertEqual(metrics([1.0, 3.0], [2.0, 2.0]), {"mae": 1.0, "rmse": 1.0, "r2": 0.0})
        self.assertIsNone(metrics([1.0, 1.0], [1.0, 1.0])["r2"])

    def test_invalid_split(self):
        for fraction in (0, 1, -1):
            with self.assertRaises(ValueError):
                evaluate(self.daily, fraction)

    def test_daily_aggregation_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observations.csv"
            rows = [[f"2020-01-{i:02d} 00:00:00", i] for i in range(1, 11)]
            rows.append(["2020-01-01 01:00:00", 3])
            def write():
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["date", "pm2_5"])
                    writer.writerows(rows)
            write()
            daily, quality = load_daily(path)
            self.assertEqual(daily[0][1], 2.0)
            self.assertEqual(quality["input_rows"], 11)
            rows.append(rows[0])
            write()
            with self.assertRaisesRegex(ValueError, "Duplicate timestamp"):
                load_daily(path)


if __name__ == "__main__":
    unittest.main()
