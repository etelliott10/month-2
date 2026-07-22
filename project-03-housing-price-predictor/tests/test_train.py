import unittest
from pathlib import Path

from src.train import FEATURES, TARGET, load_data, train_and_evaluate


class TrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parents[1]
        cls.data = load_data(cls.project_root)

    def test_data_has_required_columns(self):
        required_columns = FEATURES + [TARGET, "date"]

        for column in required_columns:
            self.assertIn(column, self.data.columns)

    def test_data_is_sorted_by_date(self):
        self.assertTrue(self.data["date"].is_monotonic_increasing)

    def test_training_returns_nonnegative_errors(self):
        results = train_and_evaluate(self.data)

        self.assertGreaterEqual(results["baseline_mae"], 0)
        self.assertGreaterEqual(results["linear_mae"], 0)
        self.assertGreaterEqual(results["forest_mae"], 0)


if __name__ == "__main__":
    unittest.main()
