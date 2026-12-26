import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from llmr.profiles import ITEMS, _contrasts, run_profiles


def example():
    rng = np.random.default_rng(329)
    n = 600
    group = rng.integers(2, size=n)
    age = rng.integers(18, 70, size=n)
    x = 1 + rng.binomial(3, 0.12 + group[:, None] * 0.76, (n, 6)).astype(float)
    x[::9, :2] = np.nan
    return pd.DataFrame(x, columns=ITEMS).assign(
        weight=rng.uniform(0.3, 2, n),
        age=age,
        gender=rng.choice(["A", "B"], n),
        country=rng.choice(["X", "Y", "Z"], n),
        education=rng.choice(["L", "M", "H"], n),
        ucla=4 + 2 * group + 0.02 * age + rng.normal(0, 0.15, n),
    )


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_recovers_two_classes_and_adjusted_difference(self):
        df = example()
        result = run_profiles(df, self.out, True, 7, max_classes=3, starts=3)
        self.assertEqual(result["selected_classes"], 2)
        self.assertGreater(result["kmeans_ari"], 0.90)
        detail = pd.read_csv(self.out / "profile_items.csv")
        np.testing.assert_allclose(detail[["p1", "p2", "p3", "p4"]].sum(axis=1), 1)
        self.assertAlmostEqual(detail.groupby("class").share.first().sum(), 1)
        est = pd.read_csv(self.out / "profile_contrasts.csv").iloc[0]
        self.assertAlmostEqual(est.adjusted_difference, 2, delta=0.1)
        self.assertGreater(est.conditional_se, 0)
        # Alter outcome and change only the arbitrary scale of survey weights.
        df["ucla"] = 12 - df.ucla
        df["weight"] *= 9
        run_profiles(df, self.out, True, 7, max_classes=3, starts=3)
        pd.testing.assert_frame_equal(detail, pd.read_csv(self.out / "profile_items.csv"))
        reverse = pd.read_csv(self.out / "profile_contrasts.csv").iloc[0]
        self.assertAlmostEqual(reverse.adjusted_difference, -est.adjusted_difference)

    def test_one_class_and_unweighted(self):
        df = example().drop(columns="weight")
        result = run_profiles(df, self.out, False, 7, max_classes=1)
        self.assertIsNone(result["kmeans_ari"])
        self.assertTrue(pd.read_csv(self.out / "profile_contrasts.csv").empty)
        table = pd.read_csv(self.out / "profile_items.csv")
        np.testing.assert_allclose(table.expected_rating, df[ITEMS].mean())

    def test_single_class_can_win_and_bch_corrects_error(self):
        df = example()
        df[ITEMS] = np.random.default_rng(18).integers(1, 5, (len(df), 6))
        report = run_profiles(df, self.out, True, 99, max_classes=3, starts=2)
        self.assertEqual(report["selected_classes"], 1)
        # Symmetric 20% misclassification shrinks the unadjusted difference to 1.2.
        base = df.iloc[:60]
        data = pd.concat([base] * 10, ignore_index=True)
        data["ucla"] = np.repeat([4, 6], 300)
        p = np.repeat([0.2, 0.8, 0.2, 0.8], [240, 60, 60, 240])
        rows, _ = _contrasts(data, np.column_stack([1 - p, p]), np.ones(600))
        self.assertAlmostEqual(rows[0][2], 2)

    def test_invalid_data_and_unstable_correction(self):
        df = example()
        post = np.full((len(df), 2), 0.5)
        self.assertEqual(_contrasts(df, post, np.ones(len(df)))[0], [])
        for col, value in [("i1", 0), ("weight", 0), ("ucla", 10), ("i3", np.nan)]:
            invalid = df.copy()
            invalid.loc[0, col] = value
            with self.assertRaises(ValueError):
                run_profiles(invalid, self.out, True, 7)
