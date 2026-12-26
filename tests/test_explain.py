"""Tests with a known linear response and a synthetic XGBoost model."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from llmr.explain import _ale, _pool_curves, explain_fold, save_explanations


class TestAle(unittest.TestCase):
    def test_weighted_centering_and_slope(self):
        x = pd.DataFrame({"age": [18, 20, 24, 27], "i1": [1, 4, 3, 2]})
        model = LinearRegression().fit(x, 0.1 * x.age - 0.6 * x.i1)
        w = np.array([3.0, 2.0, 1.0, 8.0])
        grid, curves, mass = _ale(model, x, w, "age", bins=2)
        self.assertEqual(mass, w.sum())
        np.testing.assert_allclose(curves, 0.1 * (grid - np.average(x.age, weights=w)))
        self.assertIsNone(_ale(model, x.assign(i1=2), w, "i1"))

    def test_common_support(self):
        curves = [([1, 2, 3], [-1, 0, 1], 1), ([2, 4], [-1, 1], 3)]
        pooled = _pool_curves([{"curves": {"age": c}} for c in curves])
        np.testing.assert_allclose(pooled.value, [2, 3])
        np.testing.assert_allclose(pooled.ale, [-0.75, 0.25])


@unittest.skipUnless(find_spec("xgboost"), "Install XGBoost for the TreeSHAP test")
class TestTreeShap(unittest.TestCase):
    def test_grouped_importance_and_interactions(self):
        from xgboost import DMatrix, XGBRegressor

        rng = np.random.default_rng(25)
        country = rng.integers(0, 3, 200)
        x = pd.DataFrame({"age": rng.integers(18, 80, 200), "i1": rng.integers(1, 5, 200)})
        for i in range(3):
            x[f"country_{i}"] = (country == i).astype(float)
        y = 3 + x.i1 * (country == 0) + x.country_1 + (x.age < 55)
        model = XGBRegressor(n_estimators=12, max_depth=3, n_jobs=1, random_state=3)
        model.fit(x.iloc[:130], y.iloc[:130])
        test = x.iloc[130:]
        w = rng.uniform(0.1, 3, len(test))
        matrix = DMatrix(test, nthread=1)
        phi = model.get_booster().predict(matrix, pred_contribs=True)
        pairs = model.get_booster().predict(matrix, pred_interactions=True)
        truth = np.average(np.abs(phi[:, 2:5].sum(axis=1)), weights=w)
        pair_truth = np.average(np.abs(2 * pairs[:, 1, 2:5].sum(axis=1)), weights=w)
        parts = [
            explain_fold(model, test.iloc[:30], w[:30], 0),
            explain_fold(model, test.iloc[30:], w[30:], 1),
        ]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            save_explanations(parts, out)
            importance = pd.read_csv(out / "shap_importance.csv").set_index("feature")
            interaction = pd.read_csv(out / "shap_interactions.csv").set_index(
                ["feature_a", "feature_b"]
            )
            self.assertAlmostEqual(importance.loc["country", "mean_abs_shap"], truth, places=6)
            self.assertAlmostEqual(
                interaction.loc[("country", "i1"), "mean_abs_pair_contribution"],
                pair_truth,
                places=6,
            )
            self.assertEqual(set(importance.index), {"age", "i1", "country"})
            self.assertEqual(len(pd.read_csv(out / "explanation_checks.csv")), 2)
            for filename in ["ale.png", "shap.png", "ale.csv"]:
                self.assertTrue((out / filename).stat().st_size > 0)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                save_explanations([parts[0], parts[0]], out)
        capped = explain_fold(model, test, None, 0, max_rows=10)
        self.assertEqual(capped["diagnostic"]["n_explained"], 10)
        self.assertEqual(capped["diagnostic"]["expanded_weight"], len(test))
        with self.assertRaisesRegex(ValueError, "weight"):
            explain_fold(model, test, w[:-1], 0)
