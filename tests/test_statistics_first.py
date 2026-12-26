"""Regression checks using invented values only."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f
from sklearn.linear_model import LinearRegression

from llmr.data import demo_cohort
from llmr.statistics_first import (
    _curvature,
    _features,
    _inference,
    _wald,
    run_statistics,
)
from llmr.validation import ITEMS, design, encode, metrics, splits


class StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, _ = demo_cohort(seed=17)

    def test_fold_alignment_and_gains(self):
        for scheme, weighted in [("cv", True), ("loco", False)]:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "results"
                scores = run_statistics(
                    self.df, out, weighted=weighted, scheme=scheme, folds=3, seed=42
                ).set_index("model")
                self.assertEqual(len(scores), 8)
                y = self.df.ucla.to_numpy(float)
                w = self.df.weight.to_numpy(float) if weighted else np.ones(len(y))
                for exp, label in zip(["E1", "E2", "E3"], ["S0", "S1", "S2"], strict=True):
                    features, cats = design(self.df, exp, scheme)
                    pred = np.zeros_like(y)
                    for train, test in splits(self.df, scheme, 3, 42):
                        x, z = encode(
                            features.iloc[train], features.iloc[test], cats, drop_first=True
                        )
                        pred[test] = (
                            LinearRegression().fit(x, y[train], sample_weight=w[train]).predict(z)
                        )
                    for metric, val in metrics(y, pred, w).items():
                        self.assertAlmostEqual(scores.loc[label, metric], val, places=9)
                folds = pd.read_csv(out / "folds.csv")
                self.assertTrue((folds.groupby("model").test_n.sum() == len(y)).all())
                if scheme == "loco":
                    self.assertTrue((folds.groupby("model").held_country.nunique() == 6).all())
                gains = pd.read_csv(out / "gains.csv")
                self.assertEqual(len(gains), 36)
                for row in gains.itertuples():
                    delta = scores.loc[row.extended, row.metric] - scores.loc[row.base, row.metric]
                    self.assertAlmostEqual(
                        row.improvement, delta if row.metric == "r2" else -delta
                    )
                groups = pd.read_csv(out / "country_sums.csv")
                self.assertEqual(
                    set(groups.columns),
                    {"country", "n", "mass", "sy", "sy2", "sae", "sse", "model"},
                )
                self.assertEqual(
                    {p.name for p in out.iterdir()},
                    {"metrics.csv", "folds.csv", "tests.csv", "gains.csv", "country_sums.csv"},
                )
                self.assertEqual(len(groups), 8 * self.df.country.nunique())
                self.assertEqual(set(groups.model), set(scores.index))

    def test_design_and_restricted_tails(self):
        items = [i for i in ITEMS if i != "i3"]
        a, _ = _features(self.df, "loco", items)
        b, _ = _features(self.df.assign(i3=888, total=555, ucla=123), "loco", items)
        pd.testing.assert_frame_equal(a, b)
        self.assertNotIn("country", a)
        np.testing.assert_allclose(a[items].sum(axis=1), a.total, atol=1e-10)
        for v in _curvature(np.arange(-2, 10), [1, 2, 3, 4]):
            np.testing.assert_allclose(np.diff(v[:4], n=2), 0, atol=1e-10)
            np.testing.assert_allclose(np.diff(v[6:], n=2), 0, atol=1e-10)

    def test_cr1_against_direct_sandwich(self):
        rng = np.random.default_rng(13)
        n = 140
        g = 14
        country = np.arange(n) % g
        x = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
        y = x[:, 2] + rng.normal(size=n)
        w = rng.uniform(0.2, 3, n)
        h = np.linalg.inv((x.T * w) @ x)
        beta = h @ (x.T @ (w * y))
        score = x * (w * (y - x @ beta))[:, None]
        totals = np.array([score[country == i].sum(axis=0) for i in range(g)])
        cov = h @ totals.T @ totals @ h * g / (g - 1) * (n - 1) / (n - x.shape[1])
        l = np.eye(5)[[2, 3]]
        stat = (l @ beta) @ np.linalg.solve(l @ cov @ l.T, l @ beta) / 2
        out = _wald(x, y, w, country, l)
        self.assertAlmostEqual(out["wald_f"], stat)
        self.assertAlmostEqual(out["p"], f.sf(stat, 2, g - 1))

    def test_moderation_holm_and_rank_deficiency(self):
        df = self.df
        w = df.weight.to_numpy(float)
        signal = (df.total - 15) * (df.gender == "2") * 0.12 + 0.005 * (df.age - 45) * (
            df.total - 15
        )
        y = 5 + signal.to_numpy() + np.random.default_rng(55).normal(0, 0.1, len(df))
        results = _inference(df, y, w, ITEMS)
        self.assertTrue((results.status == "ok").all())
        self.assertTrue((results.holm_4 >= results.p).all())
        self.assertTrue((results.holm_4 <= 1).all())
        self.assertTrue((results[results.test.str.startswith("score_by")].holm_4 < 0.01).all())
        constant = df.assign(total=12, **dict.fromkeys(ITEMS, 2.0))
        failed = _inference(constant, y, w, ITEMS)
        self.assertTrue(failed.p.isna().all())
        self.assertTrue(failed.holm_4.isna().all())
        self.assertTrue((failed.status != "ok").all())
