"""No external data, network or accounts needed."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from zipfile import ZipFile

import numpy as np
import pandas as pd

from llmr.__main__ import ROOT, execute, parse, private_path
from llmr.analysis import associations
from llmr.data import demo_cohort
from llmr.validation import ITEMS, compare, design, encode, metrics, splits


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, _ = demo_cohort(42)

    def test_every_row_predicted_once_and_countries_disjoint(self):
        for scheme in ("cv", "loco"):
            count = np.zeros(len(self.df))
            for train, test in splits(self.df, scheme, 3, 42):
                self.assertFalse(set(train) & set(test))
                count[test] += 1
                if scheme == "loco":
                    self.assertFalse(
                        set(self.df.country.iloc[train]) & set(self.df.country.iloc[test])
                    )
                else:
                    self.assertEqual(self.df.country.iloc[test].nunique(), 6)
            np.testing.assert_array_equal(count, 1)

    def test_feature_sets_exclude_outcomes(self):
        for scheme in ("cv", "loco"):
            for exp, extra in [("E1", []), ("E2", ["total"]), ("E3", ITEMS)]:
                x, _ = design(self.df.assign(ucla=1000, proxy=1), exp, scheme)
                self.assertEqual(
                    list(x.columns),
                    ["age", "gender", "education"]
                    + (["country"] if scheme == "cv" else [])
                    + extra,
                )
                if exp == "E3":
                    np.testing.assert_allclose(x[ITEMS].sum(axis=1), self.df.total)
        subset = [i for i in ITEMS if i != "i3"]
        for exp in ["E2", "E3"]:
            a, _ = design(self.df, exp, "cv", subset)
            b, _ = design(self.df.assign(i3=999, total=999), exp, "cv", subset)
            pd.testing.assert_frame_equal(a, b)

    def test_train_only_levels(self):
        x, cats = design(self.df, "E1", "cv")
        a, b = encode(x.iloc[:200], x.iloc[200:].assign(country="new"), cats)
        self.assertEqual(list(a.columns), list(b.columns))
        self.assertTrue((b.filter(like="country_") == 0).all().all())

    def test_paired_gains_and_weighting(self):
        y = np.array([3.0, 5.0, 7.0, 9.0])
        w = np.array([1.0, 1.0, 1.0, 3.0])
        pred = {"E1": y + np.array([0.0, 0.0, 0.0, 2.0]), "E2": y + 0.25, "E3": y}
        m = metrics(y, pred["E1"], w)
        self.assertAlmostEqual(m["mae"], 1)
        self.assertAlmostEqual(m["rmse"], np.sqrt(2))
        self.assertTrue(np.isnan(metrics(y[:1], pred["E1"][:1], w[:1])["r2"]))
        rows = list(compare(y, pred, w, np.array([1, 1, 2, 2]), 1, draws=20))
        self.assertEqual(len(rows), 9)
        for row in rows:
            if row["base"] == "E1" and row["extended"] == "E3":
                metric = row["metric"]
                expected = 1 - m["r2"] if metric == "r2" else m[metric]
                self.assertAlmostEqual(row["improvement"], expected)

    def test_linear_adjustment(self):
        frame = self.df.copy()
        frame["ucla"] = 3 + 0.1 * frame.total + 0.01 * frame.age + 0.2 * (frame.gender == "1")
        for weighted in (False, True):
            table = associations(frame, weighted)
            np.testing.assert_allclose(table.estimate, 0.1, atol=1e-8)
            self.assertTrue((table.clustered_se < 1e-8).all())

    def test_private_output_and_sensitivity(self):
        with self.assertRaises(ValueError):
            private_path(ROOT / "results")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            args = parse(
                [
                    "demo",
                    "--output",
                    tmp,
                    "--models",
                    "ols",
                    "--validation",
                    "cv",
                    "--weights",
                    "weighted",
                    "--sensitivity",
                    "omit-r9",
                ]
            )
            archive = execute(args)
            with ZipFile(archive) as z:
                manifest = json.loads(z.read("manifest.json"))
                self.assertEqual(manifest["source"], "synthetic")
                self.assertNotIn("i3", manifest["items"])
                self.assertEqual(
                    set(z.namelist()),
                    {
                        "manifest.json",
                        "weighted/associations.csv",
                        "weighted/cv/folds.csv",
                        "weighted/cv/metrics.csv",
                        "weighted/cv/country_sums.csv",
                        "weighted/cv/gains.csv",
                        "weighted/cv/performance.png",
                    },
                )
                for name in z.namelist():
                    if name.endswith(".csv"):
                        self.assertNotIn(b"UniqueID", z.read(name))
