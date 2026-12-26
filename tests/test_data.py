"""Synthetic checks only. No source workbook or participant information required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from llmr.data import ITEMS, RAW_ITEMS, UCLA_ITEMS, UCLA_TOTAL, demo_cohort, load_cohort


def record(uid, **overrides):
    return {
        "UniqueID": uid,
        "QCOUNTRY": 9,
        "QGENDER": 2,
        "QAGE": 18,
        "QEDUCATION": 5,
        "allwt": 1.2345,
        "Q2023ET8_NEW": 1,
        **dict(zip(RAW_ITEMS, [1, 2, 5, 5, 3, 4])),
        **dict(zip(UCLA_ITEMS, [1, 1, 3])),
        UCLA_TOTAL: 7,
        **overrides,
    }


class DataTests(unittest.TestCase):
    def read(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            return load_cohort(path)

    def test_screening_order_and_orientation(self):
        records = [
            record(1, Q2023ET8_NEW=2),
            record(2, QAGE=17),
            record(3, QAGE=85),
            record(4, **{RAW_ITEMS[0]: 5}),
            record(5, **{UCLA_TOTAL: None}),
            record(6, **{UCLA_ITEMS[0]: ""}),
            record(7),
            record(8, QAGE=84, **{RAW_ITEMS[2]: "", RAW_ITEMS[3]: 1}),
            record(9, **dict.fromkeys(RAW_ITEMS, 1)),
        ]
        df, audit = self.read(records)
        self.assertEqual(
            [5, 2, 3],
            [audit[k] for k in ("eligible", "excluded_missing_ucla", "included")],
        )
        self.assertEqual(
            [1, 2, 1],
            [audit[k] for k in ("excluded_ai_screen", "excluded_age", "excluded_llmr")],
        )
        self.assertEqual(
            [1, 2, 2, 1],
            [
                audit[k]
                for k in (
                    "complete_llmr",
                    "partial_llmr",
                    "dk_ratings",
                    "blank_ratings",
                )
            ],
        )
        self.assertEqual(json.loads(json.dumps(audit)), audit)
        self.assertIsInstance(df.index, pd.RangeIndex)
        self.assertEqual(
            df.columns.tolist(),
            [
                "age",
                "gender",
                "education",
                "country",
                "weight",
                *ITEMS,
                "total",
                "ucla",
            ],
        )
        np.testing.assert_allclose(df.loc[0, ITEMS].astype(float), [4, 3, np.nan, np.nan, 2, 1])
        np.testing.assert_allclose(df.total, [15, 16.8, 24])
        self.assertEqual(df.ucla.tolist(), [7, 7, 7])
        self.assertEqual(df.age.tolist(), [18, 84, 18])
        self.assertEqual(df.loc[0, ["gender", "education", "country"]].tolist(), ["2", "5", "9"])
        self.assertEqual(df.weight.iloc[0], 1.2345)

    def test_fail_closed_on_invalid_codes(self):
        bad = [
            ("QGENDER", 3),
            ("QEDUCATION", 7),
            ("QCOUNTRY", ""),
            ("allwt", 0),
            ("allwt", -1),
            ("allwt", "inf"),
            ("allwt", ""),
            (RAW_ITEMS[4], 7),
            (RAW_ITEMS[4], "unknown"),
            (UCLA_ITEMS[1], 4),
            (UCLA_TOTAL, 6),
            (UCLA_TOTAL, 11),
        ]
        for name, value in bad:
            with (
                self.subTest(column=name, bad_value=value),
                self.assertRaises(ValueError),
            ):
                self.read([record(1), record(2, **{name: value})])

    def test_source_identity_and_empty_cohort(self):
        for rows in [
            [record(1), record(1, Q2023ET8_NEW=2)],
            [record("  ")],
            [record(1, QAGE=17)],
            [record(1, **{UCLA_TOTAL: None})],
            [{k: v for k, v in record(1).items() if k != RAW_ITEMS[5]}],
        ]:
            with self.assertRaises(ValueError):
                self.read(rows)

    @unittest.skipUnless(
        importlib.util.find_spec("openpyxl") and importlib.util.find_spec("python_calamine"),
        "Workbook roundtrip needs openpyxl and python-calamine",
    )
    def test_workbook_matches_shuffled_csv(self):
        rows = [record(1, extra=1), record(2, extra=2, **{RAW_ITEMS[2]: None})]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.xlsx"
            pd.DataFrame(rows).iloc[:, ::-1].to_excel(
                path, sheet_name="Data", index=False, engine="openpyxl"
            )
            actual, counts = load_cohort(path)
            expected, expected_counts = self.read(rows)
            pd.testing.assert_frame_equal(actual, expected)
            self.assertEqual(counts, expected_counts)

    def test_demo_reproducibility(self):
        df, audit = demo_cohort(15)
        pd.testing.assert_frame_equal(df, demo_cohort(15)[0])
        self.assertFalse(df.equals(demo_cohort(16)[0]))
        self.assertEqual((audit["included"], audit["countries"]), (360, 6))
        self.assertTrue(df.ucla.between(3, 9).all() and df.weight.gt(0).all())
        self.assertTrue(df[ITEMS].count(axis=1).ge(4).all())
        np.testing.assert_allclose(df.total, 6 * df[ITEMS].mean(axis=1))


if __name__ == "__main__":
    unittest.main()
