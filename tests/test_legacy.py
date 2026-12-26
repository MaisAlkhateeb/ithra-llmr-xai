"""Exercise the aggregate importer using toy values only."""

import tempfile
import unittest
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from llmr.legacy import (
    COLUMNS,
    ENDPOINTS,
    ITEMS,
    LEVELS,
    MAIN,
    MODELS,
    PAIRS,
    _holm,
    import_evidence,
    match_counts,
)


def _fixture(root):
    """Each of seven synthetic score groups has 20 people. All six items are observed."""
    tables = root / "tables"
    tables.mkdir()
    rows = {key: [] for key in COLUMNS}
    total = 20 * len(LEVELS)
    for lev in LEVELS:
        rows["score_counts"].append([lev, 20, 3, 120, 0, 8, 4])
    for endpoint, model in product(ENDPOINTS, MODELS):
        rows["effects"].append(
            [endpoint, model, total, 40, 0, -1, 1, 0.1, 0.8 if model in MAIN else None]
        )
        rows["influence"].append([endpoint, model, -0.1, 0.1])
        for lev in LEVELS:
            rows["profiles"].append([endpoint, model, lev, 40, 35, 45])
        for h, l in PAIRS:
            rows["contrasts"].append([endpoint, model, h, l, 0, -1, 1, 0.4])
    for score, arm in product(["R7-R12", "Omit R9"], "UW"):
        rows["scale"].append([score, arm, total, 0, -0.1, 0.1, 0, -0.1, 0.1, 1, 0, -1, 1, 1])
    for endpoint, arm, code in product(ENDPOINTS, "UW", (*ITEMS, "M2")):
        yes = (8 if endpoint == "Agreement" else 4) * len(LEVELS)
        rows["logits"].append(
            [
                endpoint,
                arm,
                code,
                total,
                yes,
                100 * yes / total,
                0,
                0.5,
                1,
                0.8,
                1.2,
                0.03,
                0.001 if code == "M2" else 0.75,
                0,
                -0.1,
                0.1,
                1,
                0.18 if code != "M2" else None,
            ]
        )
    for name, cols in COLUMNS.items():
        pd.DataFrame(rows[name], columns=cols.split()).to_csv(tables / f"{name}.csv", index=False)
    return tables


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tables = _fixture(self.root)
        self.out = self.root / "new"

    def test_zip_contains_only_allowlisted_files(self):
        archive = self.root / "prior.zip"
        with ZipFile(archive, "w") as z:
            for name in self.tables.iterdir():
                z.write(name, "tables/" + name.name)
            z.writestr("report/LLMR_UCLA.pdf", b"%PDF-1.4 dummy")
            z.writestr("../../unexpected.txt", "no")
            z.writestr("tables/unrelated.csv", "no")
        audit = import_evidence(archive, self.out)
        self.assertEqual(audit["nonlinear_holm_below_05"], 4)
        self.assertEqual(audit["eligible"], 20 * len(LEVELS))
        self.assertEqual(audit["countries"], 3)
        self.assertEqual(len(pd.read_csv(self.out / "endorsement.csv")), 8)
        self.assertEqual(len(list((self.out / "tables").iterdir())), 7)
        self.assertTrue((self.out / "report/LLMR_UCLA.pdf").is_file())
        self.assertIn("UCLA-3 becomes the", (self.out / "summary.md").read_text())
        with self.assertRaises(FileExistsError):
            import_evidence(self.tables, self.out)

    def test_holm_order_and_ties(self):
        np.testing.assert_allclose(_holm([0.2, 0.01, 0.2, 0.95]), [0.6, 0.04, 0.6, 0.95])
        import_evidence(self.root, self.out)
        nonlinear = pd.read_csv(self.out / "nonlinearity.csv")
        self.assertTrue(
            np.allclose(nonlinear.loc[nonlinear.outcome_code == "M2", "holm_28"], 0.028)
        )

    def test_invalid_aggregates(self):
        path = self.tables / "effects.csv"
        original = pd.read_csv(path)
        for frame in (
            original.assign(N=1),
            original.assign(UniqueID="unrelated"),
            original.assign(model="M1U"),
            original.assign(lo95=5),
            original.assign(p=2),
            original.assign(holm_8=0.1),
            original.iloc[:-1],
        ):
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                import_evidence(self.tables, self.out)
            self.assertFalse(self.out.exists())
        path.unlink()
        with self.assertRaises(ValueError):
            import_evidence(self.tables, self.out)

    def test_matching_previous_cohort(self):
        frame = pd.DataFrame({"ucla": np.repeat(list(LEVELS), 20), "country": np.arange(140) % 3})
        for i in range(1, 7):
            frame[f"i{i}"] = np.tile([4] * 4 + [3] * 4 + [2] * 12, 7)
        match_counts(frame, self.tables)
        frame.loc[0, "i1"] = 1
        with self.assertRaisesRegex(ValueError, "differs by item"):
            match_counts(frame, self.tables)
        frame.loc[0, "i2"] = frame.loc[0, "i3"] = 1
        with self.assertRaisesRegex(ValueError, "differs by UCLA"):
            match_counts(frame, self.tables)
