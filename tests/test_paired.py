import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from llmr.__main__ import execute, parse
from llmr.data import demo_cohort
from llmr.paired import cohort_digest


class PairedTests(unittest.TestCase):
    def test_survey_stops_before_ml(self):
        args = parse(["run", "--data", "example.xlsx"])
        self.assertEqual(args.stages, ["association", "statistics"])
        df, _ = demo_cohort()
        self.assertNotEqual(cohort_digest(df), cohort_digest(df.iloc[::-1]))
        self.assertNotEqual(cohort_digest(df), cohort_digest(df.assign(weight=1)))

    def test_reference_checks_and_prediction_identity(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            base = ["demo", "--output", temp, "--weights", "weighted", "--validation", "cv"]
            prior = execute(parse(base + ["--stages", "statistics"])).parent
            self.assertFalse((prior / "weighted" / "cv").exists())
            args = base + ["--stages", "prediction", "--models", "ols", "--reference", str(prior)]
            current = execute(parse(args)).parent
            gains = pd.read_csv(current / "weighted/cv/vs_statistics.csv")
            self.assertEqual(len(gains), 15)
            same = gains.reference.isin(["S0", "S1", "S2"])
            np.testing.assert_allclose(gains.loc[same, "improvement"], 0, atol=1e-10)
            manifest = prior / "manifest.json"
            original = json.loads(manifest.read_text())
            altered = dict(original)
            altered["cohort_digest"] = "different"
            manifest.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "cohort_digest"):
                execute(parse(args))
            manifest.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "folds"):
                execute(parse(args + ["--folds", "2"]))
            sums = prior / "weighted/statistics/cv/country_sums.csv"
            Path(sums).write_text("different")
            with self.assertRaisesRegex(ValueError, "modified"):
                execute(parse(args))
