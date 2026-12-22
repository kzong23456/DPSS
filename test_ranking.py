"""Small CPU tests for input provenance, fold isolation and ranking conventions."""
import unittest

import numpy as np
import pandas as pd

from ranking import SPEC, choose, design, load, screen
from reproduce import verify_inputs


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_inputs()
        cls.d = load("primary")

    def test_no_contacts_in_reduced_fit(self):
        x = self.d.iloc[:50].copy()
        blocks = SPEC["primary"]["confidence"]
        self.assertEqual(len(blocks), 7)
        self.assertNotIn("lddt_pli", design(x, 32))
        self.assertEqual(len(design(x, 32).columns.intersection(blocks)), 6)
        original = design(x, 26)
        x[blocks + ["rmsd", "joint", "previous"]] = np.nan
        pd.testing.assert_frame_equal(original, design(x, 26))

    def test_folds(self):
        d = self.d
        for column in ["system_fold", "entry_fold", "single_fold", "complete_fold"]:
            group = "pdb" if column in ("entry_fold", "single_fold") else "system"
            kept = d[d[column] >= 0]
            self.assertEqual(kept.groupby(group)[column].nunique().max(), 1)
            self.assertEqual(set(kept[column]), set(range(5)))

    def test_screen_fallback_and_tie(self):
        sample = pd.DataFrame(dict(query=[0, 0, 1, 1, 2, 2], pose=[1, 2, 4, 3, 6, 5],
                                   passed=[False, True, False, False, True, True],
                                   near=True, method="test", rmsd=1))
        sample["joint"] = sample.passed & sample.near
        scores = screen(sample, [2, 1, 3, 1, 1, 1])
        z = choose(sample, scores)
        self.assertEqual(z.pose.tolist(), [2, 4, 5])
        self.assertEqual(z.joint.tolist(), [True, False, True])

    def test_endpoints(self):
        for data, rows, passed, oracle in [(self.d, 14166, 9686, 845),
                                            (load("external"), 4212, 1293, 266)]:
            self.assertEqual(len(data), rows)
            self.assertEqual(data.passed.sum(), passed)
            self.assertEqual(data.groupby("query").joint.max().sum(), oracle)


if __name__ == "__main__":
    unittest.main()
