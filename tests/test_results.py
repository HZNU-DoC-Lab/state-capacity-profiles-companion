import unittest
from verify import adjust, gains, read


class Corrections(unittest.TestCase):
    def test_holm_with_reserved_slot(self):
        self.assertEqual(adjust([.12, .01, .09], 4), [.27, .04, .27])

    def test_bh_ties_and_monotonicity(self):
        actual = adjust([.06, .02, .02, .07], 4, "bh")
        for value, target in zip(actual, [.07, .04, .04, .07]):
            self.assertAlmostEqual(value, target)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            adjust([float("nan")], 1)

    def test_equal_and_reserved(self):
        external = read("human/external")
        self.assertEqual(sum(r["method"] == "whole-record bootstrap" for r in external), 41)
        self.assertEqual([r["stream"] for r in external if not r["p"]], ["Dots"])
        self.assertEqual([r["stream"] for r in external if r["holm"] and
                          float(r["holm"]) < .05], ["Stroop"])

    def test_replay(self):
        matches = read("networks/matches")
        kept = sum(int(r["retained"]) for r in matches)
        estimate = next(r for r in read("networks/contrasts") if r["contrast"] == "joint_B")
        self.assertEqual(kept, int(estimate["n"]))

    def test_forecast_counts(self):
        rows = read("models/forecast")
        for size, better in (("8", 11), ("70", 10)):
            self.assertEqual(gains(rows, size, "choiceNLL"), (better, 0, 13))
            self.assertEqual(gains(rows, size, "lateMAE"), (0, 1, 16))
