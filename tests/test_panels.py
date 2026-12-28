"""Cross-check the manuscript panel tables against the aggregate analyses."""
import csv
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PLATES = ROOT / "paper_figures"
HUMAN = ROOT / "data" / "figures" / "human"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def panel(name):
    return rows(PLATES / "SourceData" / f"{name}.csv")


class PanelTests(unittest.TestCase):
    def test_inventory(self):
        index = rows(PLATES / "Panel_index.csv")
        self.assertEqual(len(index), len({d["panel"] for d in index}))
        self.assertEqual(len(index), 71)
        for item in index:
            path = PLATES / item["file"]
            self.assertTrue(path.is_file(), path)
            if path.suffix == ".csv":
                self.assertEqual({d["figure_panel"] for d in rows(path)}, {item["panel"]})
        self.assertEqual(sum(i["content"] == "R plot" for i in index), 68)

    def test_external_family(self):
        external = rows(HUMAN / "external.csv")
        plotted = []
        for test, name in (("V1", "Fig4a"), ("V2", "Fig4b"), ("V5", "Fig4c")):
            plotted.extend((test, r["label"], r) for r in panel(name))
        for task, name in (("Navon", "FigS6a"), ("Stroop", "FigS6b")):
            plotted.append(("V3", task, next(r for r in panel(name) if r["label"] == "Sequence")))
        for row in panel("Fig4d"):
            plotted.append(("V4", {"Matched score": "V1", "Hard minus easy": "V2"}[row["label"]], row))
        originals = {(r["test"], r["measure"] if r["test"] == "V4" else r["stream"]): r
                     for r in external}
        self.assertEqual(len(plotted), len(external))
        self.assertEqual({(test, key) for test, key, row in plotted}, set(originals))
        for test, key, row in plotted:
            ref = originals[test, key]
            self.assertEqual(row["n"], ref["n"])
            for field, column in (("value", "effect"), ("low", "lo"), ("high", "hi"), ("holm", "holm")):
                if ref[column]:
                    self.assertAlmostEqual(float(row[field]), float(ref[column]), places=11)
                else:
                    self.assertEqual(row[field], "")

    def test_trajectory_family(self):
        source = rows(HUMAN / "physiology.csv")
        fig = panel("FigS4f")
        def key(r):
            return r["dataset"], r["predictor"], r["feature"]
        self.assertCountEqual(map(key, source), map(key, fig))
        self.assertEqual([int(r["rank"]) for r in fig], list(range(1, len(source) + 1)))
        self.assertEqual(fig, sorted(fig, key=lambda r: float(r["q10000"])))
        for a, b in zip(sorted(source, key=key), sorted(fig, key=key)):
            for name in ("valid", "p10000", "q10000", "rho", "n_pairs", "n_subjects"):
                self.assertAlmostEqual(float(a[name]), float(b[name]), places=12)
