import csv
from pathlib import Path
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_unmatched import classify

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"


class TestUnmatched(unittest.TestCase):
  def test_no_annotations(self):
    results = classify(np.array([[0., 1., 5., 8.]]), np.array([.9]), np.array([], dtype=str), np.empty((0, 4)))
    self.assertEqual((results["unmatched"], results["other"]), (1, 1))
    results = classify(np.empty((0, 4)), np.array([]), np.array(["Pedestrian"]), np.array([[0., 0., 10., 20.]]))
    self.assertFalse(any(results.values()))

  def test_priority_and_ignore_fraction(self):
    gt = np.array([[0., 0., 10., 10.], [30., 0., 40., 10.], [50., 0., 60., 10.], [0., 0., 80., 60.]])
    kinds = np.array(["Pedestrian", "Person", "Cyclist", "DontCare"])
    boxes = np.array([gt[0], gt[0], [8., 0., 18., 10.], gt[1], gt[2], [75., 0., 85., 10.], [90., 0., 95., 10.]])
    counts = classify(boxes, np.linspace(.5, 1., 7), kinds, gt)
    self.assertEqual(counts, {"outputs": 7, "unmatched": 6, "duplicate": 1, "partial": 1,
                              "person": 1, "cyclist": 1, "ignored": 1, "other": 1})

  def test_published_totals_agree_with_primary_scorer(self):
    totals = {}
    for directory in (ROOT, ROOT / "faster"):
      with (directory / "range_counts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
          if r["scope"] == "sample" and r["source"] in ("full", "small", "square", "faster"):
            totals[r["seq"], r["source"], r["threshold"]] = r["outputs"], r["unmatched"]
    self.assertEqual(len(totals), 40)
    with (ROOT / "range_unmatched.csv").open(newline="") as f:
      for r in csv.DictReader(f):
        self.assertEqual(totals.pop((r["seq"], r["source"], r["threshold"])), (r["outputs"], r["unmatched"]))
        self.assertEqual(sum(int(r[k]) for k in ("duplicate", "partial", "person", "cyclist", "ignored", "other")), int(r["unmatched"]))
    self.assertFalse(totals)
