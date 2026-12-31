"""Check first-contact cutoffs, continuous initial-gap intervals and published single-frame evidence."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_passage as passage, passage_follow as study
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestProjection(unittest.TestCase):
  def test_response_and_boundary(self):
    free = np.ones(3501)
    brake = free.copy()
    brake[101:] = 0.
    pair = {"roll": free, "close": brake}
    row = study.interval(pair, 1., .5, 2.5)
    self.assertAlmostEqual(row["pre_m"], 0.)
    self.assertAlmostEqual(row["base_m"], 0.)
    self.assertAlmostEqual(row["keep_m"], .5+.2-.005)
    self.assertAlmostEqual(row["added_mm"], 695.)
    for diff in (-.001, .001):
      test = study.witness(pair, 1., .5, 2.5, row["keep_m"]+diff)
      self.assertEqual(test["event"], "keep" if diff < 0. else "neither")
      self.assertEqual(test["cut_s"], test["keep_hit_s"] if diff < 0. else 35.)
      self.assertIsNone(test["base_hit_s"])

  def test_prior_contact_no_later_score(self):
    v = np.ones(3501)
    v[101:] = 0.
    row = study.witness({"roll": v, "close": v}, 3., .5, 2.5, .1)
    self.assertEqual(row["event"], "early")
    self.assertAlmostEqual(row["pre_s"], 1.105)
    for k in ("change_m", "cut_s", "base_hit_s", "keep_hit_s", "keep_cut_mps"):
      self.assertIsNone(row[k])

  def test_no_anticipation(self):
    v = np.ones(3501)
    w = v.copy()
    w[150] = .5
    with self.assertRaises(ValueError):
      study.witness({"roll": v, "close": w}, 2., .5, 2.5, 3.)


class TestPublished(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.front = read("passage_follow")
    cls.bounds = read("passage_follow_bounds")
    cls.examples = read("passage_follow_examples")
    cls.refs = study.references([ROOT/"crossing_passage.csv"])

  def test_twelve_glitches(self):
    self.assertEqual(len(self.refs), 36)
    self.assertEqual(len(self.front), 12)
    keys = set()
    for r in self.front:
      pair, cm = (r["plant"], int(r["delay"])), int(r["cm"])
      keys.add((pair, cm))
      base, keep, twice = (self.refs[pair, cm, m] for m in ("base", "keep", "twice"))
      for k in set(base)-{"mode", "run"}:
        self.assertEqual(base[k], twice[k])
      for k in ("use_s", "front_s", "change_s", "stop2_s", "go2_s"):
        self.assertEqual(r[k], keep[k])
      for kind, original in (("base", base), ("keep", keep)):
        for k in ("result", "tail_s", "end_m"):
          self.assertEqual(r[kind+"_"+k], original[k])
      self.assertFalse(r["go2_s"] or r["keep_tail_s"] or base["stop2_s"])
      self.assertEqual((r["base_result"], r["keep_result"]), ("P", "S"))
      self.assertLess(float(r["use_s"]), float(r["front_s"]))
      self.assertLessEqual(float(r["front_s"]), float(r["change_s"]))
      self.assertLess(float(r["change_s"]), float(r["stop2_s"]))
    self.assertEqual(keys, set(product(passage.PAIRS, passage.CM)))

  def test_counts_and_centres(self):
    def key(r):
      return tuple(r[k] for k in ("plant", "delay", "cm", "lag_s", "cap"))
    mids = {key(r): r for r in self.examples if r["series"] == "mid"}
    self.assertEqual(len(self.bounds), 252)
    self.assertEqual(len(set(map(key, self.bounds))), 252)
    self.assertEqual(len(mids), 67)
    for row in self.bounds:
      pre, base, keep = (float(row[k]) for k in ("pre_m", "base_m", "keep_m"))
      self.assertLessEqual(pre, min(base, keep))
      gap = max(0., keep-base)
      self.assertAlmostEqual(gap*1000., float(row["added_mm"]), delta=1e-5)
      if float(row["added_mm"]) > 0.:
        witness = mids.pop(key(row))
        self.assertEqual(witness["event"], "keep")
        self.assertAlmostEqual(float(witness["initial_m"]), (base+keep)/2., delta=2e-9)
        self.assertGreater(float(witness["pre_min_m"]), 0.)
        self.assertFalse(witness["base_hit_s"])
        self.assertEqual(witness["cut_s"], witness["keep_hit_s"])
      grid = study.rear.driver.GAPS
      self.assertEqual(int(row["early"]), sum(v <= pre for v in grid))
      self.assertEqual(int(row["both"]), sum(pre < v <= min(base, keep) for v in grid))
      self.assertEqual(int(row["added"]), sum(base < v <= keep for v in grid))
      self.assertEqual(int(row["removed"]), sum(keep < v <= base for v in grid))
    self.assertFalse(mids)
    counts = ("early", "both", "added", "removed")
    ordinary = [r for r in self.bounds if float(r["cap"]) >= 1.]
    gentle = [r for r in self.bounds if float(r["cap"]) < 1.]
    self.assertEqual([sum(int(r[k]) for r in ordinary) for k in counts], [432, 0, 0, 0])
    self.assertEqual([sum(int(r[k]) for r in gentle) for k in counts], [258, 1, 3, 0])
    self.assertLess(max(float(r["added_mm"]) for r in ordinary), .003)
    self.assertEqual(sum(float(r["added_mm"]) >= 10. for r in gentle), 29)

  def test_matched_model_sensitivity(self):
    grid = [r for r in self.examples if r["series"] == "grid"]
    self.assertEqual(Counter(r["event"] for r in grid), {"keep": 3, "both": 1})
    for r in grid:
      self.assertEqual((r["plant"], r["cm"]), ("slow", "900"))
      match, = [s for s in self.examples if s["series"] == "grid_spacing" and
                all(s[k] == r[k] for k in ("plant", "delay", "cm", "lag_s", "cap", "initial_m"))]
      self.assertEqual(match["event"], "neither")
      self.assertGreater(float(match["keep_min_m"]), 1.5)
      self.assertEqual(r["keep_hit_s"], r["cut_s"])
      self.assertGreater(float(r["base_cut_m"]), 0.)
      self.assertGreater(float(r["keep_cut_mps"]), 0.)
      if r["event"] == "both":
        self.assertGreater(float(r["base_hit_s"]), float(r["cut_s"]))
    example, = [r for r in grid if r["delay"] == "2" and r["cap"] == "0.75"]
    self.assertEqual((example["cut_s"], example["keep_kph"], example["base_cut_m"]), ("24.27191", "1.14353", "0.21723"))
    gaps = {float(r["initial_m"]): r["event"] for r in self.examples if r["series"] == "gap"}
    self.assertEqual(gaps, {13.2: "early", 13.25: "both", 13.3: "keep", 13.6: "neither"})


if __name__ == "__main__":
  unittest.main()
