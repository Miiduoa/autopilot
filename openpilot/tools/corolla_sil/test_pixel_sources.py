"""Cross-check the nine paired recordings and each definition of an empty scene."""
from itertools import groupby, product
import unittest

from openpilot.tools.corolla_sil import pixel_depth as pd, pixel_evidence as pe, pixel_peaks as peaks, pixel_scale
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestPixelSources(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("pixel_frames")
    cls.results = read("pixel_summary")
    cls.index = {(int(r["seq"]), int(r["lag"]), r["cohort"], r["rule"]): r for r in cls.results}
    cls.lookup = {(int(r["seq"]), int(r["frame"])): r for r in cls.rows}

  def test_pinned_coverage(self):
    self.assertEqual(set(pd.LEFT), set(pd.RIGHT))
    self.assertEqual(len(self.rows), 2717)
    self.assertEqual(len(self.lookup), len(self.rows))
    for k, sample in pd.LEFT.items():
      self.assertEqual(sample.frames, tuple(range(len(sample.frames))))
      self.assertEqual([t for seq, t in self.lookup if seq == k], list(sample.frames[1:]))
    self.assertEqual(len(self.index), len(self.results))
    self.assertEqual(set(self.index), set(product(pd.LEFT, pd.LAGS, pe.COHORTS, pe.BASES)))

  def test_object_and_box_counts(self):
    for (seq, _), r in self.lookup.items():
      positive, empty = int(r["people"]), int(r["empty"])
      self.assertFalse(positive and empty)
      self.assertLessEqual(int(r["near"]), positive)
      if r["near"] != "0":
        self.assertEqual(r["alert"], "1")
      if seq in pe.PAIRED:
        self.assertLessEqual(int(r["miss"]), positive)
        self.assertEqual(int(r["both"]), int(positive > 0 and int(r["miss"]) == positive))
        self.assertLessEqual(int(r["added"]), min(int(r["near"]), int(r["miss"])))
      else:
        self.assertEqual([r[k] for k in ("miss", "both", "added")], [""]*3)

  def test_no_collapse_of_unlabelled_vehicles(self):
    for (seq, lag, cohort, method), s in self.index.items():
      if cohort != "all" or method != "any":
        continue
      rows = [r for (k, _), r in self.lookup.items() if k == seq]
      field = "lagged" if lag else "alert"
      self.assertEqual(sum(int(r[field]) for r in rows), int(s["alert"]))
      for category, outcome in (("people", "detected"), ("empty", "empty_alert")):
        self.assertEqual(sum(int(r[field]) for r in rows if int(r[category])), int(s[outcome]))
      if not lag:
        self.assertEqual(sum(int(r["near"]) for r in rows), int(s["support"]))
    negative = self.index[18, 0, "all", "any"]
    self.assertEqual((negative["no_ped_alert"], negative["empty_alert"]), ("75", "0"))

  def test_moving_and_stopped_partition(self):
    for k, lag, method in product(pd.LEFT, pd.LAGS, pe.BASES):
      for metric in ("positive", "empty", "frames", "alert", "detected", "people", "empty_alert", "aligned", "support"):
        totals = [int(self.index[k, lag, cohort, method][metric]) for cohort in pe.COHORTS]
        self.assertEqual(totals[0], sum(totals[1:]))

  def test_joint_misses_are_not_a_blank_frame(self):
    paired = [self.index[k, 0, "all", "any"] for k in pe.PAIRED]
    for field, expected in (("people", 1403), ("missed", 245), ("supported", 153), ("blank", 0)):
      self.assertEqual(sum(int(s[field]) for s in paired), expected)
    hits = [r for r in self.rows if r["both"] == "1"]
    self.assertEqual(len(hits), 30)
    self.assertEqual(sum(k == "1" for k, _ in groupby(self.rows, lambda r: r["both"])), 15)
    self.assertTrue(all(r["seq"] == "19" and r["still"] == "0" for r in hits))
    self.assertEqual([int(r["frame"]) for r in hits if r["near"] == "0"], [741, 743])

  def test_peak_threshold_and_nonlocal_support(self):
    table = read("pixel_peaks")
    self.assertEqual(len(table), len(pd.LEFT)*len(pd.LAGS)*len(peaks.LEVELS))
    for k, lag in product(pd.LEFT, pd.LAGS):
      a, b, c = [r for r in table if (int(r["seq"]), int(r["lag"])) == (k, lag)]
      self.assertEqual([float(r["threshold"]) for r in (a, b, c)], list(peaks.LEVELS))
      row = self.index[k, lag, "all", "any"]
      for field in ("alert", "detected", "empty_alert", "peak_near"):
        self.assertGreaterEqual(int(a[field]), int(b[field]))
        self.assertGreaterEqual(int(b[field]), int(c[field]))
        if field != "peak_near":
          self.assertEqual(b[field], row[field])
      self.assertLessEqual(int(b["peak_near"]), int(row["aligned"]))

  def test_stereo_locations(self):
    rows = read("pixel_samples")
    self.assertEqual(len(rows), sum(map(len, peaks.CHECKS.values()))*len(pd.LAGS))
    for r in rows:
      seq, frame = int(r["seq"]), int(r["frame"])
      self.assertIn(frame, peaks.CHECKS[seq])
      saved = self.lookup[seq, frame]
      self.assertEqual((r["people"], r["empty"]), (saved["people"], saved["empty"]))
      if float(r["area"]) != pd.MIN_AREA:
        self.assertEqual(float(r["area"]) > pd.MIN_AREA, saved["lagged" if int(r["lag"]) else "alert"] == "1")

  def test_scale_changes_are_paired(self):
    summary, changed = read("pixel_scale"), read("pixel_changes")
    self.assertEqual({(int(r["seq"]), int(r["lag"])) for r in summary}, set(product(pixel_scale.KEYS, pd.LAGS)))
    for r in summary:
      group = [s for s in changed if (r["seq"], r["lag"]) == (s["seq"], s["lag"])]
      self.assertEqual(len({s["frame"] for s in group}), len(group))
      self.assertTrue(all(s["half"] != s["full"] for s in group))
      self.assertEqual([sum(int(s[k]) for s in group) for k in ("half", "full")], [int(r[k]) for k in ("added", "removed")])
      full = self.index[int(r["seq"]), int(r["lag"]), "all", "any"]
      for field in ("detected", "alert", "support", "aligned", "empty_alert"):
        self.assertEqual(full[field], r["half_"+field])
      self.assertEqual(int(r["half_alert"])-int(r["full_alert"]), int(r["added"])-int(r["removed"]))
