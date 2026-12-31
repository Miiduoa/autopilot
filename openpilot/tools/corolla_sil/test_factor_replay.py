"""Matched delay and projection perturbations for two previously adverse windows."""
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from openpilot.tools.corolla_sil import factor_replay as study
from openpilot.tools.corolla_sil import factor_report as report
from openpilot.tools.corolla_sil import moving_trace
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_occupancy_replay import spans
from openpilot.tools.corolla_sil.occupancy_time import includes


class TestFactors(unittest.TestCase):
  def test_crop_delay_and_ties(self):
    frames = np.arange(8)
    depth = np.arange(8.)
    mask = np.ones(8, dtype=bool)
    frames[3:5] = 3
    depth[2], depth[4] = 7., 3.
    mask[5] = False
    for delay in study.DELAYS:
      result = study.deliver(frames, mask, depth, 2, 8, delay)
      self.assertEqual(len(result), 7)
      self.assertEqual(result[:delay], ((),)*delay)
      self.assertEqual(result[delay:delay+2], ((7.,), (3., 3.)))
      self.assertEqual(sum(map(len, result)), 4 if delay == 2 else 3)
    for f, m, z, d in ((frames, mask, depth, 1), (frames+.1, mask, depth, 2), (frames, mask, np.full(8, np.inf), 3),
                       (frames[:-1], mask, depth, 2), (frames, mask.astype(int), depth, 3)):
      with self.assertRaises(ValueError):
        study.deliver(f, m, z, 2, 8, d)

  def test_grid_separates_height_channel_from_speed(self):
    grid = set(study.settings())
    self.assertEqual(len(grid), 13)
    self.assertEqual({(x, y) for x, y, _ in grid if x != y}, {(1.5, 1.7), (1.7, 1.5), (1.7, 1.9), (1.9, 1.7)})
    self.assertTrue(all(scale == 1. or x == y for x, y, scale in grid))
    self.assertEqual(sum(x == y for x, y, _ in grid), 9)

  def test_zero_impact_and_different_people(self):
    ref = {"contact_id": "1", "impact_kph": "0", "wait_s": "", "peak_decel": "1"}
    lost = {**ref, "contact_id": "", "impact_kph": ""}
    other = {**ref, "contact_id": "2", "impact_kph": "12"}
    faster = {**ref, "impact_kph": ".1"}
    rows = [(ref, ref), (ref, lost), (lost, ref), (ref, other), (faster, ref), (ref, faster)]
    stats = report.compare(rows, "", False)
    self.assertEqual((stats["before"], stats["after"]), (5, 5))
    for name in ("added", "removed", "other", "slower", "faster", "equal"):
      self.assertEqual(stats[name], 1)


class TestFactorRows(unittest.TestCase):
  def setUp(self):
    self.raw = read("factor_replay")
    self.data = report.index(self.raw)

  def test_earlier_comparisons(self):
    root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    for run in study.RUNS:
      _, earlier = study.history(root, run)
      for (arm, delay), old in earlier.items():
        r = self.data[run, arm, delay, *study.NOMINAL]
        for k in ("contact_s", "contact_id", "impact_kph", "gps_contact_s", "gps_impact_kph", "decel_s", "peak_decel", "wait_s"):
          self.assertEqual(r[k], old[k])
    for r in read("occupancy_probe"):
      h, scale = float(r["height_m"]), float(r["speed_scale"])
      new = self.data[111, r["arm"], 2, h, h, scale]
      for k in r.keys() & new.keys():
        self.assertEqual(r[k], new[k])

  def test_masks_and_time_boundaries(self):
    self.assertEqual(len(self.raw), 234)
    for row, prefix in product(self.raw, ("", "gps_")):
      windows = spans(row[prefix+"range_ms"])
      mask = "".join(str(int(includes(windows, k/10.))) for k in range(-3, 4))
      self.assertEqual(mask, row[prefix+"mask"])
      self.assertEqual(bool(row[prefix+"shift_id"]), includes(windows, study.SHIFT))
    r = self.data[104, "confirmed", 5, *study.NOMINAL]
    self.assertEqual((r["shift_id"], r["shift_type"], r["shift_kph"]), ("86", "side", "17.02679"))

  def test_missing_or_inconsistent_pairs_are_rejected(self):
    for malformed in (self.raw[:-1], self.raw + self.raw[:1], [*self.raw[:-1], {**self.raw[-1], "delay_s": ".31"}],
                      [*self.raw[:-1], {**self.raw[-1], "mask": "0"}]):
      with self.assertRaises(ValueError):
        report.index(malformed)

  def test_factorial_contrasts(self):
    for run in study.RUNS:
      for kind, _, pairs in report.contrasts(self.data, run):
        for a, b in pairs:
          x, y = report.key(a), report.key(b)
          changed = {i for i in range(6) if x[i] != y[i]}
          self.assertEqual(changed, {"delay": {2}, "depth": {4}, "lateral": {3}, "speed": {5}, "both": {3, 4}}[kind])
          if kind == "depth":
            self.assertEqual(a["reports"], b["reports"])
          if kind == "delay":
            self.assertGreaterEqual(int(a["reports"]), int(b["reports"]))

  def test_report_recomputed(self):
    actual = report.summary(self.raw)
    self.assertEqual(len(actual), 80)
    for r, saved in zip(actual, read("factor_summary"), strict=True):
      moving_trace.verify(r, saved)
      self.assertEqual(r["pairs"], {"delay": 39, "speed": 27}.get(r["factor"], 9))
      self.assertEqual(r["before"]+r["added"], r["after"]+r["removed"])
      self.assertEqual(r["after"], sum(r[k] for k in ("added", "other", "slower", "faster", "equal")))
