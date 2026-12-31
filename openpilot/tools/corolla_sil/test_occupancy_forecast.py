"""Synthetic geometry checks and paired evidence for the occupancy sensitivity grid."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil import crossing_other, occupancy_forecast as sensitivity
from openpilot.tools.corolla_sil.kitti_range import locate
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.test_crossing_other import scene
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestSensitivity(unittest.TestCase):
  def test_vary_height_about_p2_center(self):
    p2 = np.array([[710., 0., 615., 45.], [0., 713., 180., -2.], [0., 0., 1., .01]])
    boxes = np.array([[2., 510., 90., 555., 180., 1.2], [3., 640., 95., 670., 132., 1.1]])
    cloud = points(p2, [boxes])
    saved = cloud.copy()
    for h in (1.5, 1.7, 1.9):
      shifted = sensitivity.resize(cloud, p2, h)
      np.testing.assert_array_equal(shifted[:, :2], saved[:, :2])
      np.testing.assert_allclose(shifted[:, [2, 4]], locate(p2, boxes[:, 1:5], h, "fitted"), atol=1e-12, rtol=0.)
      projected = np.c_[shifted[:, 2:], np.ones(len(boxes))] @ p2.T
      expected = np.column_stack(((boxes[:, 1] + boxes[:, 3]) / 2., boxes[:, 4]))
      np.testing.assert_allclose(projected[:, :2] / projected[:, 2:], expected, atol=1e-10, rtol=0.)
      self.assertFalse(np.shares_memory(cloud, shifted))
    np.testing.assert_array_equal(cloud, saved)
    with self.assertRaises(ValueError):
      sensitivity.resize(cloud, p2, 0.)

  def test_both_speeds_and_both_horizons(self):
    # x=3.5 requires an inward speed of 1.35294 m/s in 1.7s, or .71875 m/s in 3.2s.
    x = np.full(5, 3.5)
    speed = np.array([-1., -1., -1.2, -2.4, -2.5])
    slope = np.array([-.8, -.3, -.1, -2.4, 2.])
    eligible = np.array([True, True, True, True, False])
    pred = cf.Forecast(x, np.full(5, 10.), speed, slope, np.full(5, 5),
                       np.array([False, False, False, True, False]), np.array([True, False, False, True, False]))
    self.assertTrue(sensitivity.adjust(pred, 1., eligible).proposed[0])
    slow = sensitivity.adjust(pred, .75, eligible)
    self.assertFalse(slow.proposed[0])  # ordinary fit passes 3.2 s but median does not
    fast = sensitivity.adjust(pred, 1.25, eligible)
    np.testing.assert_array_equal(fast.original, [False, False, True, True, False])
    np.testing.assert_array_equal(fast.proposed, [True, False, True, True, False])
    self.assertEqual((fast.vx[3], fast.slope[3], fast.slope[4]), (-2.5, -2.5, 2.5))
    self.assertEqual(pred.vx[3], -2.4)
    with self.assertRaises(ValueError):
      sensitivity.adjust(pred, np.nan, eligible)

  def test_gross_changes_on_each_arms_own_depth(self):
    # At nominal height, the first box estimates 34 m. Increasing height
    # removes it on depth. Decreasing height pulls the other boxes into
    # the lateral band, including an unmatched detection.
    boxes = [[19., 10., 21., 15.], [31., 10., 35., 27.], [5., 10., 9., 27.]]
    rows = [[t, pid, *boxes[pid], x, 1.7, z, 0., 0.] for t in range(33) for pid, x, z in ((0, 0., 34.), (1, 3., 10.))]
    seq, motion = scene(33, rows)
    raw = np.array([[0, *b, 1.1] for b in boxes])
    _, baseline = crossing_other.evaluate(0, seq, motion, raw)
    saved = {k: str(v) for k, v in baseline.items()}
    grid = dict(sensitivity.compare(seq, motion, raw, saved))
    short, tall = grid[1.50, 1.], grid[1.90, 1.]
    self.assertEqual((short["warnings"], short["added_negative_warn_32"], short["added_unmatched_warn"]), (3, 1, 1))
    self.assertEqual((tall["warnings"], tall["lost_hits_32"], tall["lost_hits"]), (0, 1, 1))
    saved["warnings"] = "99"
    with self.assertRaises(ValueError):
      dict(sensitivity.compare(seq, motion, raw, saved))


class TestSensitivityEvidence(unittest.TestCase):
  def test_grid_and_gross_changes_reconcile(self):
    rows = read("occupancy_forecast")
    grid = {(float(r["height_m"]), float(r["speed_scale"])): r for r in rows}
    self.assertEqual(len(rows), 9)
    self.assertEqual(set(grid), set(product((1.5, 1.7, 1.9), (.75, 1., 1.25))))
    nominal = grid[1.7, 1.]
    saved = [r for r in read("crossing_other") if r["method"] == "proposed"]
    for col in ("frames", "labels", "captures", "matched", "warnings", "hits", "unknown_warn", "unmatched_warn", "negative_warn", "extra_frames"):
      self.assertEqual(int(nominal[col]), sum(int(r[col]) for r in saved))
    for row in rows:
      self.assertEqual(tuple(int(row[k]) for k in ("positive_32", "negative_32", "unknown_32")), (1037, 1460, 2133))
      for prefix, suffix in product(("", "added_", "lost_"), ("", "_32")):
        classified = sum(int(row[prefix + k + suffix]) for k in ("hits", "negative_warn", "unknown_warn"))
        self.assertEqual(classified + int(row[prefix + "unmatched_warn"]), int(row[prefix + "warnings"]))
      for col in ("warnings", "hits", "negative_warn", "unknown_warn", "unmatched_warn", "hits_32", "negative_warn_32", "unknown_warn_32"):
        self.assertEqual(int(row[col]), int(nominal[col]) - int(row["lost_" + col]) + int(row["added_" + col]))
      self.assertEqual(int(row["matched_warn"]) + int(row["unmatched_warn"]), int(row["warnings"]))
      for col, num, den in (("matched_warn_rate", "matched_warn", 3656), ("unmatched_warn_rate", "unmatched_warn", 2434),
                            ("hit_rate_32", "hits_32", 1037), ("negative_rate_32", "negative_warn_32", 1460)):
        self.assertAlmostEqual(float(row[col]), int(row[num]) / den, delta=5.1e-6)
    swap = grid[1.9, 1.25]
    self.assertEqual(swap["hits_32"], nominal["hits_32"])
    self.assertEqual((swap["lost_hits_32"], swap["added_hits_32"]), ("13", "13"))

  def test_run_111_raw_candidates_before_depth_and_control(self):
    earlier = read("crossing_counterexample")[0]
    self.assertEqual((earlier["capture"], earlier["track"], earlier["person"]), ("34", "2", "-1"))
    for row in read("occupancy_forecast"):
      height, scale = float(row["height_m"]), float(row["speed_scale"])
      if (height, scale) == (1.7, 1.):
        for new, old in (("x_m", "estimate_x_m"), ("z_m", "estimate_z_m"), ("vx", "vx"), ("slope", "median")):
          self.assertEqual(row["probe111_" + new], earlier[old])
      self.assertEqual(row["probe111_original"], "False")
      self.assertEqual(row["probe111_confirmed"], "False")
      self.assertEqual(row["probe111_proposed"], str(scale != .75))
      self.assertEqual(row["first111_raw_original_s"], earlier["receipt_s"])
      self.assertEqual(row["first111_raw_proposed_s"], earlier["receipt_s"])
      self.assertEqual(float(row["first111_raw_extra_s"]), (.6 if scale != .75 else 3.9 if height == 1.9 else 4.5))
