"""Continuous offset geometry, with grid agreement, gaps and stale-ID cases."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import bound_sensitivity as bs
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestGeometry(unittest.TestCase):
  def test_partial_intersection_and_nonoverlapping_times(self):
    # X goes from 0 to 2.4, so only the first half can satisfy |X|<=1.2.
    # At that time, Z falls from .7 to .2, hence forward offsets <= .1.
    segment = np.array([[[0., .7], [2.4, -.3]]])
    np.testing.assert_allclose(bs.intervals(segment, 1, 0.), [[-.3, .1]])
    self.assertEqual(bs.intervals(segment, 1, 2.), [])
    self.assertEqual(bs.intervals(segment, 1, -1.2), [(-.3, .3)])
    with self.assertRaises(ValueError):
      bs.intervals(segment, 2, 0.)

  def test_gaps_and_changes_of_identity_do_not_create_paths(self):
    for last, person in ((2, 1), (1, 2)):
      rows = np.zeros((2, 11))
      rows[:, 1] = [1, person]
      rows[1, 0] = last
      rows[:, 6] = [-2., 2.]
      segments = bs.paths(rows, np.zeros(21))
      self.assertEqual(bs.intervals(segments, 0, 0.), [])
      rows[1, 0:2] = [1, 1]
      continuous = bs.paths(rows, np.zeros(21))
      self.assertEqual(bs.intervals(continuous, 0, 0.), [(-.3, .3)])
      with self.assertRaises(ValueError):
        bs.paths(rows, np.zeros(10))
      with self.assertRaises(ValueError):
        bs.paths(np.vstack((rows, rows[0])), np.zeros(21))
    self.assertEqual(bs.intervals(bs.paths(np.zeros((0, 11)), np.zeros(1)), 1, .1), [])

  def test_union_and_difference_include_tangency(self):
    self.assertEqual(bs.merge([(-.6, -.3), (.1, .2), (.2, .5), (.12, .2)]), [(-.3, -.3), (.1, .3)])
    self.assertAlmostEqual(bs.difference_length([(-.3, .3)], [(-.2, -.1), (0., .25)]), .25)
    self.assertEqual(bs.difference_length([], [(-.3, .3)]), 0.)

  def test_piecewise_geometry_matches_contact_scores_on_both_axes(self):
    rng = np.random.default_rng(205)
    gt = np.zeros((6, 11))
    gt[:, 0] = [0, 1, 2, 3, 0, 3]
    gt[:, 1] = [1, 1, 1, 1, 2, 2]
    for _ in range(5):
      front = np.linspace(1.5, 4.5, 31)
      gt[:, 6] = rng.uniform(-2.5, 2.5, 6)
      gt[:, 8] = rng.uniform(1.5, 5., 6)
      for axis in (0, 1):
        fixed = rng.uniform(-.3, .3)
        spans = bs.intervals(bs.paths(gt, front), axis, fixed)
        for offset in np.linspace(-.3, .3, 13):
          shifted = gt.copy()
          shifted[:, 6] += fixed if axis else offset
          shifted[:, 8] += offset if axis else fixed
          hit = bs.crowd_score._first_contact(shifted, front, 0.)[0] is not None
          self.assertEqual(hit, any(a <= offset <= b for a, b in spans))


class TestSlices(unittest.TestCase):
  def test_counterexample_matches_grid_and_earlier_evidence(self):
    rows = read("bound_sensitivity")
    self.assertEqual(len(rows), 24)
    for before, after in zip(rows[:12], rows[12:], strict=True):
      self.assertEqual({**before, "mode": "confirmed"}, after)
    for row in rows:
      self.assertEqual(len(row["mask"]), 121)
      self.assertEqual(row["mask"][10 if row["vary"] == "right" else 80], str(int(bool(row["point_contact_id"]))))
      if row["pose"] == "gps":
        self.assertEqual(row["mask"], "1"*121)
        self.assertEqual(row["point_contact_id"], "8")
        self.assertEqual(float(row["added_mm"]), 0.)
      elif row["policy"] == "reference":
        self.assertEqual(row["point_contact_id"], "")
        self.assertEqual(row["point_gap_m"], "0.00588")
      else:
        self.assertEqual((row["point_contact_id"], row["point_contact_type"], row["point_impact_kph"]), ("7", "side", "16.91647"))
        self.assertAlmostEqual(float(row["added_mm"]), 13.70851 if row["vary"] == "right" else 40.75405)
    for table in ("crossing_replay", "crossing_checked"):
      prior, expanded = [r for r in read(table) if r["run"] == "85"]
      self.assertEqual((prior["contact_mask"][3], expanded["contact_mask"][3]), ("1", "0"))

  def test_every_prior_shift_on_either_slice(self):
    rows = read("bound_sensitivity")
    for r in rows:
      table = "crossing_checked" if r["mode"] == "confirmed" else "crossing_replay"
      if r["policy"] == "reference":
        ref, = [p for p in read(table) if p["run"] == r["run"] and p["extended"] == "True"]
      else:
        ref, = [p for p in read("bound_replay") if p["run"] == r["run"] and p["policy"] == r["policy"] and p["mode"] == r["mode"]]
      grid = ref["contact_mask" if r["pose"] == "integrated" else "gps_contact_mask"]
      for i, x in enumerate((-.25, -.10, 0., .10, .25)):
        self.assertEqual(r["mask"][round(200*x)+60], grid[5*i+3 if r["vary"] == "right" else i])
