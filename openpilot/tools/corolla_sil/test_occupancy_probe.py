"""Whole-window perturbations of run 111, including paired earlier results."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import occupancy_forecast, occupancy_probe as probe
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestProbe(unittest.TestCase):
  def test_schedule_crop_and_ties(self):
    frames = np.array([29, 30, 30, 30, 30, 31, 163, 164])
    z = np.array([1., 5., 3., 4., 4., 7., 10., 5.])
    mask = np.ones(len(z), dtype=bool)
    mask[2] = False
    result = probe.schedule(frames, mask, z)
    self.assertEqual(len(result), 136)
    self.assertEqual([(i, depths) for i, depths in enumerate(result) if depths], [(2, (4., 4., 5.)), (3, (7.,)), (135, (10.,))])
    for f, m, d in ((frames, mask, z[:-1]), (frames, mask.astype(float), z), (frames+.1, mask, z), (frames, mask, z*np.nan)):
      with self.assertRaises(ValueError):
        probe.schedule(f, m, d)

  def test_inputs_and_contacts(self):
    candidates = {(r["height_m"], r["speed_scale"]): r for r in read("occupancy_forecast")}
    expected = set(product(occupancy_forecast.HEIGHTS, occupancy_forecast.SCALES, probe.ARMS))
    for r in read("occupancy_probe"):
      h, v, arm = float(r["height_m"]), float(r["speed_scale"]), r["arm"]
      expected.remove((h, v, arm))
      prior = candidates[r["height_m"], r["speed_scale"]]
      source = "proposed" if arm == "extended" else arm
      self.assertEqual(r["proposed34"], prior["probe111_"+source])
      self.assertEqual(r["selected34"], r["proposed34"])
      self.assertTrue(1.8 < float(r["range34_m"]) <= 35.)
      self.assertAlmostEqual(float(prior["probe111_z_m"])-float(r["range34_m"]), 6.40459, delta=.00002)
      for prefix in ("", "gps_"):
        self.assertEqual(bool(r[prefix+"contact_id"]), r[prefix+"mask"][3] == "1")
        self.assertEqual(bool(r[prefix+"impact_kph"]), r[prefix+"mask"][3] == "1")
    self.assertFalse(expected)

  def test_exact_nominal_scores_and_ranges(self):
    rows = [r for r in read("occupancy_probe") if (r["height_m"], r["speed_scale"]) == ("1.7", "1.0")]
    self.assertEqual([r["arm"] for r in rows], list(probe.ARMS))
    replay = [r for r in read("occupancy_replay") if r["run"] == "111"]
    for r in rows:
      saved, = [q for q in read("crossing_counterexample") if q["rest"] == r["arm"] and q["include_first"] == r["proposed34"]]
      for k in ("wait_s", "decel_s", "contact_s", "contact_type", "contact_id", "impact_kph", "gps_contact_id", "gps_impact_kph"):
        self.assertEqual(r[k], saved[k])
      for pose, prefix in (("integrated", ""), ("gps", "gps_")):
        after = "extended" if r["arm"] == "original" else r["arm"]
        result, = [q for q in replay if q["after"] == after and q["pose"] == pose]
        part = "prior" if r["arm"] == "original" else "final"
        self.assertEqual(r[prefix+"mask"], result[part+"_mask"])
        self.assertEqual(r[prefix+"range_ms"], result[part+"_ms"])

  def test_failed_scaled_variants_retained(self):
    for r in read("occupancy_probe"):
      if r["height_m"] == "1.5":
        self.assertEqual((r["contact_type"], r["contact_id"], r["wait_s"]), ("side", "8", "0.6"))
      if r["height_m"] == "1.9" and r["selected34"] == "False":
        self.assertEqual((r["contact_type"], r["contact_id"], r["wait_s"]), ("front", "5", "2.0"))
        self.assertAlmostEqual(float(r["impact_kph"]), 21.23927)
        self.assertFalse(r["gps_contact_id"])
