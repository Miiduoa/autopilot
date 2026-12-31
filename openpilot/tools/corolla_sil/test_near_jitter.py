"""Regression checks for a single top-edge perturbation upstream of tracking."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import near_jitter as nj
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestEdge(unittest.TestCase):
  def setUp(self):
    self.raw = np.array([[0, 1, 2, 4, 8, .9], [1, 1, 2, 4, 8, .9], [2, 1, 2, 4, 8, .9]])

  def test_only_one_corner_coordinate_in_one_frame(self):
    saved = self.raw.copy()
    i = nj.find_row(self.raw, nj.track(self.raw, 2), 1, 1)
    self.assertEqual(i, 1)
    outcome = nj.perturb(self.raw, i, -.25)
    delta = np.zeros_like(self.raw)
    delta[1, 2] = -.25
    np.testing.assert_array_equal(outcome - self.raw, delta)
    np.testing.assert_array_equal(self.raw, saved)

  def test_removal_keeps_camera_time(self):
    fewer = nj.perturb(self.raw, 1, None)
    obs = nj.track(fewer, 2)
    self.assertEqual([len(r) for r in obs], [1, 0, 1])
    np.testing.assert_array_equal(fewer[:, 0], [0., 2.])

  def test_reject_ambiguous_sources_or_bad_edges(self):
    obs = nj.track(self.raw, 2)
    with self.assertRaises(ValueError):
      nj.find_row(np.repeat(self.raw, 2, axis=0), obs, 1, 1)
    with self.assertRaises(ValueError):
      nj.find_row(self.raw, obs, 1, 7)
    for offset in (np.nan, -2.1, 6., np.inf):
      with self.assertRaises(ValueError):
        nj.perturb(self.raw, 1, offset)


class TestJitterEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("near_jitter")
    cls.by_key = {(int(r["run"]), float(r["top_shift_px"]) if r["top_shift_px"] else None): r for r in cls.rows}

  def test_unchanged_comparison_matches_near(self):
    self.assertEqual(len(self.rows), 50)
    self.assertEqual(set(self.by_key), set(product(nj.RUNS, nj.OFFSETS)))
    prior = {int(r["run"]): r for r in read("near_replay") if r["limit_m"] == "20"}
    for k in nj.RUNS:
      row = self.by_key[k, 0.]
      for field in prior[k].keys() & row.keys():
        self.assertEqual(prior[k][field], row[field])
      self.assertEqual((row["extended"], row["plane"]), ("True", "False"))

  def test_time_and_pixel_geometry(self):
    for (k, shift), r in self.by_key.items():
      old = self.by_key[k, 0.]
      self.assertEqual((r["frame"], r["track"]), (old["frame"], old["track"]))
      self.assertEqual((r["removed"] == "True", bool(r["observed_track"])), (shift is None, shift is not None))
      if shift is not None:
        self.assertAlmostEqual(float(old["height_px"])-float(r["height_px"]), shift)
        self.assertEqual(r["selected"] == "True", r["plane"] == "True" or
                         (r["extended"] == "True" and float(r["camera_z_m"]) <= nj.LIMIT))
      if r["first_diff_s"]:
        self.assertGreaterEqual(float(r["first_diff_s"])+1e-8, (.4 if k == 111 else .1)+float(r["delay_s"]))
      else:
        self.assertEqual(r["delivered_diff"], "0")
        for field in ("wait_s", "peak_decel", "contact_id", "impact_kph", "gps_contact_id", "gps_impact_kph"):
          self.assertEqual(r[field], old[field])

  def test_two_pixel_height_loss_returns_all_four_contacts(self):
    for k in nj.RUNS:
      for shift in nj.OFFSETS:
        r = self.by_key[k, shift]
        self.assertEqual(r["later_diff"], "0")
        if k == 111:
          self.assertEqual((r["frame"], r["delivered_diff"], r["gps_contact_id"]), ("34", "0", "7"))
          continue
        missed = shift is None or shift == 2.
        self.assertEqual((r["frame"], r["track"]), ("901", "975"))
        self.assertEqual((r["extended"], r["selected"]), (str(not missed), str(not missed)))
        self.assertEqual(r["contact_id"], "86" if missed else "")
        self.assertEqual(r["gps_contact_id"], "86" if missed and k != 139 else "")
        if missed:
          self.assertAlmostEqual(float(r["wait_s"])-float(self.by_key[k, 0.]["wait_s"]), .9)
          self.assertEqual(r["impact_kph"], self.by_key[k, None]["impact_kph"])
      if k != 111:
        lower = self.by_key[k, 2.]
        self.assertLess(float(lower["camera_z_m"]), nj.LIMIT)
        self.assertLess(float(lower["x_m"])+3.2*float(lower["speed"]), -1.2)
        self.assertLess(float(lower["x_m"])+3.2*float(lower["slope"]), -1.2)
