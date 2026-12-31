"""Analytic entry windows, first contact probes and the published four-trajectory experiment."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import occupancy_synthetic as occ
from openpilot.tools.corolla_sil.test_bound_synthetic import straight
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestOccupancy(unittest.TestCase):
  def test_front_and_rear_use_full_car_and_both_person_edges(self):
    span = occ.passage(straight(10.))
    self.assertAlmostEqual(span.front, (27. - .3 - 1.5) / 10.)
    self.assertAlmostEqual(span.rear, (27. + .3 + 4.63 - 1.5) / 10.)
    np.testing.assert_allclose(span.window(1.5), [.92, 3.043])
    np.testing.assert_allclose(span.window(.5), [-2.28, 3.043])

  def test_clipping_overlap_disjoint_and_reversed(self):
    a, b = occ.Passage(2.1, 2.6), occ.Passage(2.4, 3.1)
    for speed, common, removed, added in ((1.5, 1.8, .3, .5), (1., 2.6, 0., .5)):
      result = occ.durations(a, b, speed)
      self.assertAlmostEqual(result["both_s"], common)
      self.assertAlmostEqual(result["removed_s"], removed)
      self.assertAlmostEqual(result["added_s"], added)
      self.assertAlmostEqual(occ.durations(b, a, speed)["net_s"], removed - added)
    separate = occ.durations(occ.Passage(.8, 1.2), occ.Passage(3., 4.), 4.)
    self.assertEqual(separate["both_s"], 0.)
    self.assertAlmostEqual(separate["removed_s"], 1.)
    self.assertAlmostEqual(separate["added_s"], 1.6)

  def test_bidirectional_oracle_and_corrupt_geometry(self):
    before, after = straight(10.), straight(9.5)
    old = before.cols["x"].copy()
    for speed in (.5, .95, 1.5, 4.):
      row = occ.paired(before, after, speed)
      self.assertGreater(row["entry_probes"], 20)
      self.assertEqual(row["oracle_checks"], 4 * row["entry_probes"])
    np.testing.assert_array_equal(before.cols["x"], old)
    # The earlier front strike and the later side contact are separate worlds.
    with self.assertRaises(ValueError):
      occ.check(before, occ.Passage(2.4, 3.), 1.5, 2., 1)
    with self.assertRaises(ValueError):
      occ.check(after, occ.Passage(2.4, 3.), 1.5, 3.1, -1)

  def test_invalid_inputs_and_censored_passage(self):
    for start, end in ((-1., 2.), (1., 1.), (2., 1.), (2., 6.1), (np.nan, 2.)):
      with self.assertRaises(ValueError):
        occ.Passage(start, end)
    for speed in (np.nan, np.inf, -1., 0.):
      with self.assertRaises(ValueError):
        occ.Passage(2., 3.).window(speed)
    with self.assertRaises(ValueError):
      occ.passage(straight(5.))  # front enters, rear does not clear the crossing by 6 s
    stale = straight(10.)
    stale.t[100] += .002
    with self.assertRaises(ValueError):
      occ.passage(stale)


class TestOccupancyEvidence(unittest.TestCase):
  def test_report_matches_previous_passages_and_interval_partitions(self):
    rows = read("occupancy_synthetic")
    saved = {(r["plant"], r["policy"]): r for r in read("bound_synthetic") if r["case"] == "passed"}
    self.assertEqual(len(rows), 12)
    self.assertEqual({(r["plant"], float(r["lateral_mps"])) for r in rows},
                     set(product(("nominal", "slow"), (.5, .95, 1., 1.5, 2.5, 4.))))
    for row in rows:
      n = {k: float(v) for k, v in row.items() if k != "plant"}
      self.assertEqual((n["entry_probes"], n["oracle_checks"]), (31, 124))
      self.assertAlmostEqual(n["lateral_duration_s"], 2.4 / n["lateral_mps"], delta=5.1e-6)
      for prefix, arm in (("ref", "reference"), ("restore", "restore")):
        prior = saved[row["plant"], arm]
        self.assertEqual(row[prefix + "_front_s"], prior["standing_s"])
        self.assertEqual(row[prefix + "_rear_s"], prior["latest_entry_s"])
        self.assertAlmostEqual(n[prefix + "_raw_start_s"], n[prefix + "_front_s"] - 2.4 / n["lateral_mps"], delta=1.1e-5)
        self.assertEqual(n[prefix + "_start_s"], max(0., n[prefix + "_raw_start_s"]))
        self.assertAlmostEqual(n[prefix + "_width_s"], n[prefix + "_rear_s"] - n[prefix + "_start_s"], delta=1.1e-5)
        if n["lateral_mps"] == 1.5:
          self.assertEqual(row[prefix + "_start_s"], prior["earliest_entry_s"])
      self.assertAlmostEqual(n["both_s"], n["ref_rear_s"] - n["restore_start_s"], delta=1.1e-5)
      self.assertAlmostEqual(n["added_s"], n["restore_width_s"] - n["both_s"], delta=1.1e-5)
      self.assertAlmostEqual(n["removed_s"], n["ref_width_s"] - n["both_s"], delta=1.1e-5)
      self.assertAlmostEqual(n["net_s"], n["added_s"] - n["removed_s"], delta=1.1e-5)
      self.assertGreater(n["net_s"], 0.)
      self.assertEqual(n["removed_s"] == 0., n["lateral_mps"] == .5)
