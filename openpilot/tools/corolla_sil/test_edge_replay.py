"""Independent paired replay checks including timing masks and a hypothetical following vehicle."""
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import edge_replay as er, occupancy_time
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read
from openpilot.tools.corolla_sil.test_occupancy_replay import spans


class TestSelection(unittest.TestCase):
  def test_no_branch_reuses_only_the_current_path(self):
    reference = ({}, object(), object())
    with patch.object(er.plane_replay, "divergence", return_value=None), patch.object(er.crossing_replay, "execute") as run:
      first, result = er.compare(None, object(), None, reference)
      self.assertIsNone(first)
      self.assertIs(result, reference)
      run.assert_not_called()

  def test_branch_even_after_a_contact_and_reject_mismatched_prefix(self):
    original, new = ({"end_s": 1.}, object(), object()), ({"end_s": 1.}, object(), object())
    for reported in (1.2, 1.3, None):
      with (patch.object(er.plane_replay, "divergence", side_effect=[1.2, reported]),
            patch.object(er.crossing_replay, "execute", return_value=new) as run, patch.object(er, "check_prefix") as prefix):
        if reported == 1.2:
          self.assertEqual(er.compare(1, 2, 3, original), (1.2, new))
        else:
          with self.assertRaises(ValueError):
            er.compare(1, 2, 3, original)
        run.assert_called_once_with(1, 2)
        prefix.assert_called_once_with(new[1], original[1], 1.2)

  def test_common_horizon_before_first_touch(self):
    class Trace:
      t = np.arange(401)/100.
      cols = {"v_true": np.where(t <= 1., 20., 0.)}

    row = ({}, Trace(), [])
    a = er.rear(row, row, 1.009)
    b = er.rear(row, row, 4.)
    self.assertEqual(a["rear_edge_min_gap_m"], 10.)
    self.assertIsNone(a["rear_base_contact_s"])
    self.assertGreater(b["rear_edge_contact_s"], 1.)
    self.assertEqual(b["rear_base_contact_s"], b["rear_edge_contact_s"])

  def test_missing_or_duplicate_reference(self):
    rows = read("near_replay")
    ref = [r for r in rows if r["limit_m"] == "20"]
    for wrong in (ref[:-1], [*ref[:-1], ref[0]]):
      with patch.object(er.bound_report, "read", return_value=wrong), self.assertRaises(ValueError):
        er.prior(None)


class TestReplayEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("edge_replay")
    cls.prior = er.prior(ROOT / "near_replay.csv")

  def test_all_vehicle_and_input_pairs(self):
    self.assertEqual([r["run"] for r in self.rows], list(self.prior))
    for r in self.rows:
      before = self.prior[r["run"]]
      for field in er.occupancy_replay.IDENTITY:
        self.assertEqual(before[field], r[field])
      self.assertEqual(int(r["prior_boxes"]), int(before["original_boxes"])+int(before["kept_extra"]))
      self.assertGreaterEqual(int(r["added_boxes"]), 0)
      self.assertEqual(before["first_s"], r["base_delta_s"])
      if r["first_s"]:
        self.assertGreater(int(r["added_boxes"]), 0)
      else:
        for name in er.FIELDS:
          self.assertEqual(r[name], before[name])
        self.assertEqual(float(r["slower_kph"])+float(r["faster_kph"]), 0.)
        for k in ("contact_s", "min_gap_m", "closing_kph"):
          self.assertEqual(r["rear_base_"+k], r["rear_edge_"+k])
    self.assertEqual(sum(bool(r["first_s"]) for r in self.rows), 92)
    self.assertEqual(sum(bool(r["base_delta_s"]) for r in self.rows), 27)

  def test_recompute_phase_ranges_and_offset_masks(self):
    for r in self.rows:
      prev = self.prior[r["run"]]
      for p in ("", "gps_"):
        self.assertEqual(r[p+"prior_mask"], prev[p+"mask"])
        a, b = spans(prev[p+"ranges_ms"]), spans(r[p+"ranges_ms"])
        for name, left, right in (("added_ms", b, a), ("removed_ms", a, b)):
          total = 1000.*sum(v-u for u, v in occupancy_time.excess(left, right))
          self.assertAlmostEqual(float(r[p+name]), total, delta=.00001)
        mask = "".join(str(int(occupancy_time.includes(b, t/10.))) for t in range(-3, 4))
        self.assertEqual(r[p+"mask"], mask)
        grid = r[p+"contact_mask"]
        self.assertEqual((len(grid), grid[12], mask[3]), (25, mask[3], str(int(r[p+"contact"] == "True"))))
        self.assertTrue(all(x <= y for x, y in zip(grid, prev[p+"contact_mask"], strict=True)))
        self.assertEqual(float(r[p+"added_ms"]), 0.)

  def test_no_improvement_with_integrated_pose_and_two_gps_changes(self):
    rows = [r for r in self.rows if r["method"].startswith("approach")]
    self.assertEqual(len(rows), 108)
    self.assertEqual(sum(bool(r["impact_kph"]) for r in rows), 45)
    self.assertEqual(sum(bool(r["gps_impact_kph"]) for r in rows), 46)
    self.assertEqual(sum(bool(r["impact_kph"] and r["gps_impact_kph"]) for r in rows), 38)
    self.assertEqual([r["run"] for r in rows if r["gps_contact"] != self.prior[r["run"]]["gps_contact"]], ["92", "95"])
    self.assertTrue(all(r["contact_mask"] == self.prior[r["run"]]["contact_mask"] for r in rows))
    self.assertEqual(max(float(r["impact_kph"] or 0) for r in rows), 38.00055)

  def test_rear_trace_counterexample(self):
    for start, counts in (("control", (2, 3)), ("approach", (22, 22))):
      rows = [r for r in self.rows if r["method"].startswith(start)]
      self.assertEqual(tuple(sum(bool(r["rear_"+k+"_contact_s"]) for r in rows) for k in ("base", "edge")), counts)
      for r in rows:
        for k in ("base", "edge"):
          event = r["rear_"+k+"_contact_s"]
          gap = float(r["rear_"+k+"_min_gap_m"])
          self.assertTrue(0. <= gap <= 10.)
          self.assertEqual(bool(event), gap == 0.)
          if event:
            self.assertLessEqual(float(event), float(r["common_end_s"]))
    changes = [r for r in self.rows if bool(r["rear_base_contact_s"]) != bool(r["rear_edge_contact_s"])]
    self.assertEqual([r["run"] for r in changes], ["152"])
    self.assertEqual((changes[0]["rear_base_min_gap_m"], changes[0]["rear_edge_closing_kph"]), ("0.12166", "7.59082"))
