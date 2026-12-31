"""Cross-check scoring offsets, attribution and cutoff against saved SIL comparisons."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import occupancy_warnings as audit
from openpilot.tools.corolla_sil.moving_trace import Box, Tick
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestEntryClock(unittest.TestCase):
  def test_interpolated_front_and_censored_rear(self):
    t = np.arange(101) / 100.
    result = SimpleNamespace(t=t, cols={"x": 10. * t, "v_true": np.full(len(t), 10.), "a_true": np.zeros(len(t))})
    labels = np.zeros((11, 11))
    labels[:, 0] = np.arange(11)
    labels[:, 1] = 5
    labels[:, 6] = -1.875 + np.arange(11) / 10.
    labels[:, 8] = 5.
    hit = audit.geometry(labels, result, 5)
    self.assertTrue(hit["contact"])
    self.assertAlmostEqual(hit["entry_s"], .675)
    self.assertAlmostEqual(hit["front_reach_s"], .32)
    self.assertIsNone(hit["rear_reach_s"])
    labels[:, 6] -= .2
    clear = audit.geometry(labels, result, 5)
    self.assertFalse(clear["contact"])
    self.assertAlmostEqual(clear["rear_reach_s"], .843)
    self.assertLess(clear["rear_overlap_m"], 0.)

  def test_no_match_credit_after_cutoff_and_no_unmatched_credit(self):
    ticks = [Tick((), (), None) for _ in range(15)]
    unknown = Box(3, -1, 12., None)
    actual = Box(4, 7, 8., None)
    ticks[7] = Tick((unknown,), (unknown,), None)
    ticks[8] = Tick((actual,), (actual,), None)
    cloud = np.array([[11.], [12.], [13.]])
    info = audit.warnings(ticks, np.zeros(71), cloud, np.array([7, 7, 7]), np.ones(3, dtype=bool),
                          10, 2, np.array([0., 8., 30.]), 7, .3999)
    self.assertEqual((info["matches"], info["reports"], info["behind"]), (1, 1, 1))
    self.assertEqual((info["candidate_ticks"], info["selected_ticks"]), (0, 0))
    self.assertEqual(info["owners_at_entry"], "-1")
    self.assertEqual(info["last_any_s"], .35)


class TestOccupancyEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("occupancy_warnings")
    cls.cases = {(int(r["run"]), r["policy"], int(r["person"])): r for r in cls.rows}

  def test_receipts_and_latest_warning(self):
    self.assertEqual(len(self.rows), 6)
    self.assertEqual(len(self.cases), 6)
    for r in self.rows:
      self.assertEqual(r["owners_at_entry"], "")
      self.assertEqual(r["last_owners"], "-1")
      self.assertEqual(sum(int(r[k]) for k in ("behind", "passed", "ahead", "distant")), int(r["reports"]))
      self.assertLessEqual(int(r["reports"]), int(r["matches"]))
      self.assertLessEqual(int(r["selected_ticks"]), int(r["candidate_ticks"]))
      self.assertLess(float(r["last_any_s"]), float(r["entry_s"]))
      self.assertAlmostEqual(float(r["z_from_front_m"]) + 4.93, float(r["rear_overlap_m"]))
      self.assertEqual(r["contact"] == "True", float(r["rear_overlap_m"]) >= 0.)
      if r["contact"] == "True":
        self.assertEqual((r["person"], r["entry_s"], r["entry_kph"]), (r["contact_id"], r["contact_s"], r["impact_kph"]))
        self.assertEqual(r["rear_reach_s"], "")
      else:
        self.assertLess(float(r["rear_reach_s"]), float(r["entry_s"]))

  def test_offset_cannot_change_detections_or_controls(self):
    prior = {r["policy"]: r for r in read("bound_sensitivity") if
             (r["mode"], r["pose"], r["vary"]) == ("extended", "integrated", "right")}
    for policy, baseline in (("extended", "reference"), ("restore", "restore")):
      shifted, plain = self.cases[85, policy, 7], self.cases[85, policy, 8]
      for field in ("gap_m", "nearest", "contact_id", "contact_s", "impact_kph"):
        self.assertEqual(shifted[field], prior[baseline]["point_" + field])
      self.assertEqual((shifted["dx_m"], shifted["dz_m"]), ("-0.25", "0.1"))
      self.assertEqual((shifted["matches"], shifted["first_match_frame"], shifted["first_receipt_s"]), ("1", "78", "3.1"))
      self.assertEqual((shifted["behind"], shifted["candidate_ticks"], shifted["selected_ticks"]), ("1", "0", "0"))
      self.assertEqual((plain["selected_ticks"], plain["last_selected_s"]), ("7", "2.5"))
      self.assertEqual(shifted["last_any_s"], plain["last_any_s"])
      self.assertEqual(plain["contact_id"], "8")

  def test_unshifted_pair_reproduces_earlier_side_case(self):
    prior = {r["extended"]: r for r in read("crossing_replay") if r["run"] == "111"}
    for policy, arm, last in (("original", "False", "3.95"), ("extended", "True", "4.15")):
      case = self.cases[111, policy, 8]
      for field in ("contact", "contact_id", "contact_s", "impact_kph", "gap_m"):
        self.assertEqual(case[field], prior[arm][field])
      self.assertEqual((case["first_selected_s"], case["last_selected_s"]), ("3.9", last))
      self.assertLess(float(case["last_selected_s"]), float(case["front_reach_s"]))
      self.assertEqual(case["entry_s"], "5.76383")
