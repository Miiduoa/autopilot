"""Verify same-trajectory attribution and all reported missing-line ticks."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import bound_owners as audit
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_trace import Box, Tick
from openpilot.tools.corolla_sil.receipt_trace import tag
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestReplacement(unittest.TestCase):
  def compare(self, depth: float):
    travel = np.arange(61) * .1
    prior = audit.Detection(3, 5, 10., 1., 11, False)
    replacement = audit.Detection(4, -1, depth, None, 12, True)

    def history(*reports: Box):
      boxes: list[list[Box]] = [[] for _ in range(7)]
      for b in reports:
        boxes[b.received].append(b)
      plan = Virtual(tuple(tuple(b.depth for b in row) for row in boxes), False, stopped_hold=12, recheck=True)
      return tag(boxes, plan, travel, audit.shadow(plan, travel), .6)

    return travel, history(prior), history(prior, replacement)

  def test_new_report_is_in_range_but_bound_is_already_behind(self):
    travel, old, new = self.compare(5.)
    row = audit.describe(8, 40, travel, old, new)
    self.assertEqual(row["cause"], "passed_at_receipt")
    self.assertEqual((row["old_capture"], row["new_capture"]), (40, 41))
    self.assertEqual(row["new_owner"], -1)
    self.assertIsNone(row["new_depth_error_m"])
    self.assertAlmostEqual(row["new_receipt_range_m"], 1.)
    self.assertAlmostEqual(row["new_gap_m"], -.8)
    self.assertAlmostEqual(row["old_gap_m"], 4.2)

  def test_crossing_on_second_control_update(self):
    travel, old, new = self.compare(6.)
    self.assertTrue(new[8].chosen)
    with self.assertRaises(ValueError):
      audit.describe(8, 40, travel, old, new)
    row = audit.describe(9, 40, travel, old, new)
    self.assertEqual(row["cause"], "passed_after_receipt")
    self.assertAlmostEqual(row["new_receipt_range_m"], 2.)
    self.assertAlmostEqual(row["new_range_m"], 1.5)
    self.assertAlmostEqual(row["new_gap_m"], -.3)
    # A new, unrelated cause or an ambiguous tie must not be attributed.
    for candidates in ((), new[9].candidates * 2):
      new[9] = Tick(candidates, (), None)
      with self.assertRaises(ValueError):
        audit.describe(9, 40, travel, old, new)

  def test_depth_behind_camera_cannot_displace_prior_row(self):
    travel, old, new = self.compare(4.)
    self.assertEqual(new, old)
    with self.assertRaises(ValueError):
      audit.describe(8, 40, travel, old, new)


class TestOwnersEvidence(unittest.TestCase):
  def test_both_methods_drop_the_same_bound_at_receipt(self):
    rows = read("bound_owners")
    summary = {}
    for arm in ("extended", "confirmed"):
      summary[arm] = {(r["run"], r["tick"]): {k: v for k, v in r.items() if k != "arm"} for r in rows if r["arm"] == arm}
    self.assertEqual(summary["extended"], summary["confirmed"])
    self.assertEqual(set(summary["extended"]), {("25", "78"), ("85", "52"), ("85", "53"), ("88", "52"), ("88", "53")})
    for row in rows:
      self.assertEqual(row["cause"], "passed_at_receipt")
      self.assertEqual(row["old_chosen_before_replace"], "True")
      self.assertEqual((row["old_track"], row["new_track"]), ("22", "52") if row["run"] == "25" else ("3", "7"))
      self.assertGreater(float(row["new_receipt_range_m"]), 0.)
      self.assertLess(float(row["new_receipt_range_m"]), 1.8)
      self.assertLess(float(row["new_depth_error_m"]), 0.)

  def test_all_shadow_missing_and_no_double_count_of_baselines(self):
    rows = read("bound_owners")
    self.assertEqual(len(rows), 10)
    self.assertEqual(len({(r["run"], r["arm"], r["tick"]) for r in rows}), 10)
    for arm, name in (("extended", "crossing_replay"), ("confirmed", "crossing_checked")):
      peers = {r["run"]: r for r in read(name) if r["extended"] == "True" and int(r["shadow_missing"])}
      viewed = [r for r in rows if r["arm"] == arm]
      self.assertEqual(Counter(r["run"] for r in viewed), {k: int(v["shadow_missing"]) for k, v in peers.items()})
      for r in viewed:
        saved = peers[r["run"]]
        for field in ("source", "plant", "seq", "start", "end_s"):
          self.assertEqual(r[field], saved[field])
        self.assertLessEqual(float(r["time_s"]), float(saved["end_s"]))
        self.assertEqual(float(r["time_s"]), int(r["tick"]) / 20.)
        self.assertGreater(float(r["old_gap_m"]), 0.)
        self.assertLessEqual(float(r["new_gap_m"]), 0.)
        self.assertEqual((r["old_owner"], r["new_owner"]), ("5", "8"))
        self.assertEqual((r["old_capture"], r["new_capture"]), ("75", "76") if r["run"] == "25" else ("72", "73"))
        for prefix in ("old", "new"):
          receipt = float(r[f"{prefix}_receipt_s"])
          self.assertEqual(round(receipt * 10), int(r[f"{prefix}_capture"]) - int(r["start"]) + 3)
          self.assertLessEqual(receipt, float(r["time_s"]))
          depth = float(r[f"{prefix}_depth_m"])
          self.assertAlmostEqual(float(r[f"{prefix}_bound_m"]), depth - 1.8)
          self.assertAlmostEqual(float(r[f"{prefix}_range_m"]), depth - float(r["travel_m"]), delta=1.1e-5)
          self.assertAlmostEqual(float(r[f"{prefix}_gap_m"]), float(r[f"{prefix}_range_m"]) - 1.8)
