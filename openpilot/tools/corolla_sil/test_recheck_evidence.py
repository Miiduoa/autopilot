"""Paired outcome checks for delayed observations, including counterexamples."""
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.recheck_response import sensitivity
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestRecheckEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.baseline = read("camera_pedestrian")
    cls.recheck = read("moving_recheck")
    cls.response = read("recheck_response")

  def test_unchanged_inputs_and_no_alteration_without_recheck(self):
    self.assertEqual(len(self.recheck), 192)
    active = set()
    for old, new in zip(self.baseline, self.recheck, strict=True):
      for key in ("run", "source", "method", "hold", "seq", "start", "end", "plant", "initial_kph", "set_kph",
                  "can_invalid_ticks", "last_invalid_tick", "first_enabled_tick"):
        self.assertEqual(old[key], new[key])
      count = int(new["recheck_ticks"])
      self.assertEqual(sum(int(new[f"age{k}_ticks"]) for k in (1, 2, 3)), count)
      self.assertEqual(int(new["checked_ticks"]), 1 + math.floor(20 * float(new["end_s"]) + 1e-8))
      for key in ("recheck_s", "receipt_s", "receipt_m", "recheck_m", "first_bound_m"):
        self.assertEqual(bool(new[key]), count > 0)
      if not count:
        self.assertEqual(old, {k: new[k] for k in old})
        continue
      active.add(int(new["run"]))
      self.assertGreater(float(new["receipt_m"]), 35.)
      self.assertTrue(0. < float(new["recheck_m"]) <= 35.)
      self.assertIn(round(float(new["recheck_s"]) - float(new["receipt_s"]), 6), (.1, .2, .3))
      self.assertLessEqual(float(new["recheck_s"]), float(new["end_s"]))
    self.assertEqual(active, {18, 19, 20, 21, 22, 23, 26, 29, 108, 111, 152, 155})
    totals = [sum(int(row[key]) for row in self.recheck) for key in ("checked_ticks", "recheck_ticks", "age1_ticks", "age2_ticks", "age3_ticks")]
    self.assertEqual(totals, [28544, 44, 12, 12, 20])

  def test_outcome_by_delay_and_estimator(self):
    for d, contacts, moving, gps, stops, brakes in ((0, 19, 18, 17, 10, 4), (1, 20, 20, 19, 9, 6), (3, 18, 17, 23, 9, 6)):
      rows = [r for r in self.recheck if r["source"] != "labels" and r["method"] == f"approach_plus_{d}"]
      controls = [r for r in self.recheck if r["method"] == f"control_plus_{d}"]
      self.assertEqual((len(rows), len(controls)), (36, 16))
      self.assertEqual(sum(r["contact"] == "True" for r in rows), contacts)
      self.assertEqual(sum(float(r["impact_kph"] or 0.) > 0. for r in rows), moving)
      self.assertEqual(sum(r["gps_contact"] == "True" for r in rows), gps)
      self.assertEqual(sum(r["terminal_stop"] == "True" for r in rows), stops)
      self.assertEqual(sum(float(r["peak_decel"]) >= 2. for r in controls), brakes)
      self.assertTrue(all(r["contact"] == r["terminal_stop"] == "False" for r in controls))

  def test_crossing_disagreement_and_adverse_contact_changes(self):
    def pair(i, column):
      return self.baseline[i][column], self.recheck[i][column]

    self.assertEqual(pair(18, "impact_kph"), ("8.16508", "8.37028"))
    self.assertEqual(pair(19, "impact_kph"), ("9.11809", "9.24409"))
    self.assertEqual(pair(20, "contact_id"), ("7", "8"))
    self.assertEqual(pair(22, "impact_kph"), ("21.2437", ""))
    self.assertEqual(pair(111, "impact_kph"), ("21.23927", ""))
    self.assertEqual(pair(111, "gps_contact"), ("False", "True"))

  def test_offset_order_and_sign(self):
    gt = np.zeros((1, 9))
    gt[0, 6], gt[0, 8] = 1.4, .35
    self.assertEqual(sensitivity(gt, np.zeros(1)), "11000" + "0" * 20)
    self.assertEqual(sensitivity(gt[:0], np.zeros(1)), "0" * 25)

  def test_repeat_includes_both_arms_for_every_changed_run(self):
    expected = [(r["run"], flag) for r in self.recheck if int(r["recheck_ticks"]) for flag in ("False", "True")]
    self.assertEqual([(r["run"], r["recheck"]) for r in self.response], expected)
    for row in self.response:
      base = (self.recheck if row["recheck"] == "True" else self.baseline)[int(row["run"])]
      for key in ("source", "method", "plant", "wait_s"):
        self.assertEqual(row[key], base[key])
      for prefix in ("", "gps_"):
        mask = row[prefix+"contact_mask"]
        self.assertEqual(len(mask), 25)
        self.assertTrue(set(mask) <= {"0", "1"})
        self.assertEqual(mask[12] == "1", base[prefix+"contact"] == "True")
        self.assertEqual(mask[12] == "1", float(row[prefix+"gap_m"]) == 0.)
        if mask[12] == "1":
          self.assertEqual(row[prefix+"nearest_s"], base[prefix+"contact_s"])
          self.assertEqual(row[prefix+"nearest_kph"], base[prefix+"impact_kph"])
          if not prefix:
            self.assertEqual(row["nearest_id"], base["contact_id"])

  def test_near_misses_and_deceleration_not_equivalent_to_initial_request(self):
    changed = {int(r["run"]): r for r in self.response if r["recheck"] == "True"}
    self.assertEqual([changed[22][k] for k in ("gap_m", "nearest_id", "gps_gap_m", "gps_nearest_id")], ["0.09611", "5", "0.01121", "7"])
    self.assertEqual([changed[111][k] for k in ("gap_m", "gps_gap_m", "gps_nearest_kph")], ["0.14867", "0.0", "9.6576"])
    self.assertEqual([changed[21][k] for k in ("wait_s", "plan_s", "pcm_s", "decel_s")], ["0.5", "0.51", "0.63", "2.41"])

  def test_paired_offsets_are_stress_cases_not_probability_estimates(self):
    for mask, expected in (("contact_mask", (63, 9, 17, 161)), ("gps_contact_mask", (24, 38, 0, 188))):
      pairs = [s + t for a, b in zip(self.response[::2], self.response[1::2], strict=True)
               if a["method"].startswith("approach_") for s, t in zip(a[mask], b[mask], strict=True)]
      self.assertEqual(tuple(pairs.count(v) for v in ("00", "01", "10", "11")), expected)
