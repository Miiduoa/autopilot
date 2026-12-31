"""Synthetic timing and command checks for the gap/reacquisition comparison."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import recovery_gap as gap
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def decisions(mode: str, stationary: bool = False):
  selector = gap.mr.Selection(gap.schedule(mode, 36.))
  log = []
  for i in range(201):
    x = min(i / 10., 2.) if stationary else i / 10.
    candidates = selector.at(i, x)
    line = next((bound for bound in candidates if bound > x), None)
    log.append(gap.mr.Decision(candidates, line, 0., False))
  return log


class TestRecoveryGap(unittest.TestCase):
  def test_missing_receipts_are_not_missing_bounds(self):
    for mode, count, resume, used in (("continuous", 91, None, 181), ("gap6", 85, 1.7, 175),
                                      ("gap15", 76, 2.6, 157), ("lost", 1, None, 8)):
      plan = gap.schedule(mode, 36.)
      self.assertEqual((plan.combine, plan.hold, plan.stopped_hold, plan.recheck), (False, 3, 12, False))
      self.assertEqual(plan.depths[:10], ((),) * 10)
      self.assertEqual(plan.depths[10], (36.,))
      self.assertEqual(sum(bool(row) for row in plan.depths), count)
      events = gap.intervals(decisions(mode), 10.)
      self.assertEqual((events["first_s"], events["used_ticks"], events["resume_s"]), (1., used, resume))
      self.assertEqual(events["release_s"], 1.4 if mode != "continuous" else None)

  def test_stationary_extension_and_exact_cutoff(self):
    held = decisions("gap15", stationary=True)
    self.assertIsNone(gap.intervals(held, 2.2999)["release_s"])
    at = gap.intervals(held, 2.3)
    self.assertEqual((at["release_s"], at["release_kind"], at["resume_s"]), (2.3, "expired", None))
    self.assertEqual(gap.intervals(held, 2.6)["resume_s"], 2.6)
    self.assertIsNone(gap.intervals(decisions("gap6", stationary=True), 10.)["release_s"])
    passed = [gap.mr.Decision((2.,), x, 0., False) for x in (2., None)]
    self.assertEqual(gap.intervals(passed, .05)["release_kind"], "passed")

  def test_only_transmitted_changes_at_or_before_cutoff(self):
    clock = np.arange(21)

    def sample():
      signals = {key: np.zeros(21) for key in ("x", "v_true", "a_true", "a_target", "accel_cmd", "pcm_cmd")}
      signals["acc_sent"] = clock % 3 == 0
      return SimpleNamespace(t=clock / 100., cols=signals)

    original, changed = sample(), sample()
    changed.cols["a_target"][5:] = .2
    changed.cols["pcm_cmd"][[4, 6, 9]] = 1.
    self.assertEqual(gap.changes(changed, original, .059)["pcm_changes"], 0)
    self.assertEqual(gap.changes(changed, original, .06),
                     {"pcm_changes": 1, "first_pcm_change_s": .06, "max_pcm_delta": 1., "target_changes": 1})
    changed.cols["acc_sent"][6] = False
    with self.assertRaises(ValueError):
      gap.check_prefix(changed, original, .08)
    with self.assertRaises(RuntimeError):
      gap.changes(changed, original, .06)


class TestRecoveryGapEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("recovery_gap")
    cls.data = {(int(r["kph"]), r["plant"], r["mode"], int(float(r["duration_s"]))): r for r in cls.rows}

  def test_grid_and_prefix(self):
    groups = tuple(product((36, 54), ("nominal", "slow")))
    expected = {(*k, "none", 0) for k in groups} | {(*k, m, d) for k in groups for m in gap.GAPS for d in (0, 3)}
    self.assertEqual(len(self.rows), 36)
    self.assertEqual(set(self.data), expected)
    for (speed, plant, mode, duration), row in self.data.items():
      base = self.data[speed, plant, "none", 0]
      for field in ("initial_z_m", "receipt_x_m", "capture_range_m", "receipt_kph"):
        self.assertEqual(row[field], base[field])
      self.assertAlmostEqual(float(row["initial_z_m"]) - float(row["receipt_x_m"]), 34., delta=1.1e-5)
      expected_reports = {"continuous": 91, "gap6": 85, "gap15": 76, "lost": 1, "none": 0}
      self.assertEqual(int(row["reports"]), expected_reports[mode])
      self.assertEqual(row["first_s"], "" if mode == "none" else "1.0")
      if mode in ("gap6", "gap15", "lost"):
        self.assertEqual((row["release_s"], row["release_kind"]), ("1.4", "expired"))
        self.assertEqual(row["resume_s"], {"gap6": "1.7", "gap15": "2.6", "lost": ""}[mode])
      self.assertEqual((row["can_invalid_ticks"], row["last_invalid_tick"], row["first_enabled_tick"]), ("1", "0", "51"))
      self.assertTrue(all(row[k] == "0" for k in ("blocked_tx", "safety_invalid", "can_invalid_after_50", "disengagements")))
      if duration == 0:
        self.assertTrue(all(row[k] == "0" for k in ("probe_ticks", "changed_ticks", "target_changes", "pcm_changes")))

  def test_truncated_person_scores_and_empty_controls(self):
    for (speed, plant, mode, _), row in self.data.items():
      original = self.data[speed, plant, mode, 0]
      end = float(row["person_end_s"])
      self.assertEqual(float(row["common_end_s"]), min(end, float(original["person_end_s"])))
      self.assertLessEqual(int(row["common_pcm_changes"]), int(row["pcm_changes"]))
      for key in ("used_ticks", "probe_ticks", "changed_ticks"):
        self.assertLessEqual(int(row["person_" + key]), int(row[key]))
      self.assertLessEqual(int(row["changed_ticks"]), int(row["probe_ticks"]))
      self.assertEqual(bool(row["first_reduction_s"]), int(row["changed_ticks"]) > 0)
      if row["first_pcm_change_s"]:
        self.assertGreaterEqual(float(row["first_pcm_change_s"]), float(row["first_reduction_s"]))
      if row["contact"] == "True":
        self.assertEqual(row["contact_s"], row["person_end_s"])
        self.assertLessEqual(abs(float(row["person_gap_m"])), 1e-5)
      else:
        self.assertFalse(row["contact_s"] or row["impact_kph"])
        self.assertEqual(end, 10.)
        self.assertGreater(float(row["person_gap_m"]), 0.)
      for key in ("stop_s", "restart_s"):
        if row["person_" + key]:
          self.assertLessEqual(float(row["person_" + key]), end)
          self.assertEqual(row["person_" + key], row["empty_" + key])

  def test_published_empty_stops_and_paired_contacts(self):
    # Preserve the measured tradeoffs in the fixed report, not a target for future control.
    deltas = []
    for (speed, plant, mode, duration), row in self.data.items():
      stopped = speed == 36 and mode in ("continuous", "gap6")
      self.assertEqual(row["empty_terminal_stop"], str(stopped))
      self.assertEqual(row["contact"], str(not stopped))
      self.assertEqual(row["empty_restarts"], "0")
      if duration:
        original = self.data[speed, plant, mode, 0]
        self.assertEqual(row["empty_stop_s"], original["empty_stop_s"])
        if stopped:
          self.assertEqual(row["person_gap_m"], original["person_gap_m"])
          self.assertAlmostEqual(float(row["empty_stationary_s"]) + float(row["empty_stop_s"]), 10.)
        else:
          deltas.append(float(row["impact_kph"]) - float(original["impact_kph"]))
    self.assertEqual((len(deltas), sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)), (12, 2, 3))

  def test_candidate_changes_can_end_before_or_after_a_command(self):
    for (speed, _, mode, duration), row in self.data.items():
      if duration and mode == "gap6":
        self.assertEqual(int(row["person_probe_ticks"]), 6)
        self.assertGreater(int(row["person_changed_ticks"]), 0)
        self.assertEqual(row["pcm_changes"], "0")
      if duration and speed == 54 and mode == "continuous":
        self.assertEqual((row["release_kind"], row["probe_ticks"], row["person_probe_ticks"]), ("passed", "60", "0"))
        self.assertGreater(float(row["release_s"]), float(row["contact_s"]))
    row = self.data[54, "slow", "gap15", 3]
    self.assertEqual((row["pcm_changes"], row["common_pcm_changes"]), ("48", "0"))
    self.assertGreater(float(row["first_pcm_change_s"]), float(row["contact_s"]))
