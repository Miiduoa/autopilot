"""Boundary, retention, paired scoring and published synthetic SIL checks."""
from itertools import product
import unittest
from unittest.mock import Mock

import numpy as np

from openpilot.tools.corolla_sil import recheck_control as rc
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def empty_trace() -> rc.Trace:
  result = Mock(spec=rc.Result)
  result.t = np.arange(601) / 100.
  result.cols = {"x": 10. * result.t, "v_true": np.full(601, 10.), "a_true": np.zeros(601)}
  return rc.Trace("constant", {}, result, [rc.replay.Decision((), None, 0., False)] * 121)


class TestRecheckControl(unittest.TestCase):
  def test_single_receipt_and_expiry(self):
    for distance, age in ((34.9, 0), (35., 0), (35.01, 1), (36.25, 2), (37.25, 3), (38.5, None)):
      z = 10. + distance
      candidate = rc.plan("recheck", z)
      self.assertEqual([(i, row) for i, row in enumerate(candidate.depths) if row], [(10, (z,))])
      selector = rc.Selection(candidate)
      ticks = [i for i in range(121) if selector.at(i, i / 2.)]
      self.assertEqual(ticks, [] if age is None else list(range(20 + age * 2, 28)))
    for method, depth in (("bad", 36.), ("receipt", float("nan")), ("none", 0.)):
      with self.assertRaises(ValueError):
        rc.plan(method, depth)

  def test_no_candidate_reuse_after_divergence(self):
    trace = empty_trace()
    self.assertTrue(rc.identical(rc.plan("receipt", 45.01), trace))
    self.assertFalse(rc.identical(rc.plan("receipt", 45.), trace))
    self.assertFalse(rc.identical(rc.plan("recheck", 45.01), trace))
    self.assertTrue(rc.identical(rc.plan("recheck", 48.01), trace))
    trace.decisions.pop()
    with self.assertRaises(ValueError):
      rc.identical(rc.plan("none", 45.), trace)

  def test_contact_labels_do_not_change_the_trajectory(self):
    trace = empty_trace()
    original = trace.result.cols["x"].copy()
    # Lateral center X=0 and absolute depth 45.01. Bumper + half the person's length is 1.80 m.
    hit = rc.score(rc.standing(45.01), trace.result, -rc.BUMPER)
    self.assertAlmostEqual(hit["contact_s"], 4.321)
    self.assertAlmostEqual(hit["impact_kph"], 36.)
    self.assertFalse(rc.score(np.empty((0, 11)), trace.result, -rc.BUMPER)["contact"])
    np.testing.assert_array_equal(trace.result.cols["x"], original)


class TestRecheckControlEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("recheck_control")
    cls.cases = {(int(r["initial_kph"]), r["plant"], float(r["range_m"]), r["method"]): r for r in cls.rows}

  def test_grid_prefix_and_startup(self):
    self.assertEqual(len(self.rows), len(self.cases))
    self.assertEqual(set(self.cases), set(product((36, 54), ("nominal", "slow"), rc.RANGES, ("none", "receipt", "recheck"))))
    for (speed, plant, distance, _), r in self.cases.items():
      baseline = self.cases[speed, plant, distance, "none"]
      for field in ("receipt_x_m", "receipt_kph", "initial_z_m", "capture_range_m"):
        self.assertEqual(r[field], baseline[field])
      self.assertAlmostEqual(float(r["initial_z_m"]) - float(r["receipt_x_m"]), distance, delta=1.1e-5)
      self.assertGreater(float(r["capture_range_m"]), distance)
      self.assertEqual((float(r["capture_s"]), float(r["receipt_s"]), float(r["empty_end_s"])), (.8, 1., 6.))
      self.assertLess(int(r["last_invalid_tick"]), int(r["first_enabled_tick"]))
      self.assertLess(int(r["first_enabled_tick"]), 80)
      for field in ("blocked_tx", "safety_invalid", "can_invalid_after_50", "disengagements"):
        self.assertEqual(r[field], "0")

  def test_waiting_ticks_and_reused_cases(self):
    runs: dict[str, tuple] = {}
    for (speed, plant, distance, method), r in self.cases.items():
      ticks = int(r["active_ticks"])
      if method == "none" or (distance > 35. and method == "receipt"):
        self.assertEqual(ticks, 0)
      elif distance <= 35.:
        self.assertEqual(ticks, 8)
      else:
        self.assertIn(ticks, (0, 2, 4, 6))
      if ticks:
        self.assertAlmostEqual(float(r["first_s"]), 1.4 - ticks / 20.)
        self.assertEqual(float(r["last_s"]), 1.35)
        self.assertAlmostEqual(float(r["bound_m"]), float(r["initial_z_m"]) - 1.80, delta=1.1e-5)
      else:
        self.assertEqual(r["run"], self.cases[speed, plant, distance, "none"]["run"])
        self.assertFalse(r["first_s"] or r["last_s"] or r["bound_m"])
        for field in ("extra_decel", "max_speed_loss_kph", "less_travel_m"):
          self.assertEqual(float(r[field]), 0.)
      shared = (speed, plant, ticks, r["bound_m"], r["max_speed_loss_kph"], r["empty_peak_decel"])
      self.assertEqual(runs.setdefault(r["run"], shared), shared)
      self.assertEqual(r["person_contact"], str(bool(r["contact_s"])))
      if r["contact_s"]:
        self.assertEqual(r["contact_s"], r["person_end_s"])
        self.assertLessEqual(abs(float(r["person_final_gap_m"])), 1e-5)
        self.assertGreater(float(r["contact_s"]), 1.35)
    self.assertEqual(len(runs), len(set(runs.values())))

  def test_published_tradeoff_on_the_same_depth(self):
    # Audit the recorded counterexamples only. No prescribed impact speed is
    # imposed on a live planner or on a future simulation.
    self.assertEqual(len({r["run"] for r in self.rows}), 26)
    self.assertTrue(all((r["can_invalid_ticks"], r["last_invalid_tick"], r["first_enabled_tick"]) == ("1", "0", "51") for r in self.rows))
    changed = []
    for (speed, plant, distance, method), row in self.cases.items():
      if method != "recheck":
        continue
      original = self.cases[speed, plant, distance, "receipt"]
      if row["run"] == original["run"]:
        continue
      self.assertGreater(distance, 35.)
      self.assertEqual(original["active_ticks"], "0")
      self.assertGreater(float(row["extra_decel"]), 0.)
      self.assertGreater(float(row["max_speed_loss_kph"]), 0.)
      self.assertEqual((row["person_contact"], original["person_contact"]), ("True", "True"))
      changed.append(float(row["impact_kph"]) - float(original["impact_kph"]))
    self.assertEqual((len(changed), sum(x > 0 for x in changed), sum(x < 0 for x in changed)), (14, 6, 8))
    worst = self.cases[54, "nominal", 38.50, "recheck"]
    baseline = self.cases[54, "nominal", 38.50, "none"]
    self.assertEqual(worst["active_ticks"], "2")
    self.assertAlmostEqual(float(worst["impact_kph"]) - float(baseline["impact_kph"]), max(changed))
    self.assertLess(float(worst["contact_s"]), float(baseline["contact_s"]))
    self.assertLess(float(worst["less_travel_m"]), 0.)
