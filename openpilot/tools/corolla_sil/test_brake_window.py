"""Tests for the fixed-line timing experiment and its recorded controls."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import brake_window as bw
from openpilot.tools.corolla_sil.brake_window_geometry import intervals
from openpilot.tools.corolla_sil.moving_gate import Selection
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestFixed(unittest.TestCase):
  def test_depth_does_not_move_with_the_car(self):
    plan = bw.constant(44., 2)
    self.assertEqual(plan.depths[:2], ((), ()))
    self.assertEqual(plan.depths[2:], ((44.,),) * (bw.COUNT-2))
    gate = Selection(plan)
    travel = [0., 1., 8., 9., 9., 18., 43.]
    rows = [gate.at(i, x) for i, x in enumerate(travel)]
    self.assertEqual(rows[:4], [()]*4)
    self.assertEqual(rows[4:], [(42.2,)]*3)
    self.assertFalse(any(z > travel[-1] for z in rows[-1]))

  def test_invalid_fixed_report(self):
    for z, tick in ((0., 1), (1.8, 1), (np.nan, 0), (np.inf, 3), (44., -1), (44., bw.COUNT), (44., True)):
      with self.assertRaises(ValueError):
        bw.constant(z, tick)

  def test_rear_censoring_and_contact(self):
    moving = np.full(801, 10.)
    stopped = 10. * np.maximum(0., 1. - np.arange(801)/300.)
    prefix = bw.rear(stopped, .739)
    self.assertEqual(prefix["rear_end_s"], .73)
    self.assertEqual(prefix, bw.rear(stopped[:74], .73))
    self.assertIsNone(prefix["rear_contact_s"])
    self.assertGreater(bw.rear(stopped, 8.)["rear_critical_gap_m"], 10.)
    self.assertGreater(bw.rear(stopped, 8.)["rear_closing_kph"], 0.)
    self.assertEqual(bw.rear(moving, 8.)["rear_min_gap_m"], 10.)
    for end in (-.1, 8.1):
      with self.assertRaises(ValueError):
        bw.rear(moving, end)

  def test_first_contact_with_any_person_limits_credit(self):
    t = np.arange(101)/100.
    speed = np.where(t < .5, 1., 0.)
    travel = np.r_[0., np.cumsum((speed[:-1]+speed[1:])*.005)]
    decel = np.where(t < .45, 0., -1.)
    result = SimpleNamespace(t=t, cols={"x": travel, "v_true": speed, "a_true": decel, "a_target": decel,
                                         "enabled": np.ones_like(t), "pcm_cmd": decel, "acc_sent": np.ones_like(t)})
    log = [SimpleNamespace(line=40.) for _ in range(21)]
    gt = np.zeros((2, 11))
    gt[:, [0, 1, 8]] = [[4., 8, 50.], [6., 5, 50.]]
    clean = bw.assess(gt, result, log, 44.)
    self.assertTrue(clean["joint"])
    self.assertEqual(clean["stop_s"], .5)
    self.assertEqual(clean["decel_s"], .45)
    self.assertFalse(bw.assess(gt, result, log, 2.)["terminal_short"])
    gt[0, 8] = 2.
    hit = bw.assess(gt, result, log, 44.)
    self.assertFalse(hit["joint"])
    self.assertEqual((hit["contact_ids"], hit["last_s"], hit["rear_end_s"]), ("8", .4, .4))
    self.assertFalse(any(hit[k] for k in ("stop_s", "terminal_stop", "margin_m", "pcm_s", "decel_s")))


class TestGeometry(unittest.TestCase):
  def test_interior_crossing_cropped_to_width(self):
    first, = intervals(np.array([[2., -2., 20.], [3., 2., 30.]]))
    self.assertAlmostEqual(first["begin_s"], .22)
    self.assertAlmostEqual(first["end_s"], .28)
    self.assertEqual((first["min_m"], first["max_m"]), (22., 28.))
    self.assertFalse(first["left_censored"] or first["right_censored"])

  def test_gaps_isolated_touches_and_invalid_frames(self):
    track = np.array([[0., 0., 20.], [1., 0., 18.], [2., 0., 22.], [4., -1.2, 16.]])
    first, isolated = intervals(track)
    self.assertTrue(first["left_censored"] and first["right_censored"])
    self.assertEqual((first["min_m"], first["max_m"]), (18., 22.))
    self.assertEqual((isolated["begin_s"], isolated["end_s"]), (.4, .4))
    self.assertTrue(isolated["left_censored"] and isolated["right_censored"])
    for bad in (track[:0], track[[0, 0]], track[::-1]):
      with self.assertRaises(ValueError):
        intervals(bad)

  def test_observed_crossings(self):
    rows = read("brake_window_geometry")
    by = {(r["pose"], int(r["person"])): r for r in rows}
    self.assertEqual(len(rows), 10)
    self.assertEqual(set(by), set(product(("integrated", "gps"), (5, 7, 8, 10, 11))))
    for pose in ("integrated", "gps"):
      self.assertLess(float(by[pose, 5]["end_s"]), float(by[pose, 8]["begin_s"]))
      self.assertLess(float(by[pose, 8]["max_m"]), float(by[pose, 5]["min_m"]))
    for prior in read("factor_deadline"):
      if prior["run"] == "111" and prior["lag_ms"] == "0.0":
        ref = by[prior["pose"], int(prior["person"])]
        self.assertEqual((ref["begin_s"], ref["begin_z_m"]), (prior["entry_s"], prior["entry_z_m"]))


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("brake_window")
    cls.by = {(r["plant"], r["mode"], r["pose"], float(r["receipt_s"] or "-1")): r for r in rows}
    assert len(rows) == len(cls.by) == 132

  def test_matrix_and_gate(self):
    arms = [("recorded", 3.9), ("empty", -1.)] + [("fixed", t/10.) for t in range(9, 40)]
    self.assertEqual(set(self.by), {(p, a, label, t) for p, label in product(bw.RUNS, ("integrated", "gps")) for a, t in arms})
    for (plant, mode, _, onset), row in self.by.items():
      self.assertEqual(int(row["run"]), bw.RUNS[plant])
      self.assertEqual((row["seq"], row["start"], row["end"]), ("15", "30", "165"))
      self.assertEqual((row["initial_kph"], row["z_m"], row["line_m"]), ("38.42756", "44.0306", "42.2306"))
      if mode == "empty":
        self.assertFalse(row["first_s"] or row["range_m"])
      else:
        self.assertEqual(float(row["first_s"]), onset)
        self.assertTrue(0. < float(row["range_m"]) <= 35.)
    for plant in bw.RUNS:
      series = [float(self.by[plant, "fixed", "integrated", t/10.]["range_m"]) for t in bw.ONSET]
      self.assertTrue(np.all(np.diff(series) < 0.))

  def test_recorded_and_late_controls(self):
    edge = {int(r["run"]): r for r in read("edge_replay")}
    for plant, pose in product(bw.RUNS, ("integrated", "gps")):
      source = edge[bw.RUNS[plant]]
      original = self.by[plant, "recorded", pose, 3.9]
      late = self.by[plant, "fixed", pose, 3.9]
      for field in ("contact_s", "impact_kph"):
        self.assertEqual(original[field], source[("gps_" if pose == "gps" else "") + field])
      self.assertEqual((original["contact_ids"], original["contact_type"]), ("5", "front"))
      self.assertEqual(late["range_m"], original["range_m"])
      if pose == "integrated":
        self.assertEqual(original["rear_min_gap_m"], source["rear_edge_min_gap_m"])

  def test_raw_detection_is_not_the_frozen_warning(self):
    detections = [r for r in read("focus_match") if r["source"] == "square"]
    first = next(r for r in detections if r["raw_score"])
    tracked = next(r for r in detections if r["track"])
    self.assertEqual((first["frame"], first["raw_score"], first["alert"]), ("48", "0.28593", "False"))
    self.assertEqual((tracked["frame"], tracked["alert"]), ("64", "True"))
    prior, = [r for r in read("focus_trace") if r["run"] == "77" and r["mode"] == "prior"]
    self.assertEqual((prior["first_frame"], prior["first_source"]), (tracked["frame"], "square"))
    fixed = self.by["slow", "fixed", "integrated", 3.9]
    self.assertEqual((fixed["line_m"], fixed["first_s"]), (prior["target_m"], prior["first_receipt_5_s"]))

  def test_distinct_endpoints(self):
    for row in self.by.values():
      end = float(row["end_s"])
      self.assertTrue(0. <= end - float(row["rear_end_s"]) < .010001)
      for t in ("last_s", "plan_s", "pcm_s", "decel_s", "passed_s", "stop_s", "rear_contact_s"):
        if row[t]:
          self.assertLessEqual(float(row[t]), end)
      self.assertEqual(bool(row["margin_m"]), row["terminal_stop"] == "True")
      self.assertEqual(row["contact"] == "True", bool(row["contact_ids"]))
      self.assertEqual(bool(row["contact_ids"]), row["terminal_stop"] == "")
      self.assertEqual(row["terminal_short"] == "True", float(row["margin_m"] or "0") > 0.)
      self.assertEqual(row["joint"] == "True", row["terminal_short"] == "True" and not row["rear_contact_s"])
      for prefix in ("rear", "one", "fast"):
        self.assertEqual(bool(row[prefix+"_contact_s"]), bool(row[prefix+"_closing_kph"]))
        self.assertEqual(bool(row[prefix+"_contact_s"]), float(row[prefix+"_critical_gap_m"]) >= 10.)

  def test_stop_then_different_people_and_clear_pass(self):
    # The middle clear band is not a second opportunity to stop.
    for plant, pose, last_stop, last_eight, seven, first_five in (
      ("nominal", "integrated", 15, 20, None, 23), ("nominal", "gps", 16, 21, None, 27),
      ("slow", "integrated", 12, 17, 18, 20), ("slow", "gps", 12, 18, 19, 25)):
      for tick in bw.ONSET:
        r = self.by[plant, "fixed", pose, tick/10.]
        person = "" if tick <= last_stop else "8" if tick <= last_eight else "7" if tick == seven else "5" if tick >= first_five else ""
        self.assertEqual(r["contact_ids"], person)
        self.assertEqual(r["terminal_short"] == "True", tick <= last_stop)
        if tick <= last_stop:
          self.assertLess(float(r["rear_contact_s"]), float(r["stop_s"]))
        if not person and tick > last_stop:
          self.assertFalse(r["stop_s"])
        self.assertEqual(r["joint"], "False")

  def test_late_deceleration_and_contact_at_rest(self):
    for plant, pose in product(bw.RUNS, ("integrated", "gps")):
      early = self.by[plant, "fixed", pose, 2.7]
      capture = self.by[plant, "fixed", pose, 3.4]
      recorded = self.by[plant, "recorded", pose, 3.9]
      for row in (early, capture, recorded):
        self.assertEqual((row["contact_ids"], row["contact_type"]), ("5", "front"))
        self.assertLessEqual(float(row["receipt_s"]), float(row["plan_s"]))
        self.assertLess(float(row["plan_s"]), float(row["pcm_s"]))
        self.assertGreaterEqual(float(row["min_pcm"]), -3.5)
        if row["decel_s"]:
          self.assertLess(float(row["pcm_s"]), float(row["decel_s"]))
      self.assertLess(float(early["impact_kph"]), float(capture["impact_kph"]))
      self.assertLess(float(capture["impact_kph"]), float(recorded["impact_kph"]))
    at_rest = self.by["slow", "fixed", "gps", 1.3]
    self.assertLess(float(at_rest["stop_s"]), float(at_rest["contact_s"]))
    self.assertEqual(float(at_rest["impact_kph"]), 0.)

  def test_follower_counts_once_per_stopped_trajectory(self):
    pairs = [(self.by[plant, "fixed", "integrated", tick/10.], self.by[plant, "fixed", "gps", tick/10.])
             for plant, tick in product(bw.RUNS, bw.ONSET)]
    clean = [(a, b) for a, b in pairs if a["terminal_short"] == b["terminal_short"] == "True"]
    self.assertEqual(len(clean), 11)
    for a, b in clean:
      for key in ("stop_s", "stop_front_m", "rear_contact_s", "one_contact_s", "fast_contact_s", "margin_m"):
        self.assertEqual(a[key], b[key])
      self.assertTrue(a["rear_contact_s"] and a["one_contact_s"])
      self.assertFalse(a["fast_contact_s"])
      self.assertLess(float(a["gap_m"]), float(a["margin_m"]))
