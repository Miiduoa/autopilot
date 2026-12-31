"""Regression checks for the uninterrupted rear-driver study and evidence."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import crossing_tail_driver as driver, crossing_tail_follow as follow
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestFollowing(unittest.TestCase):
  def test_candidate(self):
    gate = follow.Ideal(None, "margin", 5)
    with patch.object(follow.sil.Live, "at", return_value=(18.,)):
      self.assertEqual(gate.at(0, 17.999), (18.,))
      self.assertEqual(gate.at(0, 18.), (18., 23.4))
    with patch.object(follow.sil.Live, "at", return_value=()):
      self.assertEqual(gate.at(0, 18.), ())

  def test_causal_speed_and_spacing(self):
    speed = np.r_[np.full(50, 5.), np.zeros(200), np.full(200, 6.)]
    for method in driver.DRIVERS:
      for initial in driver.GAPS:
        rear = driver.follow(speed, method, .5, 2.5, initial)
        np.testing.assert_array_equal(rear[:100], np.full(100, 5.))
        self.assertAlmostEqual(rear[100], 4.975)
        self.assertTrue(np.all(rear >= 0.))
        self.assertLessEqual(np.max(np.diff(rear)), .015+1e-9)
        self.assertGreaterEqual(np.min(np.diff(rear)), -.025-1e-9)
        np.testing.assert_array_equal(rear[:300], driver.follow(speed[:300], method, .5, 2.5, initial))
    with self.assertRaises(ValueError):
      driver.follow(speed, "spacing", .5, 0., 6.)

  def test_partial_endpoint(self):
    front = np.ones(4)
    rear = np.full(4, 3.)
    gap = .032+driver.distance(front)-driver.distance(rear)
    clear = driver.segment(front, rear, gap, 1, .015)
    self.assertAlmostEqual(clear[0], .002)
    self.assertAlmostEqual(clear[1], .015)
    self.assertIsNone(clear[2])
    for end in (.016, .017, .030):
      hit = driver.segment(front, rear, gap, 0, end)
      np.testing.assert_allclose(hit, (0., .016, 7.2), atol=1e-11, rtol=0.)
    with self.assertRaises(ValueError):
      driver.segment(front, rear, gap, 2, .030)

  def test_extremum(self):
    lead = np.array([0., 2.])
    rear = np.ones(2)
    near = driver.segment(lead, rear, np.full(2, .0045), 0, .008)
    np.testing.assert_allclose(near[:2], (.002, .005), atol=1e-10)
    self.assertIsNone(near[2])
    hit = driver.segment(lead, rear, np.full(2, .0021), 0, .008)
    np.testing.assert_allclose(hit, (0., .003, 1.44), atol=1e-10)


class TestFollowingEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.front = read("crossing_tail_follow_front")
    cls.rows = read("crossing_tail_follow")
    cls.pairs = {(r["driver"], float(r["lag_s"]), float(r["cap_mps2"]), float(r["initial_m"])): r for r in cls.rows}

  def test_arrivals(self):
    self.assertEqual(len(self.front), 4)
    for old in read("crossing_corridor_finish"):
      a, b = [r for r in self.front if r["mode"] == old["mode"]]
      self.assertEqual((a["arm"], b["arm"]), ("original", "add"))
      self.assertEqual({k: a[k] for k in old}, old)
      for k in ("release_s", "front_s", "last_line_s", "first_stop_s", "first_move_s"):
        self.assertEqual(a[k], b[k])
      self.assertEqual([b[k] for k in ("add_s", "stop_s", "stop_m", "restart_s", "contact_s", "stopped", "end_s")],
                       ["15.7", "16.74", "18.6544", "", "", "True", "25.0"])
      for r in (a, b):
        self.assertEqual([r[k] for k in ("blocked", "invalid", "rx_invalid")], ["0"]*3)

  def test_complete_and_censored(self):
    self.assertEqual(set(self.pairs), set(driver.grid()))
    self.assertEqual(len(self.rows), len(self.pairs))
    for r in self.rows:
      before = r["event"] == "early"
      self.assertEqual(bool(r["pre_kph"]), before)
      self.assertEqual(bool(r["add_gap_m"]), not before)
      self.assertLessEqual(float(r["pre_time_s"]), 15.7)
      for key, end in (("base", 20.39646), ("add", 20.39646), ("extended", 25.)):
        if before:
          self.assertTrue(all(not r[key+"_"+k] for k in ("time_s", "min_m", "kph")))
          continue
        self.assertLessEqual(15.7, float(r[key+"_time_s"]))
        self.assertLessEqual(float(r[key+"_time_s"]), end)
        self.assertEqual(bool(r[key+"_kph"]), float(r[key+"_min_m"]) == 0.)
      if before:
        continue
      self.assertEqual(bool(r["base_kph"]), r["event"] in {"original", "both"})
      self.assertEqual(bool(r["add_kph"]), r["event"] in {"add", "both"})
      if r["add_kph"]:
        for field in ("min_m", "time_s", "kph"):
          self.assertEqual(r["add_"+field], r["extended_"+field])
      self.assertLessEqual(float(r["extended_min_m"]), float(r["add_min_m"]))

  def test_effects(self):
    counts = {"speed": {"early": 33, "neither": 92, "original": 1, "add": 2},
              "spacing": {"early": 31, "neither": 92, "both": 1, "add": 4}}
    for method in driver.DRIVERS:
      rows = [r for r in self.rows if r["driver"] == method]
      self.assertEqual(Counter(r["event"] for r in rows), counts[method])
      for row in rows:
        self.assertEqual(row["add_kph"], row["extended_kph"])
        if row["event"] == "add":
          self.assertGreaterEqual(float(row["lag_s"]), 1.5)
          self.assertEqual(float(row["cap_mps2"]), 1.)
        if row["event"] == "early":
          self.assertLess(float(row["pre_time_s"]), 13.33)
      case = self.pairs[method, 2., 1., 16.]
      self.assertEqual(case["event"], "add")
      self.assertLess(float(case["move_gap_m"]), .51)
      self.assertGreater(float(case["add_gap_m"]), 3.2)
      self.assertEqual(self.pairs[method, 2., 2.5, 16.]["event"], "neither")
    self.assertEqual(self.pairs["speed", .5, 1.5, 3.]["event"], "original")
    self.assertEqual(self.pairs["spacing", .5, 1.5, 3.]["event"], "neither")
