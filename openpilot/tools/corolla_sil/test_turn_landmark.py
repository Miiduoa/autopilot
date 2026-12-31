"""Synthetic landmark packet clock, policy boundaries and paired branch-choice evidence."""
from collections import Counter
import csv
from itertools import product
from math import pi
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_landmark as tl
from openpilot.tools.corolla_sil.turn_fault import Pose
from openpilot.tools.corolla_sil.turn_reroute import Trip


class TestLandmark(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)
    self.trip = Trip("left", 108., 3.)

  def test_distinct_packets_and_elapsed_distance(self):
    sensor = tl.Landmarks(3)
    sensor.queue.extend((tl.Reading(0, 0., (13.,)), tl.Reading(2, .8, (12.2,)), tl.Reading(4, 1.6, ())))
    for tick in range(5):
      self.assertEqual(sensor.receive(tick, .4 * tick), ())
    self.assertEqual(sensor.receive(5, 2.), (11.,))
    self.assertAlmostEqual(sensor.receive(6, 2.4)[0], 10.6)
    self.assertEqual(sensor.receive(7, 2.8), ())
    sensor.queue.extend((tl.Reading(6, 2.4, (10.6,)), tl.Reading(10, 4., (9.,))))
    self.assertEqual(sensor.receive(13, 5.2), ())  # missing capture 8

  def test_late_packets_and_no_future(self):
    queue = tl.Landmarks(13)
    queue.queue.extend((tl.Reading(0, 0., (15.,)), tl.Reading(2, .6, (14.4,)), tl.Reading(4, 1.2, (2.,))))
    self.assertEqual(queue.receive(14, 4.2), ())
    self.assertEqual(queue.receive(15, 4.5), (10.5,))
    self.assertEqual(queue.receive(17, 5.1), ())
    queue.received.clear()
    queue.received.extend((tl.Reading(6, 1.8, (13.2,)), tl.Reading(8, 2.4, (12.6,))))
    self.assertEqual(queue.receive(24, 7.2), ())

  def test_sensor_geometry_without_road_identity(self):
    state = Pose(97., 0., 0.)
    self.assertEqual(tl.observe(self.trip, state, 0, 37., "normal").ranges, (11.,))
    self.assertEqual(tl.observe(self.trip, state, 0, 37., "gap").ranges, ())
    self.assertEqual(tl.observe(self.trip, state, 0, 37., "blind").ranges, ())
    self.assertEqual(tl.observe(self.trip, Pose(104., 0., 0.), 0, 44., "ghost").ranges, (4., 12.))
    self.assertEqual(tl.observe(self.trip, Pose(81., 0., 0.), 0, 21., "normal").ranges, (11.,))
    for sign in (-1, 1):
      turn = Pose(108., 25. * sign, pi * sign / 2.)
      self.assertEqual(tl.observe(self.trip, turn, 0, 0., "normal").ranges, (11.,))
    with self.assertRaises(ValueError):
      tl.observe(self.trip, state, 1, 37., "normal")

  def test_policy_limits(self):
    self.assertEqual(tl.decision("nav", 9., (20.,), 0, 3.), ("turn", None))
    self.assertEqual(tl.decision("verify", 9., (12.,), 0, 3.)[0], "turn")
    self.assertEqual(tl.decision("verify", 9., (12.01,), 0, 3.)[0], "handoff")
    self.assertEqual(tl.decision("local", 14., (9.,), 0, 3.)[0], "turn")
    self.assertEqual(tl.decision("local", 14.01, (9.,), 0, 3.)[0], "go")
    self.assertEqual(tl.decision("local", 6., (), 5, 3.)[0], "wait")
    self.assertEqual(tl.decision("local", 6., (), 6, 3.)[0], "handoff")
    self.assertEqual(tl.decision("reserve", 11., (), 0, 4.)[0], "handoff")
    self.assertEqual(tl.decision("reserve", 11., (), 0, 3.)[0], "go")
    self.assertEqual(tl.decision("reserve", 18., (10.,), 0, 4.)[0], "handoff")
    self.assertEqual(tl.decision("reserve", 26., (10.,), 0, 4.)[0], "go")

  def test_independent_physical_windows(self):
    for s, expected in ((79.99, None), (80., 92.), (86., 92.), (86.01, None), (96., 108.), (102., 108.), (102.01, None)):
      self.assertEqual(tl.branch(s, (92., 108.)), expected)
    self.assertAlmostEqual(tl.stop_distance(3.), 3.45)
    self.assertAlmostEqual(tl.stop_distance(4.), 5.6)

  def test_closed_loop_recovery_and_hidden_failure(self):
    old = tl.run(self.trip, "map", "normal", "nav")
    new = tl.run(self.trip, "map", "normal", "local")
    self.assertEqual((old["outcome"], new["outcome"]), ("no_opening", "arrived"))
    self.assertAlmostEqual(new["first_s"], 13.)
    self.assertAlmostEqual(new["map_m"], 13.)
    self.assertAlmostEqual(new["local_m"], 8.8)
    self.assertEqual((new["turn1"], new["turn2"]), ("left", "right"))
    for arm in tl.ARMS:
      self.assertEqual(tl.run(self.trip, "earlier", "normal", arm)["outcome"], "spur")
    correlated = tl.run(self.trip, "common", "normal", "local")
    self.assertTrue(correlated["early"])
    self.assertGreater(correlated["visit_gap_m"], 5.)
    self.assertLess(correlated["goal_m"], 5.)

  def test_anonymous_false_positive_and_wait(self):
    late = tl.run(self.trip, "later", "normal", "local")
    self.assertEqual(late["outcome"], "handoff")
    self.assertLess(late["stop_margin_m"], 0.)
    self.assertEqual(tl.run(self.trip, "later", "ghost", "local")["outcome"], "no_opening")
    delayed = tl.run(self.trip, "clean", "gap", "local")
    self.assertGreater(delayed["wait_ticks"], 0)
    self.assertEqual(delayed["outcome"], "arrived")
    self.assertEqual(tl.run(self.trip, "clean", "blind", "verify")["outcome"], "handoff")
    with self.assertRaises(ValueError):
      tl.run(self.trip, "clean", "unseen", "local")


class TestLandmarkEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/turn_landmark.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))

  def test_paired_grid_and_scoring(self):
    self.assertEqual(len(self.rows), 960)
    grid = product(("left", "right"), (108., 132.), (3., 4.), tl.OFFSETS, tl.SENSORS, tl.ARMS)
    nav = {}
    for r, condition in zip(self.rows, grid, strict=True):
      self.assertEqual((r["side"], float(r["x_m"]), float(r["speed"]), r["offset"], r["sensor"], r["arm"]), condition)
      arrived = float(r["goal_m"]) <= 5.
      self.assertEqual(arrived, r["outcome"] == "arrived")
      self.assertEqual(r["visited"], str(bool(r["visit_gap_m"])))
      self.assertEqual(r["early"], str(bool(r["visit_gap_m"]) and float(r["visit_gap_m"]) > 5.))
      if r["outcome"] == "handoff":
        self.assertLessEqual(float(r["next_margin_m"]), float(r["stop_margin_m"]))
        self.assertFalse(arrived)
      else:
        self.assertEqual((r["next_margin_m"], r["stop_margin_m"]), ("", ""))
      if r["arm"] == "nav":
        # Changing the sensor must not affect the navigation-only reference.
        key = condition[:4]
        record = {k: value for k, value in r.items() if k != "sensor"}
        self.assertEqual(nav.setdefault(key, record), record)
      if r["outcome"] == "spur":
        self.assertTrue(22. <= float(r["true_lead_m"]) <= 28.)
        self.assertEqual(r["offset"], "earlier")
      if r["outcome"] == "arrived":
        self.assertTrue(6. <= float(r["true_lead_m"]) <= 12.)
        self.assertEqual(r["turn1"], r["side"])
        self.assertNotEqual(r["turn2"], r["turn1"])

  def test_rejections_and_stopping_room(self):
    for arm, expected in (
      ("nav", (80, 120, 40, 0, 0, 0, 0, 40)),
      ("verify", (40, 8, 20, 172, 108, 0, 40, 20)),
      ("local", (112, 8, 32, 88, 76, 48, 16, 48)),
      ("reserve", (68, 0, 20, 152, 36, 28, 40, 28)),
    ):
      subset = [r for r in self.rows if r["arm"] == arm]
      outcomes = Counter(r["outcome"] for r in subset)
      transitions = Counter((b["outcome"], a["outcome"]) for b, a in zip(self.rows[::4], subset, strict=True))
      late = sum(bool(r["next_margin_m"]) and float(r["next_margin_m"]) < 0. for r in subset)
      actual = (outcomes["arrived"], outcomes["no_opening"], outcomes["spur"], outcomes["handoff"], late,
                transitions["no_opening", "arrived"], transitions["arrived", "handoff"], sum(r["early"] == "True" for r in subset))
      self.assertEqual(actual, expected)

  def test_faults_are_not_interchangeable(self):
    counts = Counter((r["offset"], r["arm"]) for r in self.rows if r["outcome"] == "arrived")
    for offset, expected in zip(tl.OFFSETS, ((40, 20, 32, 20), (0, 0, 32, 20), (0, 0, 16, 8), (40, 20, 32, 20),
                                            (0, 0, 0, 0), (0, 0, 0, 0)), strict=True):
      self.assertEqual(tuple(counts[offset, a] for a in tl.ARMS), expected)
    for r in self.rows:
      if r["sensor"] == "blind" and r["arm"] != "nav":
        self.assertEqual(r["outcome"], "handoff")
      if r["offset"] == "common" and r["outcome"] == "arrived":
        self.assertEqual(r["early"], "True")
    waiting = [r for r in self.rows if int(r["wait_ticks"])]
    self.assertEqual({r["arm"] for r in waiting}, {"local"})
    self.assertEqual((len(waiting), sum(r["outcome"] == "arrived" for r in waiting)), (140, 40))
