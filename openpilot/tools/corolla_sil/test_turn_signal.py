"""Causal lamp matching, stop/entry timing and paired simulated signal results."""
from collections import Counter
import csv
from itertools import product
from math import sqrt
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_signal as ts
from openpilot.tools.corolla_sil.turn_reroute import Trip


class TestArrows(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)
    self.trip = Trip("left", 108., 3.)

  def test_yellow_not_modeled_instant_transition(self):
    self.assertFalse(ts.green("release", 0, 11.999, 10.))
    self.assertTrue(ts.green("release", 0, 12., 10.))
    for name, offset in ts.CLOSURES.items():
      change = 10. + offset
      self.assertTrue(ts.green(name, 0, change - .001, 10.))
      self.assertFalse(ts.green(name, 0, change, 10.))
      for lamp in (-1, 1):
        self.assertFalse(ts.green(name, lamp, change - .001, 10.))
        self.assertTrue(ts.green(name, lamp, change, 10.))
    with self.assertRaises(ValueError):
      ts.green("go", 2, 1., 10.)

  def test_observation_has_no_truth_identifier(self):
    # A true green and a false green with swapped range assignments can produce identical packets.
    clean, correct = ts.observe("go", self.trip, 10, 39.)
    swapped, wrong = ts.observe("swap", self.trip, 10, 39.)
    self.assertEqual(clean, swapped)
    self.assertEqual((correct, wrong), ((0, 1), (1, 0)))
    self.assertEqual(ts.observe("missing", self.trip, 10, 39.)[1], (1,))
    self.assertEqual(ts.observe("block", self.trip, 10, 10.)[1], (-1,))
    with self.assertRaises(ValueError):
      ts.observe("go", self.trip, 11, 0.)

  def test_delayed_gate_no_second_use_of_same_green(self):
    gate = ts.Gate(False, 3)
    gate.queue.extend(ts.Packet(t, ((20., t < 4),)) for t in range(0, 8, 2))
    for tick in range(5):
      gate.receive(tick)
      self.assertIsNone(ts.permission(tick, tuple(gate.seen), 20., False))
    gate.receive(5)
    self.assertEqual(ts.permission(5, tuple(gate.seen), 20., False), (0, 0))
    gate.receive(7)
    self.assertIsNone(ts.permission(7, tuple(gate.seen), 20., False))
    p, q = ts.Packet(4, ((20., True),)), ts.Packet(6, ((20., True),))
    for pair, tick in (((p, p), 5), ((p, q), 5), ((p, q), 12), ((p, ts.Packet(8, q.lamps)), 9)):
      self.assertIsNone(ts.permission(tick, pair, 20., False))
    self.assertEqual(ts.permission(11, (p, q), 22., False), (0, 0))
    self.assertIsNone(ts.permission(11, (p, q), 22.01, False))

  def test_adjacent_lamp_and_ambiguity(self):
    pair = tuple(ts.Packet(t, ((48., False), (60., True))) for t in (0, 2))
    self.assertEqual(ts.permission(5, pair, 56., True), (1, 1))
    self.assertIsNone(ts.permission(5, pair, 56., False))
    self.assertIsNone(ts.permission(5, pair, 48., False))
    self.assertIsNone(ts.permission(5, pair, 54., True))  # equidistant
    overlap = tuple(ts.Packet(t, ((48., True), (49., True))) for t in (0, 2))
    self.assertIsNone(ts.permission(5, overlap, 48., False))
    shift = ts.Packet(0, ((48., True),)), ts.Packet(2, ((49.01, True),))
    self.assertIsNone(ts.permission(5, shift, 48., False))

  def test_full_stop_before_two_new_captures(self):
    gate = ts.Gate(False, 3)
    self.assertEqual(gate.act(1, 3., 20.), "brake")
    gate.queue.extend(ts.Packet(t, ((20., True),)) for t in range(2, 16, 2))
    for tick in range(2, 15):
      gate.receive(tick)
      self.assertEqual(gate.act(tick, 1. if tick < 10 else 0., 45.), "brake")
    gate.receive(15)
    self.assertEqual(gate.act(15, 0., 45.), "go")
    self.assertEqual((gate.station, gate.stop, gate.allow), (20., 10, 15))
    expired = ts.Gate(False, 3)
    self.assertEqual(expired.act(1, 4., 30.), "brake")
    self.assertEqual(expired.act(30, 0., 30.), "brake")
    self.assertEqual(expired.act(89, 0., 30.), "brake")
    self.assertEqual(expired.act(90, 0., 30.), "handoff")

  def test_analytic_braking_and_first_passage(self):
    for speed, expected in ((2., 1.8), (3., 3.45), (4., 5.6)):
      car = ts.Motion(speed)
      for _ in range(4):
        car.advance(0.)
        self.assertEqual(car.speed, speed)
      for _ in range(int(5. * speed)):
        car.advance(0.)
      self.assertEqual(car.speed, 0.)
      self.assertAlmostEqual(car.distance, expected)
    slowing = ts.entry_time(10, .09, 2., 1.8)
    starting = ts.entry_time(10, .0025, 0., .2)
    assert slowing is not None and starting is not None
    self.assertAlmostEqual(slowing, 1. + (2. - sqrt(4. - .36)) / 2.)
    self.assertAlmostEqual(starting, 1.05)
    self.assertIsNone(ts.entry_time(10, .01, .2, 0.))
    self.assertIsNone(ts.entry_time(10, 0., 0., 0.))
    self.assertEqual(ts.entry_time(10, 0., 0., .2), 1.)

  def test_engine_wrong_lamp_and_alias(self):
    road = [ts.run(self.trip, "later", "block", arm) for arm in ("map", "near")]
    self.assertEqual([r["outcome"] for r in road], ["red", "signal_help"])
    self.assertEqual((road[0]["wrong_lamp"], road[1]["wrong_lamp"]), (1, None))
    self.assertAlmostEqual(road[1]["margin_m"], .55)
    alternate = ts.run(self.trip, "repeat", "block", "pace")
    self.assertEqual((alternate["outcome"], alternate["spur"], alternate["wrong_lamp"]), ("spur", 1, 0))
    with self.assertRaises(ValueError):
      ts.run(self.trip, "clean", "unknown", "pace")

  def test_stop_late_or_restart(self):
    trip = Trip("right", 108., 4.)
    late = ts.run(trip, "clean", "release", "near")
    self.assertEqual((late["outcome"], late["stop_s"], late["allow_s"]), ("red", None, None))
    self.assertAlmostEqual(late["entry_s"], 10.1 + (4. - sqrt(16. - 4. * 2.6)) / 2.)
    safe = ts.run(trip, "clean", "release", "pace")
    self.assertEqual(safe["outcome"], "arrived")
    self.assertAlmostEqual(safe["margin_m"], 2.)
    self.assertLess(safe["stop_s"], safe["allow_s"])
    self.assertLess(safe["allow_s"], safe["entry_s"])

  def test_recheck_after_green_cannot_guarantee_stop(self):
    caught = ts.run(self.trip, "clean", "plus05", "watch")
    self.assertEqual((caught["outcome"], caught["withdraw_s"]), ("signal_help", 15.3))
    self.assertAlmostEqual(caught["margin_m"], .13)
    late = ts.run(self.trip, "later", "close", "watch")
    self.assertEqual(late["outcome"], "red")
    self.assertLess(late["withdraw_s"], late["entry_s"])
    self.assertIsNone(late["allow_s"])


class TestSignalEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/turn_signal.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))

  def test_complete_grid_and_physical_line(self):
    self.assertEqual(len(self.rows), 1560)
    grid = product(("left", "right"), (3., 4.), ts.ROADS, ts.SCENES, ts.ARMS)
    for r, expected in zip(self.rows, grid, strict=True):
      speed = float(r["speed"])
      self.assertEqual((r["side"], speed, r["road"], r["scene"], r["arm"]), expected)
      self.assertEqual(bool(r["stop_s"]), bool(r["margin_m"]))
      if r["stop_s"]:
        self.assertGreaterEqual(float(r["margin_m"]), 0.)
        if r["allow_s"]:
          self.assertGreaterEqual(float(r["allow_s"]) + 1e-8, float(r["stop_s"]) + .5)
      self.assertEqual(bool(r["entry_s"]), bool(r["spur"]))
      self.assertEqual(bool(r["wrong_lamp"]), bool(r["allow_s"] or r["withdraw_s"]))
      if r["entry_s"]:
        # Reconstruct the exact light schedule at the reported instant, without green().
        t, nominal = float(r["entry_s"]), 43. / speed
        scene = r["scene"]
        center = scene in ("go", "delay", "missing")
        if scene == "release":
          center = t >= nominal + 2.
        if scene in ("close", "plus05", "plus15", "plus25"):
          center = t < nominal + {"close": -.3, "plus05": .5, "plus15": 1.5, "plus25": 2.5}[scene]
        permitted = scene == "open" or center != (r["spur"] == "1")
        self.assertEqual(r["outcome"] != "red", permitted)
        if r["outcome"] == "arrived":
          self.assertEqual(r["spur"], "0")
          self.assertLess(float(r["allow_s"]), t)
        if not r["allow_s"]:
          self.assertIn(r["outcome"], ("red", "overrun"))
      else:
        self.assertIn(r["outcome"], ("nav_help", "signal_help"))

  def test_counts_and_hidden_failures(self):
    expected = {
      "local": (44, 64, 8, 56, 52, 36, 48, 12, 84, 8, 124),
      "map": (48, 76, 20, 28, 52, 36, 52, 16, 42, 32, 120),
      "near": (66, 68, 12, 28, 52, 34, 44, 10, 42, 12, 130),
      "pace": (46, 46, 0, 38, 52, 78, 104, 26, 38, 12, 130),
      "tight": (22, 56, 32, 28, 52, 70, 76, 6, 42, 4, 62),
      "watch": (46, 44, 0, 38, 52, 80, 106, 26, 38, 12, 130),
    }
    for arm in ts.ARMS:
      rows = [r for r in self.rows if r["arm"] == arm]
      counts = Counter(r["outcome"] for r in rows)
      stops = sum(bool(r["stop_s"]) for r in rows)
      resumes = sum(bool(r["stop_s"] and r["allow_s"]) for r in rows)
      actual = tuple(counts[k] for k in ("arrived", "red", "overrun", "spur", "nav_help", "signal_help"))
      diagnostics = (stops, resumes, sum(r["spur"] == "1" for r in rows),
                     sum(r["wrong_lamp"] == "1" for r in rows), sum(bool(r["wrong_lamp"]) for r in rows))
      self.assertEqual(actual + diagnostics, expected[arm])
    self.assertTrue(all(not r["allow_s"] for r in self.rows if r["scene"] == "delay"))
    self.assertEqual(sum(r["arm"] == "map" and r["wrong_lamp"] == "1" and r["outcome"] == "arrived" for r in self.rows), 4)

  def test_phase_shift_changes_direction_of_effect(self):
    for extra, expected in ((False, (30, 36, 62, 28, 0, 0)), (True, (36, 10, 6, 18, 18, 8))):
      rows = [r for r in self.rows if r["scene"].startswith("plus") == extra]
      near, pace = ([r["outcome"] for r in rows if r["arm"] == a] for a in ("near", "pace"))
      pairs = Counter(zip(near, pace, strict=True))
      self.assertEqual((near.count("arrived"), pace.count("arrived"), near.count("red"), pace.count("red"),
                        pairs["arrived", "red"], pairs["arrived", "signal_help"]), expected)

  def test_revoked_permissions_are_not_stops(self):
    pace, watch = ([r for r in self.rows if r["arm"] == a] for a in ("pace", "watch"))
    withdrawn = [(a, b) for a, b in zip(pace, watch, strict=True) if b["withdraw_s"]]
    self.assertEqual(Counter((a["outcome"], b["outcome"]) for a, b in withdrawn), {("red", "red"): 10, ("red", "signal_help"): 2})
    for _, r in withdrawn:
      self.assertLess(float(r["choice_s"]), float(r["withdraw_s"]))
      self.assertLess(float(r["withdraw_s"]), float(r["entry_s"] or r["stop_s"]))
      self.assertEqual(r["allow_s"], "")
