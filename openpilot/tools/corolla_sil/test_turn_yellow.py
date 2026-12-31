"""Desktop queue, synthetic phase boundaries and independent evidence checks."""
from collections import Counter, deque
import csv
from itertools import product
from math import pi
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_signal as ts
from openpilot.tools.corolla_sil import turn_yellow as ty


class TestYellow(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)

  def test_schedule_and_deadlines(self):
    p = ty.Phase(4., 6.)
    self.assertEqual([p.color(t, .5) for t in (3.99, 4., 5.99, 6., 6.49, 6.5)], list("RGGYYR"))
    self.assertEqual(p.color(6., 0.), "R")
    self.assertEqual(p.deadlines(), (60, 63))
    self.assertEqual(ty.Phase(0., 6.01).deadlines(), (61, 65))
    self.assertEqual(ty.schedule(4., "rolling", .5).end, 11.25)
    self.assertEqual(ty.schedule(4., "restart", .5), ty.Phase(14.25, 14.75))
    for scene in ("open", "closed"):
      self.assertEqual(ty.schedule(3., scene, 0.).color(30., 3.), "G" if scene == "open" else "R")
    with self.assertRaises(ValueError):
      ty.schedule(4., "restart", 0.)
    with self.assertRaises(ValueError):
      ty.run(3., "clean", "rolling", 0., "invalid", 1.)

  def test_queued_margin_matches_delayed_ramps(self):
    for v, expected in ((2., 1.8), (3., 3.45), (4., 5.6)):
      self.assertAlmostEqual(ty.State(3., v, (v,) * 4).stop_margin(8.), 5. - expected)
    for v, queue in ((0., (3.,) * 4), (2., (3., 2., 0., 4.)), (3.4, (2., 0., 0., 0.)), (4., (0.,) * 4)):
      state = ty.State(39., v, queue)
      motion = ts.Motion(v)
      motion.distance = state.distance
      motion.queue = deque(queue)
      for _ in range(40):
        motion.advance(0.)
      self.assertEqual(motion.speed, 0.)
      self.assertAlmostEqual(state.stop_margin(), 43. - motion.distance)
    self.assertAlmostEqual(ty.State(43., 0., (3.,) * 4).stop_margin(), -.32)

  def test_pending_restart_is_not_standstill(self):
    motion = ts.Motion(0.)
    gate = ty.Monitor(motion, True)
    gate.act(5, 0., 8.)
    self.assertEqual(gate.act(6, 0., 8.), "brake")
    gate.seen.extend(ts.Packet(t, ((8., True),)) for t in (6, 8))
    self.assertEqual(gate.act(11, 0., 8.), "go")
    self.assertEqual((gate.stops, gate.release, gate.stop), ([6], 11, None))
    motion.advance(3.)
    self.assertEqual(motion.speed, 0.)
    gate.allow = None
    for tick in range(12, 17):
      self.assertEqual(gate.act(tick, motion.speed, 8.), "brake")
      self.assertIsNone(gate.stop)
      motion.advance(0.)
    self.assertEqual(motion.speed, 0.)
    self.assertEqual(gate.act(17, motion.speed, 8.), "brake")
    self.assertEqual(gate.stops, [6, 17])

  def test_extra_half_meter_uses_the_same_delayed_queue(self):
    motion = ts.Motion(1.)
    gate = ty.Monitor(motion, True, lambda tick, d: ts.Packet(tick, ((6., False),)))
    gate.release = gate.allow = 3
    gate.station = 6.
    gate.queue.extend(ts.Packet(t, ((6., True),)) for t in (0, 2, 4))
    for tick in range(6, 9):
      gate.receive(tick)
      self.assertEqual(gate.allow, 3)
      motion.advance(1.)
    gate.receive(9)
    self.assertEqual((gate.allow, gate.cancel), (None, 9))
    motion.distance = .5
    gate.allow = 11
    gate.receive(12)
    self.assertEqual(gate.allow, 11)  # the observation window ends at 0.5 m

  def test_signal_timing_cannot_authorize_amber(self):
    for arm in ("watch", "resume"):
      row = ty.sweep(4., "later", "restart", 1., arm)
      self.assertAlmostEqual(row["instant_m"], 1.68)
      self.assertAlmostEqual(row["delivery_m"], .72)
      if arm == "watch":
        self.assertEqual(row["colors"], "RRRYY")
        self.assertEqual(row["outcome"], "late")
      else:
        self.assertEqual(row["colors"], "-----")
        self.assertEqual((row["withdraw_s"], row["restop_s"]), (15.7, 16.9))
        self.assertEqual(row["outcome"], "signal_help")
        self.assertAlmostEqual(row["margin_m"], .72)

  def test_preceding_harness_is_restored(self):
    originals = ts.Motion, ts.Gate, ts.green
    before = ts.run(ty.Trip("left", 108., 3.), "clean", "plus05", "watch")
    row = ty.run(3., "clean", "rolling", .5, "watch", 0.)
    self.assertEqual((ts.Motion, ts.Gate, ts.green), originals)
    for key in ("choice_s", "stop_s", "margin_m", "withdraw_s", "entry_s", "outcome"):
      self.assertEqual(row[key], before[key])

  def test_same_speed_requests_for_all_amber_lengths(self):
    original = ts.Motion.advance
    requests = []

    def record(motion, target):
      requests.append(target)
      original(motion, target)

    with patch.object(ts.Motion, "advance", record):
      for scenario, shift, arm in (("rolling", .5, "watch"), ("restart", 1., "resume"), ("restart", 2.5, "edge")):
        traces = []
        for duration in ty.DURATIONS:
          requests.clear()
          ty.run(3., "later", scenario, shift, arm, duration)
          traces.append(tuple(requests))
        self.assertTrue(traces[0])
        self.assertEqual(len(set(traces)), 1)

  def test_extend_watch_only_after_stopping(self):
    paused = ty.run(3., "later", "restart", 2., "edge", 1.)
    missed = ty.run(3., "later", "restart", 2., "crawl", 1.)
    self.assertEqual(paused["outcome"], "signal_help")
    self.assertEqual(missed["color"], "R")
    self.assertAlmostEqual(paused["margin_m"], .35)
    self.assertAlmostEqual(missed["delivery_m"], .35)
    late = ty.run(3., "later", "restart", 2.5, "edge", 1.)
    self.assertAlmostEqual(late["delivery_m"], -.05)
    self.assertLess(late["withdraw_s"], late["entry_s"])
    self.assertIsNone(late["restop_s"])


class TestAmberEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    with (root / "turn_yellow.csv").open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    with (root / "turn_signal.csv").open(newline="") as f:
      cls.prior = {(r["arm"], r["speed"], r["road"], r["scene"]): r for r in csv.DictReader(f) if r["side"] == "left"}

  def test_grid_color_and_historical_controls(self):
    self.assertEqual(len(self.rows), 912)
    grid = product((3., 4.), ty.ROADS, ty.SCENES, ty.ARMS)
    for row, expected in zip(self.rows, grid, strict=True):
      v, road, (scene, shift), arm = expected
      self.assertEqual((float(row["v"]), row["road"], (row["scene"], float(row["shift"])), row["arm"]), expected)
      if row["entry_s"]:
        entry = float(row["entry_s"])
        start = 43. / v + 3.5 if scene in ("restart", "long") else 0.
        end = shift + (start if start else 43. / v)
        if scene == "open":
          colors = "GGGGG"
        elif scene == "closed" or entry < start:
          colors = "RRRRR"
        else:
          colors = "".join("G" if entry < end - 1e-5 else "Y" if entry < end + d - 1e-5 else "R" for d in (0., .5, 1., 2., 3.))
        self.assertEqual(colors, row["colors"])
        self.assertEqual(row["outcome"] == "arrived", colors == "GGGGG")
      else:
        self.assertEqual((row["outcome"], row["colors"]), ("signal_help", "-----"))
      if row["restop_s"]:
        self.assertLess(float(row["stop_s"]), float(row["release_s"]))
        self.assertLess(float(row["release_s"]), float(row["withdraw_s"]))
        self.assertLess(float(row["withdraw_s"]), float(row["restop_s"]))
        self.assertGreaterEqual(float(row["margin_m"]), 0.)
      if arm in ("near", "pace", "watch") and scene == "rolling" and shift in (.5, 1.5, 2.5):
        old = self.prior[arm, row["v"], road, {.5: "plus05", 1.5: "plus15", 2.5: "plus25"}[shift]]
        for k in ("choice_s", "stop_s", "withdraw_s", "margin_m", "entry_s"):
          self.assertEqual(row[k], old[k])
        self.assertEqual("red" if row["outcome"] == "late" else row["outcome"], old["outcome"])

  def test_effect_of_yellow_length_and_queued_stops(self):
    # Counts exclude additional long-green positive controls.
    expected = {
      "near": ((64, 44, 28, 8), (72, 60, 48, 30, 28), (8, 24, 12), 26),
      "pace": ((43, 61, 0, 40), (61, 45, 29, 1, 0), (21, 28, 12), 37),
      "watch": ((43, 56, 0, 45), (56, 40, 24, 1, 0), (16, 28, 12), 32),
      "resume": ((43, 40, 0, 61), (40, 24, 10, 0, 0), (0, 28, 12), 16),
      "crawl": ((28, 48, 0, 68), (48, 32, 16, 0, 0), (9, 24, 15), 24),
      "edge": ((28, 41, 0, 75), (41, 25, 10, 0, 0), (2, 24, 15), 17),
    }
    for arm in ty.ARMS:
      rows = [r for r in self.rows if r["arm"] == arm and r["scene"] != "long"]
      counts = Counter(r["outcome"] for r in rows)
      actual = tuple(counts[k] for k in ("arrived", "late", "initial", "signal_help"))
      red = tuple(sum(r["colors"][i] == "R" for r in rows) for i in range(5))
      margins = Counter()
      uncleared = 0
      for row in rows:
        if row["outcome"] == "late":
          m = row["delivery_m"]
          margins["past" if not m else "negative" if float(m) < 0. else "possible"] += 1
          speed = float(row["v"])
          end = 43. / speed + float(row["shift"]) + (3.5 if row["scene"] == "restart" else 0.)
          uncleared += float(row["entry_s"]) + 2.5 * pi / speed > end + 3.
      self.assertEqual((actual, red, (margins["possible"], margins["negative"], margins["past"]), uncleared), expected[arm])

  def test_recheck_and_slow_restarts(self):
    def changes(a, b, scene):
      x, y = ([r["outcome"] for r in self.rows if r["arm"] == arm and r["scene"] == scene] for arm in (a, b))
      return Counter((p, q) for p, q in zip(x, y, strict=True) if p != q)
    self.assertEqual(changes("pace", "watch", "rolling"), {("late", "signal_help"): 5})
    self.assertEqual(changes("watch", "resume", "restart"), {("late", "signal_help"): 16})
    self.assertEqual(changes("resume", "crawl", "restart"), {("late", "signal_help"): 7, ("arrived", "late"): 15})
    self.assertEqual(changes("crawl", "edge", "restart"), {("late", "signal_help"): 7})
    long = Counter(r["arm"] for r in self.rows if r["scene"] == "long" and r["outcome"] == "arrived")
    self.assertEqual(tuple(long[a] for a in ty.ARMS), (4, 8, 8, 8, 8, 8))
