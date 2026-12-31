"""Causal sight timing, speed intervals, delayed last-stop oracle and archived paired costs."""
from collections import Counter, deque
import csv
from itertools import pairwise, product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_visibility as tv


class TestVisibility(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)

  def test_old_range_model_and_boundary(self):
    for tick, d, arrival, reach in product(range(0, 40, 2), (0., 20., 34.), (None, 2., 5.), (16, 60)):
      self.assertEqual(tv.measure(tick, d, arrival, reach), tc.measure(tick, d, arrival, reach == 16))
    self.assertIsNotNone(tv.measure(10, 32., 1., 16))
    self.assertIsNone(tv.measure(10, 31.999, 1., 16))
    with self.assertRaises(ValueError):
      tv.measure(11, 32., 1., 16)

  def test_interval_handles_a_low_speed_estimate(self):
    frames = ((130, 94.55), (132, 93.20))
    self.assertFalse(tc.warning(frames, 135, 47.95))
    self.assertTrue(tv.possible(frames, 135, 47.95))
    for pair in (frames[:1], ((130, None), frames[1]), ((126, 94.55), frames[1]), ((130, 48.), (132, 52.))):
      self.assertFalse(tv.possible(pair, 135, 47.95))
    for tick in (131, 138):
      self.assertFalse(tv.possible(frames, tick, 47.95))
    self.assertFalse(tv.possible(((130, 40.), (132, 38.)), 135, 47.95))

  def test_no_access_to_undelivered_visibility(self):
    def create(first):
      motion = tc.ts.Motion(4.)
      motion.distance = 34.
      return tv.ViewGate(motion, lambda t, d: None, 10, 4., "view", 10., lambda t, d: first if t == 0 else 84.)
    for report in (None, 16., 84.):
      gate = create(report)
      for tick in range(5):
        gate.receive(tick)
        self.assertTrue(gate.insufficient(tick, 43.))
      gate.receive(5)
      self.assertEqual(gate.insufficient(5, 43.), report != 84.)
      for tick in (6, 7):
        gate.receive(tick)
      self.assertFalse(gate.insufficient(7, 43.))
      gate.recent[-1] = (4, 60.)
      self.assertTrue(gate.insufficient(7, 43.))

  def test_forecast_depends_on_pending_commands_and_clock(self):
    running = tv.State(34., 4., (4.,) * 4)
    slowing = tv.State(34., 4., (0.,) * 4)
    # 41 steps at 4 m/s clear the lane with 0.5 m error allowance.
    expected = 43. + .5 + (4.63 + 1.8) / 2. - 32. + 10. * (.5 + 4.1)
    self.assertAlmostEqual(tv.required(running, 4., 43., 32., .5, 10.), expected)
    self.assertGreater(tv.required(slowing, 4., 43., 32., .5, 10.), expected)
    self.assertAlmostEqual(tv.required(running, 4., 43., 32., .6, 10.), expected + 1.)
    self.assertEqual(slowing.queued, (0.,) * 4)
    with self.assertRaises(ValueError):
      tv.required(running, 4., 43., 35., .5, 10.)

  def test_independent_last_stop_and_minimum_detection_reach(self):
    for v, road, plan in product((3., 4.), tc.ty.ROADS, tc.PLANS):
      ref, states = tv.reference(v, road, plan)
      arrival = 43. / v + (3.5 if plan == "long" else 0.) + 4.
      audit = tv.audit(ref, states, arrival)
      last = round(audit["last_stop_s"] * 10)
      self.assertGreaterEqual(audit["last_stop_s"], audit["grant_s"])
      for i in (last, last + 1):
        state = states[i]
        sim = tc.ts.Motion(state.speed)
        sim.distance = state.distance
        sim.queue = deque(state.queued)
        for _ in range(40):
          sim.advance(0.)
        self.assertEqual(sim.speed, 0.)
        self.assertEqual(sim.distance <= 43. + 1e-8, i == last)
      captures = [k for k in range(last) if k % 2 == 0 and k + 3 <= last]
      distances = [48. + 8. * (arrival - k / 10.) - states[k].distance for k in captures]
      self.assertAlmostEqual(audit["stop_range_m"], min(max(a, b) for a, b in pairwise(distances)))
      with self.assertRaises(ValueError):
        tv.range_at(4, states, arrival)

  def test_engine_empty_road_and_obstruction(self):
    for key, expected in (("view16", "signal_help"), ("low", "signal_help"), ("lost", "signal_help"), ("view84", "arrived")):
      run, _ = tv.replay(3., "clean", "rolling", None, tv.PROFILES[key])
      self.assertEqual(run.row["outcome"], expected)
    arrival = 43. / 3. + 4.5
    for key, expected in (("held60", "contact"), ("bound60", "signal_help"), ("high", "contact"), ("miss", "contact")):
      run, _ = tv.replay(3., "later", "rolling", arrival, tv.PROFILES[key])
      self.assertEqual(tc.score(run, arrival)["outcome"], expected)

  def test_two_captures_possible_only_after_release(self):
    arrival = 19.75
    for road in tc.ty.ROADS:
      _, states = tv.reference(4., road, "long")
      self.assertAlmostEqual(tv.range_at(149, states, arrival) or 0., 49.8)
      self.assertGreater(tv.range_at(152, states, arrival) or 0., 48.)
      self.assertAlmostEqual(tv.range_at(153, states, arrival) or 0., 46.6)
      self.assertAlmostEqual(states[153].stop_margin(), 1.68)
      self.assertAlmostEqual(states[159].stop_margin(), 0.)
      self.assertLess(states[160].stop_margin(), 0.)
      before, _ = tv.replay(4., road, "long", arrival, tv.PROFILES["slow48"])
      after, _ = tv.replay(4., road, "long", arrival, tv.Profile(48, 48, "follow", 6.))
      self.assertEqual(tc.score(before, arrival)["outcome"], "contact")
      self.assertEqual(after.row["withdraw_s"], 15.3)
      self.assertAlmostEqual(after.row["margin_m"], 1.68)
      self.assertEqual(after.row["outcome"], "signal_help")



class TestVisibilityEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    with (root / "turn_visibility.csv").open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    with (root / "turn_clearance.csv").open(newline="") as f:
      cls.previous = {(r["v"], r["road"], r["plan"], r["offset"], r["arm"]): r["outcome"] for r in csv.DictReader(f)}

  def test_grid_and_unmodified_controls(self):
    self.assertEqual(len(self.rows), 80)
    grid = product((3., 4.), tc.ty.ROADS, tc.PLANS, (None, *tc.OFFSETS))
    for r, expected in zip(self.rows, grid, strict=True):
      self.assertEqual((float(r["v"]), r["road"], r["plan"], float(r["offset"]) if r["offset"] else None), expected)
      if not r["offset"]:
        self.assertEqual((r["grant_range_m"], r["stop_range_m"], r["speed_est"]), ("", "", ""))
        continue
      key = (r["v"], r["road"], r["plan"], r["offset"])
      for column, arm in (("light", "light"), ("held16", "held_hidden"), ("held60", "held")):
        self.assertEqual(r[column], self.previous[(*key, arm)])
      self.assertEqual(r["miss"], r["light"])
      self.assertEqual(r["high"], r["bound16"])

  def test_ranges_and_speed_measurements(self):
    hits = [r for r in self.rows if r["light"] == "contact"]
    self.assertEqual(len(hits), 24)
    for key, first, last, counts in (("grant_range_m", 31., 57.81667, (0, 2, 7, 15, 20, 24)), ("stop_range_m", 25.79, 52.61667, (0, 4, 12, 20, 23, 24))):
      values = [float(r[key]) for r in hits]
      self.assertEqual((min(values), max(values)), (first, last))
      self.assertEqual(tuple(sum(v <= z for v in values) for z in (16., 32., 40., 48., 52., 60.)), counts)
    for r in hits:
      self.assertAlmostEqual(float(r["last_stop_s"]) - float(r["grant_s"]), .4 if r["plan"] == "rolling" else 1.)
      self.assertLessEqual(abs(float(r["speed_est"]) - 8.), 2.75)
    miss, = [r for r in hits if r["held60"] == "contact"]
    self.assertEqual((miss["speed_est"], miss["bound60"]), ("6.75", "signal_help"))

  def test_counts_include_stops_and_empty_road_rejections(self):
    data = [r for r in self.rows if r["offset"]]
    empty = [r for r in self.rows if not r["offset"]]
    self.assertEqual((len(data), len(empty)), (72, 8))
    expected = {
      "held16": (47, 24, 0, 1, 0), "bound16": (46, 24, 0, 2, 0), "view16": (0, 0, 0, 72, 8),
      "held60": (31, 1, 4, 36, 0), "bound60": (28, 0, 4, 40, 0), "view60": (0, 0, 0, 72, 8),
      "held68": (30, 1, 4, 37, 0), "bound68": (24, 0, 4, 44, 0), "view68": (12, 0, 2, 58, 4),
      "held84": (30, 1, 4, 37, 0), "bound84": (18, 0, 4, 50, 0), "view84": (17, 0, 3, 52, 0),
      "high": (46, 24, 0, 2, 0), "low": (0, 0, 0, 72, 8), "lost": (0, 0, 0, 72, 8), "slow": (27, 0, 3, 42, 0),
      "view48": (0, 0, 0, 72, 8), "slow48": (18, 2, 2, 50, 4), "reveal": (10, 0, 5, 57, 2), "miss": (48, 24, 0, 0, 0),
    }
    self.assertEqual(set(expected), set(tv.PROFILES))
    for arm, counts in expected.items():
      measured = Counter(r[arm] for r in data)
      self.assertEqual(tuple(measured[k] for k in ("arrived", "contact", "late", "signal_help")) +
                       (sum(r[arm] == "signal_help" for r in empty),), counts)
    pairs = Counter((r["held60"], r["bound60"]) for r in data)
    self.assertEqual((pairs["contact", "signal_help"], pairs["arrived", "signal_help"], pairs["arrived", "late"]), (1, 2, 1))

  def test_follow_up_keeps_the_green_overruns(self):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/turn_visibility_follow.csv"
    with path.open(newline="") as f:
      follow = list(csv.DictReader(f))
    for old, row in zip(self.rows, follow, strict=True):
      for k in ("v", "road", "plan", "offset"):
        self.assertEqual(old[k], row[k])
      self.assertEqual(old["slow48"], row["before"])
      if row["after"] == "overrun":
        self.assertEqual(row["color"], "G")
        self.assertLess(float(row["withdraw_s"]), float(row["entry_s"]))
        self.assertIn(float(row["stall_m"]), (1.92, 2.48))
      if row["before"] == "contact":
        self.assertEqual((row["release_s"], row["withdraw_s"], row["restop_s"], row["margin_m"]), ("14.9", "15.3", "16.1", "1.68"))
    pairs = Counter((r["before"], r["after"]) for r in follow if r["offset"])
    self.assertEqual(pairs, {("signal_help", "signal_help"): 50, ("arrived", "arrived"): 15, ("arrived", "overrun"): 3,
                             ("late", "late"): 2, ("contact", "signal_help"): 2})
