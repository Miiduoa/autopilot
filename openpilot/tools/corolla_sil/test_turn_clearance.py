"""Independent rectangle projection, trigger clock and archived turn comparisons."""
from collections import Counter
import csv
from itertools import product
from math import cos, sin
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_reroute as tr
from openpilot.tools.corolla_sil import turn_signal as ts


def projected_gap(d: float, x: float) -> float:
  """Project all eight corners from the existing trajectory onto four independent axes."""
  pose = tr.position(d + 60., 108., "left", "through")
  u = np.array([cos(pose.yaw), sin(pose.yaw)])
  v = np.array([-u[1], u[0]])
  ego = np.array([[pose.x - 108., pose.y] + a*u + b*v for a, b in product((-4.63, 0.), (-.9, .9))])
  other = np.array([[x + a, 3.5 + b] for a, b in product((-2.315, 2.315), (-.9, .9))])
  gaps = []
  for axis in (u, v, np.array([1., 0.]), np.array([0., 1.])):
    p, q = ego @ axis, other @ axis
    gaps.extend((min(p) - max(q), min(q) - max(p)))
  return max(gaps)


class TestClearance(unittest.TestCase):
  def test_independent_rotating_rectangles(self):
    d = np.repeat(np.linspace(39., 55., 81), 7)
    x = np.tile(np.linspace(-10., 5., 7), 81)
    expected = [projected_gap(float(a), float(b)) for a, b in zip(d, x, strict=True)]
    np.testing.assert_allclose(tc.separation(d, x), expected, atol=1e-12)
    self.assertTrue(any(g < 0. for g in expected))
    self.assertTrue(any(g > 0. for g in expected))

  def test_contact_time_and_tail_clearance(self):
    path = tc.PathTrace(np.array([tc.CLEAR, tc.CLEAR]), np.zeros(2))
    first = tc.contact(path, 5.)
    self.assertIsNotNone(first)
    self.assertAlmostEqual(first or 0., 5. - (2.315 + .9) / 8., delta=.0001)
    self.assertIsNone(path.passed(tc.CLEAR))
    self.assertIsNone(tc.contact(tc.PathTrace(path.d + .0001, path.v), 5.))
    self.assertIsNone(tc.contact(tc.PathTrace(np.array([43., 43.]), path.v), 5.))

  def test_overlap_shorter_than_a_millisecond(self):
    arrival = 5.
    start = arrival - 3.215 / 8.
    t = np.arange(81) / 10.
    for shift in (.0002, -.0002):
      trace = tc.PathTrace(tc.CLEAR + 3. * (t - start - shift), np.full(81, 3.))
      first = tc.contact(trace, arrival)
      self.assertAlmostEqual(trace.passed(tc.CLEAR) or 0., start + shift, delta=1e-8)
      if shift > 0.:
        self.assertIsNotNone(first)
        self.assertAlmostEqual(first or 0., start, delta=.0001)
      else:
        self.assertIsNone(first)

  def test_motion_bounds_and_linear_acceleration(self):
    trace = tc.PathTrace(np.array([0., .01, .04]), np.array([0., .2, .4]))
    np.testing.assert_allclose(trace.at(np.array([.05, .15, .2])), [.0025, .0225, .04])
    for v in ([0., 4.1], [0., np.nan], [0.], [0., -.2], [0., 1.]):
      with self.assertRaises(ValueError):
        tc.PathTrace(np.array([0., .01]), np.array(v))
    with self.assertRaises(ValueError):
      tc.contact(trace, float("nan"))

  def test_warning_clock_and_ambiguity(self):
    # 10 m/s closing, current estimate at exactly 55 m past the measured station.
    self.assertTrue(tc.warning(((0, 108.), (2, 106.)), 5, 48.))
    self.assertFalse(tc.warning(((0, 108.1), (2, 106.1)), 5, 48.))
    self.assertTrue(tc.warning(((0, 48.), (2, 46.)), 5, 48.))
    self.assertFalse(tc.warning(((0, 47.9), (2, 45.9)), 5, 48.))
    for frames in ((), ((0, 60.),), ((0, None), (2, 58.)), ((0, 60.), (4, 58.)), ((0, 58.), (2, 60.))):
      self.assertFalse(tc.warning(frames, 5, 48.))
    for tick in (1, 8):
      self.assertFalse(tc.warning(((0, 60.), (2, 58.)), tick, 48.))

  def test_delayed_visibility_and_one_second_hold(self):
    self.assertIsNotNone(tc.measure(0, 0., 1., False))
    self.assertIsNone(tc.measure(0, 0., 1., True))
    self.assertIsNone(tc.measure(0, 0., None, False))
    gate = tc.YieldCheck(ts.Motion(3.), lambda tick, d: {0: 62., 2: 60.}.get(tick), 10)
    for tick in range(5):
      gate.receive(tick)
      self.assertFalse(tc.warning(tuple(gate.recent), tick, 48.))
    gate.receive(5)
    gate.seen.extend(ts.Packet(t, ((48., True),)) for t in (0, 2))
    self.assertEqual(gate.act(5, 3., 48.), "brake")
    self.assertEqual((gate.warning, gate.veto, gate.until), (5, 5, 15))
    self.assertEqual(len(gate.seen), 2)
    gate.motion = ts.Motion(0.)  # settled stop, no queued acceleration
    gate.receive(7)
    gate.act(7, 0., 48.)
    for tick in (15, 16):
      gate.seen.clear()
      gate.seen.extend(ts.Packet(t, ((48., True),)) for t in (10, 12))
      self.assertEqual(gate.act(tick, 0., 48.), "brake" if tick == 15 else "go")

  def test_real_navigation_and_unchanged_empty_motion(self):
    with patch("requests.sessions.Session.request", side_effect=AssertionError("No network")) as blocked:
      control = tc.replay(3., "clean", "rolling", None, "light")
      clear = tc.replay(3., "clean", "rolling", None, "held")
      np.testing.assert_array_equal(clear.trace.d, control.trace.d)
      arrival = 43. / 3. + 4.5
      collision = tc.score(control, arrival)
      self.assertEqual(collision["outcome"], "contact")
      self.assertIsNone(collision["clear_s"])
      self.assertAlmostEqual(collision["contact_s"], 18.4709, delta=.0002)
      veto = tc.score(tc.replay(3., "clean", "rolling", arrival, "seen"), arrival)
      self.assertEqual((veto["outcome"], veto["stop_s"], veto["veto_s"]), ("signal_help", 16.3, 14.9))
      obscured = tc.score(tc.replay(3., "clean", "rolling", arrival, "held_hidden"), arrival)
      self.assertEqual(obscured["contact_s"], collision["contact_s"])
      blocked.assert_not_called()

  def test_non_green_entry_retains_failure(self):
    arrival = 43. / 3. + 1.5
    run = tc.replay(3., "later", "rolling", arrival, "seen")
    r = tc.score(run, arrival)
    self.assertEqual((r["outcome"], r["color"]), ("late", "Y"))
    self.assertIsNone(r["clear_s"])
    self.assertLess(r["entry_s"], r["stall_s"])
    self.assertAlmostEqual(r["past_m"], .73)


class TestClearanceEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    with (root / "turn_clearance.csv").open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    with (root / "turn_yellow.csv").open(newline="") as f:
      cls.baseline = {(r["v"], r["road"], r["scene"], r["shift"]): r for r in csv.DictReader(f) if r["arm"] == "resume"}

  def test_paired_grid_and_contact_censoring(self):
    self.assertEqual(len(self.rows), 360)
    conditions = product((3., 4.), tc.ty.ROADS, tc.PLANS, tc.OFFSETS, tc.ARMS)
    for r, key in zip(self.rows, conditions, strict=True):
      v, _, plan, offset, arm = key
      self.assertEqual((float(r["v"]), r["road"], r["plan"], float(r["offset"]), r["arm"]), key)
      start = 43. / v + (3.5 if plan == "long" else 0.)
      self.assertAlmostEqual(float(r["arrival_s"]), start + offset, places=5)
      self.assertAlmostEqual(float(r["red_s"]), start + (8. if plan == "long" else 5.), places=5)
      if arm == "light":
        baseline = self.baseline[r["v"], r["road"], plan, str(tc.PLANS[plan])]
        self.assertEqual(baseline["outcome"], r["ghost_outcome"])
        for k in ("stop_s", "release_s", "entry_s"):
          self.assertEqual(baseline[k], r[k])
      if r["veto_s"]:
        self.assertLessEqual(float(r["alert_s"]), float(r["veto_s"]))
      if r["contact_s"]:
        self.assertEqual((r["outcome"], r["color"], r["clear_s"], r["stall_s"]), ("contact", "G", "", ""))
        self.assertLess(float(r["entry_s"]), float(r["contact_s"]))
      else:
        self.assertEqual(r["outcome"], r["ghost_outcome"])
      if r["outcome"] == "arrived":
        self.assertEqual(r["color"], "G")
        self.assertLess(float(r["entry_s"]), float(r["clear_s"]))
      if r["outcome"] == "signal_help":
        self.assertTrue(r["stop_s"])
        self.assertFalse(r["entry_s"] or r["clear_s"])
      if r["outcome"] == "late":
        self.assertEqual(r["color"], "Y")
        self.assertNotEqual(bool(r["clear_s"]), bool(r["stall_s"]))

  def test_contact_visibility_and_costs(self):
    for arm, expected in (
      ("light", (48, 24, 0, 0, 72, 0, 36, 48, 2)),
      ("seen", (37, 5, 24, 6, 42, 44, 56, 41, 0)),
      ("hidden", (47, 24, 1, 0, 71, 1, 37, 47, 2)),
      ("held", (31, 1, 36, 4, 32, 48, 56, 35, 0)),
      ("held_hidden", (47, 24, 1, 0, 71, 5, 37, 47, 2)),
    ):
      rows = [r for r in self.rows if r["arm"] == arm]
      counts = Counter(r["outcome"] for r in rows)
      actual = tuple(counts[k] for k in ("arrived", "contact", "signal_help", "late"))
      controls = (sum(r["ghost_outcome"] == "arrived" for r in rows), sum(bool(r["veto_s"]) for r in rows),
                  sum(bool(r["stop_s"]) for r in rows), sum(bool(r["clear_s"]) for r in rows),
                  sum(bool(r["contact_s"]) and float(r["arrival_s"]) >= float(r["red_s"]) for r in rows))
      self.assertEqual(actual + controls, expected)
    self.assertEqual({float(r["past_m"]) for r in self.rows if r["stall_s"]}, {.73, .88})

  def test_prevented_contacts_never_count_as_arrivals(self):
    def transitions(arm):
      return Counter((a["outcome"], b["outcome"]) for a, b in
                     zip(self.rows[::len(tc.ARMS)], (r for r in self.rows if r["arm"] == arm), strict=True))
    for arm, blocked, late, residual in (("seen", 16, 3, 5), ("held", 22, 1, 1), ("held_hidden", 0, 0, 24)):
      pairs = transitions(arm)
      self.assertEqual((pairs["contact", "signal_help"], pairs["contact", "late"], pairs["contact", "contact"]),
                       (blocked, late, residual))
      self.assertEqual(pairs["contact", "arrived"], 0)
