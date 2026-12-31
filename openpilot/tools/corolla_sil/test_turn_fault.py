"""Offline navigation harness mechanics and the archived two-turn comparisons."""
import csv
from itertools import product
from math import floor, pi
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil import turn_fault as tf
from openpilot.tools.corolla_sil.junction_nav import _point


def probe(layout, arm, x, y, bearing, previous=None):
  with patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}):
    engine = tf.ARMS[arm](None, None, params={})
  steps, _ = tf.fixture(layout)
  engine.route = steps
  engine.route_geometry = [navd.step_geometry(step) for step in steps]
  engine.step_idx = 0
  engine.last_position = _point(x, y)
  engine.last_bearing = bearing
  engine.previous_fix = previous
  return engine.step_projection()[0]


class TestTurnFault(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("network access")))
    self.addCleanup(blocked.assert_not_called)
    self.left = tf.Layout("left", 40., 14., 3.)

  def test_pose_on_tangents_and_all_branches(self):
    for direction, sign in (("left", 1), ("right", -1)):
      layout = tf.Layout(direction, 40., 16., 4.)
      tangent = 35. + tf.ARC
      first = tf.pose(layout, tangent, direction, "through")
      self.assertAlmostEqual(first.x, 40.)
      self.assertAlmostEqual(first.y, 5. * sign)
      self.assertAlmostEqual(first.yaw, sign * pi / 2.)
      station = tangent + 6. + tf.ARC + 10.
      good = tf.pose(layout, station, direction, layout.other)
      wrong = tf.pose(layout, station, direction, direction)
      self.assertAlmostEqual(good.x, 55.)
      self.assertAlmostEqual(wrong.x, 25.)
      self.assertAlmostEqual(good.y, 16. * sign)
      self.assertAlmostEqual(wrong.y, good.y)
      self.assertAlmostEqual(good.yaw, 0.)
      self.assertAlmostEqual(abs(wrong.yaw), pi)
      self.assertEqual(tf.pose(layout, station, "through", direction), tf.Pose(station, 0., 0.))
      self.assertAlmostEqual(layout.deviation(60., 0.), 16.)
      self.assertAlmostEqual(layout.deviation(120., 16. * sign), 0.)
      self.assertAlmostEqual(layout.deviation(123., 20. * sign), 5.)

  def test_branches_cannot_affect_pre_choice_motion(self):
    for side, lead, speed in product(("left", "right"), tf.LEADS, (3., 4.)):
      layout = tf.Layout(side, 41.5, 16., speed)
      first, second = layout.gates(lead)
      # For every sample through the first gate the entire trajectory is independent of the future choice.
      for t in range(floor(first) + 1):
        self.assertEqual(tf.pose(layout, t * speed, side, side), tf.pose(layout, t * speed, "through", side))
      self.assertEqual(tf.pose(layout, second * speed, side, side), tf.pose(layout, second * speed, side, layout.other))
      self.assertAlmostEqual(tf.pose(layout, first * speed, side, side).x, layout.approach - lead)
      self.assertAlmostEqual(tf.pose(layout, second * speed, side, side).y, layout.sign * (layout.gap - lead))

  def test_fault_schedule_and_navigation_selection(self):
    p = tf.Pose(40., 4., pi / 2.)
    self.assertEqual(tuple(map(floor, self.left.gates())), (10, 14))
    self.assertEqual(tuple(map(floor, self.left.gates(6.))), (11, 15))
    for fault, missing in (("recover", [12, 13]), ("bearing", [12, 13]), ("dark", [13, 14]), ("miss", [10]), ("ghost_gap", [8, 9])):
      self.assertEqual([t for t in range(21) if tf.sample(self.left, fault, t, p) is None], missing)
    for fault, expected in (("normal", 0.), ("bearing", 45.)):
      fix = tf.sample(self.left, fault, 14, p)
      assert fix is not None
      self.assertAlmostEqual(fix.bearing, expected)
    msg = SimpleNamespace(maneuverType="turn", maneuverModifier="right", maneuverDistance=15.)
    packet = SimpleNamespace(valid=True, navInstruction=msg)
    self.assertEqual(tf.choose(packet), ("right", "right", 15.))
    msg.maneuverDistance = 15.01
    self.assertEqual(tf.choose(packet), ("through", "right", 15.01))
    packet.valid = False
    self.assertEqual(tf.choose(packet), ("through", "invalid", None))

  def test_heading_and_jump_gate(self):
    for bearing, expected in ((0., 1), (20., 1), (340., 1), (21., 0), (339., 0)):
      self.assertEqual(probe(self.left, "heading", 40., 4., bearing), expected)
    self.assertEqual(probe(self.left, "original", 40., 4., 0.), 0)
    self.assertEqual(probe(self.left, "heading", 40., 2.9, 0.), 0)
    self.assertEqual(probe(self.left, "heading", 38.4, 4., 0.), 0)
    self.assertEqual(probe(self.left, "checked", 40., 4., 0., _point(27.)), 0)
    self.assertEqual(probe(self.left, "checked", 40., 4., 0., _point(40., 1.)), 1)
    self.assertEqual(probe(self.left, "checked", 40., 4., 0.), 1)
    # A native transition is never vetoed even on a large jump.
    self.assertEqual(probe(self.left, "checked", 40., 8., 90., _point(20.)), 1)

  def test_real_engine_recovery_and_closed_loop(self):
    old = tf.run(self.left, "recover", "original")
    new = tf.run(self.left, "recover", "heading")
    self.assertEqual((old["first"], old["second"], old["second_shown_s"]), ("left", "left", 15))
    self.assertEqual((new["first"], new["second"], new["second_shown_s"]), ("left", "right", 14))
    self.assertEqual((old["reroute_s"], new["reroute_s"]), (28, None))
    self.assertEqual((old["first_off_s"], new["first_off_s"]), (None, None))
    self.assertAlmostEqual(old["end_x"] + new["end_x"], 80.)
    self.assertEqual(new["invalid_ticks"], 2)
    self.assertEqual(tf.run(self.left, "dark", "heading")["outcome"], "second_through")
    self.assertEqual(tf.run(self.left, "miss", "heading")["outcome"], "first_through")
    self.assertEqual(tf.run(self.left, "ghost_gap", "checked")["outcome"], "first_opposite")

  def test_published_modifier_drives_path(self):
    original = navd.set_banner

    def changed(msg, banners, distance):
      original(msg, banners, distance)
      if distance < 15. and msg.maneuverModifier == "left":
        msg.maneuverModifier = "right"

    with patch.object(navd, "set_banner", changed):
      result = tf.run(self.left, "normal", "original")
    self.assertEqual(result["outcome"], "first_opposite")
    self.assertLess(result["end_y"], -50.)
    self.assertIsNone(result["second"])
    self.assertEqual(result["reroutes"], 2)

  def test_reject_invalid_experiment(self):
    with self.assertRaises(ValueError):
      tf.Layout("left", 40., 5., 4.)
    for fault, arm, lead in (("normal", "none", 9.), ("unknown", "original", 9.), ("normal", "original", 4.)):
      with self.assertRaises(ValueError):
        tf.run(self.left, fault, arm, lead)


class TestTurnFaultEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/turn_fault.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))

  def test_all_conditions_and_retries(self):
    keys = {(r["side"], float(r["approach_m"]), float(r["gap_m"]), float(r["speed_mps"]), r["fault"], float(r["lead_m"]), r["arm"])
            for r in self.rows}
    self.assertEqual(len(self.rows), 1344)
    self.assertEqual(keys, set(product(("left", "right"), (40., 41.5), (14., 16., 20., 26.), (3., 4.), tf.FAULTS, tf.LEADS, tf.ARMS)))
    for r in self.rows:
      ok = r["first"] == r["side"] and r["second"] in ("left", "right") and r["second"] != r["side"]
      self.assertEqual(ok, r["outcome"] == "both")
      self.assertEqual(not ok, bool(r["reroute_s"]))
      self.assertEqual(r["first"] != r["side"], r["second"] == "")
      self.assertEqual(bool(r["reroute_s"]), int(r["reroutes"]) > 0)
      if r["reroute_s"]:
        self.assertGreater(float(r["reroute_s"]), float(r["first_gate_s"]))
        self.assertLessEqual(float(r["reroute_s"]), float(r["end_s"]))

  def test_outcomes_and_hidden_regressions(self):
    for lead, scores in ((9., ((12, 28, 28), (12, 28, 28), (12, 12, 12), (0, 0, 0), (0, 0, 0), (12, 8, 28), (12, 8, 8))),
                         (6., ((22, 32, 32), (22, 30, 30), (22, 26, 26), (18, 24, 24), (16, 24, 24), (22, 8, 32), (22, 8, 8)))):
      for fault, expected in zip(tf.FAULTS, scores, strict=True):
        group = [r for r in self.rows if float(r["lead_m"]) == lead and r["fault"] == fault]
        self.assertEqual(tuple(sum(r["outcome"] == "both" for r in group if r["arm"] == a) for a in tf.ARMS), expected)
        if fault == "ghost_gap":
          def successful(rows, arm):
            return {(r["side"], r["approach_m"], r["gap_m"], r["speed_mps"]) for r in rows if r["arm"] == arm and r["outcome"] == "both"}
          before, after = successful(group, "original"), successful(group, "checked")
          self.assertEqual((len(after - before), len(before - after)), (6, 10) if lead == 9. else (2, 16))

  def test_stale_choice_and_tangent_are_distinct(self):
    wrong = [r for r in self.rows if r["lead_m"] == "9.0" and r["fault"] == "normal" and r["arm"] == "original"
             and r["outcome"] == "second_opposite"]
    self.assertEqual(len(wrong), 20)
    self.assertTrue(all(float(r["second_shown_s"]) > float(r["second_gate_s"]) for r in wrong))
    self.assertEqual(sum(float(r["second_shown_s"]) <= float(r["second_gate_s"]) + 4. / float(r["speed_mps"]) for r in wrong), 18)
