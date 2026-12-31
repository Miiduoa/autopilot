"""Navigation replay fixtures and independent scoring, without external data or a network."""
import csv
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, along_path
from openpilot.tools.corolla_sil.nav_missed import APPROACH, EXIT, RADIUS, SCALE, closest, control, replay, route


def scenarios():
  return itertools.product(("left", "right"), (False, True), (False, True))


class TestMissedRoute(unittest.TestCase):
  def setUp(self):
    self.network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network access")))
    self.addCleanup(self.network.assert_not_called)

  def test_response_geometry_and_banner_order(self):
    # Starting north, left is west and right is east. Check coordinates in
    # the raw longitude/latitude order independently of the scoring axes.
    start = np.array([8., 49., np.pi / 2])
    for direction, marker, dense in scenarios():
      steps, transform = route(start, direction, marker, dense)
      self.assertEqual([s["maneuver"]["type"] for s in steps], ["depart", "turn"] + (["arrive"] if marker else []))
      self.assertEqual(steps[0]["bannerInstructions"][0]["primary"]["modifier"], direction)
      self.assertEqual(steps[1]["bannerInstructions"][0]["primary"]["type"], "arrive")
      corner = np.array(steps[0]["geometry"]["coordinates"][-1])
      goal = np.array(steps[-1]["geometry"]["coordinates"][-1])
      self.assertAlmostEqual(corner[0], start[0])
      self.assertAlmostEqual((corner[1] - start[1]) * SCALE, APPROACH)
      east = (goal[0] - corner[0]) * SCALE * np.cos(np.deg2rad(start[1]))
      self.assertAlmostEqual(east, -EXIT if direction == "left" else EXIT)
      np.testing.assert_allclose((goal - start[:2]) @ transform, [APPROACH, EXIT])
      for step, length in zip(steps[:2], (APPROACH, EXIT), strict=True):
        self.assertEqual(len(step["geometry"]["coordinates"]), int(length / 5.) + 1 if dense else 2)
      if marker:
        self.assertEqual(steps[-1]["bannerInstructions"], [])
        self.assertEqual(steps[-1]["distance"], 0.)
        self.assertEqual(steps[-1]["geometry"]["coordinates"], [goal.tolist(), goal.tolist()])

  def test_closest_includes_between_samples_and_endpoints(self):
    self.assertEqual(closest(np.array([[3., 4.]])), 5.)
    self.assertEqual(closest(np.array([[3., 4.], [3., 4.], [6., 8.]])), 5.)
    self.assertEqual(closest(np.array([[-30., 0.], [30., 0.]])), 0.)
    self.assertEqual(closest(np.array([[-30., RADIUS], [30., RADIUS]])), RADIUS)

  def test_stop_at_destination_retains_route(self):
    for direction, marker, dense in scenarios():
      with self.subTest(direction=direction, marker=marker, dense=dense):
        r = replay(control("stop", direction), direction, marker, dense)
        self.assertIsNone(r["removed_s"])
        self.assertIsNone(r["reroute_s"])
        self.assertIsNone(r["first_off_s"])
        self.assertEqual(r["invalid_ticks"], 0)
        self.assertEqual(r["end_s"], 15)
        self.assertEqual(r["end_banner"], "arrive")
        self.assertAlmostEqual(r["end_remaining_m"], 0., delta=.01)
        self.assertAlmostEqual(r["end_goal_m"], 0., delta=.01)

  def test_removal_after_departing_from_goal_is_not_a_missed_visit(self):
    for direction, marker, dense in scenarios():
      with self.subTest(direction=direction, marker=marker, dense=dense):
        r = replay(control("past", direction), direction, marker, dense)
        self.assertIsNone(r["reroute_s"])
        self.assertEqual(r["removed_s"], r["end_s"])
        self.assertGreater(r["end_goal_m"], RADIUS)
        self.assertAlmostEqual(r["min_goal_m"], 0., delta=.01)
        self.assertFalse(r["removed_without_visit"])

  def test_first_reroute_ends_replay_even_when_destination_persists(self):
    # Stay off both legs long enough for a request. No subsequent positions
    # (including a late visit) may be used to judge the first route.
    track = control("straight", "left")
    track[10:] = [10. / SCALE, -30. / SCALE, 0.]
    r = replay(track, "left", True, False)
    self.assertEqual(r["first_off_s"], 1)
    self.assertEqual(r["reroute_s"], r["end_s"])
    self.assertLess(r["end_s"], 15)
    self.assertIsNone(r["removed_s"])
    self.assertAlmostEqual(r["end_off_m"], 30.)
    self.assertGreater(r["min_goal_m"], RADIUS)
    track[r["end_s"] * 10 + 1:] = [APPROACH / SCALE, EXIT / SCALE, 0.]
    self.assertEqual(replay(track, "left", True, False), r)

  def test_driving_straight_never_visits_either_destination(self):
    for direction, marker, dense in scenarios():
      r = replay(control("straight", direction), direction, marker, dense)
      self.assertAlmostEqual(r["min_goal_m"], EXIT)
      self.assertGreater(r["end_off_m"], RADIUS)
      self.assertIsNone(r["removed_s"])
      self.assertIsNone(r["arrive_banner_s"])
      self.assertIsNone(r["first_negative_far_s"])
      self.assertIsNotNone(r["reroute_s"])
      self.assertIsNotNone(r["first_off_s"])

  def test_only_full_seconds_and_past_samples_count(self):
    track = control("stop", "right")
    r = replay(track[:40], "right", False, False)
    self.assertEqual(r["end_s"], 3)
    self.assertEqual(replay(track[:31], "right", False, False), r)
    self.assertAlmostEqual(r["min_goal_m"], np.hypot(10., EXIT))
    self.assertEqual(r["end_banner"], "turn")

  def test_reject_invalid_tracks(self):
    for track in (np.empty((0, 3)), np.zeros(2), np.zeros((1, 4)), np.array([[1., np.nan, 1.]]), np.array([[8., 49., 90.]])):
      with self.assertRaises(ValueError):
        replay(track, "left", True, False)
    with self.assertRaises(ValueError):
      replay(np.zeros((1, 3)), "other", True, False)


class TestRouteProgress(unittest.TestCase):
  def test_projection_is_clamped_and_invariant_to_extra_points(self):
    for xs in ([0, 100], [0, 0, 30, 60, 100, 100]):
      path = np.column_stack((xs, np.zeros(len(xs)))) / METERS_PER_DEGREE
      for x, y, progress, offset in ((-20, 0, 0, 20), (45, 20, 45, 20), (110, 0, 100, 10), (100, 40, 100, 40)):
        self.assertTrue(np.allclose(along_path(path, np.array([x, y]) / METERS_PER_DEGREE), (progress, offset)))
    self.assertEqual(along_path(np.zeros((2, 2)), [0., 0.]), (0., 0.))


class TestMissedEvidence(unittest.TestCase):
  @staticmethod
  def table(suffix):
    with (Path(__file__).resolve().parents[3] / f"docs/altis/research/nav_{suffix}.csv").open(newline="") as stream:
      rows = list(csv.DictReader(stream))
    assert len(rows) == 192
    return {tuple(r[k] for k in ("source", "seq", "direction", "marker", "dense")): r for r in rows}

  def test_complete_grid_and_cutoffs(self):
    inputs = [("kitti", str(i)) for i in range(21)] + [(kind, "") for kind in ("stop", "past", "straight")]
    for name in ("before", "after"):
      data = self.table(name)
      self.assertEqual(set(data), {(*case, direction, str(marker), str(dense))
                                   for case in inputs for direction, marker, dense in scenarios()})
      for row in data.values():
        self.assertFalse(row["reroute_s"] and row["removed_s"])
        if row["reroute_s"] or row["removed_s"]:
          self.assertEqual(row["end_s"], row["reroute_s"] or row["removed_s"])
        self.assertLessEqual(float(row["min_goal_m"]), float(row["end_goal_m"]))
        self.assertEqual(row["removed_without_visit"] == "True", bool(row["removed_s"]) and float(row["min_goal_m"]) > RADIUS)
        self.assertEqual(bool(row["first_negative_far_s"]), int(row["negative_far_ticks"]) > 0)

  def test_earlier_failures_and_reroute_tradeoff(self):
    before, after = self.table("before"), self.table("after")
    for marker, dense in itertools.product(("False", "True"), repeat=2):
      old, new = ([r for k, r in table.items() if k[0] == "kitti" and k[3:] == (marker, dense)] for table in (before, after))
      self.assertEqual(sum(r["removed_without_visit"] == "True" for r in old), 25 if marker == "False" else 2)
      self.assertEqual(sum(bool(r["reroute_s"]) for r in old), 2 if marker == "False" else 27)
      self.assertFalse(any(r["removed_s"] or r["first_negative_far_s"] for r in new))
      self.assertEqual(sum(bool(r["reroute_s"]) for r in new), 30)
      self.assertEqual([(r["seq"], r["direction"]) for r in new if r["reroute_s"] and float(r["end_off_m"]) <= RADIUS],
                       [("4", "right")])
    a = before["kitti", "1", "left", "False", "False"]
    b = after["kitti", "1", "left", "False", "False"]
    self.assertEqual((a["removed_s"], b["reroute_s"], a["end_goal_m"], b["end_goal_m"]), ("10", "10", "95.18672", "95.18672"))

  def test_normal_arrivals_and_missed_turns(self):
    for key, row in self.table("after").items():
      if key[0] == "stop":
        self.assertEqual((row["end_banner"], row["removed_s"], row["reroute_s"]), ("arrive", "", ""))
        self.assertLessEqual(float(row["end_remaining_m"]), .01)
      elif key[0] == "past":
        self.assertEqual((row["removed_s"], row["reroute_s"], float(row["min_goal_m"])), ("13", "", 0.))
      elif key[0] == "straight":
        self.assertEqual((row["removed_s"], row["arrive_banner_s"], row["reroute_s"]), ("", "", "10"))
