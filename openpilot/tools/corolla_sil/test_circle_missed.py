"""Independent checks for the isolated missed-exit replay and the paired report."""
import csv
from itertools import product
from math import hypot
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import circle_missed as cm
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point

ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"


def load(name: str):
  with (ROOT / name).open(newline="") as f:
    return list(csv.DictReader(f))


def detector(trip: nc.Trip, arm: str):
  with patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}):
    engine = cm.ARMS[arm](SimpleNamespace(frame=0), None, params={})
  engine.route = nc.route(trip, False)
  engine.route_geometry = [navd.step_geometry(step) for step in engine.route]
  engine.step_idx = 1

  def observe(past: float, *, leave: bool = False, elapsed: int = 1):
    engine.sm.frame += elapsed
    engine.last_position = _point(*trip.position(trip.target + past, miss=not leave)[:2])
    return engine.should_recompute()

  return observe


class TestCircleMissed(unittest.TestCase):
  def test_trigger_requires_a_near_fix_and_consecutive_departure(self):
    trip = nc.Trip("west", "left", "close", 4.)
    for arm, at in (("diverge", 12), ("confirm", 16)):
      trigger = detector(trip, arm)
      self.assertFalse(any(trigger(d) for d in (-16, -12, -8, -4, 0, 4)))
      self.assertFalse(any(trigger(d) for d in range(8, at, 4)))
      self.assertTrue(trigger(at))
      missing = detector(trip, arm)
      self.assertFalse(missing(0))
      self.assertFalse(missing(8, elapsed=2))
      self.assertFalse(any(missing(d) for d in (12, 16, 20)))
      actual_exit = detector(trip, arm)
      self.assertFalse(any(actual_exit(d, leave=True) for d in (-4, 0, 4, 8, 12, 16, 20)))

  def test_base_reroute_rule_is_retained(self):
    for arm in cm.ARMS:
      trigger = detector(nc.Trip("east", "right", "wide", 4.), arm)
      self.assertEqual([trigger(d) for d in (28., 32., 36., 40.)], [False, False, False, True])

  def test_replacement_from_request_only(self):
    for entry, side in product(nc.ENTRIES, nc.SIDES):
      trip = nc.Trip(entry, side, "wide", 4.)
      goal = _point(*trip.position(trip.target + 48.)[:2])
      ring = _point(*trip.position(trip.target + 12., miss=True)[:2])
      route = cm.replacement(ring, goal)
      self.assertEqual(len(route), 3)
      self.assertAlmostEqual(route[0]["distance"], 116., delta=.02)
      self.assertAlmostEqual(route[1]["distance"], 48., delta=.001)
      np.testing.assert_allclose(local_meters(route[0]["geometry"]["coordinates"][0], ring), [0., 0.], atol=1e-5)
      self.assertEqual(route[0]["geometry"]["coordinates"][-1], route[1]["geometry"]["coordinates"][0])
      self.assertEqual(route[1]["geometry"]["coordinates"][-1], goal)
      road = _point(*trip.position(trip.target + 12.)[:2])
      direct = cm.replacement(road, goal)
      self.assertEqual(len(direct), 2)
      self.assertAlmostEqual(direct[0]["distance"], 36., delta=.001)
      self.assertEqual(cm.replacement(cm.CENTER, goal), [])

  def test_adjacent_exit_closest_distance(self):
    # Compare the analytic minimum with a dense independent sample of the neighboring radial road.
    for target in (32, 96):
      x, y, _ = nc.pose(target + 48., target)
      for past in (160., 172., 180., 210.):
        points = [nc.pose(target + float(s), target + 8) for s in np.linspace(8., past - 128., 1501)]
        gap = min(hypot(px - x, py - y) for px, py, _ in points)
        self.assertAlmostEqual(cm.closest("ghost", past), gap, delta=.0001)
      self.assertGreater(cm.closest("ghost", 210.), 25.)
    self.assertEqual(cm.closest("follow", 44.), 4.)
    self.assertEqual(cm.closest("miss", 44.), 48.)
    self.assertEqual(cm.closest("miss", 172.), 4.)
    with self.assertRaises(ValueError):
      cm.replay(nc.Trip("east", "left", "wide", 4.), "ghost", "original")

  def test_initial_decision_cannot_anticipate_a_later_fix(self):
    trip = nc.Trip("west", "left", "close", 4.)
    for tick in range(38):
      self.assertEqual(cm.sample(trip, "miss", tick), cm.sample(trip, "shadow", tick))
    self.assertNotEqual(cm.sample(trip, "miss", 38), cm.sample(trip, "shadow", 38))
    with patch.object(navd.requests, "get", side_effect=AssertionError("No external requests")) as external:
      for scene in ("miss", "shadow", "retry", "down"):
        self.assertEqual(cm.replay(trip, scene, "diverge")["request_s"], 37)
      external.assert_not_called()


class TestMissedEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = load("circle_missed.csv")
    cls.results = {(r["entry"], r["side"], r["layout"], float(r["speed_mps"]), r["scene"], r["arm"]): r for r in cls.rows}

  def test_grid_and_baseline_at_original_cutoff(self):
    expected = {(e, s, l, v, f, a) for e, s, l, v, f, a in product(nc.ENTRIES, nc.SIDES, nc.LAYOUTS, nc.SPEEDS, cm.SCENES, cm.ARMS)
                if f != "ghost" or l == "close"}
    self.assertEqual(len(self.rows), 648)
    self.assertEqual(set(self.results), expected)
    prior = [r for r in load("nav_circle.csv") if r["fault"] == "miss"]
    self.assertEqual(len(prior), 16)
    for row in prior:
      key = (row["entry"], row["side"], row["layout"], float(row["speed_mps"]), "miss")
      replay = self.results[(*key, "original")]
      self.assertEqual(replay["request_s"], row["reroute_s"])
      self.assertGreater(int(replay["end_s"]), int(row["end_s"]))
      if row["side"] == "left":
        self.assertLessEqual(float(replay["peak_m"]), 15.6)
        self.assertFalse(replay["adopt_s"])
      else:
        self.assertGreater(float(replay["peak_m"]), 25.)
      for arm in ("diverge", "confirm"):
        item = self.results[(*key, arm)]
        self.assertEqual(item["adopt_s"], item["request_s"])
        self.assertEqual(item["ready_s"], item["adopt_s"])
        self.assertTrue(item["request_s"])
        self.assertEqual(int(item["requests"]), 1)
        self.assertLess(int(item["ring_wrong"]) + int(item["ring_blank"]), int(replay["ring_wrong"]) + int(replay["ring_blank"]))

  def test_lost_fix_never_bridged_or_rerouted_early(self):
    for r in self.rows:
      if r["scene"] == "miss_gap":
        key = (r["entry"], r["side"], r["layout"], float(r["speed_mps"]), "miss_gap", "original")
        self.assertEqual(r["request_s"], self.results[key]["request_s"])
        self.assertGreater(int(r["ring_blank"]), 0)
      if r["retry_s"]:
        self.assertEqual(int(r["retry_s"]) - int(r["request_s"]), 10)
      if r["scene"] == "retry" and r["request_s"]:
        self.assertEqual(r["no_route"], "1")
        self.assertEqual(r["adopt_s"], r["retry_s"])
      if r["scene"].endswith("down"):
        self.assertEqual(r["requests"], r["no_route"])
        self.assertFalse(r["adopt_s"] or r["ready_s"])
      self.assertLessEqual(int(r["ring_wrong"]) + int(r["ring_blank"]), int(r["ring_ticks"]))
      self.assertEqual(r["adopt_s"], r["ready_s"])

  def test_replays_match_archived_rows(self):
    for scene, arm in (("miss_noise", "original"), ("miss_shift", "confirm"), ("ghost", "confirm"),
                       ("retry", "diverge"), ("long_shadow_down", "confirm")):
      trip = nc.Trip("east", "left", "close", 3.2)
      row = cm.replay(trip, scene, arm)
      expected = self.results[("east", "left", "close", 3.2, scene, arm)]
      self.assertEqual({k: "" if v is None else str(round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, expected)

  def test_first_pass_failure_not_confused_with_second_pass_success(self):
    for arm, wrong, blank in (("original", 64, 0), ("diverge", 20, 0), ("confirm", 28, 0)):
      clean = [r for r in self.rows if r["scene"] == "miss" and r["side"] == "left" and r["arm"] == arm]
      self.assertEqual(len(clean), 8)
      self.assertEqual(sum(int(r["ring_ticks"]) for r in clean), 272)
      self.assertEqual(sum(int(r["ring_wrong"]) for r in clean), wrong)
      self.assertEqual(sum(int(r["ring_blank"]) for r in clean), blank)
      for r in clean:
        self.assertTrue(r["visit_s"])
        self.assertLess(abs(float(r["gate_err_m"])), .01)
        self.assertEqual(r["false_visit"], "0")
    for r in self.rows:
      if r["scene"] == "shift":
        self.assertEqual(r["requests"], "0")
        self.assertLess(float(r["gate_err_m"]), -3.)
      if r["scene"] == "miss_shift" and r["side"] == "left":
        self.assertEqual(abs(float(r["gate_err_m"])) > 3., r["arm"] == "original")

  def test_false_requests_and_false_arrival(self):
    for arm, errors, lost in (("original", 0, 0), ("diverge", 64, 32), ("confirm", 32, 16)):
      follows = [r for r in self.rows if r["scene"] in cm.FOLLOWS and r["arm"] == arm]
      self.assertEqual(len(follows), 112)
      self.assertEqual(sum(bool(r["request_s"]) for r in follows), errors)
      self.assertEqual(sum(not r["visit_s"] for r in follows), lost)
      for r in follows:
        if r["scene"] in ("follow", "noise", "shift"):
          self.assertFalse(r["request_s"])
        if r["scene"] == "long_shadow_down" and arm != "original":
          self.assertEqual(r["exit_bad"], r["exit_ticks"])
          self.assertFalse(r["visit_s"])
    for r in self.rows:
      phantom = r["scene"] == "ghost"
      self.assertEqual(int(r["false_visit"]), int(phantom))
      self.assertEqual(int(r["false_remove"]), int(phantom))
      if phantom:
        self.assertGreater(float(r["visit_gap_m"]), 25.)
        self.assertGreater(int(r["remove_s"]), int(r["visit_s"]))

  def test_all_left_table_denominators_and_no_route_cost(self):
    self.assertEqual(sum(int(r["end_s"]) + 1 for r in self.rows), 39924)
    expected = {"miss_noise": ((64, 0), (20, 0), (28, 0)), "miss_gap": ((52, 12), (52, 12), (52, 12)),
                "miss_shift": ((272, 0), (36, 0), (44, 0)), "retry": ((64, 0), (20, 80), (28, 80)),
                "down": ((64, 0), (20, 252), (28, 244))}
    for scene, pairs in expected.items():
      for arm, (wrong, blank) in zip(("original", "diverge", "confirm"), pairs, strict=True):
        subset = [r for r in self.rows if r["scene"] == scene and r["side"] == "left" and r["arm"] == arm]
        self.assertEqual(len(subset), 8)
        self.assertEqual(sum(int(r["ring_ticks"]) for r in subset), 272)
        self.assertEqual(sum(int(r["ring_wrong"]) for r in subset), wrong)
        self.assertEqual(sum(int(r["ring_blank"]) for r in subset), blank)
        if scene == "down" and arm != "original":
          self.assertEqual(sum(int(r["no_route"]) for r in subset), 44)
          self.assertFalse(any(r["visit_s"] or r["gate_err_m"] for r in subset))
