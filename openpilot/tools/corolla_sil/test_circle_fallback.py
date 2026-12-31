"""Geometry, causal cache lifetime and comparative evidence for NoRoute replay."""
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil import circle_fallback as cf
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point

ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"
GOAL = _point(40., 48.)


def memory():
  arc = np.array([_point(0.), _point(40.)])
  return cf.Snapshot(GOAL, arc, np.array([arc[-1], GOAL]), 0)


def read(name):
  with (ROOT / name).open(newline="") as f:
    return list(csv.DictReader(f))


class TestFallback(unittest.TestCase):
  def test_unverified_only_and_expiry(self):
    snap = memory()
    self.assertEqual(snap.hints(1, GOAL, _point(8.))["match"].state, "blank")
    self.assertEqual(snap.hints(2, GOAL, _point(12.))["match"].state, "blank")
    at3 = snap.hints(3, GOAL, _point(16.))
    self.assertEqual(at3["empty"].state, "blank")
    for m in ("project", "match", "radial"):
      self.assertEqual(at3[m].state, "unverified")
      self.assertAlmostEqual(at3[m].unverified_m or -1., 24., places=4)
    self.assertEqual(snap.hints(40, GOAL, _point(20.))["project"].state, "unverified")
    self.assertTrue(all(n.state == "blank" for n in snap.hints(41, GOAL, _point(24.)).values()))

  def test_no_reuse_after_changed_or_cancelled_destination(self):
    for goal in (None, _point(40., -48.)):
      snap = memory()
      self.assertTrue(all(n.state == "blank" for n in snap.hints(1, goal, _point(4.)).values()))
      self.assertTrue(all(n.state == "blank" for n in snap.hints(2, GOAL, _point(8.)).values()))

  def test_continuity_after_bad_observation(self):
    for tick, position in ((3, None), (3, _point(12., 3.1)), (3, _point(7.)), (3, _point(16.)), (4, _point(12.))):
      snap = memory()
      snap.hints(1, GOAL, _point(4.))
      snap.hints(2, GOAL, _point(8.))
      interrupted = snap.hints(tick, GOAL, position)
      self.assertEqual(interrupted["match"].state, "blank")
      self.assertEqual(interrupted["project"].state, "blank" if position is None else "unverified")
      self.assertEqual(snap.hints(tick + 1, GOAL, _point(16.))["match"].state, "blank")
    snap = memory()
    for t in range(1, 6):
      self.assertEqual(snap.hints(t, GOAL, _point(4.))["match"].state, "blank")

  def test_real_route_shapes_and_undetectable_common_error(self):
    for scene, radial, shortened in (("down", True, False), ("shift", False, True),
                                     ("skew", False, False), ("common", True, True)):
      steps = cf.planned(nc.Trip("east", "left", "close", 4.), scene)
      geometry = [navd.step_geometry(step) for step in steps]
      snap = cf.Snapshot(steps[-1]["maneuver"]["location"], geometry[1], geometry[2], 0)
      self.assertEqual(snap.radial, radial)
      self.assertAlmostEqual(snap.length, 84. if shortened else 96., delta=.02)
      # A snapshot must survive route clearing/replacement without sharing geometry.
      geometry[1].fill(0.)
      self.assertTrue(np.all(snap.arc != 0.))

  def test_no_change_to_engine_and_no_early_access_to_recovery(self):
    trip = nc.Trip("west", "left", "close", 4.)
    with patch.object(navd.requests, "get", side_effect=AssertionError("No external HTTP")) as external:
      failed, all_frames = cf.replay(trip, "down")
      recovered, first_ten = cf.replay(trip, "retry")
      restored_ghost, before_wrong_arrival = cf.replay(trip, "restore_ghost")
      self.assertEqual(recovered["restored_s"] - recovered["request_s"], 10)
      self.assertEqual(first_ten, all_frames[:10])
      self.assertEqual(first_ten, before_wrong_arrival)
      self.assertGreater(restored_ghost["visited_s"], restored_ghost["restored_s"])
      self.assertEqual(restored_ghost["false_remove"], 1)
      self.assertFalse(failed["visited_s"] or failed["removed_s"])
      self.assertTrue(recovered["visited_s"])
      # Suppress every supplemental note. Engine requests and destination state must be identical.
      with patch.object(cf.Snapshot, "hints", return_value=dict.fromkeys(cf.METHODS, cf.Note())):
        self.assertEqual(cf.replay(trip, "retry")[0], recovered)
        self.assertEqual(cf.replay(trip, "down")[0], failed)
        self.assertEqual(cf.replay(trip, "restore_ghost")[0], restored_ghost)
      external.assert_not_called()

  def test_same_input_with_opposite_physical_truth(self):
    trip = nc.Trip("west", "left", "close", 4.)
    _, blind = cf.replay(trip, "phantom")
    _, ring = cf.replay(trip, "down")
    self.assertEqual(blind, ring[:len(blind)])
    self.assertTrue(any(x.notes["radial"].unverified_m is not None for x in blind))

  def test_clamped_endpoint_counterexample(self):
    trip = nc.Trip("west", "left", "close", 3.2)
    _, frames = cf.replay(trip, "down")
    by_time = {frame.t: frame.notes for frame in frames}
    # The second exit is reached at t=82.5, so the next fix is 1.6 m along the departure road.
    self.assertAlmostEqual(by_time[82]["match"].unverified_m or 0., 1.6, delta=.001)
    self.assertEqual(by_time[83]["radial"].unverified_m, 0.)
    self.assertEqual(by_time[83]["radial"].state, "unverified")
    self.assertEqual(by_time[84]["radial"].state, "blank")


class TestFallbackEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("circle_fallback.csv")
    cls.by_case = {(r["entry"], r["side"], float(r["speed_mps"]), r["scene"]): r for r in cls.rows}

  def test_complete_partitions_and_retained_invalid_status(self):
    self.assertEqual(len(self.rows), 112)
    self.assertEqual(set(self.by_case), set(product(nc.ENTRIES, nc.SIDES, nc.SPEEDS, cf.SCENES)))
    for r in self.rows:
      n = int(r["invalid_ticks"])
      self.assertEqual(n, int(r["empty_missing"]))
      for method in cf.METHODS:
        self.assertEqual(sum(int(r[method + key]) for key in ("_good", "_wrong", "_missing")), n)
        self.assertLessEqual(int(r[method + "_near_ok"]), min(int(r["near"]), int(r[method + "_good"])))
        self.assertLessEqual(int(r[method + "_false_near"]), n - int(r["near"]))
        self.assertGreaterEqual(int(r[method + "_missing"]), max(int(r["expired"]), int(r["no_fix"])))
      for metric in ("_good", "_wrong", "_false_near", "_near_ok"):
        self.assertLessEqual(int(r["radial" + metric]), int(r["match" + metric]))
        self.assertLessEqual(int(r["match" + metric]), int(r["project" + metric]))
      if r["scene"] in ("follow", "success"):
        self.assertEqual(n, 0)
      if r["scene"] == "cancel":
        self.assertGreater(int(r["cancel_ticks"]), 0)
      if r["scene"] in ("retry", "restore_ghost"):
        self.assertEqual(n, 10)
        self.assertEqual(int(r["restored_s"]) - int(r["request_s"]), 10)
      self.assertEqual(r["false_visit"] == "1", r["scene"] == "restore_ghost")
      self.assertEqual(r["false_remove"] == "1", r["scene"] == "restore_ghost")
      if r["no_route"] != "0" and not r["restored_s"]:
        self.assertFalse(r["visited_s"] or r["removed_s"])

  def test_inherited_service_and_arrival_behavior(self):
    count = 0
    for row in read("circle_missed.csv"):
      if (row["arm"] == "confirm" and row["layout"] == "close" and
          row["scene"] in ("follow", "miss", "down", "retry", "long_shadow_down")):
        scene = {"miss": "success", "long_shadow_down": "shadow"}.get(row["scene"], row["scene"])
        current = self.by_case[(row["entry"], row["side"], float(row["speed_mps"]), scene)]
        for key in ("request_s", "requests", "no_route", "false_visit", "false_remove"):
          self.assertEqual(current[key], row[key])
        self.assertEqual(current["visited_s"], row["visit_s"])
        self.assertEqual(current["restored_s"], row["adopt_s"])
        count += 1
    self.assertEqual(count, 40)

  def test_saved_rows_against_replay(self):
    for scene in ("common", "gap", "skew", "restore_ghost"):
      row = cf.score(nc.Trip("east", "right", "close", 3.2), scene)
      self.assertEqual({k: "" if v is None else str(v) for k, v in row.items()}, self.by_case[("east", "right", 3.2, scene)])

  def test_outage_denominators_and_tradeoffs(self):
    def totals(keys, scene=None):
      return tuple(sum(int(r[k]) for r in self.rows if scene is None or r["scene"] == scene) for k in keys)

    self.assertEqual(totals(("invalid_ticks", "near", "out", "no_fix", "expired", "cancel_ticks")),
                     (3156, 168, 1044, 32, 476, 252))
    for method, counts in (("empty", (0, 0, 3156, 0, 0)), ("project", (830, 1818, 508, 962, 132)),
                           ("match", (669, 257, 2230, 65, 95)), ("radial", (533, 141, 2482, 37, 71))):
      self.assertEqual(totals([f"{method}_{name}" for name in ("good", "wrong", "missing", "false_near", "near_ok")]), counts)
    self.assertEqual(totals(("match_wrong", "radial_wrong"), "shift"), (112, 0))
    self.assertEqual(totals(("match_good", "radial_good"), "skew"), (136, 0))
    self.assertEqual(totals(("match_wrong", "radial_wrong"), "common"), (112, 112))
    self.assertEqual(totals(("match_wrong", "radial_wrong"), "phantom"), (16, 16))
