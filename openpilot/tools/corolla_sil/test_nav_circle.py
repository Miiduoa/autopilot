"""Independent geometric controls, causality checks and archived paired roundabout evidence."""
import csv
from itertools import product
from math import pi
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point


def exit_banner(meters: float, text: str = "Exit 2") -> nc.Banner:
  return nc.Banner(nc.EXIT, "right", text, meters)


class TestCircle(unittest.TestCase):
  def test_geometry_against_cardinal_points(self):
    r = 64. / pi
    for entry, sign in (("west", 1.), ("east", -1.)):
      for side, north, number in (("left", 1., 6), ("right", -1., 2)):
        trip = nc.Trip(entry, side, "close", 4.)
        steps = nc.route(trip, False)
        self.assertEqual(steps[1]["maneuver"]["exit"], number)
        self.assertEqual([step["maneuver"]["type"] for step in steps], ["depart", "roundabout", nc.EXIT, "arrive"])
        self.assertEqual(steps[1]["bannerInstructions"][0]["primary"]["text"], f"Exit {number}")
        corners = [step["geometry"]["coordinates"][0] for step in steps]
        expected = [[-r - 40., 0.], [-r, 0.], [0., north * r], [0., north * (r + 48.)]]
        np.testing.assert_allclose(local_meters(corners, _point(0.)), sign * np.array(expected), atol=.0001)
        self.assertAlmostEqual(steps[1]["distance"], r * pi * (.5 if side == "right" else 1.5), delta=.01)
        self.assertAlmostEqual(trip.gate(trip.target) * 4., 40. + trip.target - 4.)
        for i in range(3):
          self.assertEqual(steps[i]["geometry"]["coordinates"][-1], corners[i + 1])

  def test_receiver_only_uses_local_service_and_preserves_no_fix(self):
    trip = nc.Trip("west", "right", "close", 4.)
    with patch.object(nc.navd.requests, "get", side_effect=AssertionError("external HTTP")) as external:
      streams, request, visited = nc.replay(trip, "gps_gap")
      external.assert_not_called()
    self.assertTrue(visited)
    self.assertIsNone(request)
    raw = streams["raw"]
    self.assertEqual(raw[0], nc.Banner("roundabout", "right", "Exit 2", 40.))
    self.assertEqual(raw[13].kind if raw[13] else None, nc.EXIT)
    for stream in streams.values():
      self.assertIsNone(stream[17])
      self.assertIsNotNone(stream[18])

  def test_previous_banner_expires_and_does_not_override_a_new_exit(self):
    check = nc.Check()
    self.assertEqual(check.update(exit_banner(16.), 4.), exit_banner(16.))
    self.assertEqual(check.update(exit_banner(4.), 4.), exit_banner(12.))
    self.assertIsNone(check.update(exit_banner(0.), 4.))
    self.assertEqual(check.update(exit_banner(4.), 4.), exit_banner(4.))
    self.assertEqual(check.update(exit_banner(0.), 4.), exit_banner(0.))
    self.assertIsNone(check.update(exit_banner(0.), 4.))
    self.assertIsNone(check.update(exit_banner(12.), 4.))
    new = exit_banner(15., "Exit 3")
    self.assertEqual(check.update(new, 4.), new)
    self.assertIsNone(check.update(None, 4.))
    self.assertEqual(check.update(exit_banner(1.), 4.), exit_banner(1.))
    self.assertIsNone(check.update(nc.Banner("arrive", "", "Destination", 14.), 4.))

  def test_distance_and_speed_thresholds(self):
    self.assertTrue(nc.cue(exit_banner(8.)))
    self.assertFalse(nc.cue(exit_banner(8.01)))
    self.assertFalse(nc.cue(nc.Banner("roundabout", "right", "Exit 2", 0.)))
    check = nc.Check()
    check.update(exit_banner(16.), 4.)
    self.assertEqual(check.update(exit_banner(9.), 4.), exit_banner(9.))
    self.assertEqual(check.update(exit_banner(1.99), 4.), exit_banner(5.))
    for increase, distance in ((3., 10.5), (3.01, 4.)):
      guard = nc.Check(guard=True)
      guard.update(exit_banner(16.), 4.)
      self.assertEqual(guard.update(exit_banner(4.), 4. + increase), exit_banner(distance))
      self.assertIsNone(guard.update(exit_banner(4.), float("nan")))

  def test_no_future_position_used_for_same_prefix(self):
    trip = nc.Trip("east", "left", "close", 4.)
    cutoff = trip.gate(96.)
    clean = nc.replay(trip, "clean")[0]
    lag = nc.replay(trip, "lag")[0]
    for method, samples in clean.items():
      self.assertEqual(samples[:cutoff], lag[method][:cutoff])
    self.assertNotEqual(clean["raw"][cutoff], lag["raw"][cutoff])
    self.assertTrue(nc.cue(lag["guard"][cutoff]))
    self.assertFalse(nc.cue(lag["raw"][cutoff]))

  def test_missed_exit_recompute_and_unchanged_projection(self):
    # At 4 m/s, four fixes beyond 25 m from the end of a 90 degree arc are s=60, 64, 68, 72.
    raw, request, visited = nc.replay(nc.Trip("west", "right", "close", 4.), "miss")
    self.assertFalse(visited)
    self.assertEqual(request, 28)
    self.assertTrue(nc.cue(raw["raw"][19]))
    self.assertIsNone(raw["guard"][19])
    self.assertIsNotNone(raw["raw"][24])
    self.assertEqual(raw["raw"][25:29], [None] * 4)
    # Missing a 270 degree exit keeps every point close to at least one end of the current arc.
    streams, request, visited = nc.replay(nc.Trip("west", "left", "close", 4.), "miss")
    self.assertIsNone(request)
    self.assertFalse(visited)
    self.assertTrue(all(streams["raw"]))
    last = streams["raw"][-1]
    self.assertIsNotNone(last)
    if last is not None:
      self.assertAlmostEqual(last.meters, 84., delta=.01)


class TestCircleEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/nav_circle.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))

  def test_full_grid_and_exit_gate(self):
    self.assertEqual(len(self.rows), 160)
    keys = {(r["entry"], r["side"], r["layout"], float(r["speed_mps"]), r["fault"]) for r in self.rows}
    self.assertEqual(keys, set(product(nc.ENTRIES, nc.SIDES, nc.LAYOUTS, nc.SPEEDS, nc.FAULTS)))
    for r in self.rows:
      speed = float(r["speed_mps"])
      gate = float(r["gate_s"])
      self.assertEqual(r["side"], r["entry_side"])
      self.assertEqual(float(r["entry_m"]), 40.)
      distance = (72. if r["side"] == "right" else 136.) - speed * gate
      self.assertAlmostEqual(distance, float(r["truth_m"]))
      self.assertTrue(4. - 1e-6 <= distance < 4. + speed)
      self.assertEqual(int(r["visited"]), int(r["fault"] != "miss"))
      for method in ("raw", "check", "guard"):
        text = r[method + "_gate_text"]
        measured = r[method + "_gate_m"]
        if measured:
          self.assertAlmostEqual(float(measured) - distance, float(r[method + "_gate_err_m"]))
        else:
          self.assertFalse(text or r[method + "_gate_err_m"])
        matched = r[method + "_first"] == r["target"] and text == "Exit " + r["target"]
        self.assertEqual(int(r[method + "_match"]), int(matched))

  def test_replays_match_evidence(self):
    for fault in ("jump", "speed_jump", "linked", "miss"):
      trip = nc.Trip("east", "left", "close", 3.2)
      row, = [r for r in self.rows if (r["entry"], r["side"], r["layout"], r["speed_mps"], r["fault"]) == ("east", "left", "close", "3.2", fault)]
      actual = nc.score(trip, fault)
      self.assertEqual({k: "" if v is None else str(round(v, 4) if isinstance(v, float) else v) for k, v in actual.items()}, row)

  def test_matched_counts_include_regressions_and_wrong_ordinal(self):
    modes = ("raw", "check", "guard")
    expected = {"clean": (16, 16, 16), "noise": (16, 16, 16), "jump": (8, 16, 16), "lag": (0, 16, 16),
                "bias": (8, 0, 0), "gps_gap": (0, 0, 0), "speed_jump": (16, 0, 16), "linked": (8, 0, 8),
                "wrong_text": (0, 0, 0), "miss": (16, 16, 16)}
    for fault, totals in expected.items():
      subset = [r for r in self.rows if r["fault"] == fault]
      self.assertEqual(len(subset), 16)
      self.assertEqual(tuple(sum(int(r[m + "_match"]) for r in subset) for m in modes), totals)
    for method, early, absent, gain, lost in (("raw", 24, 32, 0, 0), ("check", 24, 40, 24, 32), ("guard", 16, 24, 24, 8)):
      self.assertEqual(sum(int(r[method + "_first"]) < int(r["target"]) for r in self.rows if r[method + "_first"]), early)
      self.assertEqual(sum(not r[method + "_first"] for r in self.rows), absent)
      self.assertEqual(sum(r["raw_match"] == "0" and r[method + "_match"] == "1" for r in self.rows), gain)
      self.assertEqual(sum(r["raw_match"] == "1" and r[method + "_match"] == "0" for r in self.rows), lost)
      for r in self.rows:
        self.assertEqual(r["entry_text"] == "Exit " + r["target"], r["fault"] != "wrong_text")
        if r["fault"] == "wrong_text":
          self.assertEqual(r[method + "_first"], r["target"])
          self.assertEqual(r[method + "_gate_text"], "Exit " + str(int(r["target"]) + 1))
        if r["fault"] == "bias" and method != "raw":
          self.assertEqual(r[method + "_gate_m"], "")

  def test_missing_a_turn_is_scored_separately(self):
    self.assertEqual(sum(int(r["end_s"]) + 1 for r in self.rows), 7008)
    self.assertEqual(sum(int(r["later_gates"]) for r in self.rows), 16)
    for mode, total in (("raw", 8), ("check", 4), ("guard", 4)):
      self.assertEqual(sum(int(r[mode + "_later"] or 0) for r in self.rows), total)
    for r in self.rows:
      if r["fault"] == "miss" and r["side"] == "right":
        self.assertEqual(r["reroute_s"], "28" if float(r["speed_mps"]) == 4. else "34")
      else:
        self.assertFalse(r["reroute_s"])
