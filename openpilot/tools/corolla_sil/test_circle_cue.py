"""Check receiver vetoes, delayed correspondence, navigation replay and paired roundabout outcomes."""
import csv
from itertools import product
from math import hypot, nan
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import circle_arrival as ca
from openpilot.tools.corolla_sil import circle_cue as cc
from openpilot.tools.corolla_sil import circle_missed as cm
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point

ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"


def read(stem):
  with (ROOT / (stem + ".csv")).open(newline="") as f:
    return list(csv.DictReader(f))


def key(r):
  return r["entry"], r["side"], float(r["speed_mps"]), r["road"], r["fault"]


class TestReceiver(unittest.TestCase):
  def test_veto_cannot_turn_silence_into_guidance(self):
    self.assertIsNone(cc.display(None, True, 0.))
    for distance in (0., 5.):
      raw = cc.Cue("arrive", "", distance)
      self.assertIsNone(cc.display(raw, False, 0.))
      self.assertIsNone(cc.display(raw, True, 5.01))
      self.assertIsNone(cc.display(raw, True, nan))
      self.assertIs(cc.display(raw, True, 5.), raw)
    for raw in (cc.Cue("arrive", "", 5.01), cc.Cue("turn", "right", 0.)):
      self.assertIs(cc.display(raw, False, 30.), raw)

  def test_disagreement_must_precede_two_matched_samples_off_route(self):
    route = object()

    def ask(check, t, difference, deviation=7., path=route):
      return check.update(t, path, (0., 0.), ca.Trace(t, ((difference, 0.),)), deviation, 3.2)

    for conflict, first, last, expected in ((10., 7., 7., False), (10.1, 6., 7., False), (11., 7., 6., False), (11., 7., 7., True)):
      check = cc.Rejoin()
      self.assertFalse(ask(check, 0, conflict))
      self.assertFalse(ask(check, 1, 5., first))
      self.assertEqual(ask(check, 2, 5., last), expected)
    for interruption in ("gap", "route", "expired", "missing"):
      check = cc.Rejoin()
      ask(check, 0, 12.)
      ask(check, 1, 2.)
      if interruption == "gap":
        self.assertFalse(ask(check, 3, 0.))
      elif interruption == "route":
        self.assertFalse(ask(check, 2, 0., path=object()))
      elif interruption == "expired":
        for t in range(2, 10):
          self.assertFalse(ask(check, t, 7.))
        self.assertFalse(ask(check, 10, 2.))
        self.assertFalse(ask(check, 11, 2.))
      else:
        self.assertFalse(check.update(2, route, (0., 0.), None, 10., 3.2))
        self.assertFalse(ask(check, 3, 0.))

  def test_delayed_match_uses_capture_time_and_rechecks_current_fix(self):
    for age, end, dev, expected in ((0, 19., 7., False), (2, 19., 7., True), (2, 19.01, 7., False), (2, 19., 6., False)):
      route = object()
      check = cc.Rejoin(age)
      result = []
      for t, gps in enumerate((0., 4., 8., 12., end)):
        # Samples captured at 0, 1, 2 arrive at 2, 3, 4. Last displacement limit is 2 * 4 + 3.
        burst = ca.Trace(t - 2, (((12., 4., 8.)[t - 2], 0.),)) if t >= 2 else None
        result.append(check.update(t, route, (gps, 0.), burst, 7. if t < 4 else dev, 4.))
      self.assertEqual(result, [False] * 4 + [expected])
    check = cc.Rejoin(2)
    self.assertFalse(check.update(0, object(), (0., 0.), ca.Trace(1, ((15., 0.),)), 7., 4.))
    self.assertIsNone(check.conflict)

  def test_map_connects_the_physical_corner_and_goal(self):
    for entry, side in product(nc.ENTRIES, nc.SIDES):
      trip = nc.Trip(entry, side, "close", 4.)
      goal = nc.route(trip, False)[-1]["maneuver"]["location"]
      branch = _point(*cc.detour_pose(trip, cc.BEND - 11.)[:2])
      corner = _point(*cc.detour_pose(trip, cc.BEND)[:2])
      leg = _point(*cc.detour_pose(trip, cc.FINISH - 7.)[:2])
      path = cc.replacement(branch, goal)
      self.assertEqual([step["maneuver"]["type"] for step in path], ["depart", "turn", "arrive"])
      self.assertEqual(path[1]["maneuver"]["modifier"], "right")
      self.assertAlmostEqual(path[0]["distance"], 11., delta=.001)
      self.assertLess(hypot(*local_meters(path[0]["geometry"]["coordinates"][-1], corner)), .001)
      self.assertAlmostEqual(path[1]["distance"], cc.FINISH - cc.BEND, delta=.001)
      self.assertEqual(path[-1]["maneuver"]["location"], goal)
      link = cc.replacement(leg, goal)
      self.assertEqual(len(link), 2)
      self.assertAlmostEqual(link[0]["distance"], 7., delta=.001)
      self.assertEqual(cc.replacement(cm.CENTER, goal), [])

  def test_independent_motion_turns_once_and_stays_causal(self):
    for entry, side, speed in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS):
      trip = nc.Trip(entry, side, "close", speed)
      x0, y0, bearing = trip.position(-nc.APPROACH)
      motion = ca.Integrator(bearing)
      for t in range(1, 112):
        if cc.station(trip, t) < 28.:
          self.assertEqual(cc.fix(trip, "detour", "early", t), cc.fix(trip, "detour", "late", t))
        block = cc.measured(trip, "detour", "mid", t)
        assert block is not None
        self.assertEqual(block, cc.measured(trip, "detour", "lag2", t + 2))
        motion.consume(block)
        x, y, _ = cc.detour_pose(trip, cc.station(trip, t))
        self.assertLess(hypot(motion.x - x + x0, motion.y - y + y0), .6)

  def test_invalid_plan_rejected(self):
    for road, fault, method in (("unknown", "clean", "mask"), ("ghost", "unknown", "wait"),
                                ("detour", "early", "pair"), ("detour", "retry_lag", "wait")):
      with self.assertRaises(ValueError):
        cc.replay(nc.Trip("west", "left", "close", 4.), road, fault, method)


class TestCueEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("circle_cue")
    cls.data = {(*key(r), r["method"]): r for r in cls.rows}

  def test_complete_pairs_and_distinct_counters(self):
    expected = {(e, s, v, road, f, m) for e, s, v in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS)
                for road, faults in cc.SCENES.items() for f, m in product(faults, cc.METHODS)}
    self.assertEqual(len(expected), 528)
    expected.update((e, s, v, road, f, m) for e, s, v in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS)
                    for road, faults in cc.DELAYED.items() for f, m in product(faults, ("reroute", "pair")))
    self.assertEqual(len(expected), 640)
    self.assertEqual(set(self.data), expected)
    self.assertEqual(len(self.rows), len(expected))
    self.assertEqual(sum(int(r["ticks"]) for r in self.rows), 61152)
    for k, r in self.data.items():
      main = self.data[*k[:-1], "reroute"]
      for field in ("ticks", "near_s", "near_n", "turn_n", "restored_s"):
        self.assertEqual(r[field], main[field])
      for w in ("turn", "near"):
        self.assertLessEqual(int(r[w + "_ok"]) + int(r[w + "_blank"]), int(r[w + "_n"]))
      self.assertLessEqual(int(r["pre_far"]), int(r["pre_bad"]))
      self.assertEqual(bool(r["zero_s"]), any(int(r[f]) for f in ("pre_bad", "post_bad", "near_zero")))
      self.assertEqual(bool(r["ok_s"]), bool(int(r["near_ok"])))
      if r["ok_s"]:
        self.assertGreaterEqual(int(r["ok_s"]), int(r["near_s"]))
      if r["ready_s"]:
        self.assertGreater(int(r["ready_s"]), int(r["restored_s"]))
      if r["method"] == "mask":
        old = self.data[*k[:-1], "wait"]
        for field in ("requests", "no_route", "visit_s", "remove_s"):
          self.assertEqual(r[field], old[field])
        for field in ("pre_bad", "post_bad", "near_ok"):
          self.assertLessEqual(int(r[field]), int(old[field]))
        self.assertGreaterEqual(int(r["near_blank"]), int(old["near_blank"]))

  def test_reproduce_prior_wait_method_before_and_after_deletion(self):
    old = [r for r in read("circle_arrival") if r["method"] == "wait" and (*key(r), "wait") in self.data]
    self.assertEqual(len(old), 88)
    for row in old:
      repeated = self.data[*key(row), "wait"]
      for field in ("requests", "no_route", "visit_s", "remove_s", "zero_s", "zero_gap_m"):
        self.assertEqual(repeated[field], row[field])
      self.assertEqual(min(int(repeated["ticks"]), int(repeated["remove_s"] or 1000) + 1), int(row["ticks"]))

  def test_three_primary_methods_have_distinct_costs(self):
    for method, early, over, post, correct, blank, turns, recovery, calls in (
        ("wait", 928, 920, 704, 368, 0, 0, 0, 220), ("mask", 48, 40, 0, 188, 180, 0, 0, 220),
        ("reroute", 48, 40, 0, 168, 200, 64, 44, 308)):
      group = [r for r in self.rows if r["method"] == method and r["fault"] in cc.SCENES[r["road"]]]
      self.assertEqual(len(group), 176)
      totals = tuple(sum(int(r[col]) for r in group) for col in ("pre_bad", "pre_far", "post_bad", "near_ok", "near_blank", "turn_ok", "requests"))
      self.assertEqual(totals, (early, over, post, correct, blank, turns, calls))
      self.assertEqual(sum(bool(r["ready_s"]) for r in group), recovery)
      self.assertEqual(sum(int(r["near_n"]) for r in group), 368)
      self.assertEqual(sum(int(r["turn_n"]) for r in group), 280)
      self.assertEqual(sum(int(r["early_remove"]) for r in group), 24)
      self.assertEqual(sum(int(r["pre_bad"]) > 0 for r in group), 128 if method == "wait" else 24)
      self.assertEqual(sum(int(r["off_turn"]) for r in group), 44 if method == "reroute" else 0)
      self.assertEqual(sum(int(r["ticks"]) for r in group), 16800)

  def test_shared_errors_and_no_route_survive_the_recheck(self):
    for r in self.rows:
      if r["method"] != "reroute":
        continue
      if (r["road"], r["fault"]) in (("ghost", "linked"), ("fork4", "clean"), ("fork6", "anchor")):
        self.assertGreater(int(r["pre_bad"]), 0)
      if r["road"] == "ghost" and r["fault"] in ("restore", "clean"):
        self.assertFalse(r["zero_s"])
      if r["fault"] in ("early", "mid"):
        self.assertEqual(r["turn_ok"], r["turn_n"])
        self.assertEqual(int(r["ready_s"]) - int(r["restored_s"]), 2)
      if r["fault"] == "down":
        self.assertFalse(r["ready_s"] or r["adopt_s"] or r["visit_s"])
        self.assertEqual(r["near_blank"], r["near_n"])
      if r["fault"] == "retry":
        self.assertEqual(int(r["adopt_s"]) - int(r["extra_s"]), 10)
      if r["fault"] == "dual":
        self.assertTrue(r["extra_s"])
        self.assertGreater(int(r["off_turn"]), 0)

  def test_delayed_evidence_may_restore_or_cost_navigation(self):
    pairs = [(r, self.data[*k[:-1], "reroute"]) for k, r in self.data.items() if r["method"] == "pair"]
    self.assertEqual(len(pairs), 64)
    for i, expected in enumerate(((124, 24, 20, 24, 28), (76, 12, 0, 0, 0))):
      totals = [sum(int(p[i][field]) for p in pairs) for field in ("requests", "no_route", "turn_ok", "off_turn")]
      self.assertEqual((*totals, sum(bool(p[i]["ready_s"]) for p in pairs)), expected)
    for paired, ordinary in pairs:
      self.assertFalse(ordinary["extra_s"])
      if paired["road"] == "detour" and paired["fault"] == "lag2":
        self.assertEqual(int(paired["extra_s"]) - int(paired["restored_s"]), 3)
        self.assertEqual(int(paired["ready_s"]) - int(paired["restored_s"]), 4)
        self.assertGreater(int(paired["turn_ok"]), 0)
        self.assertFalse(ordinary["ready_s"])
      if paired["fault"] == "dual_lag":
        self.assertFalse(paired["extra_s"])
      if paired["fault"] == "dual_long":
        self.assertTrue(paired["extra_s"])
        self.assertGreater(int(paired["off_turn"]), 0)
        self.assertFalse(int(ordinary["off_turn"]))
      if paired["fault"] == "retry_lag" and paired["speed_mps"] == "4.0":
        self.assertFalse(paired["visit_s"])
        self.assertTrue(ordinary["visit_s"])

  def test_one_detour_geometry_and_timing(self):
    # West entry, left target, 4 m/s: second opportunity at (40 + 96 + 128) / 4 = 66 s.
    row = self.data["west", "left", 4., "detour", "mid", "reroute"]
    self.assertEqual(tuple(int(row[k]) for k in ("restored_s", "extra_s", "adopt_s", "ready_s")), (76, 77, 77, 78))
    self.assertEqual((row["turn_n"], row["turn_ok"]), ("3", "3"))
    # At t=89, station is 92 m and the center has passed the destination by about 2 m.
    self.assertEqual(row["zero_s"], "89")
    self.assertAlmostEqual(float(row["zero_gap_m"]), 2.0462)

  def test_rerun_selected_rows_and_original_messages(self):
    trip = nc.Trip("west", "right", "close", 3.2)
    with patch.object(navd.requests, "get", side_effect=AssertionError("No external requests")) as network:
      wait = cc.replay(trip, "detour", "mid", "wait")
      receiver = cc.replay(trip, "detour", "mid", "mask")
      self.assertEqual(wait.cues, receiver.raw)
      for raw, cue in zip(receiver.raw, receiver.cues, strict=True):
        self.assertTrue(cue is None or cue is raw)
      for road, fault, method in (("ghost", "restore", "wait"), ("lap", "dual", "reroute"), ("detour", "late", "mask"),
                                  ("detour", "early", "reroute"), ("detour", "down", "reroute"), ("detour", "retry_lag", "pair")):
        actual = cc.score(trip, road, fault, method)
        expected = self.data[trip.entry, trip.side, trip.speed, road, fault, method]
        self.assertEqual(expected, {k: "" if v is None else str(round(v, 4) if isinstance(v, float) else v) for k, v in actual.items()})
      network.assert_not_called()
