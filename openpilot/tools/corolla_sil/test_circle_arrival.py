"""Timing, independent motion and report checks for the desktop arrival replay."""
import csv
from itertools import product
from math import hypot, nan
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil import circle_arrival as ca
from openpilot.tools.corolla_sil import nav_circle as nc

ROOT = Path(__file__).resolve().parents[3] / "docs/altis/research"


def load(stem):
  with (ROOT / (stem + ".csv")).open(newline="") as f:
    return list(csv.DictReader(f))


def count(rows, key):
  return sum(int(r[key]) for r in rows)


class TestIndependentMotion(unittest.TestCase):
  def test_directions_zero_and_bad_packets(self):
    motion = ca.Integrator(90.)
    delta = ((1., 0.), (1., 90.), (1., 90.), (0., -90.)) + ((0., 0.),) * 6
    trace = motion.consume(ca.Burst(1, delta))
    assert trace is not None
    self.assertEqual(len(trace.points), 11)
    self.assertAlmostEqual(trace.points[-1][0], 0.)
    self.assertAlmostEqual(trace.points[-1][1], 1.)
    self.assertIsNone(motion.consume(ca.Burst(3, delta)))
    self.assertIsNone(motion.consume(ca.Burst(2, delta)))
    for bad in (delta[:9], ((-1., 0.),) * 10, ((0., nan),) * 10):
      self.assertIsNone(ca.Integrator(0.).consume(ca.Burst(1, bad)))

  def test_no_gps_or_future_position_in_wheel_sensor(self):
    trip = nc.Trip("west", "right", "close", 4.)
    for t in range(72):
      self.assertEqual(ca.fix(trip, "lap", "clean", t), ca.fix(trip, "ghost", "clean", t))
      a = ca.measured(trip, "lap", "clean", t)
      b = ca.measured(trip, "ghost", "clean", t)
      self.assertEqual(a, ca.measured(trip, "ghost", "linked", t))
      if t <= 50:  # 40 + 32 + 128 m; the physical paths are still identical.
        self.assertEqual(a, b)
      if a is not None and b is not None:
        self.assertEqual([x for x, _ in a.increments], [x for x, _ in b.increments])
        self.assertEqual(a, ca.measured(trip, "lap", "lag2", t + 2))
    with patch.object(ca.cm, "sample", side_effect=AssertionError("GPS must not enter the motion fixture")):
      self.assertNotEqual(ca.measured(trip, "lap", "clean", 51), ca.measured(trip, "ghost", "clean", 51))

  def test_integrated_endpoints_against_independent_geometry(self):
    for entry, side, speed, road in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS, ("lap", "ghost")):
      trip = nc.Trip(entry, side, "close", speed)
      x0, y0, bearing = trip.position(-nc.APPROACH)
      motion = ca.Integrator(bearing)
      sign = 1 if entry == "west" else -1
      turn = trip.target + (136 if road == "ghost" else 128)
      for t in range(1, 101):
        burst = ca.measured(trip, road, "clean", t)
        assert burst is not None
        motion.consume(burst)
        x, y, _ = nc.pose(t * speed - nc.APPROACH, turn)
        self.assertLess(hypot(sign * x - x0 - motion.x, sign * y - y0 - motion.y), .4)

  def test_parallel_gap_is_distance_to_already_traveled_path(self):
    trip = nc.Trip("west", "right", "close", 4.)
    # A 12 m diagonal at 30 degrees then a parallel street 6 m away.
    self.assertEqual(ca.closest(trip, "fork6", 50), 48.)
    self.assertAlmostEqual(ca.closest(trip, "fork6", 51), hypot(48. - 2. * 3. ** .5, 2.))
    self.assertAlmostEqual(ca.closest(trip, "fork6", 61), hypot(48. - (6. * 3. ** .5 + 32.), 6.))
    self.assertEqual(ca.closest(trip, "fork6", 63), 6.)
    self.assertEqual(ca.closest(trip, "fork4", 75), 4.)
    self.assertEqual(ca.closest(trip, "lap", 61), 4.)
    self.assertGreater(ca.closest(trip, "ghost", 80), 26.)
    self.assertEqual(ca.closest(trip, "lap", 70), 0.)
    self.assertAlmostEqual(ca.current_gap(trip, "lap", 70), 32.)
    self.assertGreater(ca.current_gap(trip, "ghost", 70), 32.)
    self.assertGreater(ca.current_gap(trip, "fork6", 70), 30.)

  def test_startup_calibration_can_confuse_slow_movement_and_bias(self):
    self.assertEqual(ca.startup("changed"), ca.startup("yaw_minus"))
    moved = ca.startup("creep")
    self.assertEqual(moved[-1][0], .06)
    self.assertEqual(ca.estimate_bias(moved), ca.estimate_bias(ca.startup("yaw_plus")))
    self.assertAlmostEqual(ca.estimate_bias(moved), .08)
    self.assertEqual(ca.estimate_bias(tuple((n / 100., n / 10.) for n in range(51))), 0.)
    with self.assertRaises(ValueError):
      ca.estimate_bias(moved[:-1])
    sensor = ca.Integrator(90., 1.)
    sensor.consume(ca.Burst(1, ((.4, .1),) * 10))
    self.assertAlmostEqual(sensor.x, 4.)
    self.assertAlmostEqual(sensor.y, 0.)

  def test_delayed_confirmation_must_match_pending_stamp_and_route(self):
    route, goal = object(), (3., 4.)
    for age in range(1, 4):
      review = ca.Review(2)
      self.assertIsNone(review.check(5, route, goal, True, True, ca.Trace(6, ((3., 4.),))))
      for dt in range(1, age):
        self.assertIsNone(review.check(5 + dt, route, goal, True, False, None))
      check = review.check(5 + age, route, goal, True, False, ca.Trace(5, ((0., 0.),)))
      self.assertEqual(check, 5. if age <= 2 else None)
      self.assertIsNone(review.check(6 + age, route, goal, True, False, ca.Trace(5, ((0., 0.),))))
    for changed in ((None, None, False), (route, goal, False), (object(), goal, True), (route, (4., 3.), True)):
      review = ca.Review(2)
      review.check(5, route, goal, True, True, None)
      review.check(6, *changed, False, None)
      self.assertIsNone(review.check(7, route, goal, True, False, ca.Trace(5, (goal,))))
    review = ca.Review(2)
    review.check(5, route, goal, True, True, None)
    self.assertIsNone(review.check(7, route, goal, True, False, ca.Trace(5, (goal,))))

  def test_unsupported_combinations(self):
    for road, fault, method in (("lap", "linked", "wait"), ("unknown", "clean", "now"), ("direct", "clean", "unknown")):
      with self.assertRaises(ValueError):
        ca.replay(nc.Trip("east", "left", "close", 4.), road, fault, method)


class TestArrivalReport(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = load("circle_arrival")
    cls.data = {(r["entry"], r["side"], float(r["speed_mps"]), r["road"], r["fault"], r["method"]): r for r in cls.rows}

  def test_grid_timing_and_event_consistency(self):
    expected = {(e, s, v, road, f, m) for e, s, v in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS)
                for road, faults in ca.SCENES.items() for f, m in product(faults, ca.METHODS)}
    expected.update((e, s, v, road, f, m) for e, s, v in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS)
                    for road, faults in ca.CALIBRATION.items() for f, m in product(faults, ("wait", "cal")))
    self.assertEqual(len(expected), 792)
    self.assertEqual(len(expected), len(self.rows))
    self.assertEqual(set(self.data), expected)
    for key, row in self.data.items():
      base = self.data[*key[:-1], "wait" if row["fault"] in ca.BOOT_ONLY else "confirm"]
      for field in ("proposal_s", "zero_s", "zero_gap_m", "adopt_s", "reached_s"):
        self.assertEqual(row[field], base[field])
      wrong = row["road"] in ("fork6", "fork4", "ghost")
      for phase in ("visit", "remove"):
        when, gap = row[phase + "_s"], row[phase + "_gap_m"]
        self.assertEqual(bool(when), bool(gap))
        self.assertEqual(int(row["false_" + phase]), int(bool(gap) and float(gap) > 5.))
        self.assertEqual(int(row["wrong_" + phase]), int(wrong and bool(when)))
        self.assertEqual(int(row["miss_" + phase]), int(not wrong and not when))
      if row["remove_s"]:
        self.assertGreater(int(row["remove_s"]), int(row["visit_s"]))
        self.assertEqual(int(row["ticks"]), int(row["remove_s"]) + 1)
      if row["visit_s"] and row["method"] != "confirm":
        self.assertLessEqual(float(row["min_check_m"]), 5.)
        self.assertLessEqual(int(row["proposal_s"]), int(row["evidence_s"]))
        self.assertEqual(int(row["visit_s"]) - int(row["evidence_s"]), 2 if row["fault"] == "lag2" else 0)

  def test_prior_ghost_and_restored_route_match_original_times(self):
    old = [r for r in load("circle_missed") if r["scene"] == "ghost" and r["arm"] == "confirm"]
    retry = [r for r in load("circle_fallback") if r["scene"] == "restore_ghost"]
    self.assertEqual((len(old), len(retry)), (8, 8))
    for row in old + retry:
      clean = row["scene"] == "ghost"
      key = (row["entry"], row["side"], float(row["speed_mps"]), "ghost", "clean" if clean else "restore")
      base, review = self.data[*key, "confirm"], self.data[*key, "wait"]
      for new, alt in (("visit_s", "visited_s"), ("remove_s", "removed_s"), ("adopt_s", "restored_s")):
        self.assertEqual(base[new], row[new if clean else alt])
      for field in ("requests", "no_route", "false_visit", "false_remove"):
        self.assertEqual(base[field], row[field])
      if clean:
        self.assertEqual(base["visit_gap_m"], row["visit_gap_m"])
      self.assertFalse(review["visit_s"] or review["remove_s"])
      self.assertGreater(float(review["min_check_m"]), 25.)
      self.assertGreater(float(review["zero_gap_m"]), 25.)

  def test_control_costs_and_counterexamples(self):
    def rows(road, fault, method="wait"):
      group = [r for r in self.rows if (r["road"], r["fault"], r["method"]) == (road, fault, method)]
      self.assertEqual(len(group), 8)
      return group

    for road, fault in (("direct", "clean"), ("lap", "clean"), ("lap", "restore"), ("lap", "lag2")):
      self.assertTrue(all(r["visit_s"] and r["remove_s"] for r in rows(road, fault)))
    for r in rows("lap", "lag2"):
      self.assertEqual(int(r["visit_s"]) - int(r["proposal_s"]), 2)
    self.assertEqual(count(rows("lap", "lag2", "now"), "miss_visit"), 8)
    for fault in ("down", "lag3", "missing"):
      self.assertEqual(count(rows("lap", fault), "miss_remove"), 8)
    self.assertEqual(count(rows("ghost", "linked"), "false_remove"), 8)
    self.assertEqual(count(rows("fork4", "clean"), "false_remove"), 0)
    self.assertEqual(count(rows("fork4", "clean"), "wrong_remove"), 8)
    self.assertEqual(count(rows("fork6", "clean"), "wrong_remove"), 0)
    self.assertEqual(count(rows("fork6", "anchor"), "false_remove"), 8)

  def test_primary_totals_exclude_follow_up_and_have_separate_denominators(self):
    self.assertEqual(count(self.rows, "ticks"), 68211)
    for method, false, wrong, missed in (("confirm", 104, 112, 8), ("now", 24, 32, 56), ("wait", 24, 32, 48)):
      group = [r for r in self.rows if r["method"] == method and r["fault"] not in ca.BOOT_ONLY]
      correct = [r for r in group if r["road"] in ("direct", "lap")]
      other = [r for r in group if r["road"] not in ("direct", "lap")]
      self.assertEqual((len(correct), len(other)), (96, 120))
      self.assertEqual(count(group, "false_visit"), 112 if method == "confirm" else 24)
      self.assertEqual(count(other, "false_remove"), false)
      self.assertEqual(sum(bool(r["zero_s"]) for r in other), 112)
      self.assertEqual(sum(float(r["zero_gap_m"] or 0.) > 5. for r in other), 104)
      for phase in ("visit", "remove"):
        self.assertEqual(count(correct, "miss_" + phase), missed)
        self.assertEqual(count(other, "wrong_" + phase), wrong)

  def test_calibration_replaces_some_failures_with_others(self):
    paired = [(r, self.data[*key[:-1], "wait"]) for key, r in self.data.items() if r["method"] == "cal"]
    self.assertEqual(len(paired), 112)
    for idx, missed, wrong in ((0, 14, 16), (1, 16, 24)):
      group = [p[idx] for p in paired]
      self.assertEqual(count(group, "false_remove"), 16)
      self.assertEqual(sum(float(r["zero_gap_m"]) > 5. for r in group), 56)
      for phase in ("visit", "remove"):
        self.assertEqual(count(group, "miss_" + phase), missed)
        self.assertEqual(count(group, "wrong_" + phase), wrong)
    for cal, old in paired:
      self.assertEqual(cal["zero_gap_m"], old["zero_gap_m"])
      if cal["road"] == "lap" and cal["fault"] in ("yaw_plus", "yaw_minus"):
        self.assertEqual((old["miss_remove"], cal["miss_remove"]), ("1", "0"))
      if cal["road"] == "lap" and cal["fault"] == "changed":
        self.assertEqual((old["miss_remove"], cal["miss_remove"]), ("0", "1"))
      if cal["road"] == "fork6" and cal["fault"] == "creep":
        self.assertEqual((old["false_remove"], cal["false_remove"]), ("0", "1"))

  def test_reproduce_report_with_only_in_process_service(self):
    with patch.object(navd.requests, "get", side_effect=AssertionError("Unexpected network call")) as network:
      trip = nc.Trip("east", "left", "close", 3.2)
      for road, fault, method in (("ghost", "restore", "confirm"), ("fork6", "yaw_minus", "wait"), ("lap", "lag2", "wait"),
                                  ("direct", "noise", "now"), ("ghost", "clean", "wait"), ("lap", "down", "wait"),
                                  ("fork6", "creep", "cal"), ("lap", "changed", "cal")):
        row = ca.replay(trip, road, fault, method)
        archived = self.data[trip.entry, trip.side, trip.speed, road, fault, method]
        self.assertEqual(archived, {k: "" if v is None else str(round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
      network.assert_not_called()
