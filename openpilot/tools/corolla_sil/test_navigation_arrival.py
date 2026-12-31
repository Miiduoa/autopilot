"""Check the bounds and trade-offs of desktop-only destination inference."""
from collections import Counter
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import navigation_arrival as arrival
from openpilot.tools.corolla_sil import navigation_gap as gap
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def straight(speed=14.):
  segment = np.zeros((arrival.LENGTH, 3))
  segment[:, 0] = speed * np.arange(arrival.LENGTH) / (10. * arrival.nav.SCALE)
  return segment


class TestRecordedArrival(unittest.TestCase):
  def setUp(self):
    stub = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network request")))
    self.addCleanup(stub.assert_not_called)

  def test_no_future_observation_and_delivery_variants(self):
    path = straight()
    other = path.copy()
    other[31:] = 0.
    for mode in arrival.MODES:
      first = [o for o in arrival.observations(path, mode) if o.time <= 3]
      second = [o for o in arrival.observations(other, mode) if o.time <= 3]
      self.assertEqual(first, second)
      self.assertEqual(len(first), 3 if mode == "skip" else 4)
      self.assertEqual(first[-1].source, gap.INTERNAL if mode.startswith("switch") else gap.EXTERNAL)
      self.assertEqual(first[-1].stamp, 0 if mode == "stale" else first[-1].time)
      if mode == "stale":
        self.assertEqual(first[-1].location, first[0].location)
    self.assertEqual(arrival.starts(141), (0,))
    self.assertEqual(arrival.starts(142), (0, 71))
    with self.assertRaises(ValueError):
      arrival.starts(70)
    with self.assertRaises(ValueError):
      list(arrival.observations(path, "unknown"))
    with self.assertRaises(ValueError):
      arrival.replay([], path[25, :2], "motion")

  def test_interpolates_same_source_but_not_discontinuous_fixes(self):
    path = straight()
    dest = path[25, :2]
    for mode in ("clean", "skip", "switch", "stale"):
      data = list(arrival.observations(path, mode))
      for arm in arrival.ARMS:
        row = arrival.replay(data, dest, arm)
        success = arm in ("original", "consistent") or mode == "clean"
        self.assertEqual(row["joins"], int(arm == "consistent" and mode != "clean"))
        self.assertEqual(row["removed_s"], 5 if success else None)
        grade = arrival.grade(path, dest, row)
        self.assertEqual((grade["arrival_ref_s"], grade["departure_ref_s"]), (3, 5))
        self.assertEqual(grade["missed_removal"], not success)

  def test_single_lateral_jump_and_constant_bias(self):
    path = straight(speed=8.)
    dest = arrival.offset_point(path[25], 8)
    for mode, arm in product(("jump", "switch_jump", "bias"), arrival.ARMS):
      row = arrival.replay(list(arrival.observations(path, mode)), dest, arm)
      grade = arrival.grade(path, dest, row)
      self.assertEqual(grade["min_m"], 8.)
      self.assertEqual(row["jumps"], int(mode != "bias" and arm in ("motion", "consistent")))
      self.assertEqual(grade["early_visit"], not row["jumps"])
      self.assertEqual(grade["early_removal"], not row["jumps"])

  def test_braking_outlier_and_recovery(self):
    # A valid rapid speed change can also be rejected. Subsequent fresh fixes
    # recover without inserting the extrapolated position into the engine.
    path = straight(10.)
    path[20:, 0] = path[20, 0]
    result = arrival.replay(list(arrival.observations(path, "clean")), path[20, :2], "motion")
    self.assertEqual((result["visit_s"], result["jumps"], result["removed_s"]), (2, 1, None))
    self.assertEqual(result["invalid"], 1)

  def test_agreement_does_not_hold_with_a_step_in_position(self):
    path = straight()
    path[30:, 1] += 1.1 / arrival.nav.SCALE
    data = list(arrival.observations(path, "switch"))
    row = arrival.replay(data, path[25, :2], "consistent")
    self.assertEqual((row["joins"], row["jumps"], row["removed_s"]), (0, 0, None))

  def test_curved_path_hidden_between_fixes_breaks_consistency_check(self):
    # Identical 1 Hz readings can hide a 20 cm change between two fixes.
    for sign in (-1., 1.):
      straight_path = straight()
      dest = arrival.offset_point(straight_path[25], -5. + .1 * sign)
      path = straight_path.copy()
      path[21:30, 1] += sign * .2 * np.sin(np.pi * np.arange(1, 10) / 10.)**2 / arrival.nav.SCALE
      data = list(arrival.observations(path, "switch"))
      self.assertEqual(data, list(arrival.observations(straight_path, "switch")))
      checked = arrival.replay(data, dest, "consistent")
      self.assertEqual(checked["joins"], 1)
      self.assertEqual(arrival.grade(straight_path, dest, checked)["early_removal"], False)
      self.assertEqual(arrival.grade(straight_path, dest, checked)["missed_removal"], False)
      grade = arrival.grade(path, dest, checked)
      self.assertEqual(grade["early_removal"], sign > 0)
      self.assertEqual(grade["missed_removal"], sign < 0)
      if sign > 0:
        guarded = arrival.replay(data, dest, "guarded")
        self.assertFalse(arrival.grade(path, dest, guarded)["early_removal"])

  def test_missing_between_frame_reference_is_scored_by_segment(self):
    path = straight(120.)
    dest = (path[21, :2] + path[22, :2]) / 2.
    grade = arrival.grade(path, dest, {"visit_s": 2, "removed_s": 3})
    self.assertEqual((grade["arrival_ref_s"], grade["departure_ref_s"]), (3, 4))
    self.assertTrue(grade["early_visit"] and grade["early_removal"])
    self.assertEqual(grade["min_m"], 0.)
    self.assertFalse(grade["missed_visit"] or grade["missed_removal"])


class TestArrivalEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("navigation_arrival")

  def test_design_and_reference_are_shared(self):
    rows = self.rows
    self.assertEqual(len(rows), 3360)
    self.assertEqual({int(r["seq"]) for r in rows}, set(range(21)))
    windows = {(int(r["seq"]), int(r["start"])) for r in rows}
    self.assertEqual(len(windows), 40)
    index = {(int(r["seq"]), int(r["start"]), r["mode"], int(r["offset"]), r["arm"]) for r in rows}
    expected = {(*w, *key) for w in windows for key in product(arrival.MODES, arrival.OFFSETS, arrival.ARMS)}
    self.assertEqual(index, expected)
    reference = {}
    for r in rows:
      k = (r["seq"], r["start"], r["offset"])
      label = (r["min_m"], r["arrival_ref_s"], r["departure_ref_s"])
      self.assertEqual(reference.setdefault(k, label), label)
      self.assertEqual(bool(r["arrival_ref_s"]), float(r["min_m"]) <= 5.)
      self.assertEqual(bool(r["arrival_ref_s"]), r["offset"] == "0")
      if r["removed_s"]:
        self.assertLess(int(r["visit_s"]), int(r["removed_s"]))
      for reference_field, observed, event in (("arrival_ref_s", "visit_s", "visit"), ("departure_ref_s", "removed_s", "removal")):
        actual, estimate = r[reference_field], r[observed]
        self.assertEqual(r["early_" + event] == "True", bool(estimate) and (not actual or int(estimate) < int(actual)))
        self.assertEqual(r["missed_" + event] == "True", bool(actual) and not estimate)

  def test_clean_inputs_and_unobservable_bias(self):
    for arm in arrival.ARMS:
      for mode, counts in (("clean", (0, 0, 0, 0)), ("bias", (40, 40, 21, 20))):
        subset = [r for r in self.rows if r["mode"] == mode and r["arm"] == arm]
        totals = tuple(sum(r[k] == "True" for r in subset) for k in ("early_visit", "missed_visit", "early_removal", "missed_removal"))
        self.assertEqual(totals, counts)
        self.assertTrue(all(r["rejected"] == "0" for r in subset))

  def test_all_methods_and_adverse_failures(self):
    for arm, early, missed, visits, joins in (("original", 65, 20, 40, 0), ("guarded", 49, 72, 92, 0),
                                            ("motion", 21, 85, 105, 0), ("consistent", 21, 44, 64, 357)):
      subset = [r for r in self.rows if r["arm"] == arm]
      counts = Counter(k for r in subset for k in ("early_removal", "missed_removal", "missed_visit") if r[k] == "True")
      self.assertEqual((counts["early_removal"], counts["missed_removal"], counts["missed_visit"]), (early, missed, visits))
      self.assertEqual(sum(int(r["joins"]) for r in subset), joins)
      self.assertEqual(sum(bool(r["departure_ref_s"]) for r in subset), 140)
      self.assertEqual(sum(bool(r["arrival_ref_s"]) for r in subset), 280)
    failures = Counter(r["mode"] for r in self.rows if r["arm"] == "consistent" and r["missed_removal"] == "True")
    self.assertEqual(failures, {"skip": 6, "stale": 6, "jump": 6, "switch_jump": 6, "bias": 20})
