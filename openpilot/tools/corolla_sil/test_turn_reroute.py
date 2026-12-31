"""Response validation, delayed delivery and paired closed-loop detour evidence."""
from collections import Counter
import csv
from itertools import pairwise, product
from math import hypot
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import navd
from openpilot.tools.corolla_sil import turn_reroute as tr
from openpilot.tools.corolla_sil.junction_nav import _point


class TestTurnReroute(unittest.TestCase):
  def setUp(self):
    request = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("network access")))
    self.addCleanup(request.assert_not_called)
    self.trip = tr.Trip("left", 108., 3.)

  def test_path_length_is_independent_of_bypass(self):
    for side, detour, speed in product(("left", "right"), (90., 108., 132.), (3., 4.)):
      trip = tr.Trip(side, detour, speed)
      for corner in (tr.FIRST, trip.detour):
        gate1, gate2 = trip.gates(corner)
        first = tr.position(gate1 * speed, corner, side, tr.opposite(side))
        second = tr.position(gate2 * speed, corner, side, tr.opposite(side))
        self.assertAlmostEqual(first.x, corner - tr.LEAD)
        self.assertAlmostEqual(abs(second.y), tr.GAP - tr.LEAD)
        # The instant of commitment precedes the tangent, so no feedback
        # from the second choice is visible to the deciding packet.
        self.assertEqual(second, tr.position(gate2 * speed, corner, side, side))
        end = tr.position(trip.end_tick() * speed, corner, side, tr.opposite(side))
        self.assertAlmostEqual(end.y, tr.GAP if side == "left" else -tr.GAP)
        self.assertTrue(0. <= detour + tr.LAST - end.x < speed)
        wrong = tr.position(trip.end_tick() * speed, corner, tr.opposite(side), side)
        self.assertAlmostEqual(hypot(end.x - wrong.x, end.y - wrong.y), 2. * tr.GAP)

  def test_endpoint_and_signed_turn_check(self):
    for side in ("left", "right"):
      for offset, flip, endpoint_ok, geometry_ok in ((0., False, True, True), (12., False, False, True),
                                                       (0., True, True, False), (-12., False, False, False)):
        steps = tr.route(self.trip, 75. - offset, 108., side, flip)
        paths = [navd.step_geometry(s) for s in steps]
        args = steps, paths, _point(75.), self.trip.goal(side)
        self.assertEqual(tr.agrees(*args), endpoint_ok)
        self.assertEqual(tr.agrees(*args, geometry_check=True), geometry_ok)
      # A dummy zero-length arrival marker does not attest to the true driving endpoint.
      steps = tr.route(self.trip, 75., 108., side)
      paths = [navd.step_geometry(s) for s in steps]
      paths[-1][:] = self.trip.goal(tr.opposite(side))
      self.assertFalse(tr.agrees(steps, paths, _point(75.), self.trip.goal(tr.opposite(side))))
      paths[1][0] = _point(110.)
      self.assertFalse(tr.agrees(steps, paths, _point(75.), self.trip.goal(side), geometry_check=True))

  def test_latest_never_uses_an_unreturned_packet(self):
    queue = [(19., "previous"), (22.2, "next")]
    self.assertEqual(tr.latest(queue, 20.25), "previous")
    self.assertEqual(tr.latest(queue, 22.199), "previous")
    self.assertEqual(tr.latest(queue, 22.2), "next")
    for corner, expected in ((90., False), (108., True)):
      result = tr.run(tr.Trip("left", corner, 4.), "slow", "original")
      self.assertEqual((result["request_s"], result["response_s"], result["skipped"]), (20., 22.2, 2))
      self.assertEqual((result["reply_route"], result["reply_banner"]), ("published", "invalid"))
      self.assertEqual(result["within5"], expected)
      self.assertEqual(result["choice1"], "left" if expected else "through")

  def test_service_failure_backoff_and_recovery(self):
    service = tr.Service(self.trip, "offline")
    with patch.object(tr, "Service", return_value=service):
      result = tr.run(self.trip, "offline", "retry")
    calls = [a for a, _, _ in service.calls]
    self.assertEqual(calls[:4], [0., 25., 27., 37.])
    self.assertTrue(all(b - a == 10. for a, b in pairwise(calls[2:])))
    self.assertFalse(result["within5"])
    for fault in ("empty", "invalid"):
      regular = tr.run(self.trip, fault, "original")
      self.assertFalse(regular["within5"])
      early = tr.run(self.trip, fault, "retry")
      self.assertEqual((early["reply_route"], early["usable_route_s"], early["choice1"]), ("cleared", 27., "left"))
      self.assertTrue(early["within5"])

  def test_stale_response_and_user_change(self):
    stale = tr.run(self.trip, "replay", "original")
    self.assertEqual((stale["reply_route"], stale["reply_banner"], stale["within5"]), ("published", "invalid", False))
    current = tr.run(self.trip, "replay", "checked")
    self.assertEqual((current["reply_route"], current["usable_route_s"], current["within5"]), ("cleared", 27., True))
    for arm in tr.ARMS:
      result = tr.run(self.trip, "changed", arm)
      self.assertEqual((result["goal_side"], result["reply_route"], result["reply_banner"]), ("right", "cleared", "invalid"))
      self.assertEqual((result["usable_route_s"], result["choice1"], result["choice2"]), (26., "right", "left"))

  def test_false_rejection_and_consistent_wrong_map(self):
    for fault in ("wrong_goal", "wrong_banner"):
      old = tr.run(self.trip, fault, "original")
      new = tr.run(self.trip, fault, "geometry")
      self.assertEqual((old["choice1"], old["reply_banner"], old["within5"]), ("right", "right", False))
      self.assertEqual((new["rejected"], new["choice1"], new["within5"]), (1, "left", True))
    self.assertFalse(tr.run(self.trip, "offset", "checked")["within5"])
    self.assertTrue(tr.run(self.trip, "offset", "geometry")["within5"])
    result = tr.run(self.trip, "shifted", "geometry")
    self.assertEqual((result["rejected"], result["banner1"], result["choice1"]), (0, "left", "through"))

  def test_invalid_configuration(self):
    with self.assertRaises(ValueError):
      tr.Trip("left", 10., 4.)
    with self.assertRaises(ValueError):
      tr.run(self.trip, "other", "original")
    with self.assertRaises(ValueError):
      tr.run(self.trip, "detour", "missing")

  def test_retry_at_and_after_choice_time(self):
    trip = tr.Trip("left", 90., 3.)
    on_time = tr.run(trip, "empty", "retry")
    late = tr.run(trip, "retry_late", "retry")
    self.assertEqual(on_time["gate1_s"], 27.)
    self.assertEqual((on_time["usable_route_s"], on_time["choice1"]), (27., "left"))
    self.assertEqual((late["usable_route_s"], late["choice1"]), (27.1, "through"))


class TestTurnRerouteEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/turn_reroute.csv"
    with path.open(newline="") as f:
      cls.rows = list(csv.DictReader(f))

  def test_complete_conditions_and_goal(self):
    options = product(("left", "right"), (90., 108., 132.), (3., 4.), tr.FAULTS, tr.ARMS)
    self.assertEqual(len(self.rows), 624)
    for row, (side, detour, speed, fault, arm) in zip(self.rows, options, strict=True):
      self.assertEqual((row["side"], float(row["detour_m"]), float(row["speed_mps"]), row["fault"], row["arm"]),
                       (side, detour, speed, fault, arm))
      goal = tr.opposite(side) if fault == "changed" else side
      self.assertEqual(row["goal_side"], goal)
      arrived = row["choice1"] == goal and row["choice2"] == tr.opposite(goal)
      self.assertEqual(float(row["goal_m"]) <= 5., arrived)
      self.assertEqual(row["within5"], str(arrived))
      self.assertEqual(row["visited"], str(arrived))
      if fault == "follow":
        self.assertEqual((row["request_s"], row["reply_route"], row["reroutes"]), ("", "", "0"))
      else:
        self.assertEqual(float(row["request_s"]), 25. if speed == 3. else 20.)
        before_choice = bool(row["usable_route_s"]) and float(row["usable_route_s"]) <= float(row["gate1_s"])
        self.assertEqual(before_choice, arrived)
      self.assertEqual(int(row["skipped"]), 2 if fault == "slow" else 0)
      if fault == "shifted":
        self.assertEqual((row["reply_route"], row["choice1"]), ("published", "through"))
        self.assertGreater(float(row["distance1_m"]), 15.)

  def test_first_reply_and_outcomes(self):
    counts = Counter((r["fault"], r["arm"]) for r in self.rows if r["within5"] == "True")
    expected = {"follow": (12, 12, 12, 12), "detour": (12, 12, 12, 12), "slow": (8, 8, 8, 8), "offline": (0, 0, 0, 0),
                "empty": (4, 10, 10, 10), "invalid": (4, 10, 10, 10), "replay": (4, 4, 10, 10), "wrong_goal": (0, 0, 10, 10),
                "wrong_banner": (0, 0, 0, 10), "offset": (12, 12, 0, 12), "changed": (10, 10, 10, 10), "shifted": (0, 0, 0, 0),
                "retry_late": (4, 8, 8, 8)}
    self.assertEqual(set(expected), set(tr.FAULTS))
    for fault, scores in expected.items():
      self.assertEqual(tuple(counts[fault, arm] for arm in tr.ARMS), scores)
    for r in self.rows:
      if r["fault"] == "changed":
        self.assertEqual((r["reply_route"], r["reply_banner"]), ("cleared", "invalid"))
      if r["fault"] == "replay" and r["arm"] in ("original", "retry"):
        self.assertEqual((r["reply_route"], r["reply_banner"]), ("published", "invalid"))
      if r["fault"] == "wrong_goal" and r["arm"] in ("original", "retry"):
        self.assertEqual(r["choice1"], tr.opposite(r["goal_side"]))

  def test_recovery_and_cost_relative_to_original(self):
    def group(arm):
      return [r for r in self.rows if r["arm"] == arm]
    baseline = group("original")
    for arm, success, extra, lost, calls, rejected, wrong in (
      ("original", 70, 0, 0, 340, 0, 24), ("retry", 86, 16, 0, 356, 0, 24),
      ("checked", 90, 32, 12, 402, 48, 12), ("geometry", 112, 42, 0, 342, 36, 0),
    ):
      rows = group(arm)
      pairs = Counter((a["within5"], b["within5"]) for a, b in zip(baseline, rows, strict=True))
      self.assertEqual((pairs["False", "True"], pairs["True", "False"]), (extra, lost))
      self.assertEqual(sum(r["within5"] == "True" for r in rows), success)
      self.assertEqual(sum(int(r["reroutes"]) for r in rows), calls)
      self.assertEqual(sum(int(r["rejected"]) for r in rows), rejected)
      self.assertEqual(sum(r["choice1"] not in ("through", r["goal_side"]) for r in rows), wrong)
