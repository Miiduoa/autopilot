"""Causal spacing evidence, aliasing and archived per-condition comparisons."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_landmark as tl
from openpilot.tools.corolla_sil import turn_sequence as ts
from openpilot.tools.corolla_sil.turn_fault import Pose
from openpilot.tools.corolla_sil.turn_reroute import Trip


class TestSpacing(unittest.TestCase):
  def setUp(self):
    blocked = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(blocked.assert_not_called)
    self.trip = Trip("left", 108., 4.)

  def test_hidden_and_repeated_geometry(self):
    for x, expected in ((66., ((), (), (10.,))), (82., ((10.,), (), (10.,))), (98., ((10.,), (10.,), (10.,)))):
      self.assertEqual(tuple(ts.sample(self.trip, Pose(x, 0., 0.), 0, x - 60., mode).ranges
                             for mode in ("normal", "hidden", "repeat")), expected)
    for mode in ("normal", "repeat", "hidden", "bad_gap"):
      self.assertEqual(ts.sample(self.trip, Pose(108., 25., 1.570796), 0, 0., mode).ranges, (11.,))
    self.assertEqual(ts.sample(self.trip, Pose(104., 0., 0.), 0, 0., "bad_ghost").ranges, (4., 12.))
    with self.assertRaises(ValueError):
      ts.sample(self.trip, Pose(77., 0., 0.), 0, 0., "unknown")

  def test_anchored_only_by_received_observations(self):
    gate = ts.Spacing(16., True)
    packets = tl.Landmarks(3)
    packets.queue.extend((tl.Reading(0, 0., (12.,)), tl.Reading(2, .8, (11.2,)), tl.Reading(4, 1.6, ())))
    for tick in range(5):
      gate.update(.4 * tick, packets.receive(tick, .4 * tick))
      self.assertEqual(gate.stations, [])
    for tick in range(5, 9):
      gate.update(.4 * tick, packets.receive(tick, .4 * tick))
      self.assertEqual(gate.stations, [12.])
    gate.update(11.9, ())
    gate.decide("reserve", 16., (), 0, 4.)
    self.assertIsNone(gate.evidence.predicted)
    gate.update(12., ())
    gate.decide("reserve", 16., (), 0, 4.)
    self.assertEqual(gate.evidence.predicted, 16.)
    with self.assertRaises(ValueError):
      gate.update(11.9, ())

  def test_range_agreement_or_handoff(self):
    def decide(mapped, ranges, anchor=False):
      gate = ts.Spacing(16., not anchor)
      gate.update(0., (10.,))
      gate.update(17., ranges)
      return gate.decide("reserve", mapped, ranges, 0, 4.)[0]
    self.assertEqual(decide(18., (8.,)), "turn")
    self.assertEqual(decide(9., (7.99,)), "handoff")
    self.assertEqual(decide(9., (9.01,)), "go")
    self.assertEqual(decide(9., (8., 10.)), "handoff")
    self.assertEqual(decide(9., ()), "handoff")
    self.assertEqual(decide(9., (), True), "turn")
    self.assertEqual(decide(18.01, (8.,)), "go")
    with self.assertRaises(ValueError):
      ts.Spacing(0., True)

  def test_ambiguous_predecessors_and_second_turn(self):
    gate = ts.Spacing(16., True)
    gate.update(0., (6., 10.))
    gate.update(17., (9.,))
    self.assertEqual(gate.decide("reserve", 11., (9.,), 0, 4.)[0], "handoff")
    self.assertIsNone(gate.evidence.predicted)
    gate = ts.Spacing(16., True)
    gate.update(0., (10.,))
    gate.update(17., (9.,))
    self.assertEqual(gate.decide("reserve", 9., (9.,), 0, 4.)[0], "turn")
    gate.update(30., (12.,))
    self.assertEqual(gate.stations, [10., 26.])
    for mapped, ranges in ((9., ()), (12., (9.,)), (21., (12.,))):
      self.assertEqual(gate.decide("reserve", mapped, ranges, 0, 4.), tl.decision("reserve", mapped, ranges, 0, 4.))

  def test_same_prefix_can_mean_two_different_roads(self):
    # Two local origins 16 m apart, with identical remaining map distances.
    # Absolute GPS and road identity are unavailable to the offline selector.
    gate = ts.Spacing(16., True)
    packets = tl.Landmarks(3)
    for tick in range(111):
      d = .4 * tick
      if tick % 2 == 0:
        normal = ts.sample(self.trip, Pose(60. + d, 0., 0.), tick, d, "normal")
        repeat = ts.sample(self.trip, Pose(44. + d, 0., 0.), tick, d, "repeat")
        self.assertEqual(normal, repeat)
        packets.queue.append(normal)
      confirmed = packets.receive(tick, d)
      gate.update(d, confirmed)
      if gate.decide("reserve", 48. - d, confirmed, 0, 4.)[0] == "turn":
        self.assertEqual(tl.branch(60. + d, (92., 108.)), 108.)
        self.assertEqual(tl.branch(44. + d, (76., 92., 108.)), 92.)
        break
    else:
      self.fail("No turn requested")

  def test_closer_disagreement_and_missing_evidence(self):
    for previous in (True, False):
      gate = ts.Spacing(24., True, veto=True)
      gate.update(0., (10.,) if previous else ())
      gate.update(16., (11.,))
      self.assertEqual(gate.decide("reserve", 15., (11.,), 0, 4.)[0], "handoff")
    gate = ts.Spacing(24., True, veto=True)
    gate.update(0., (10.,))
    gate.update(16., (11.01,))
    self.assertEqual(gate.decide("reserve", 15., (11.01,), 0, 4.)[0], "go")
    self.assertEqual(gate.decide("reserve", 20.1, (11.,), 0, 4.)[0], "go")
    self.assertEqual(ts.sample(self.trip, Pose(96., 0., 0.), 0, 0., "upstream").ranges, (4., 12.))
    self.assertEqual(ts.sample(self.trip, Pose(96., 0., 0.), 0, 0., "bad_only").ranges, ())
    self.assertEqual(ts.sample(self.trip, Pose(104., 0., 0.), 0, 0., "bad_only").ranges, (12.,))

  def test_actual_engine_and_restored_baselines(self):
    for sensor in ("normal", "delay", "gap", "ghost", "blind"):
      for arm in ("local", "reserve"):
        base = tl.run(self.trip, "later", sensor, arm)
        repeat = ts.run(self.trip, "later", sensor, arm)
        self.assertEqual(base, {k: repeat[k] for k in base})
        self.assertIs(tl.decision, ts.BASE_DECISION)
        self.assertIs(tl.observe, ts.BASE_SENSOR)
        self.assertIs(tl.branch, ts.BASE_BRANCH)
    for offset, sensor, expected in (("earlier", "normal", "handoff"), ("earlier", "repeat", "spur"),
                                     ("later", "normal", "arrived"), ("clean", "bad_ghost", "no_opening")):
      result = ts.run(self.trip, offset, sensor, "sequence")
      self.assertEqual(result["outcome"], expected)
      if expected == "arrived":
        self.assertLess(result["goal_m"], 5.)
        self.assertTrue(result["match"])
        self.assertEqual((result["turn1"], result["turn2"]), ("left", "right"))
    with self.assertRaises(ValueError):
      ts.run(self.trip, "clean", "normal", "unsupported")


class TestSpacingEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    with (root / "turn_sequence.csv").open(newline="") as f:
      cls.rows = list(csv.DictReader(f))
    with (root / "turn_landmark.csv").open(newline="") as f:
      cls.old = {(r["side"], r["x_m"], r["speed"], r["offset"], r["sensor"], r["arm"]): r for r in csv.DictReader(f)}

  def test_paired_grid_and_previous_study(self):
    self.assertEqual(len(self.rows), 528)
    grid = product(("left", "right"), (108., 132.), (3., 4.), tl.OFFSETS, ts.PROFILES)
    for r, condition in zip(self.rows, grid, strict=True):
      self.assertEqual((r["side"], float(r["x_m"]), float(r["speed"]), r["offset"], r["sensor"]), condition)
      for arm in ts.ARMS:
        self.assertEqual(bool(r[arm + "_margin_m"]), r[arm] == "handoff")
        if arm in ("local", "reserve") and r["sensor"] in tl.SENSORS:
          baseline = self.old[(r["side"], r["x_m"], r["speed"], r["offset"], r["sensor"], arm)]
          self.assertEqual(r[arm], baseline["outcome"])
          self.assertEqual(r[arm + "_margin_m"], baseline["next_margin_m"])
          self.assertEqual(int(r[arm + "_early"]), int(baseline["early"] == "True"))
      for arm, prefix in (("sequence", ""), ("veto", "veto_")):
        self.assertEqual(float(r[prefix + "goal_m"]) <= 5., r[arm] == "arrived")
        if r[prefix + "turn1"] != "through":
          self.assertEqual(r[prefix + "turn1"], r["side"])
          self.assertEqual(r[prefix + "match"], "True")
          self.assertLessEqual(abs(float(r[prefix + "local_m"]) - float(r[prefix + "pred_m"])), 1.00001)
          lead = float(r[prefix + "true_lead_m"]) - (16. if r[arm] == "spur" else 0.)
          self.assertTrue(6. <= lead <= 12.)

  def test_outcomes_and_handoff_room(self):
    groups = [tl.SENSORS, ("hidden", "repeat", "bad_gap", "bad_ghost"), ("upstream", "bad_only")]
    expected = [
      [(112, 8, 32, 88, 76, 48), (68, 0, 20, 152, 36, 28), (100, 0, 0, 140, 16, 40), (100, 0, 0, 140, 16, 40), (100, 0, 0, 140, 16, 40)],
      [(128, 8, 24, 32, 32, 64), (112, 0, 24, 56, 16, 48), (40, 64, 8, 80, 16, 16), (40, 32, 8, 112, 48, 16), (40, 0, 8, 144, 40, 16)],
      [(24, 24, 16, 32, 28, 8), (8, 20, 16, 52, 24, 0), (40, 32, 0, 24, 0, 16), (40, 32, 0, 24, 0, 16), (16, 32, 0, 48, 24, 0)],
    ]
    for profiles, cells in zip(groups, expected, strict=True):
      rows = [r for r in self.rows if r["sensor"] in profiles]
      self.assertEqual(len(rows), 48 * len(profiles))
      for arm, cell in zip(ts.ARMS, cells, strict=True):
        outcomes = Counter(r[arm] for r in rows)
        late = sum(float(r[arm + "_margin_m"]) < 0. for r in rows if r[arm] == "handoff")
        early = sum(int(r[arm + "_early"]) for r in rows)
        self.assertEqual((outcomes["arrived"], outcomes["no_opening"], outcomes["spur"], outcomes["handoff"], late, early), cell)

  def test_paired_changes(self):
    base = [r for r in self.rows if r["sensor"] in tl.SENSORS]
    controls = [r for r in self.rows if r["sensor"] in ("hidden", "repeat", "bad_gap", "bad_ghost")]
    for rows, baseline, gains, lost, errors in ((base, "local", 24, 36, 0), (base, "reserve", 32, 0, 0), (controls, "reserve", 12, 60, 24)):
      change = Counter((r[baseline], r["sequence"]) for r in rows)
      self.assertEqual(sum(r[baseline] != "arrived" and r["sequence"] == "arrived" for r in rows), gains)
      self.assertEqual((change["arrived", "handoff"], change["arrived", "no_opening"]), (lost, errors))
    self.assertEqual(sum(r["sensor"] == "repeat" and r["sequence"] == "spur" for r in self.rows), 8)

  def test_conflicting_readings_do_not_resolve_aliasing(self):
    changes = Counter((r["sensor"], r["sequence"], r["veto"]) for r in self.rows if r["sequence"] != r["veto"])
    self.assertEqual(changes, {("bad_ghost", "no_opening", "handoff"): 32, ("upstream", "arrived", "handoff"): 24})
    late = [r for r in self.rows if r["sensor"] == "upstream" and r["sequence"] == "arrived" and r["veto"] == "handoff"]
    self.assertTrue(all(float(r["veto_margin_m"]) < 0. for r in late))
    self.assertEqual(sum(r["sensor"] == "bad_only" and r["veto"] == "no_opening" for r in self.rows), 32)
    for r in self.rows:
      if r["sensor"] == "repeat" and r["offset"] == "earlier":
        self.assertEqual(r["veto"], "spur")
