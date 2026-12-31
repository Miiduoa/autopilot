"""Causality, axis-aligned geometry and evidence checks for the desktop US-101 gap comparison."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic, traffic_delay, traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_launch
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def scene():
  data = np.zeros((243, 18))
  t = np.arange(81)
  for car in range(3):
    block = data[car*81:(car+1)*81]
    block[:, 0] = car+1
    block[:, 1] = t
    block[:, 4] = gap.SPACING*.5/traffic.FT
    block[:, 5] = (200.+t*(2.-.2*car)+[0., 22., -11.][car])/traffic.FT
    block[:, 8:10] = np.array([4.5, 1.8])/traffic.FT
    block[:, 13] = 1.
  return data


def arguments(data, timing="fresh"):
  return replay.scenario(data, *traffic_probe_launch.index(data), traffic.Event("steady", 30, 1, 2), timing)


class TestTrafficGap(unittest.TestCase):
  def test_capture_age_no_hidden_fresh_packet(self):
    for timing in traffic_delay.TIMING:
      stamps = [gap.sample(j, timing) for j in range(60)]
      for j, stamp in enumerate(stamps):
        self.assertLess(stamp.older, stamp.recent)
        self.assertLess(stamp.recent, stamp.latest)
        self.assertLessEqual(stamp.latest, j+5)
        self.assertAlmostEqual(stamp.age, (j+5-stamp.latest)*.1)
        if timing == "burst":
          self.assertFalse({stamp.latest, stamp.recent, stamp.older} & {0, 1, 2})
      self.assertTrue(np.all(np.diff([s.latest for s in stamps]) > 0))
    self.assertEqual(gap.sample(0, "burst").latest, -1)
    with self.assertRaises(ValueError):
      gap.sample(60, "fresh")

  def test_position_history_matches_legacy_warning_at_recorded_pose(self):
    data = scene()
    data[81:162, 4] += np.linspace(0., 4., 81)/traffic.FT
    data[120:162, 13] = 2.
    for timing in traffic_delay.TIMING:
      args, _, _ = arguments(data, timing)
      for j, snap in enumerate(args[0]):
        index = 15+snap.capture
        expected = traffic_delay.warnings(data, index, index+np.array([81, 162]), 2, gap.sample(j, timing))
        seen, predicted, _, _ = gap.warning(snap, data[index, 5]*traffic.FT, data[15+snap.old, 5]*traffic.FT)
        self.assertEqual((seen, predicted), (expected[0], expected[3]))

  def test_ego_future_never_enters_dynamic_trial(self):
    data = scene()
    before, _, _ = arguments(data, "delay")
    data[16:81, 4:6] += 2000.
    data[:, 11:13] = 9000.
    after, recording, _ = arguments(data, "delay")
    for lateral in gap.LATERAL:
      a, b = (gap.simulate(*args, lateral, "guard") for args in (before, after))
      np.testing.assert_array_equal(a.y, b.y)
      np.testing.assert_array_equal(a.lateral.x, b.lateral.x)
      self.assertEqual(a.gaps, b.gaps)
    with self.assertRaises(ValueError):
      gap.simulate(*before, "quiet", "front", recorded=recording)

  def test_other_future_does_not_rewrite_delayed_prefix(self):
    data = scene()
    before, _, _ = arguments(data, "delay")
    # Remove a lead after j=12. First affected packet arrives at j=16 and applies at j=19.
    data[81+15+13:162, 5] += 2000.
    after, _, _ = arguments(data, "delay")
    a, b = (gap.simulate(*args, "stay", "front") for args in (before, after))
    np.testing.assert_array_equal(a.demand[:16], b.demand[:16])
    np.testing.assert_array_equal(a.y[:20], b.y[:20])
    self.assertGreater(b.y[-1], a.y[-1])

  def test_noncausal_frame_rejected(self):
    args, _, _ = arguments(scene())
    obs = (replace(args[0][0], capture=1), *args[0][1:])
    with self.assertRaises(ValueError):
      gap.simulate(obs, *args[1:], "quiet", "guard")

  def test_rear_pressure_only_attenuates_discretionary_braking(self):
    follow = gap.Neighbors(front=14., rear=5., catching=2.)
    self.assertEqual(gap.request(follow, 20., 20., True), (-.75, True))
    self.assertLess(gap.request(follow, 20., 20., False)[0], -.75)
    # The same rear pressure cannot alter an urgent lead response.
    self.assertEqual(gap.request(replace(follow, closing=6.), 20., 20., True), (-3., False))
    self.assertEqual(gap.request(gap.Neighbors(rear=0., catching=7.), 20., 20., True), (0., False))

  def test_empty_lane_controls_and_actuator_delay(self):
    data = scene()
    args, _, _ = arguments(data[:81])
    for method in gap.LONGITUDINAL[1:]:
      trial = gap.simulate(*args, "stay", method)
      np.testing.assert_allclose(trial.speed, 20.)
      np.testing.assert_allclose(trial.y, 230.+2.*np.arange(61))
    args, recording, world = arguments(data)
    outcomes = replay.trials(args, recording, world, "stay")
    for method, lag in (("front", 3), ("guard", 3), ("lag", 8)):
      acceleration = outcomes[method].trial.acceleration
      self.assertTrue(np.all(acceleration[:lag] == 0.))
      self.assertEqual(acceleration[lag], -.25)
      self.assertGreaterEqual(np.min(acceleration), -3.)
      self.assertLessEqual(np.max(acceleration), 1.2)
    self.assertEqual(gap.advance(2., .05, -3., -3.), (2.0025, 0., -.5))

  def test_body_face_and_ambiguous_chord(self):
    args, _, _ = arguments(scene()[:81])
    trial = gap.simulate(*args, "stay", "guard")
    x, y = args[1], trial.y[0]

    def vehicle(dx, dy, vx, vy):
      return probe.Tracks(*(np.array([v]) for v in (0, 2, x+dx, y+dy, vx, 20.+vy, 1.8, 4.5, .1)))

    for values, expected in (((0., 5., 0., -10.), "nose"), ((0., -5.13, 0., 10.), "tail"), ((2.3, 0., -10., 0.), "side")):
      result = replay.score(trial, vehicle(*values), *args[-2:])
      self.assertEqual(result.side, expected)
      self.assertIsNotNone(result.hit)
      assert result.hit is not None
      self.assertAlmostEqual(result.hit.time, .05)
    self.assertEqual(replay.score(trial, vehicle(0., 0., 0., 0.), *args[-2:]).side, "unknown")
    near = replay.score(trial, vehicle(0., 4.502, 0., 0.), *args[-2:])
    self.assertIsNone(near.hit)
    self.assertTrue(near.uncertain)

  def test_response_sensitivity_cannot_see_future_and_can_affect_a_third_car(self):
    args, _, _ = arguments(scene()[:81])
    trial = gap.simulate(*args, "stay", "guard")
    k = np.tile(np.arange(61), 2)
    ids = np.repeat([2, 3], 61)
    y = trial.y[k]-traffic.LENGTH-3.5+.2*k-5.5*(ids-2)
    world = probe.Tracks(k, ids, trial.lateral.x[k], y, k*0., k*0.+22., k*0.+1.8, k*0.+4.5, .1*(k < 60))
    baseline = replay.score(trial, world, *args[-2:])
    self.assertEqual(baseline.side, "tail")
    alerts = follow.triggers(world, trial)
    self.assertEqual(alerts[2], 3)
    later = replace(world, y=world.y+np.where(k > 3, 100., 0.))
    self.assertEqual(follow.triggers(later, trial)[2], 3)
    moved, times = follow.shift(world, alerts, 3)
    self.assertEqual(times[2], 6)
    np.testing.assert_array_equal(moved.y[:7], world.y[:7])
    self.assertAlmostEqual(world.y[7]-moved.y[7], .01)
    new, _, pairs, stats = follow.compare(world, baseline, alerts, 3)
    self.assertIsNone(new)
    self.assertEqual(pairs, {(2, 3)})
    self.assertEqual(stats["trade"], 1)
    self.assertFalse(follow.secondary(world, 2, 6.))
    self.assertFalse(follow.secondary(moved, 2, 1.4))

  def test_no_extra_reverse_displacement_on_stopped_track(self):
    args, _, _ = arguments(scene()[:81])
    trial = gap.simulate(*args, "stay", "guard")
    k = np.arange(61)
    stopped = probe.Tracks(k, k*0+3, trial.lateral.x, k*0.+22., k*0., k*0., k*0.+1.8, k*0.+4.5, .1*(k < 60))
    moved, active = follow.shift(stopped, {3: 0}, 3)
    self.assertFalse(active)
    np.testing.assert_array_equal(moved.y, stopped.y)
    np.testing.assert_array_equal(moved.vy, stopped.vy)


class TestGapEvidence(unittest.TestCase):
  def test_grid_replicates_prior_denominators_and_recorded_outcomes(self):
    table = read("traffic_gap")
    self.assertEqual(len(table), 90)
    indexed = {(r["kind"], r["timing"], r["lateral"], r["motion"]): r for r in table}
    self.assertEqual(len(indexed), len(table))
    for old in read("traffic_roll_fixed"):
      if old["mode"] != "quiet" or old["initial"] != "zero":
        continue
      for lane, key in (("quiet", "contact_65"), (old["reference"], "reference_65")):
        group = old["kind"], old["timing"], lane
        self.assertEqual(indexed[(*group, "recorded")]["contact"], old[key])
        for motion in gap.LONGITUDINAL:
          r = indexed[(*group, motion)]
          self.assertEqual(r["requests"], old["requests"])
          self.assertEqual(sum(int(r[c]) for c in ("contact", "target", "origin", "unfinished")), int(r["requests"]))
          self.assertEqual(sum(int(r[c]) for c in ("nose", "tail", "side", "unknown")), int(r["contact"]))
          self.assertEqual(int(r["contact"]), int(indexed[(*group, "coast")]["contact"])+int(r["added"])-int(r["removed"]))
          self.assertLessEqual(int(r["hard"]), int(r["brake"]))
          self.assertLessEqual(int(r["late"]), int(r["contact"]))
          self.assertLessEqual(int(r["edge_hit"]), min(int(r["edge"]), int(r["contact"])))
          if motion not in ("guard", "lag"):
            self.assertEqual(r["limited"], "0")

  def test_all_first_contacts_appear_in_detail(self):
    cases = read("traffic_gap_cases")
    detail = {(row["case"], row["timing"], row["policy"]): row for row in cases}
    self.assertEqual(len(detail), len(cases))
    counts = Counter()
    for row in cases:
      for mode, k in replay.SHORT.items():
        outcome = row[k]
        if "@" not in outcome:
          self.assertIn(outcome, ("T", "O", "U"))
          continue
        self.assertTrue(.5 <= float(outcome.split("@")[1][:-1]) <= 6.5)
        key = row["kind"], row["timing"], row["policy"], mode
        counts[key, outcome[-1]] += 1
        if k in row["edge"]:
          counts[key, "edge"] += 1
    for row in read("traffic_gap"):
      key = row["kind"][0], row["timing"][0], row["lateral"][0], row["motion"]
      for face in ("nose", "tail", "side", "unknown"):
        self.assertEqual(counts[key, face[0]], int(row[face]))
      self.assertEqual(counts[key, "edge"], int(row["edge_hit"]))
    for row in read("traffic_gap_story"):
      result = detail[row["case"], row["timing"][0], row["lateral"][0]][replay.SHORT[row["motion"]]]
      self.assertEqual(row["result"], result)
      if row["limited_s"]:
        self.assertNotEqual(row["motion"], "front")
        self.assertLess(float(row["back_m"])-2.*max(0., float(row["catching_mps"])), 2.001)
        self.assertGreaterEqual(float(row["gap_m"])-2.*max(0., float(row["closing_mps"])), 2.999)
    self.assertEqual(detail["212", "b", "q"]["g"], "1406@3.67458t")
    self.assertEqual(detail["474", "d", "q"]["r"], "2977@5.31226n")
    self.assertEqual(detail["474", "d", "q"]["c"], "O")

  def test_paired_counterexamples_and_interior_domain(self):
    table = read("traffic_gap_pairs")
    self.assertEqual(len(table), 68)
    indexed = {(r["kind"], r["lateral"], r["motion"], r["vs"], r["scope"]): r for r in table}
    self.assertEqual(len(indexed), len(table))
    for key, r in indexed.items():
      self.assertEqual(int(r["contact"]), int(r["reference"])+int(r["added"])-int(r["removed"]))
      if key[-1] == "inner":
        for field in tuple(r)[5:]:
          self.assertLessEqual(int(r[field]), int(indexed[(*key[:-1], "all")][field]))
    for scope, expected in (("all", (713, 48, 45, 17, 20)), ("inner", (540, 32, 36, 13, 9))):
      familiar = indexed["change", "quiet", "guard", "coast", scope]
      self.assertEqual(tuple(int(familiar[k]) for k in ("requests", "reference", "contact", "added", "removed")), expected)

  def test_rear_response_and_transferred_overlap(self):
    totals = Counter()
    for r in read("traffic_gap"):
      if r["lateral"] == "quiet":
        totals[r["kind"], r["motion"]] += int(r["contact"])
    table = read("traffic_gap_follow")
    self.assertEqual(len(table), 12)
    for r in table:
      self.assertEqual(int(r["reference"]), totals[r["kind"], r["motion"]])
      self.assertEqual(int(r["contact"]), int(r["reference"])+int(r["added"])-int(r["removed"]))
      self.assertLessEqual(int(r["trade"]), min(int(r["removed"]), int(r["extra_pair"])))
    cases = read("traffic_gap_follow_cases")
    self.assertEqual({r["extra"] for r in cases if r["case"] == "49"}, {"397-405"})
    alert = [r for r in cases if r["case"] == "212"]
    self.assertEqual([r["action"] for r in alert], ["1406@1.9", "1406@2.4"])
    self.assertFalse(any(r["new_id"] for r in alert))
    for response in ("0.3", "0.8"):
      matched = [r for r in cases if r["motion"] == "guard" and r["response_s"] == response]
      summary = [r for r in table if r["motion"] == "guard" and r["response_s"] == response]
      self.assertEqual(sum("@" in r["reference"] for r in matched), sum(int(r["reference"]) for r in summary))
      self.assertEqual(sum(bool(r["new_id"]) for r in matched), sum(int(r["contact"]) for r in summary))
      self.assertEqual(sum(bool(r["extra"]) for r in matched), sum(int(r["extra_pair"]) for r in summary))

  def test_prior_speed_estimation_does_not_change_reference_or_grid_size(self):
    rows = read("traffic_gap_initial")
    self.assertEqual(len(rows), 6)
    for kind in ("change", "steady"):
      block = {r["history_s"]: r for r in rows if r["kind"] == kind}
      self.assertEqual(set(block), {"0.3", "0.5", "1.0"})
      for r in block.values():
        self.assertEqual(int(r["requests"]), 713 if kind == "change" else 128)
        self.assertEqual(int(r["contact"]), int(r["reference"])+int(r["added"])-int(r["removed"]))
        self.assertEqual(int(r["contact"]), int(block["0.5"]["contact"])+int(r["vs_half_added"])-int(r["vs_half_removed"]))
        self.assertEqual(int(r["contact"]), sum(int(r[k]) for k in ("nose", "tail", "side")))
      self.assertEqual(int(block["0.5"]["contact"]), 45 if kind == "change" else 20)
    details = read("traffic_gap_initial_cases")
    for r in details:
      self.assertGreater(float(r["initial_mps"]), 0.)
      if r["case"] == "212" and r["history_s"] == "0.5":
        self.assertEqual(r["guard"], "1406@3.67458t")

  def test_speed_grid_changes_both_decisions_and_geometry(self):
    rows = read("traffic_gap_speed")
    grid = {round(1000*float(r["bias_mps"])): r for r in rows if r["history_s"] == "0.5"}
    self.assertEqual(sorted(grid), list(range(-50, 51, 5)))
    for k, r in grid.items():
      self.assertEqual(r["changes_s"], "0.6|2.0" if k < -10 else "0.6|2.1")
      self.assertEqual("@" in r["result"], -10 <= k <= 25)
      self.assertEqual(r["flags"], "---RR" if k < -10 else "----RR")
      self.assertEqual(float(r["min_a"]), 0.)

  def test_independent_pair_transfer_timing(self):
    pairs = read("traffic_gap_transfer")
    self.assertEqual(len(pairs), 10)
    early = [r for r in pairs if r["case"] == "49" and r["response_s"] == "0.3"]
    self.assertEqual(len(early), 3)
    for r in early:
      self.assertLess(float(r["pair_s"]), float(r["reference"].split("@")[1][:-1]))
      self.assertEqual(r["pair"], "397-405")
    self.assertTrue(all(r["edge"] == "False" for r in pairs))
