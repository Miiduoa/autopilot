"""Counterfactual US-101 traffic responses, checked on synthetic scenes and derived evidence."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np
from openpilot.tools.corolla_sil import traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_response as model
from openpilot.tools.corolla_sil import traffic_response_replay as study
from openpilot.tools.corolla_sil import traffic_response_tail as tail
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def scene(*, extra=True, distance=2.5, approach=.55):
  data = np.zeros((81*(4 if extra else 3), 18))
  t = np.arange(81)
  now = (t-15)/10.
  for i, block in enumerate(data.reshape(-1, 81, 18)):
    block[:, 0] = i+1
    block[:, 1] = t
    block[:, 4] = .5*gap.SPACING/traffic.FT
    rear = -traffic.LENGTH-(2.+2.*approach)+approach*now
    block[:, 5] = (200.+2.*t+[0., 19.5, rear, rear-4.5-distance][i])/traffic.FT
    block[:, 8:10] = np.array([4.5, 1.8])/traffic.FT
    block[:, 13] = 1.
  return data


def inputs(data, timing="fresh"):
  args, _, world = replay.scenario(data, *traffic_probe_launch.index(data), traffic.Event("steady", 30, 1, 2), timing)
  return args, world, gap.simulate(*args, "quiet", "guard")


def chronology(args, world, delay):
  """Independent time-forward trigger check on synthetic tracks present in every frame."""
  actors = {int(uid): np.flatnonzero(world.ids == uid) for uid in np.unique(world.ids)}
  alarms = {}
  trial = gap.simulate(*args, "quiet", "guard")
  active = {}
  moved = world
  for j in range(3, gap.COUNT+1):
    new = {}
    for uid, rows in actors.items():
      if uid in alarms:
        continue
      i, k = rows[j], rows[j-3]

      def threat(length, x, width, current, earlier, i=i, k=k):
        behind = current-length-world.y[i]
        closing = (earlier-length-world.y[k]-behind)/.3
        return (0. <= behind <= 2.+2.*closing and closing > .5 and abs(world.x[i]-x) <= (world.width[i]+width)*.5+.25)

      if threat(traffic.LENGTH, trial.lateral.x[j], 1.8, trial.y[j], trial.y[j-3]):
        new[uid] = j
      for leader in active:
        a, b = actors[leader][j], actors[leader][j-3]
        body = world.length[a], world.x[a], world.width[a]
        if threat(*body, moved.y[a], moved.y[b]) and not threat(*body, world.y[a], world.y[b]):
          new[uid] = j
    if new:
      alarms.update(new)
      moved, active = follow.shift(world, alarms, delay)
      obs, _ = model.update(args[0], world, moved)
      trial = gap.simulate(obs, *args[1:], "quiet", "guard")
  return alarms, trial


class TestResponse(unittest.TestCase):
  def test_stationary_relative_gap_no_actions(self):
    args, world, base = inputs(scene(approach=-3., extra=False))
    for r in model.solve(args, world, base, "guard", 3):
      self.assertFalse(r.alarms)
      self.assertFalse(r.actions)
      self.assertIsNone(r.receipt)
      self.assertIs(r.trial, base)

  def test_delayed_history_rebuild_does_not_reuse_source_velocity(self):
    for timing, first in (("fresh", 7), ("delay", 10), ("burst", 10)):
      args, world, _ = inputs(scene(), timing)
      obs = args[0]
      adjusted, active = follow.shift(world, {3: 3}, 3)
      self.assertEqual(active[3], 6)
      packets, received = model.update(obs, world, adjusted)
      self.assertEqual(received, first)
      self.assertTrue(all(packets[k] is obs[k] for k in range(first)))
      for j, snap in enumerate(packets):
        if j < first:
          continue
        uid = np.flatnonzero(snap.ids == 3)[0]
        rows = np.flatnonzero(world.ids == 3)
        self.assertAlmostEqual(snap.y[uid], adjusted.y[rows[snap.capture]])
        velocity = (adjusted.y[rows[snap.capture]]-adjusted.y[rows[snap.old]])/.5
        self.assertAlmostEqual(snap.vy[uid], velocity)
      self.assertAlmostEqual((obs[first].y-packets[first].y).max(), .01)
      self.assertAlmostEqual((obs[first].vy-packets[first].vy).max(), .02)
      # Late in the clip the response is still 2 m/s below the recorded speed.
      self.assertAlmostEqual((obs[-1].vy-packets[-1].vy).max(), 2.)

  def test_future_edits_and_source_ego_cannot_rewrite_prefix(self):
    def replay_until(data):
      args, world, base = inputs(data, "delay")
      return model.solve(args, world, base, "guard", 3)[-1]
    data = scene()
    before = replay_until(data)
    data[16:81, 4:6] += 1000.
    data[162+15+29:243, 5] -= 1000.
    after = replay_until(data)
    np.testing.assert_array_equal(before.trial.y[:33], after.trial.y[:33])
    np.testing.assert_array_equal(before.trial.lateral.x[:33], after.trial.lateral.x[:33])
    np.testing.assert_array_equal(before.trial.demand[:32], after.trial.demand[:32])
    prefix = before.world.frame < 29
    np.testing.assert_array_equal(before.world.y[prefix], after.world.y[prefix])

  def test_interleaved_history_and_chronological_response(self):
    for timing, delay in (("fresh", 3), ("delay", 8), ("burst", 3)):
      args, world, base = inputs(scene(), timing)
      lead, old_lead, back, old_back = model.ahead(world, 3)
      self.assertGreater(len(lead), 0)
      self.assertTrue(np.all(world.ids[lead] == world.ids[old_lead]))
      self.assertTrue(np.all(world.ids[back] == world.ids[old_back]))
      self.assertTrue(np.all(world.frame[lead]-world.frame[old_lead] == 3))
      self.assertTrue(np.all(world.frame[old_lead] == world.frame[old_back]))
      alarms, trajectory = chronology(args, world, delay)
      resolved = model.solve(args, world, base, "guard", delay)[-1]
      self.assertEqual(resolved.alarms, alarms)
      self.assertEqual(resolved.parents, {4: 3})
      np.testing.assert_array_equal(resolved.trial.y, trajectory.y)
      np.testing.assert_array_equal(resolved.trial.lateral.x, trajectory.lateral.x)

  def test_coupled_actuation_and_chain_avoidance(self):
    args, world, base = inputs(scene())
    original = replay.score(base, world, *args[-2:])
    frozen, direct, chain = [study.assess(world, e, args, original) for e in model.solve(args, world, base, "guard", 3)]
    self.assertEqual(frozen.active, {3: 6})
    self.assertEqual(study.effects(direct, frozen), (7, 14, 17, None))
    self.assertAlmostEqual(direct.extra[3, 4], 2.35)
    self.assertEqual(chain.active, {3: 6, 4: 13})
    self.assertFalse(chain.conflict)
    np.testing.assert_array_equal(base.y[:18], direct.exchange.trial.y[:18])
    self.assertLess(direct.exchange.trial.y[18], base.y[18])
    slow = model.solve(args, world, base, "guard", 8)[-1]
    self.assertEqual(slow.receipt, 12)
    np.testing.assert_array_equal(slow.trial.y, base.y)

  def test_tight_spacing_contact_precedes_ego_application(self):
    args, world, base = inputs(scene(distance=1.))
    original = replay.score(base, world, *args[-2:])
    frozen, direct, chain = [study.assess(world, e, args, original) for e in model.solve(args, world, base, "guard", 3)]
    self.assertAlmostEqual(direct.extra[3, 4], 1.6)
    self.assertGreater(chain.extra[3, 4], direct.extra[3, 4])
    self.assertEqual(study.effects(direct, frozen), (7, 14, None, None))
    self.assertTrue(chain.conflict)

  def test_half_pulse_and_rejections(self):
    args, world, base = inputs(scene())
    full, direct, _ = model.solve(args, world, base, "guard", 3)
    half, _, _ = model.solve(args, world, base, "guard", 3, pulse=.5)
    np.testing.assert_allclose(half.world.y, .5*(world.y+full.world.y))
    with self.assertRaises(ValueError):
      model.update(args[0], world, replace(direct.world, ids=world.ids[::-1]))
    with self.assertRaises(ValueError):
      model.solve(args, world, base, "guard", 0)
    with self.assertRaises(ValueError):
      model.solve(args, world, base, "guard", 3, pulse=-1.)

  def test_different_secondary_responses_do_not_precede_their_own_delay(self):
    args, world, base = inputs(scene())
    _, direct, full = model.solve(args, world, base, "guard", 3)
    for delay, pulse in ((8, 1.), (3, .5), (8, .5)):
      variant = tail.heterogeneous(args, world, base, direct, delay, pulse)
      first = variant.alarms[4]+delay
      same = (world.ids != 4) | (world.frame <= first)
      np.testing.assert_array_equal(direct.world.y[same], variant.world.y[same])
      self.assertEqual(variant.actions[4], first)
      i = (world.ids == 4) & (world.frame == first+1)
      self.assertAlmostEqual((world.y[i]-variant.world.y[i]).item(), .01*pulse)
      self.assertGreater(variant.world.y[-1], full.world.y[-1])


class TestResponseEvidence(unittest.TestCase):
  def test_grid_matches_unmodified_and_one_way_prior(self):
    prior = {(r["kind"], r["motion"], r["response_s"]): r for r in read("traffic_gap_follow")}
    rows = read("traffic_response")
    grid = {(r["kind"], r["motion"], r["delay"], r["pulse"], r["mode"]): r for r in rows}
    self.assertEqual(len(rows), 30)
    self.assertEqual(len(grid), len(rows))
    for key, r in grid.items():
      old = prior[key[:3]]
      self.assertEqual(r["requests"], old["requests"])
      self.assertEqual(r["reference"], old["reference"])
      self.assertEqual(int(r["contact"]), int(r["reference"])+int(r["added"])-int(r["removed"]))
      self.assertEqual(int(r["contact"]), sum(int(r[k]) for k in ("nose", "tail", "side")))
      self.assertLessEqual(int(r["contact"]), int(r["union"]))
      self.assertLessEqual(int(r["union"]), int(r["contact"])+int(r["extra_pair"]))
      for smaller, larger in (("applied", "command"), ("command", "receipt"), ("receipt", "moved"), ("indirect", "moved")):
        self.assertLessEqual(int(r[smaller]), int(r[larger]))
      if r["mode"] == "frozen":
        self.assertEqual(r["receipt"], "0")
        if r["pulse"] == "1.0":
          for c in ("contact", "moved", "removed", "added", "extra_pair", "trade"):
            self.assertEqual(r[c], old[c])
      if r["mode"] != "chain":
        self.assertEqual(r["indirect"], "0")

  def test_matching_and_inner_pairs(self):
    summary = {(r["kind"], r["motion"], r["delay"], r["pulse"], r["mode"]): r for r in read("traffic_response")}
    pairs = read("traffic_response_pairs")
    grid = {(r["kind"], r["motion"], r["delay"], r["pulse"], r["mode"], r["vs"], r["scope"]): r for r in pairs}
    self.assertEqual(len(pairs), 60)
    self.assertEqual(len(grid), 60)
    for key, r in grid.items():
      self.assertEqual(int(r["before"])+int(r["added"])-int(r["removed"]), int(r["after"]))
      self.assertLessEqual(int(r["earlier"])+int(r["later"]), min(int(r["before"]), int(r["after"])))
      if r["scope"] == "all":
        self.assertEqual(r["after"], summary[key[:5]]["union"])
        self.assertEqual(r["before"], summary[(*key[:4], r["vs"])]["union"])
        for field in tuple(r)[7:]:
          self.assertLessEqual(int(grid[(*key[:-1], "inner")][field]), int(r[field]))

  def test_case_counts_and_propagated_pairs(self):
    stats = Counter()
    for r in read("traffic_response_cases"):
      for m, letter in zip(study.NAMES, "fcp", strict=True):
        key = r["kind"], r["motion"], r["delay"], r["pulse"], m
        stats[key, "extra_pair"] += bool(r[letter+"_pair"])
        if m != "frozen":
          for field, suffix in (("command", "_request"), ("applied", "_applied"), ("lateral", "_turn")):
            stats[key, field] += bool(r[letter+suffix])
    for r in read("traffic_response"):
      key = r["kind"], r["motion"], r["delay"], r["pulse"], r["mode"]
      for field in ("extra_pair", "command", "applied", "lateral"):
        self.assertEqual(int(r[field]), stats[key, field])
    timing = [r for r in read("traffic_response_cases") if r["case"] == "49" and r["motion"] == "guard" and r["delay"] == "0.3"]
    self.assertEqual(len(timing), 3)
    for r in timing:
      self.assertEqual(r["c_pair"], "397-405@4.67990")
      self.assertFalse(r["p_pair"])
      self.assertIn("397<405@3.4", r["reactions"])

  def test_indirect_response_changes_and_late_overlap(self):
    report = read("traffic_response_tail")
    self.assertEqual(len(report), 10)
    summary = {(r["kind"], r["mode"]): r for r in read("traffic_response")
               if (r["motion"], r["delay"], r["pulse"]) == ("guard", "0.3", "1.0")}
    details = read("traffic_response_tail_cases")
    prior = read("traffic_probe_launch")
    for row in report:
      k, mode = row["kind"], row["mode"]
      self.assertEqual(row["requests"], summary[k, "coupled"]["requests"])
      self.assertEqual(row["contact"], summary[k, "coupled"]["contact"])
      self.assertEqual(int(row["union"]), int(summary[k, "coupled"]["union"])+int(row["added"])-int(row["removed"]))
      if mode in ("chain", "coupled"):
        self.assertEqual(row["extra"], summary[k, mode]["extra_pair"])
        self.assertEqual(row["indirect"], summary[k, mode]["indirect"])
      cases = [d for d in details if d["mode"] == mode and prior[int(d["case"])-1]["kind"] == k]
      self.assertEqual(sum(bool(d["extra"]) for d in cases), int(row["extra"]))
      self.assertEqual(sum(bool(d["later"]) for d in cases), int(row["late"]))
      self.assertEqual(row["truncated"], "0")
      self.assertEqual(row["late"], row["late_complete"])
      self.assertLessEqual(int(row["late"]), int(row["extended"]))
    for r in details:
      if r["later"]:
        self.assertFalse(r["extra"])
        self.assertNotIn("@", r["ego"])
        for item in r["later"].split("|"):
          self.assertTrue(6.5 < float(item.split("@")[1]) <= 8.5)
    self.assertEqual([r["extra"] for r in details if r["mode"] == "both" and r["case"] == "49"], ["397-405@5.80079"]*3)
    self.assertEqual([r["later"] for r in details if r["mode"] == "chain" and r["later"]], ["321-323@7.93827"]*3)

  def test_command_receipt_and_lag(self):
    details = read("traffic_response_effect")
    summary = read("traffic_response")
    self.assertEqual(len(details), sum(int(r["command"]) for r in summary if r["mode"] == "coupled"))
    applied = Counter()
    for row in details:
      key = row["kind"], row["motion"], row["delay"], row["pulse"]
      applied[key] += bool(row["applied"])
      self.assertLessEqual(float(row["seen"]), float(row["command"]))
      self.assertLessEqual(float(row["capture"]), float(row["command"]))
      self.assertAlmostEqual(float(row["due"])-float(row["command"]), .3 if row["motion"] == "guard" else .8)
      self.assertLess(float(row["command"]), float(row["end"]))
      if row["applied"]:
        self.assertLessEqual(float(row["due"]), float(row["applied"]))
        self.assertLess(float(row["applied"]), float(row["end"]))
        self.assertEqual(row["effect"], "applied")
      if row["effect"] == "late":
        self.assertGreaterEqual(float(row["due"]), float(row["end"])-1e-5)
    for r in summary:
      if r["mode"] == "coupled":
        self.assertEqual(int(r["applied"]), applied[r["kind"], r["motion"], r["delay"], r["pulse"]])

  def test_post_contact_command_differences_are_flagged(self):
    rows = [r for r in read("traffic_response_effect") if (r["motion"], r["delay"], r["pulse"]) == ("guard", "0.3", "1.0")]
    self.assertEqual(Counter(r["effect"] for r in rows), {"late": 8, "limited": 2, "applied": 11})
    self.assertEqual(sum(int(r["after_original"]) for r in rows if r["effect"] == "applied"), 4)
    for row in rows:
      after = bool(row["original_hit"]) and float(row["original_hit"]) <= float(row["command"])
      self.assertEqual(int(row["after_original"]), after)
      if row["case"] == "373":
        self.assertTrue(after)
        self.assertEqual(row["old_front"], row["new_rear"])
        self.assertLess(float(row["old_front_gap"]), 0.)
