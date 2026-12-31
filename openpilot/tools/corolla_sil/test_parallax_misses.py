"""Synthetic causal tests and aggregate checks for the controlled KITTI replay."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_misses as probe, parallax_misses_score as score, parallax_motion as pm
from openpilot.tools.corolla_sil import pixel_depth as pd
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def peak(x=None):
  grid = np.zeros((len(pg.X), len(pd.Z)), dtype=np.float32)
  if x is not None:
    grid[round(x*10)+pg.RADIUS, 8] = .1
  return grid


def pose(x):
  p = np.eye(4)
  p[0, 3] = x
  return p


class TestCausal(unittest.TestCase):
  def test_binary_history_is_causal_and_expires(self):
    flags = np.zeros(27, bool)
    flags[[1, 4, 16]] = True
    expected = np.zeros_like(flags)
    expected[1:15] = expected[16:] = True
    self.assertEqual(score.starts(score.pulses(flags)), 2)
    np.testing.assert_array_equal(score.pulses(flags, 0), flags)
    for end in range(len(flags)+1):
      np.testing.assert_array_equal(score.pulses(flags[:end]), expected[:end])
    for invalid in (-1, True, .5):
      with self.assertRaises(ValueError):
        score.pulses(flags, invalid)
    with self.assertRaises(ValueError):
      score.pulses(flags.astype(float))

  def test_uncertainty_uses_orientation_and_grid_pitch(self):
    stamps = np.arange(11)
    positions = np.column_stack((-.02*stamps, np.zeros(11), np.full(11, 8.)))
    axes = np.tile(np.eye(3)[:, [0, 2]], (11, 1, 1))
    direct = probe.fit(stamps, positions, axes, np.eye(3))
    turned = probe.fit(stamps, positions, axes[:, :, ::-1], np.eye(3))
    self.assertAlmostEqual(direct.vx, -.2)
    self.assertAlmostEqual(direct.uncertainty, .05*3/1.1)
    self.assertAlmostEqual(turned.uncertainty, .125*3/1.1)
    self.assertTrue(probe.supplemental(1.5, direct))
    self.assertFalse(probe.supplemental(1.5, turned))
    self.assertFalse(probe.supplemental(-1.5, direct))
    self.assertFalse(probe.supplemental(1.7, direct))
    self.assertFalse(probe.supplemental(1.2, direct))
    self.assertFalse(probe.supplemental(1.4, probe.Estimate(-.2, .2, True)))
    self.assertFalse(probe.supplemental(1.4, probe.Estimate(-.2, .1, False)))
    positions[4, 0] += .3
    self.assertFalse(probe.fit(stamps, positions, axes, np.eye(3)).valid)
    positions[:, 0] = -.02*stamps
    positions[:, 2] = .36*stamps
    self.assertFalse(probe.fit(stamps, positions, axes, np.eye(3)).valid)

  def test_noncausal_or_invalid_history(self):
    for stamps in (np.array([1, 1]), np.array([1, 0]), np.array([0, 3]), np.arange(12), np.array([0., 1.]), np.array([0])):
      n = len(stamps)
      with self.assertRaises(ValueError):
        probe.fit(stamps, np.ones((n, 3)), np.ones((n, 3, 2)), np.eye(3))
    with self.assertRaises(ValueError):
      probe.fit(np.arange(3), np.full((3, 3), np.nan), np.ones((3, 3, 2)), np.eye(3))

  def test_level_stages(self):
    for x, n, estimate, reason in ((1.2, 2, None, "central"), (1.3, 3, None, "short"),
                                   (1.5, 4, probe.Estimate(-1., .2, False), "rejected"),
                                   (1.5, 4, probe.Estimate(.5, .2, True), "away"),
                                   (1.5, 5, probe.Estimate(-.3, .2, True), "slow"),
                                   (-2.2, 5, probe.Estimate(.45, .2, True), "far"),
                                   (-2., 5, probe.Estimate(.45, .2, True), "hit")):
      self.assertEqual(probe.stage(x, n, estimate), reason)

  def test_pose_cancels_camera_motion(self):
    model = probe.Predictor()
    for t in range(11):
      step = model.step(peak(2.5-.1*t), pose(.1*t))
      self.assertEqual(step.plus.tolist(), [False])
      self.assertEqual(step.base.tolist(), [False])
    self.assertAlmostEqual(step.fits[0].vx, 0.)

  def test_warmup_gap_and_prefix(self):
    model = probe.Predictor()
    outputs = []
    for t in range(15):
      frame = model.step(peak(1.6), pose(-.025*t))
      self.assertEqual(frame.plus.tolist(), [t >= 6])
      self.assertEqual(frame.base.tolist(), [False])
      self.assertEqual(frame.sizes, [min(t+1, 11)])
      outputs.append(frame)
    self.assertFalse(model.step(peak(), pose(0.)).plus.any())
    self.assertEqual(model.step(peak(1.6), pose(-.4)).sizes, [10])
    for _ in range(2):
      self.assertFalse(model.step(peak(), pose(0.)).plus.any())
    restart = model.step(peak(1.6), pose(0.))
    self.assertEqual(restart.sizes, [1])
    self.assertFalse(restart.plus.any())
    short = probe.Predictor()
    for t, ref in enumerate(outputs[:8]):
      current = short.step(peak(1.6), pose(-.025*t))
      np.testing.assert_array_equal(current.plus, ref.plus)
      self.assertEqual(current.fits, ref.fits)

  def test_no_change_to_standard_track_or_alerts(self):
    original, plus = pm.Tracker(), probe.Predictor()
    for t in range(12):
      grid = peak(2.6-.1*t)+peak(-3.+.1*t)
      row = plus.step(grid, pose(0.))
      old = original.step(grid, pose(0.))
      np.testing.assert_array_equal(row.local.ids, old.ids)
      np.testing.assert_array_equal(row.local.velocity, old.velocity)
      np.testing.assert_array_equal(np.flatnonzero(row.base), old.entering()[0])
      self.assertTrue(np.all(~row.base | row.plus))
    self.assertTrue(row.base.any())

  def test_suppression_and_competition(self):
    grid = peak(2.)+peak(2.4)*.5
    tracks = pm.Tracker().step(grid, np.eye(4))
    self.assertEqual(len(tracks.ids), 1)
    for x, expected in ((3., "absent"), (2.4, "suppressed"), (2.1, "contested")):
      person = np.zeros(11)
      person[6:9] = [x, 1., 5.]
      self.assertEqual(score.missing(grid, tracks, person), expected)

  def test_frozen_capture_pose_entry_and_gap(self):
    stamps = np.arange(21)
    xyz = np.tile([1.1, 1., 5.], (21, 1))
    xyz[0, 0] = 1.6
    poses = np.array([pose(0.)]+[pose(1.)]*19+[pose(0.)])
    self.assertEqual(score.lead_time(stamps, xyz, 0, poses), 20)
    poses[5] = pose(0.)
    self.assertEqual(score.lead_time(stamps, xyz, 0, poses), 5)
    with self.assertRaises(ValueError):
      score.lead_time(np.delete(stamps, 2), np.delete(xyz, 2, axis=0), 0, poses)


class TestEvidence(unittest.TestCase):
  def test_denominators_and_attribution(self):
    table = read("parallax_misses_summary")
    reference = {(r["seq"], r["mode"]): r for r in read("parallax_edge_summary") if r["edge"] == "1216"}
    rows = {(r["seq"], r["mode"], r["method"]): r for r in table}
    self.assertEqual(len(rows), len(table))
    self.assertEqual(set(rows), set(product(map(str, pd.LEFT), ("sync", "skew"), score.METHODS)))
    for (seq, mode), old in reference.items():
      base, plus = (rows[seq, mode, k] for k in score.METHODS)
      for k in score.METRICS:
        self.assertEqual(base[k], old[k])
      for key in ("in", "out", "unknown", "in_pair", "out_pair", "unknown_pair", "assignments", "frames", "empty", "no_ped", "peaks"):
        self.assertEqual(base[key], plus[key])
      for key in ("in_hit", "out_hit", "unknown_hit", "forecasts", "extra", "no_ped_extra", "empty_extra", "early_2", "early_5"):
        self.assertLessEqual(int(base[key]), int(plus[key]))
      for r in (base, plus):
        self.assertTrue(int(r["early_5"]) <= int(r["early_2"]) <= int(r["in_hit"]))
        self.assertEqual(int(r["alert"]), int(r["surface"])+int(r["extra"]))
        self.assertTrue(int(r["alert"]) <= int(r["held"]) <= int(r["frames"]))
        self.assertTrue(int(r["held_starts"]) <= int(r["starts"]))
        self.assertTrue(int(r["held_empty"]) <= int(r["empty"]))
        self.assertTrue(int(r["held_no_ped"]) <= int(r["no_ped"]))
        self.assertEqual(int(r["forecasts"]), sum(int(r[k]) for k in ("unmatched", "other_match", "in_hit", "out_hit", "unknown_hit")))

  def test_specific_people_and_timing(self):
    people = read("parallax_misses_people")
    failed = {(r["seq"], r["id"]): r for r in people if r["base_n"] == "0"}
    detail = read("parallax_misses_frames")
    self.assertEqual((len(people), len(failed), len(detail)), (45, 13, 148))
    self.assertEqual(sum(int(r["samples"]) for r in people), 714)
    self.assertEqual(sum(int(r["base_n"]) for r in people), 349)
    self.assertEqual(sum(int(r["plus_n"]) for r in people), 389)
    self.assertEqual({key for key, r in failed.items() if int(r["plus_n"])}, {("19", p) for p in ("35", "47", "48")})
    self.assertEqual({(r["seq"], r["id"]) for r in detail}, set(failed))
    for r in people:
      self.assertEqual(sum(int(r[k]) for k in score.STAGES), int(r["samples"]))
      self.assertEqual(r["base_n"], r["hit"])
      if r["base_delay"]:
        self.assertLessEqual(int(r["plus_delay"]), int(r["base_delay"]))
    for (seq, pid), summary in failed.items():
      trace = [r for r in detail if (r["seq"], r["id"]) == (seq, pid)]
      self.assertEqual(len(trace), int(summary["samples"]))
      self.assertEqual(len({r["frame"] for r in trace}), len(trace))
      self.assertEqual(Counter(r["reason"] for r in trace), Counter({k: int(summary[k]) for k in score.STAGES}))
      for r in trace:
        self.assertTrue(1 <= int(r["lead"]) <= 20)
        self.assertEqual(bool(r["claimed_by"]), r["reason"] == "contested")
      hits = [r for r in trace if r["plus"] == "1"]
      self.assertEqual(len(hits), int(summary["plus_n"]))
      if hits:
        self.assertEqual(int(hits[0]["frame"])-int(summary["first"]), int(summary["plus_delay"]))
        self.assertEqual(hits[0]["lead"], summary["plus_lead"])
        self.assertTrue(all(r["surface"] == "1" and r["reason"] == "slow" and r["fit"] == "1" for r in hits))
        for latency in (2, 5):
          self.assertEqual(int(summary[f"plus_early_{latency}"]), int(any(int(r["lead"]) > latency for r in hits)))

  def test_reconstruct_misses_from_original_people(self):
    prior = [r for r in read("parallax_edge_incoming") if r["label"] == "in"]
    people = read("parallax_misses_people")
    self.assertEqual(len({(r["seq"], r["id"]) for r in people}), 45)
    for person in people:
      source = [r for r in prior if r["seq"] == person["seq"] and r["id"] == person["id"]]
      self.assertEqual(len(source), int(person["samples"]))
      self.assertEqual(sum(int(r["new_hit"]) for r in source), int(person["base_n"]))
      self.assertEqual(sum(r["new_pair"] == "0" for r in source), sum(int(person[k]) for k in ("absent", "suppressed", "contested")))
      self.assertEqual(sorted(int(r["frame"]) for r in source), list(range(int(person["first"]), int(person["last"])+1)))
    for name, two, five in (("base", 31, 31), ("plus", 35, 34)):
      self.assertEqual(sum(int(r[name+"_early_2"]) for r in people), two)
      self.assertEqual(sum(int(r[name+"_early_5"]) for r in people), five)
    counts = Counter(r["reason"] for r in read("parallax_misses_frames"))
    self.assertEqual(counts, Counter({"absent": 40, "suppressed": 5, "contested": 12, "central": 11, "short": 8,
                                     "rejected": 1, "away": 18, "slow": 53}))

  def test_held_controls_are_not_additional_person_detections(self):
    summaries = read("parallax_misses_summary")
    for mode, growth, vacant in (("sync", 0, 0), ("skew", 7, 7)):
      changes = Counter()
      for seq in map(str, pd.LEFT):
        base, plus = [r for r in summaries if (r["seq"], r["mode"]) == (seq, mode)]
        for key in ("held", "held_empty", "held_no_ped"):
          delta = int(plus[key])-int(base[key])
          self.assertGreaterEqual(delta, 0)
          changes[key] += delta
      self.assertEqual((changes["held"], changes["held_empty"]), (growth, vacant))

  def test_no_double_counting_new_frames(self):
    data = read("parallax_misses_added")
    totals = read("parallax_misses_summary")
    self.assertEqual(len(data), len({(r["seq"], r["mode"], r["frame"], r["track"]) for r in data}))
    for r in data:
      self.assertEqual(int(r["new_frame"]), int(r["surface"] == r["base_any"] == "0"))
      self.assertTrue(int(r["known"]) <= int(r["long_n"]) <= probe.WINDOW)
      self.assertGreaterEqual(int(r["long_n"]), probe.MIN_POINTS)
      self.assertEqual(bool(r["id"]), r["label"] != "unmatched")
      self.assertEqual(bool(r["lead"]), r["label"] == "in")
      if r["prior_gap"]:
        self.assertTrue(0 < int(r["prior_gap"]) < int(r["frame"]))
      if r["id"]:
        self.assertTrue(1 <= int(r["same"]) <= int(r["known"]))
    new_sync = [r for r in data if r["mode"] == "sync" and r["new_frame"] == "1"]
    self.assertEqual({(r["seq"], r["frame"], r["id"]) for r in new_sync}, {("16", "52", "22"), ("16", "52", "23")})
    for seq, mode in product(map(str, pd.LEFT), ("sync", "skew")):
      base, plus = [r for r in totals if (r["seq"], r["mode"]) == (seq, mode)]
      local = [r for r in data if (r["seq"], r["mode"]) == (seq, mode)]
      self.assertEqual(len(local), int(plus["forecasts"])-int(base["forecasts"]))
      for label in ("in", "out", "unknown"):
        self.assertEqual(sum(r["label"] == label for r in local), int(plus[label+"_hit"])-int(base[label+"_hit"]))
      for key, tag in (("extra", None), ("empty_extra", "empty"), ("no_ped_extra", "no_ped")):
        frames = {r["frame"] for r in local if r["new_frame"] == "1" and (tag is None or r[tag] == "1")}
        self.assertEqual(len(frames), int(plus[key])-int(base[key]))
    self.assertEqual(Counter((r["seq"], r["id"], r["label"]) for r in data if r["mode"] == "sync" and r["label"] in ("in", "out", "unknown")),
                     Counter({(r["seq"], r["id"], r["label"]): int(r["added"]) for r in read("parallax_misses_changes")}))


if __name__ == "__main__":
  unittest.main()
