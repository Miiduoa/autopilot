"""Precomputed KITTI comparisons and synthetic stereo fault checks. No KITTI files required."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_gap as study, parallax_gap_score as score
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_parallax_stress import outcome, slots


def cloud(*xs, z=5.5):
  return np.array([[x, .45, z] for x in xs], float).reshape(-1, 3)


def samples(pair_frames, tall_frames, speed=1.6, z=5.5):
  def capture(t, frames):
    return cloud(1.8+(6-t)*.1*speed, z=z) if t in frames else cloud()
  return {t: study.Surfaces(capture(t, tall_frames), capture(t, pair_frames)) for t in (1, 2, 5, 6)}


def pose(n=14):
  return np.tile(np.eye(4), (n, 1, 1))


class TestGap(unittest.TestCase):
  def test_match_reciprocal_unique(self):
    rotation = np.eye(3)
    self.assertIsNone(study.match(cloud(1.), cloud(), 0, rotation, 1))
    self.assertIsNone(study.match(cloud(1.), cloud(.9, 1.1), 0, rotation, 1))
    self.assertIsNone(study.match(cloud(1., 1.2), cloud(1.1), 0, rotation, 1))
    self.assertIsNone(study.match(cloud(1., 1.2), cloud(1.22), 0, rotation, 1))
    self.assertEqual(study.match(cloud(1., 1.2), cloud(.95, 1.19), 1, rotation, 1), 1)
    self.assertIsNone(study.match(cloud(1.), cloud(1.5), 0, rotation, 1))
    self.assertEqual(study.match(cloud(1.), cloud(1.5), 0, rotation, 3), 0)

  def test_mixed_unique_exposures_and_real_elapsed_time(self):
    frames = samples((5, 6), (1, 2, 5, 6))
    self.assertIsNone(study.fit(frames, np.eye(3), 6, 0, "pair", False))
    mixed = study.fit(frames, np.eye(3), 6, 0, "pair", True)
    assert mixed is not None
    np.testing.assert_allclose(mixed.velocity, [-1.6, 0., 0.], atol=1.e-10)
    self.assertEqual(mixed.points, "23--33")
    frames[2] = study.Surfaces(cloud(), cloud())
    self.assertIsNone(study.fit(frames, np.eye(3), 6, 0, "pair", True))

  def test_no_shortcuts(self):
    frames = samples((1, 2, 5, 6), (), z=5.5)
    for history in (frames | {7: frames[1]}, dict.fromkeys(range(1, 7), frames[1]),
                    {k: v for k, v in frames.items() if k > 1}, frames | {0: frames[1]}):
      with self.assertRaises(ValueError):
        study.fit(history, np.eye(3), 6, 0, "pair", True)
    no_bridge = dict.fromkeys((1, 3, 4, 5, 6), frames[1])
    no_bridge[1] = study.Surfaces(cloud(), cloud())
    self.assertIsNone(study.fit(no_bridge, np.eye(3), 6, 0, "pair", False))

  def test_fitted_motion_limits(self):
    frames = samples((1, 2, 5, 6), (), speed=0.)
    frames[1] = study.Surfaces(cloud(), cloud(2.22))
    frames[6] = study.Surfaces(cloud(), cloud(2.22))
    self.assertIsNone(study.fit(frames, np.eye(3), 6, 0, "pair", False))
    frames = samples((1, 2, 5, 6), (), speed=0.)
    for i, z in ((1, 6.2), (2, 5.5), (5, 4.8), (6, 4.1)):
      frames[i] = study.Surfaces(cloud(), cloud(1.8, z=z))
    self.assertIsNone(study.fit(frames, np.eye(3), 6, 0, "pair", False))

  def test_current_pair_inside_live_flank(self):
    frames = samples((5, 6), (1, 2))
    b = study.middle.images.masks.layers.encode(10)
    signal = {k: "-"*6+c for k, c in (("face", "-"), ("upper_lr", "-"), ("lower_lr", "-"), ("flank_lr", b))}
    decision = study.lateral.Decision(11, 6, {"face": 12., "outer": 3.5, "inward": 11., "linked": 11.}, "depth", None)
    pair = study.motion.Tracks(np.array([10]), cloud(1.8), np.zeros((1, 3)), np.ones(1))
    args = (frames, pose(), decision, signal, {6: np.array([1.7, 1.8])}, pair)
    self.assertIsNone(study.recover(*args, False))
    answer = study.recover(*args, True)
    assert answer is not None
    self.assertEqual((answer.route, answer.points), ("side", "22--33"))
    self.assertAlmostEqual(answer.at, 1.)
    self.assertEqual(answer.gap, 3.5)
    with self.assertRaises(ValueError):
      study.recover(*args[:-1], replace(pair, xyz=cloud(2.)), True)

  def test_repaired_middle_peak(self):
    frames = samples((1, 2, 5, 6), ())
    b = study.middle.images.masks.layers.encode(4)
    signal = {k: "-"*6+c for k, c in (("face", "-"), ("upper_lr", "-"), ("lower_lr", "-"), ("flank_lr", b))}
    decision = study.lateral.Decision(11, 6, {"face": 12., "outer": 2., "inward": 11., "linked": 11.}, "depth", None)
    pair = study.motion.Tracks(np.array([10]), cloud(1.8), np.zeros((1, 3)), np.ones(1))
    answer = study.recover(frames, pose(), decision, signal, {6: np.array([1.8])}, pair, False)
    assert answer is not None
    self.assertEqual((answer.route, answer.points), ("middle", "22--22"))
    self.assertAlmostEqual(answer.gap, 3.7)
    self.assertEqual(pair.ids.tolist(), [10])
    self.assertFalse(pair.velocity.any())

  def test_original_replay_and_no_reception(self):
    n = 14
    signal = dict.fromkeys(study.middle.ref.gate.pl.LABELS, "-"*n)
    signal["frames"] = str(n)
    grids = np.zeros((n, 121, 69))
    for i in range(1, 7):
      grids[i, 38+i, 24] = .10

    def replay():
      return dict(study.sweep(signal, {"samples": "0", "masks": ""}, {"n": "0", "pair": ""}, grids, pose(), np.arange(n)))

    schedules = replay()
    self.assertEqual(len(schedules), 23)
    self.assertEqual(schedules[5, 0, 0][11].estimate("gap"), schedules[5, 0, 0][11].estimate("mixed"))
    self.assertNotIn(8, schedules[5, 2, 3])
    self.assertNotIn(9, schedules[5, 2, 3])
    received = schedules[5, 2, 3][11]
    with self.assertRaises(ValueError):
      received.estimate("bad")
    self.assertIsNone(received.estimate("gap"))
    self.assertEqual(received.single, received.mixed)
    self.assertEqual(received.estimate("mixed"), 7.2)
    grids[3:5, 20, 4] = grids[7:, 20, 4] = .04
    self.assertEqual(received, replay()[5, 2, 3][11])

  def test_score_uses_same_fault_baseline(self):
    person = score.parallax_station_truth.Person(4, np.ones(3), 5., 0)
    actor = score.parallax_station_truth.Truth(person, 1, 4, 5., False, False)
    clear = score.parallax_station_truth.Truth(None, 0, None, None, True, True)

    def result(base, a, b):
      old = study.old.Observation(11, 6, "linked", None, base, None)
      pick = study.Pick("side", 1.8, 5.5, -1.6, 1., "22--33", 3.5)
      return study.Result(old, replace(pick, gap=a) if a else None, replace(pick, gap=b) if b else None)

    rows = [(1, None, actor), (1, result(None, None, 8.5), actor), (1, result(10., 5., 5.5), actor),
            (1, result(5., None, 1.), actor), (1, result(None, 3., 3.), clear), (1, result(10., 4., 5.), clear)]
    chosen = score.summarize(rows, "prefer", "all")
    keys = ("positive", "drops", "missing", "new", "near_now", "far_now", "fixed", "lost", "extras", "extra_now", "extra_closer")
    self.assertEqual(tuple(chosen[k] for k in keys), (4, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1))
    self.assertAlmostEqual(chosen["mae"], 2.5)
    with self.assertRaises(ValueError):
      score.summarize([(1, result(3., 4., None), actor)], "single", "all")


def index(row):
  return int(row["delay"]), int(row["width"]), int(row["phase"]), row["group"]


def expand(rows, bits):
  for r in rows:
    mask = int(r["mask"], 16)
    if not 0 < mask < (1 << bits):
      raise AssertionError("Invalid scenario mask")
    for bit in range(bits):
      if mask & (1 << bit):
        w, phase = divmod(bit, 10)
        yield (int(r["delay"]), 0 if bit == 20 else w+1, phase, r["seq"], int(r["t"])), r


class TestGapEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.results = {(*index(r), r["method"]): r for r in read("parallax_gap_summary")}
    cls.old = {index(r): r for r in read("parallax_stress_summary") if r["method"] == "gap"}
    cls.source = slots()
    cls.baseline = {(r["seq"], int(r["delay"]), int(r["t"])): r for r in read("parallax_stress_cases")}
    cls.history = dict(expand(read("parallax_stress_history"), 20))
    cls.effects = {"single": {}, "mixed": {}}
    for key, r in expand(read("parallax_gap_cases"), 21):
      for name in ("single", "mixed") if r["method"] == "both" else (r["method"],):
        if key in cls.effects[name]:
          raise AssertionError("Repeated outcome")
        cls.effects[name][key] = r
    cls.effects["prefer"] = cls.effects["mixed"] | {k: v for k, v in cls.effects["single"].items() if v["route"]}

  def test_complete_baselines(self):
    self.assertEqual(len(self.results), len(read("parallax_gap_summary")))
    self.assertEqual(len(self.results), 23*4*4)
    for (d, w, phase, group, method), r in self.results.items():
      self.assertIn((w, phase), study.old.FAULTS)
      self.assertIn(d, (5,) if w else (0, 2, 5))
      self.assertIn(group, ("all", "box", "occluded", "other"))
      self.assertIn(method, study.METHODS)
      self.assertEqual(sum(int(r[k]) for k in ("early", "missing", "within", "late")), int(r["positive"]))
      self.assertEqual(bool(r["mae"]), r["missing"] != r["positive"])
      self.assertLessEqual(int(r["early3"]), int(r["early"]))
      self.assertLessEqual(int(r["late3"]), int(r["late"]))
      base = self.results[d, w, phase, group, "gap"]
      self.assertTrue(all(base[k] == r[k] for k in ("n", "positive", "clear", "drops", "drop_pos")))
      if group != "other":
        prev = self.old[d, w, phase, group]
        for k in ("n", "positive", "missing", "early", "early3", "within", "late", "late3", "clear", "extras", "mae", "drops", "drop_pos"):
          self.assertEqual(base[k], prev[k])

  def test_uses_only_delivered_points(self):
    stamps = {str(k): score.parallax_clear.arrivals(len(sample.frames)) for k, sample in score.pixel_depth.LEFT.items()}
    for name, changes in self.effects.items():
      for key, row in changes.items():
        d, w, phase, seq, t = key
        slot = t-d
        i = int(row["i"])
        times = study.old.drop(stamps[seq], w, phase)
        self.assertEqual(times[slot], i)
        prior = self.history.get(key, self.baseline.get((seq, d, t)))
        if prior:
          self.assertEqual(prior["gap"], row["gap"])
        else:
          self.assertEqual(outcome(row["gap"], row), self.source[seq, d, t])
        if not row["route"]:
          self.assertEqual(outcome(row["gap"], row), "x")
          self.assertEqual(row["gap"], row["value"])
          continue
        self.assertIn(row["route"], ("tall", "middle", "side"))
        self.assertTrue(not row["gap"] or float(row["value"]) < float(row["gap"]))
        history = row["points"]
        self.assertIn("-", history)
        self.assertLessEqual(len(history), 6)
        self.assertGreaterEqual(len(history.replace("-", "")), 4)
        self.assertEqual(history[0], "3" if row["route"] == "tall" else "2")
        if name == "single" or row["route"] == "tall":
          self.assertEqual(set(history), {"-", history[0]})
        for step, channel in enumerate(history):
          self.assertEqual(i-step in times[:slot+1], channel in "23")
        self.assertEqual(bool(row["same"]), bool(row["target"]))

  def test_cover_every_prior_far_error(self):
    severe = {k for k, v in self.history.items() if outcome(v["gap"], self.baseline[k[3], 5, k[4]]) == "x"}
    self.assertEqual(len(severe), 31)
    self.assertEqual(len({k[3:] for k in severe}), 8)
    for changes in self.effects.values():
      self.assertEqual({k for k, r in changes.items() if outcome(r["gap"], r) == "x"}, severe)

  def test_transitions_match_every_summary(self):
    for (d, w, phase, group, method), summary in self.results.items():
      base = self.results[d, w, phase, group, "gap"]
      delta = Counter()
      effects = Counter()
      error = 0.
      for (delay, width, p, seq, t), r in self.effects.get(method, {}).items():
        if (delay, width, p) != (d, w, phase) or not r["route"]:
          continue
        if group == "occluded" and self.baseline.get((seq, d, t), {}).get("occ") not in ("1", "2"):
          continue
        if group == "other" and seq in ("15", "19"):
          continue
        if group == "box":
          r = dict(r, target=r["box"])
        a, b = outcome(r["gap"], r), outcome(r["value"], r)
        delta[a] -= 1
        delta[b] += 1
        if r["target"]:
          ref = float(r["target"])
          error += abs(float(r["value"])-ref)-(abs(float(r["gap"])-ref) if r["gap"] else 0.)
        effects["changed"] += 1
        effects["new"] += a == "m"
        effects["new_good"] += (a, b) == ("m", "w")
        effects["gained"] += a != "w" and b == "w"
        effects["lost"] += a == "w" and b != "w"
        effects["near_now"] += a != "s" and b == "s"
        effects["far_now"] += a != "x" and b == "x"
        effects["fixed"] += a == "x" and b == "w"
        effects["extra_now"] += a == "0"
        effects["extra_closer"] += a == "1"
      for field in tuple(summary)[tuple(summary).index("changed"):]:
        self.assertEqual(int(summary[field]), effects[field])
      for field, codes in (("missing", "m"), ("within", "w"), ("early", "se"), ("early3", "s"), ("late", "lx"), ("late3", "x"), ("extras", "1")):
        self.assertEqual(int(summary[field])-int(base[field]), sum(delta[c] for c in codes))
      initial = (int(base["positive"])-int(base["missing"]))*float(base["mae"] or 0)
      actual = (int(summary["positive"])-int(summary["missing"]))*float(summary["mae"] or 0)
      self.assertAlmostEqual(initial+error, actual, delta=.00002*(1+int(base["positive"])))

  def test_failures_when_the_gap_precedes_all_remaining_samples(self):
    failed = set()
    for (_, w, phase, seq, t), row in self.effects["prefer"].items():
      if outcome(row["gap"], row) != "x" or outcome(row["value"], row) != "x":
        continue
      failed.add((seq, t, w, phase))
      times = study.old.drop(score.parallax_clear.arrivals(len(score.pixel_depth.LEFT[int(seq)].frames)), w, phase)
      i = int(row["i"])
      received = [j for j in range(i-5, i+1) if j in times[:t-5+1]]
      self.assertEqual(received, list(range(received[0], i+1)))
      self.assertFalse(row["route"])
    expected = {("19", 311, 2, 1)} | {("19", 1020+n, 2, p) for n in range(1, 4) for p in range(1, n+1)}
    self.assertEqual(failed, expected)

  def test_same_frame_has_different_histories(self):
    slot = (5, 1, 5, "19", 1021)
    single = self.effects["single"][slot]
    mixed = self.effects["mixed"][slot]
    self.assertEqual(single["i"], "1016")
    self.assertEqual(single["i"], mixed["i"])
    self.assertEqual(single["gap"], mixed["gap"])
    self.assertEqual(outcome(single["value"], single), "x")
    self.assertEqual(outcome(mixed["value"], mixed), "w")
    self.assertEqual((mixed["points"], mixed["route"]), ("2-3333", "side"))
    self.assertLess(abs(float(mixed["at"])-1.2), .005)
    self.assertEqual(self.effects["prefer"][slot], mixed)

  def test_recovered_ranges_can_be_too_near(self):
    # Same target under both labels at t=211. At t=660 they instead refer to different people.
    severe = Counter()
    for (_, width, _, seq, t), row in self.effects["prefer"].items():
      if outcome(row["gap"], row) == "s" or outcome(row["value"], row) != "s":
        continue
      self.assertEqual((seq, row["same"]), ("19", "0"))
      severe[width, t] += 1
      box = dict(row, target=row["box"])
      if t == 660:
        self.assertNotEqual(row["pid"], row["box_pid"])
        self.assertEqual((outcome(row["gap"], box), outcome(row["value"], box)), ("x", "w"))
      else:
        self.assertEqual(row["pid"], row["box_pid"])
        self.assertEqual(outcome(row["value"], box), "s")
    self.assertEqual(severe, Counter({(1, 210): 2, (1, 211): 2, (1, 566): 1,
                                      (2, 211): 2, (2, 559): 1, (2, 560): 1, (2, 561): 1, (2, 660): 3}))

  def test_exposure_realignments_can_leave_gaps_without_injected_drops(self):
    # At the end of a skew block the right exposure jumps from 78 to 80.
    stamps = score.parallax_clear.arrivals(100)
    self.assertEqual(tuple(stamps[79:81]), (78, 80))
    intact = {k: r for k, r in self.effects["prefer"].items() if not k[1]}
    self.assertEqual(set(intact), {(5, 0, 0, "19", t) for t in (85, 86, 87)})
    for row in intact.values():
      self.assertEqual(int(row["i"])-row["points"].index("-"), 79)
      self.assertEqual(outcome(row["value"], row), ".")
      self.assertFalse(row["box"])
