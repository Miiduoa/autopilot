"""Boundary, causal loss, and report checks that do not require the raw KITTI recordings."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_stress as study, parallax_stress_score as score
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def poses(n=14):
  return np.repeat(np.eye(4)[None], n, axis=0)


def anchor(x=-1.5, speed=1., z=9., vz=0., key=10, tick=1):
  return study.previous.ref.Anchor(key, tick, np.array([x, .45, z]), np.array([speed, 0., vz]))


class TestStress(unittest.TestCase):
  def test_slots_including_earlier_omissions(self):
    stamps = np.array([0, 1, 2, -1, 3, 4, 6, 7, 8, 9, 10, 11])
    np.testing.assert_array_equal(study.drop(stamps, 1, 4), [0, 1, 2, -1, -1, 4, 6, 7, 8, 9, 10, 11])
    np.testing.assert_array_equal(study.drop(stamps, 2, 9), [0, 1, 2, -1, 3, 4, 6, 7, 8, -1, -1, 11])
    np.testing.assert_array_equal(study.drop(stamps, 0, 0), stamps)
    for width in (1, 2):
      diff = np.array([study.drop(stamps, width, phase) != stamps for phase in range(10)])
      np.testing.assert_array_equal(diff.sum(axis=0), width*(stamps > 0))
    self.assertEqual(stamps[4], 3)

  def test_schedules_rejected(self):
    for stamps in ([0, 1, 1], [0, 2, 3], [0, -1, -1, 1], [0, -2, 2], [0.0, 1.], [1, 2]):
      with self.assertRaises(ValueError):
        study.drop(np.array(stamps), 1, 0)
    for w, p in ((1, -1), (0, 2), (2, 10), (True, 1), (2, False)):
      with self.assertRaises(ValueError):
        study.drop(np.arange(6), w, p)

  def test_current_exposure_and_delivery_projection(self):
    scene = poses()
    scene[6, :3, 3] = (.15, 0., .5)
    current = anchor(vz=1.)
    focus = study.predict([current], scene, 1, 6)
    assert focus is not None
    self.assertAlmostEqual(focus.gap, 7.2)
    self.assertAlmostEqual(focus.at, -1.15)
    scene[7:, :3, 3] = 999.
    self.assertEqual(study.predict([current], scene, 1, 6), focus)
    self.assertIsNone(study.predict([current], scene, 2, 6))
    self.assertIsNone(study.predict([current], scene, 1, 1))
    with self.assertRaises(ValueError):
      study.predict([anchor(tick=2)], scene, 1, 6)
    with self.assertRaises(ValueError):
      study.predict([current], scene, 1, 8)
    with self.assertRaises(ValueError):
      study.predict([anchor(z=np.nan)], scene, 1, 6)

  def test_side_and_range_boundaries(self):
    for sign in (1, -1):
      for x, v, expected in ((1.2, 1., False), (1.3, .449, False), (1.3, .45, True), (1.3, -.6, False),
                             (1.7, 1., True), (1.7001, 1., False)):
        a = anchor(sign*x, -sign*v)
        self.assertEqual(study.predict([a], poses(), 1, 6) is not None, expected)
    for z, valid in ((2.9999, False), (3., True), (20., True), (20.001, False)):
      self.assertEqual(study.predict([anchor(z=z)], poses(), 1, 6) is not None, valid)

  def test_rounded_rotation_does_not_move_an_edge_peak_outside(self):
    scene = poses()
    scene[1, 0, 0] += 1.e-7
    a = anchor(x=-1.2)
    a = replace(a, world=scene[1, :3, :3] @ a.world)
    self.assertLess(a.moved(scene[1], 1)[0], -1.2-study.EPS)
    self.assertIsNone(study.predict([a], scene, 1, 6))

  def test_nearest_projection_not_first_track(self):
    far = anchor(z=10., key=1)
    best = anchor(z=11., vz=-3., key=3)
    near = anchor(z=9.5, x=-1.6, key=2)
    for peaks in ([best, near, far], [far, near, best]):
      selected = study.predict(peaks, poses(), 1, 6)
      assert selected is not None
      self.assertEqual(selected.key, 3)

  def test_arm_differences(self):
    peak = study.predict([anchor()], poses(), 1, 6)
    row = study.Observation(6, 1, "linked", 13., 12., peak)
    self.assertEqual([row.estimate(m) for m in study.METHODS], [12., 7.2, 12.])
    no_face = replace(row, face=None, distinct=None)
    self.assertEqual([no_face.estimate(m) for m in study.METHODS], [None, 7.2, 7.2])
    with self.assertRaises(ValueError):
      no_face.estimate("other")

  def test_delivered_frame_with_broken_history(self):
    n = 14
    signal = dict.fromkeys(study.previous.ref.gate.pl.LABELS, "-"*n)
    signal["frames"] = str(n)
    masks = {"samples": "0", "masks": ""}
    peaks = {"n": "0", "pair": ""}
    grids = np.zeros((n, 121, 69))
    for i in range(1, 7):
      grids[i, 40+i, 24] = .10

    def replay():
      return dict(study.sweep(signal, masks, peaks, grids, poses(n), np.arange(n)))

    grid = replay()
    self.assertEqual(len(grid), 23)
    self.assertEqual(grid[5, 0, 0][9].estimate("gap"), 7.2)
    self.assertNotIn(8, grid[5, 1, 3])
    self.assertEqual(grid[5, 1, 3][9].i, 4)
    self.assertIsNone(grid[5, 1, 3][9].estimate("gap"))
    self.assertEqual(grid[5, 1, 3][10].estimate("gap"), 7.2)
    self.assertIsNone(grid[5, 2, 3][10].estimate("gap"))
    # A discarded pair can never modify the estimate. A subsequent exposure also cannot change an earlier result.
    grids[3] = grids[6] = 0.
    self.assertEqual(grid[5, 1, 3][10], replay()[5, 1, 3][10])

  def test_score_boundaries_and_dropped_controls(self):
    self.assertEqual([score.code(v, 5., False) for v in (None, 1.99, 2., 4.25, 5.75, 8., 8.001)], list("msewwlx"))
    present = score.truth.Truth(score.truth.Person(2, np.array([0., 1., 6.8]), 5., 0), 1, 2, 5., False, False)
    clear = score.truth.Truth(None, 0, None, None, True, True)

    def obs(gap):
      return study.Observation(10, 5, "linked", None, gap, None)

    rows = [(obs(5.), None, present), (obs(None), obs(5.), present), (obs(2.), obs(None), present),
            (obs(None), obs(7.), clear), (obs(7.), None, clear), (obs(1.), obs(9.), present)]
    summary = score.metrics(rows, "distinct", "all")
    names = ("n", "positive", "missing", "within", "late3", "clear", "extras", "drops", "mae")
    self.assertEqual(tuple(summary[k] for k in names), (6, 4, 2, 1, 1, 2, 1, 2, 2.))
    for k in ("drop_good", "drop_extra", "drop_missing", "gained", "missing_now", "returned", "far_now", "extra_now"):
      self.assertEqual(summary[k], 1)
    for k in ("lost", "near_now", "removed"):
      self.assertEqual(summary[k], 0)


def report(name):
  return read("parallax_stress_"+name)


def outcome(value, row):
  if not row["target"]:
    return str(int(bool(value))) if row["clear"] == "1" else "."
  if not value:
    return "m"
  diff = float(value)-float(row["target"])
  return "s" if diff < -3. else "e" if diff < -.75 else "w" if diff <= .75 else "l" if diff <= 3. else "x"


def slots():
  old = {(r["seq"], int(r["delay"])): list(r["inward"]) for r in read("parallax_conflict_timelines")}
  for r in read("parallax_return_changes"):
    if r["distinct"]:
      old[r["seq"], int(r["delay"])][int(r["t"])] = outcome(r["distinct"], r)
  return {(k, d, t): value for (k, d), line in old.items() for t, value in enumerate(line) if value != "-"}


class TestStressEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.metrics = {(int(r["delay"]), int(r["width"]), int(r["phase"]), r["group"], r["method"]): r for r in report("summary")}
    cls.clean = {(r["seq"], int(r["delay"]), int(r["t"])): r for r in report("cases")}
    cls.old = slots()
    cls.effects = {}
    for r in report("history"):
      for bit in range(20):
        if int(r["mask"], 16) & (1 << bit):
          w, p = divmod(bit, 10)
          key = r["seq"], int(r["delay"]), int(r["t"]), w+1, p
          if key in cls.effects:
            raise AssertionError("Repeated effect")
          cls.effects[key] = r

  def test_old_denominators_and_rollup(self):
    self.assertEqual(len(self.metrics), 23*3*3)
    self.assertEqual(len(self.metrics), len(report("summary")))
    old = {(int(r["delay"]), r["group"]): r for r in read("parallax_return_summary") if r["method"] == "distinct"}
    for (d, w, p, group, name), r in self.metrics.items():
      self.assertIn((w, p), study.FAULTS)
      self.assertIn(d, (5,) if w else (0, 2, 5))
      self.assertIn(group, ("all", "box", "occluded"))
      self.assertIn(name, study.METHODS)
      reference = old[d, group]
      for k in ("n", "positive", "clear"):
        self.assertEqual(reference[k], r[k])
      if name == "distinct" and not w:
        for k in (reference.keys() & r.keys())-{"lost"}:
          self.assertEqual(reference[k], r[k])
      self.assertEqual(sum(int(r[k]) for k in ("missing", "early", "within", "late")), int(r["positive"]))
      self.assertLessEqual(int(r["early3"]), int(r["early"]))
      self.assertLessEqual(int(r["late3"]), int(r["late"]))
      self.assertEqual(bool(r["mae"]), int(r["missing"]) < int(r["positive"]))
      a = self.metrics[d, 0, 0, group, name]
      for metric, gain, loss, removed, sign in (("missing", "missing_now", "returned", "drop_missing", 1),
                                               ("within", "gained", "lost", "drop_good", -1), ("extras", "extra_now", "removed", "drop_extra", -1)):
        self.assertEqual(int(r[metric]), int(a[metric])+int(r[gain])-int(r[loss])+sign*int(r[removed]))

  def test_every_phase_accounts_for_the_same_frames(self):
    for (_, _, _, group, name), a in self.metrics.items():
      if a["delay"] != "5" or a["width"] != "0":
        continue
      for w in (1, 2):
        trials = [self.metrics[5, w, p, group, name] for p in range(10)]
        for k, total in (("drops", "n"), ("drop_pos", "positive"), ("drop_clear", "clear"),
                         ("drop_good", "within"), ("drop_extra", "extras")):
          self.assertEqual(sum(int(r[k]) for r in trials), w*int(a[total]))
        self.assertEqual(sum(int(r["drop_missing"]) for r in trials), w*(int(a["positive"])-int(a["missing"])))

  def test_differences_and_chronology(self):
    self.assertEqual(len(self.clean), len(report("cases")))
    for key, r in self.clean.items():
      self.assertEqual(self.old[key], outcome(r["distinct"], r))
      self.assertIn(key[2]-key[1]-int(r["i"]), (0, 1))
      if r["key"]:
        self.assertEqual(r["origin"], "linked")
        self.assertTrue(abs(float(r["x"])) > 1.2 and abs(float(r["at"])) <= 1.2)
        self.assertLess(float(r["x"])*float(r["vx"]), 0.)
        self.assertGreaterEqual(abs(float(r["vx"])), .45)
        self.assertEqual(bool(r["same"]), bool(r["target"]))
      else:
        self.assertEqual(r["wide"], r["distinct"])
      self.assertEqual(r["gap"], r["distinct"] if r["face"] else r["wide"])
    for (seq, d, t, w, p), row in self.effects.items():
      original = self.clean[seq, d, t]
      self.assertEqual(d, 5)
      self.assertEqual(row["i"], original["i"])
      self.assertGreaterEqual((t-5-p) % 10, w)
      self.assertEqual(row["gap"], row["distinct"] if original["face"] else row["wide"])
    for r in report("history"):
      self.assertTrue(0 < int(r["mask"], 16) < 1 << 20)

  def test_reconstruct_all_central_outcomes(self):
    for (d, w, p, group, method), row in self.metrics.items():
      if group != "all":
        continue
      status = Counter()
      transitions = Counter()
      for key, prior in self.old.items():
        if key[1] != d:
          continue
        initial = self.clean.get(key)
        before = outcome(initial[method], initial) if initial else prior
        if (key[2]-d-p) % 10 < w:
          after = "0" if before in "01" else "." if before == "." else "m"
        else:
          modified = self.effects.get((*key, w, p))
          after = outcome(modified[method], initial) if modified else before
          transitions[before+after] += 1
        status[after] += 1
      for name, code in (("missing", "m"), ("early3", "s"), ("within", "w"), ("late3", "x"), ("extras", "1")):
        self.assertEqual(int(row[name]), status[code])
      for name, label in (("missing_now", "m"), ("near_now", "s"), ("gained", "w"), ("far_now", "x"), ("extra_now", "1")):
        self.assertEqual(sum(n for (a, b), n in transitions.items() if a != b == label), int(row[name]))
      for name, label in (("returned", "m"), ("lost", "w"), ("removed", "1")):
        self.assertEqual(sum(n for (a, b), n in transitions.items() if b != a == label), int(row[name]))

  def test_development_examples(self):
    person = self.clean["15", 5, 83]
    self.assertEqual((person["pid"], person["i"]), ("8", "77"))
    self.assertEqual(outcome(person["distinct"], person), "x")
    self.assertEqual(outcome(person["gap"], person), "w")
    next_frame = self.clean["15", 5, 84]
    self.assertEqual(outcome(next_frame["distinct"], next_frame), "m")
    self.assertEqual(outcome(next_frame["gap"], next_frame), "w")
    for t in (219, 220):
      side = self.clean["19", 5, t]
      self.assertEqual(side["pid"], "27")
      self.assertEqual(outcome(side["wide"], side), "s")
      self.assertEqual(side["distinct"], side["gap"])
    empty = self.clean["14", 2, 65]
    self.assertEqual(outcome(empty["distinct"], empty), "0")
    self.assertEqual(outcome(empty["gap"], empty), "1")

  def test_history_failures_on_valid_receipts(self):
    affected = [("15", 83), ("15", 84), ("19", 311), ("19", 312), ("19", 937), ("19", 938),
                ("19", 1021), ("19", 1022), ("19", 1023)]
    for (seq, t), expected in zip(affected, ("5w3x", "5w3m", "4w4x", "4w1e3x", "5w3x", "5w3x", "4w4x", "4w4x", "3w5x"), strict=True):
      key = seq, 5, t
      old = self.clean[key]
      self.assertEqual(outcome(old["gap"], old), "w")
      delivered = [self.effects.get((*key, 2, p), old) for p in range(10) if (t-5-p) % 10 >= 2]
      counts = Counter(outcome(row["gap"], old) for row in delivered)
      self.assertEqual(counts, {k: int(n) for n, k in zip(expected[::2], expected[1::2], strict=True)})
    x = self.effects["15", 5, 83, 2, 5]
    self.assertEqual(x["gap"], self.clean["15", 5, 83]["distinct"])
    self.assertFalse(self.effects["15", 5, 84, 2, 5]["gap"])
    for t in (1021, 1023):
      key = "19", 5, t
      row = self.effects[*key, 1, 5]
      self.assertEqual(row["origin"], "linked")
      self.assertEqual(outcome(row["gap"], self.clean[key]), "x")
    side = self.clean["19", 5, 659]
    shift = self.effects["19", 5, 659, 1, 9]
    self.assertEqual(outcome(shift["gap"], side), "s")
    self.assertLess(abs(float(shift["gap"])-float(side["box"])), .75)
    self.assertNotEqual(side["pid"], side["box_pid"])
