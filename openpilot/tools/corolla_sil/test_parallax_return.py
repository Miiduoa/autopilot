"""Check peak boundaries, causal histories and report consistency without loading the recordings."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_clear, parallax_return as study, parallax_return_images as images
from openpilot.tools.corolla_sil import parallax_return_score as score
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def poses(n=18):
  return np.repeat(np.eye(4)[None], n, axis=0)


def decision(t=15, i=10):
  return study.ref.Decision(t, i, {"inward": 10., "linked": 10., "outer": 1.}, "motion", None)


def tracks(rows):
  xyz = np.array([[x, .45, z] for x, z, _ in rows])
  speed = np.array([[vx, 0., 0.] for _, _, vx in rows])
  return study.motion.Tracks(np.arange(len(rows)), xyz, speed, np.full(len(rows), 5))


def field():
  return np.zeros((45, len(images.pd.Z)))


class TestReturn(unittest.TestCase):
  def test_peak_order_and_nonmaximum_suppression(self):
    g = field()
    g[0, 0] = .04
    g[4, 3] = .045
    g[-1, -1] = .05
    g[4, 7] = .03
    code = images.encode(g)
    self.assertEqual(len(code), 6)
    self.assertEqual(images.encode(images.decode(code)[images.SPAN]), code)
    np.testing.assert_allclose(study.motion.peaks(images.decode(code))[:, [0, 2]], [[2.2, 20.], [-1.8, 3.75], [-1.8, 4.75]])
    self.assertFalse(images.decode("").any())
    for invalid in (code+code[:2], code[1:], "ZY", "00.0", "0043"):
      with self.assertRaises(ValueError):
        images.decode(invalid)

  def test_manifest(self):
    row = {"n": "2", "pair": ".00"}
    result = study.unpack(row, [10, 12], "pair")
    self.assertFalse(result[10].any())
    self.assertTrue(result[12].any())
    with self.assertRaises(ValueError):
      study.unpack(row, [10], "pair")
    with self.assertRaises(ValueError):
      study.unpack(dict(row, pair="."*2), [10, 12], "pair")
    self.assertEqual(study.unpack({"n": "0", "pair": ""}, [], "pair"), {})

  def test_depth_interval_and_projection(self):
    m = poses()
    m[15, 2, 3] = .5
    m[15, 0, 3] = .2
    source = tracks([(1.75, z, -.7) for z in (4.499, 4.5, 8.25, 11.5, 11.501)])
    items = study.candidates(decision(), source, m)
    self.assertEqual([p.key for p in items], [1, 2, 3])
    self.assertAlmostEqual(items[1].estimate, 5.95)
    self.assertAlmostEqual(items[1].static_x, 1.55)
    self.assertAlmostEqual(items[1].moving_x, 1.2)
    self.assertAlmostEqual(items[1].inward, .7)

  def test_receipt_age_and_side_boundaries(self):
    for sign in (1., -1.):
      data = tracks([(x*sign, 6., -sign) for x in (1.2, 1.4, 1.401, 2.15, 2.151)])
      self.assertEqual([p.key for p in study.candidates(decision(), data, poses())], [1, 2, 3])
      self.assertEqual([p.key for p in study.candidates(decision(10), data, poses())], [1])
      for time in (9, 17):
        with self.assertRaises(ValueError):
          study.candidates(decision(time), data, poses())

  def test_no_override_without_unresolved_conflict(self):
    data = tracks([(1.6, 6., -.85)])
    for reason in ("base", "enter"):
      self.assertFalse(study.candidates(replace(decision(), reason=reason), data, poses()))
    for far in (2.5, None):
      item = replace(decision(), lines={"inward": far, "linked": far, "outer": 1.})
      self.assertFalse(study.candidates(item, data, poses()))

  def test_direction_and_competing_depth(self):
    data = tracks([(-1.8, 6., 1.), (1.6, 7., .45), (1.5, 8., 0.)])
    raw = study.candidates(decision(), data, poses())
    items = study.select([replace(raw[0], size=1), *raw[1:]], raw[:1])
    self.assertIsNone(items["single"])
    self.assertEqual(items["tall"].key, 2)
    self.assertEqual(items["reach"].key, 2)
    self.assertEqual(items["fitted"].key, 0)
    self.assertEqual(items["persistent"].key, 0)
    self.assertEqual(study.select(raw[:1], [])["single"].key, 2)

  def test_dynamic_range_and_same_side_ambiguity(self):
    tracked = tracks([(1.6, 7., -.3), (2.1, 7.5, .4)])
    tracked.velocity[0, 2] = 1.5
    picks = study.select(study.candidates(decision(), tracked, poses()), [])
    self.assertAlmostEqual(picks["drift"].estimate, 5.95)
    self.assertIsNone(picks["distinct"])
    tracked.xyz[1, 0] *= -1.
    options = study.candidates(decision(), tracked, poses())
    self.assertFalse(options[0].ambiguous)
    self.assertAlmostEqual(study.select(options, [])["distinct"].estimate, 5.95)
    for item in (replace(options[0], moving_x=1.451), replace(options[0], size=3), replace(options[0], forecast=None)):
      self.assertIsNone(study.select([item], [])["drift"])
    tracked.xyz[1, 0] *= -1.
    tracked.xyz[1, 2] = 8.
    self.assertFalse(study.candidates(decision(), tracked, poses())[0].ambiguous)

  def test_later_attribution_outside_near_crop(self):
    scene = score.view_camera.actors([(1.7, 1.5, 8.5, 1.5, .5, 1., np.pi/4., 1)])
    items = np.array([[305, 36, 0, 0, 0, 0, 1.7, 1.5, 8.5]])
    owner = score.old.gt.Person(36, items[0, 6:9], 6., 0)
    near = study.candidates(decision(), tracks([(1.6, 8.25, 0.)]), poses())[0]
    self.assertEqual(score.alignment(scene, items, owner, near), 1)
    self.assertEqual(score.alignment(scene, items, owner, replace(near, x=-1.6)), 0)
    self.assertEqual(score.alignment(scene, items, replace(owner, pid=27), near), 0)

  def test_causal_tracking(self):
    m = poses()
    x = field()
    x[22+17, 13] = .05
    grids = {j: images.decode(images.encode(x)) for j in range(1, len(m))}
    stamps = np.arange(len(m))
    stamps[3] = -1
    first = study.history(grids, m, stamps)
    self.assertNotIn(3, first)
    self.assertEqual(first[4].size.tolist(), [3])
    grids[3][:] = 0.
    grids[6][:] = 0.
    m[7:, 0, 3] = 50.
    second = study.history(grids, m, stamps)
    for i in (1, 2, 4, 5):
      for key in ("ids", "xyz", "velocity", "size"):
        np.testing.assert_array_equal(getattr(first[i], key), getattr(second[i], key))
    self.assertEqual(len(second[6].ids), 0)
    stamps[3] = 2
    with self.assertRaises(ValueError):
      study.history(grids, m, stamps)


def report(name):
  return read("parallax_return_"+name)


def status(value, target):
  delta = float(value)-float(target)
  return "s" if delta < -3. else "e" if delta < -.75 else "w" if delta <= .75 else "l" if delta <= 3. else "x"


class TestReturnEvidence(unittest.TestCase):
  def test_measurement_manifest(self):
    counts = {r["seq"]: int(r["samples"]) for r in read("parallax_conflict_masks")}
    total = 0
    for row in report("peaks"):
      n = counts.pop(row["seq"])
      self.assertEqual(int(row["n"]), n)
      total += n
      for name in ("tall", "pair"):
        decoded = study.unpack(row, range(n), name)
        self.assertEqual(len(decoded), n)
        if name == "pair":
          self.assertTrue(all(g.any() for g in decoded.values()))
    self.assertFalse(counts)
    self.assertEqual(total, 880)

  def test_prior_rows(self):
    before = {(r["delay"], r["group"], r["method"]): r for r in read("parallax_conflict_summary") if r["method"] in study.BASE}
    previous = {(r["delay"], r["group"]): r for r in before.values() if r["method"] == "inward"}
    rows = report("summary")
    self.assertEqual(len({(r["delay"], r["group"], r["method"]) for r in rows}), 3*6*len(study.METHODS))
    for row in rows:
      d, g, name = row["delay"], row["group"], row["method"]
      self.assertEqual(sum(int(row[k]) for k in ("missing", "early", "within", "late")), int(row["positive"]))
      self.assertLessEqual(int(row["early3"]), int(row["early"]))
      self.assertLessEqual(int(row["late3"]), int(row["late"]))
      if name in study.BASE:
        old = before.pop((d, g, name))
        for field in old.keys() & row.keys():
          self.assertEqual(old[field], row[field])
      else:
        ref = previous[d, g]
        for field in ("n", "positive", "clear", "extras", "missing"):
          self.assertEqual(ref[field], row[field])
        self.assertEqual(int(ref["within"])+int(row["new"])-int(row["lost"]), int(row["within"]))
        self.assertEqual(int(row["added_late3"]), 0)
    self.assertFalse(before)

  def test_all_changes_and_far_errors(self):
    prior = {(r["seq"], r["delay"]): r for r in read("parallax_conflict_timelines")}
    far = {(key, i) for key, r in prior.items() for i, code in enumerate(r["inward"]) if code == "x"}
    unique = set()
    counts = Counter()
    for r in report("changes"):
      key, t = (r["seq"], r["delay"]), int(r["t"])
      self.assertNotIn((key, t), unique)
      unique.add((key, t))
      ref = prior[key]
      i, d = int(r["i"]), int(r["delay"])
      self.assertIn(t-i-d, (0, 1))
      self.assertEqual(parallax_clear.arrivals(len(ref["inward"]))[t-d], i)
      if ref["inward"][t] == "x":
        far.remove((key, t))
      else:
        self.assertTrue(any(r[k] for k in study.NEW))
      for method in study.NEW:
        if not r[method]:
          continue
        self.assertEqual(ref["conflict"][t], "d")
        self.assertNotEqual(ref["decision"][t], "e")
        self.assertLess(float(r["gated"]), float(r[method]))
        self.assertLess(float(r[method]), float(r["inward"]))
        counts[d, method, "replaced"] += 1
        counts[d, method, "clear_nearer"] += int(r["clear"])
        if r["target"]:
          start = ref["inward"][t]
          end = status(r[method], r["target"])
          self.assertEqual(start, status(r["inward"], r["target"]))
          counts[d, method, "new"] += start != "w" and end == "w"
          counts[d, method, "lost"] += start == "w" and end != "w"
          counts[d, method, "fixed_late3"] += start == "x" and end == "w"
          counts[d, method, "added_early3"] += start != "s" and end == "s"
    self.assertFalse(far)
    for row in report("summary"):
      if row["group"] == "all" and row["method"] in study.NEW:
        for field in ("new", "lost", "replaced", "clear_nearer", "fixed_late3", "added_early3"):
          self.assertEqual(counts[int(row["delay"]), row["method"], field], int(row[field]))

  def test_detailed_picks(self):
    changed = {(r["seq"], r["delay"], r["t"]): r for r in report("changes")}
    for detail in report("cases"):
      original = changed[detail["seq"], detail["delay"], detail["t"]]
      self.assertEqual(detail["i"], original["i"])
      self.assertEqual(detail["estimate"], original[detail["method"]])
      self.assertGreater(abs(float(detail["x"])), 1.2)
      self.assertGreaterEqual(int(detail["size"]), 1)
      self.assertIn(detail["same"], ("0", "1") if original["target"] else ("",))
      if detail["method"] in ("drift", "distinct"):
        self.assertGreaterEqual(int(detail["size"]), 4)
        self.assertLessEqual(abs(float(detail["moving_x"])), 1.45)
        self.assertLessEqual(float(detail["x"])*float(detail["vx"]), 0.)
        if detail["method"] == "distinct":
          self.assertEqual(detail["ambiguous"], "0")
      if detail["method"] == "fitted":
        self.assertLess(float(detail["x"])*float(detail["vx"]), 0.)
      if detail["method"] == "persistent":
        self.assertGreaterEqual(int(detail["size"]), 3)

  def test_observed_recovery_and_boundaries(self):
    changed = report("changes")
    adopted = [(r["seq"], int(r["delay"]), int(r["t"])) for r in changed if r["distinct"]]
    self.assertEqual(adopted, [("19", 2, 309), ("19", 2, 935), *(("19", 5, t) for t in (311, 312, 937, 938))])
    affected = {int(r["t"]): r for r in changed if r["delay"] == "5" and r["distinct"]}
    self.assertEqual(Counter(r["pid"] for r in affected.values()), Counter({"36": 2, "86": 2}))
    for r in affected.values():
      for name, code in (("gated", "s"), ("inward", "x"), ("distinct", "w")):
        self.assertEqual(status(r[name], r["target"]), code)
      self.assertEqual(status(r["distinct"], r["box"]), "w")
    peaks = [r for r in report("cases") if r["delay"] == "5" and r["method"] == "distinct"]
    self.assertEqual({int(r["t"]) for r in peaks if r["same"] == "1"}, set(affected))
    self.assertEqual([r["t"] for r in peaks if abs(float(r["moving_x"])) > 1.4], ["311"])
    remaining = [r for r in changed if r["target"] and status(r["distinct"] or r["inward"], r["target"]) == "x"]
    self.assertEqual([(r["seq"], r["pid"], r["t"]) for r in remaining], [("15", "8", "83")])
    overshoot = [r for r in changed if r["target"] and r["delay"] == "5" and r["drift"] and
                 status(r["drift"], r["target"]) == "s" and status(r["inward"], r["target"]) != "s"]
    self.assertEqual(Counter(r["pid"] for r in overshoot), Counter({"27": 9}))
    self.assertTrue(all(not r["distinct"] for r in overshoot))

  def test_paired_regressions_against_prior_methods(self):
    changes = {(r["seq"], int(r["t"])): r for r in report("changes") if r["delay"] == "5" and r["distinct"]}
    counter = {m: Counter() for m in ("linked", "gated", "inward")}
    for row in read("parallax_conflict_timelines"):
      if row["delay"] != "5":
        continue
      for t, current in enumerate(row["inward"]):
        new = changes.pop((row["seq"], t), None)
        label = status(new["distinct"], new["target"]) if new else current
        for method, counts in counter.items():
          previous = row[method][t]
          if previous != label:
            counts[previous+label] += 1
    self.assertFalse(changes)
    self.assertEqual(counter["inward"], {"xw": 4})
    self.assertEqual(counter["linked"], {"xw": 7, "we": 2, "ws": 1})
    gated = counter["gated"]
    self.assertEqual(sum(n for k, n in gated.items() if k.endswith("w")), 79)
    self.assertEqual(sum(n for k, n in gated.items() if k.startswith("w")), 5)
    self.assertEqual((gated["01"], gated["10"]), (23, 3))
