"""Offline signed support, temporal projection, ambiguity and full replay checks."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_clear, parallax_conflict as probe, parallax_conflict_images as masks
from openpilot.tools.corolla_sil import parallax_conflict_truth as attribution, view_camera
from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_layers as pl, pixel_depth as pd
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

IDENTITY = np.eye(4)
PAIR = {"linked": 10., "gated": 3.25, "face": 10.5}


def anchor(x=2.05, vx=-1.5, z=5.30, vz=0., tick=5):
  return probe.Anchor(1, tick, np.array([x, .45, z]), np.array([vx, 0., vz]))


def witness(track, xs=(1.6,), i=8, t=13, delivery=IDENTITY):
  return probe.compare(track, np.array(xs), 4.75, 3.25, IDENTITY, delivery, i, t)


def synthetic():
  n = 14
  grids = np.zeros((n, len(pg.X), len(pd.Z)))
  for j in range(1, 7):
    grids[j, pg.RADIUS+28-2*j, 10] = .06
  poses = np.repeat(IDENTITY[None], n, axis=0)
  signal = {k: ["-"]*n for k in pl.LABELS}
  signal["face"][6] = pl.encode(36)
  signal["flank_lr"][6] = pl.encode(10)
  return grids, poses, signal, np.arange(n)


class TestConflict(unittest.TestCase):
  def test_signed_columns(self):
    a = np.zeros((3, 45, len(pd.Z)))
    a[:2, [0, 9], 9] = pd.MIN_AREA
    a[1:, [35, 44], 9] = pd.MIN_AREA
    a[1:, [1, 42], 10] = pd.MIN_AREA
    code = masks.pack(a, 4.75)
    self.assertEqual(code, "80601")
    np.testing.assert_allclose(masks.coordinates(code), [-2.2, -1.3, 1.3, 2.2])
    with self.assertRaises(ValueError):
      masks.pack(a, 5.)
    a[1:, 10, 9] = pd.MIN_AREA
    with self.assertRaises(ValueError):
      masks.pack(a, 4.75)
    for bad in ("ffff", "00000", "xx111", "fffff1"):
      with self.assertRaises(ValueError):
        masks.coordinates(bad)

  def test_strictly_nearer(self):
    _, _, signal, _ = synthetic()
    self.assertEqual(masks.isolated(signal, 6), 5.)
    signal["lower_lr"][6] = pl.encode(10)
    self.assertIsNone(masks.isolated(signal, 6))
    signal["lower_lr"][6] = pl.encode(9)
    self.assertIsNone(masks.isolated(signal, 6))
    signal["flank_lr"][6] = pl.encode(20)
    with self.assertRaises(ValueError):
      masks.isolated(signal, 6)

  def test_side_attribution(self):
    # Target aligned with X, another box pointing diagonally away from the test column.
    scene = view_camera.actors([(1.8, 1.5, 5., 1.5, 1., .8, 0., 1), (2.5, 1.5, 5.8, 1., .2, 2., np.pi/4., 0)])
    xs = np.array([1.2, 1.8, 2.5])
    np.testing.assert_array_equal(attribution.touching(scene, xs, 4.5),
                                  [[True, False], [True, False], [False, True]])
    who = np.array([[0, 2, 0, 0, 0, 0, 1.8, 1.5, 5.]])
    near = probe.resolve(13, 8, PAIR, [witness(anchor(), (1.8,))])
    status = attribution.check(scene, who, 2, xs, 4.5, near)
    self.assertTrue(status.same and status.chosen and status.typed)
    self.assertFalse(status.other)
    other = attribution.check(scene, who, 3, xs, 4.5, near)
    self.assertTrue(other.other and not other.chosen)
    self.assertFalse(other.same)

  def test_volume_edges(self):
    self.assertTrue(witness(anchor()).paired)
    self.assertFalse(witness(anchor(), (2.,)).paired)
    self.assertIsNone(witness(anchor(z=6.25)))
    self.assertTrue(witness(anchor(z=6.2499)).paired)
    self.assertFalse(witness(anchor(vz=2.)).entering)
    self.assertTrue(witness(anchor(x=1.425, vx=-.45, tick=8)).entering)
    self.assertFalse(witness(anchor(x=1.4251, vx=-.45, tick=8)).entering)
    self.assertFalse(witness(anchor(x=1.40, vx=-.449, tick=8)).entering)
    for track in (anchor(tick=4), anchor(tick=9)):
      with self.assertRaises(ValueError):
        witness(track)

  def test_disjoint_intervals_are_not_a_distance_override(self):
    for old, flag in ((None, "single"), (4.749, "tied"), (4.75, "tied"), (4.751, "separate")):
      proposal = probe.resolve(13, 8, dict(PAIR, linked=old), [])
      self.assertEqual(proposal.conflict, flag)
      self.assertEqual(proposal.lines["inward"], old)
      chosen = probe.resolve(13, 8, dict(PAIR, linked=old), [witness(anchor())])
      self.assertEqual(chosen.conflict, flag)
      self.assertEqual(chosen.lines["inward"], PAIR["gated"])

  def test_forecast_and_pose(self):
    for sign in (-1, 1):
      w = witness(anchor(2.05*sign, -1.5*sign), (1.6*sign,))
      self.assertAlmostEqual(w.at, .85*sign)
      self.assertTrue(w.paired and w.entering)
      self.assertFalse(witness(anchor(2.05*sign, -1.5*sign), (1.6*sign,), t=8).entering)
      opposite = IDENTITY.copy()
      opposite[0, 3] = -.4*sign
      self.assertFalse(witness(anchor(2.05*sign, -1.5*sign), delivery=opposite).entering)

  def test_cannot_mix_different_anchors(self):
    closes = witness(anchor(), (-1.6,))
    leaves = witness(anchor(x=-1.6, vx=-.6), (-1.6,))
    r = probe.resolve(13, 8, PAIR, [closes, leaves])
    self.assertEqual(r.reason, "motion")
    self.assertEqual(r.lines["overlap"], 3.25)
    self.assertEqual(r.lines["unsigned"], 3.25)
    self.assertEqual(r.lines["inward"], 10.)
    self.assertEqual(probe.resolve(13, 8, PAIR, []).reason, "depth")
    self.assertEqual(probe.resolve(13, 8, PAIR, [closes]).reason, "lateral")
    valid = probe.resolve(13, 8, PAIR, [witness(anchor())])
    self.assertEqual(valid.lines["fresh"], 10.)
    self.assertEqual(valid.lines["inward"], 3.25)
    self.assertEqual(probe.resolve(13, 8, PAIR, [witness(anchor(x=1.6, tick=8))]).lines["fresh"], 3.25)

  def test_skipped_exposure_never_supplies_image(self):
    grids, poses, _, stamps = synthetic()
    stamps[4] = -1
    grids[:] = 0.
    grids[[0, 4], pg.RADIUS, 19] = .12
    history = dict(probe.anchors(grids, poses, stamps))
    self.assertNotIn(4, history)
    self.assertFalse(any(history.values()))
    stamps[4] = 3
    with self.assertRaises(ValueError):
      list(probe.anchors(grids, poses, stamps))

  def test_new_observation_supersedes_old_velocity(self):
    grids, poses, _, stamps = synthetic()
    history = dict(probe.anchors(grids, poses, stamps))
    self.assertEqual(len(history[6]), 1)
    self.assertEqual(history[6][0].tick, 6)
    self.assertEqual(history[9][0].tick, 6)
    self.assertFalse(history[10])

  def test_causal_and_no_measurement_extension(self):
    grids, poses, signal, stamps = synthetic()

    def run():
      history = dict(probe.anchors(grids, poses, stamps))
      fields = {6: np.array([1.6])}
      return {r.t: r for r in probe.candidates(signal, fields, poses, stamps, history, 5)}

    first = run()
    self.assertEqual(first[11].reason, "enter")
    self.assertEqual(first[11].lines["inward"], 3.5)
    self.assertIsNone(first[12].lines["inward"])
    grids[7:] = grids[1]
    poses[12:, 0, 3] = 20.
    signal["face"][7:] = [pl.encode(2)]*7
    self.assertEqual(first[11], run()[11])


def evidence(key):
  return read("parallax_conflict_"+key)


class TestConflictEvidence(unittest.TestCase):
  def test_mask_coverage(self):
    sources = {s["seq"]: s for s in read("parallax_layers_signals")}
    rows = evidence("masks")
    self.assertEqual(len(rows), 9)
    for row in rows:
      data = masks.unpack(sources.pop(row["seq"]), row["masks"])
      self.assertEqual(len(data), int(row["samples"]))
      for xs in data.values():
        self.assertTrue(((abs(xs) >= 1.3) & (abs(xs) <= 2.2)).all())
    self.assertFalse(sources)

  def test_common_denominators(self):
    original = {(r["delay"], r["group"], r["method"]): r for r in read("parallax_layers_summary")
                if r["method"] in ("face", "linked", "gated")}
    rows = evidence("summary")
    self.assertEqual(len({(r["delay"], r["group"], r["method"]) for r in rows}), 3*6*len(probe.METHODS))
    for r in rows:
      self.assertEqual(int(r["positive"]), sum(int(r[k]) for k in ("missing", "early", "within", "late")))
      self.assertLessEqual(int(r["early3"]), int(r["early"]))
      self.assertLessEqual(int(r["late3"]), int(r["late"]))
      self.assertLessEqual(int(r["extras"]), int(r["clear"]))
      self.assertLessEqual(int(r["positive"])+int(r["clear"]), int(r["n"]))
      key = r["delay"], r["group"], r["method"]
      if key in original:
        ref = original.pop(key)
        for field in r.keys() & ref.keys():
          self.assertEqual(r[field], ref[field])
    self.assertFalse(original)

  def test_all_receipts(self):
    series = evidence("timelines")
    self.assertEqual(len({(r["seq"], r["delay"]) for r in series}), 27)
    counts = {}
    for row in series:
      n, d = len(row["decision"]), int(row["delay"])
      stamps = parallax_clear.arrivals(n)
      for t, reason in enumerate(row["decision"]):
        self.assertIn(reason, "bdlme-")
        self.assertEqual(reason == "-", t <= d or stamps[t-d] < 0)
        self.assertEqual(row["inward"][t], row["gated" if reason == "e" else "linked"][t])
        for name in ("linked", "gated", "inward"):
          self.assertEqual(reason == "-", row[name][t] == "-")
          self.assertIn(row[name][t], "-.01meswlx")
      for name in ("linked", "gated", "inward"):
        counts.setdefault((row["delay"], name), Counter()).update(row[name])
    for r in evidence("summary"):
      key = r["delay"], r["method"]
      if r["group"] == "all" and key in counts:
        counter = counts.pop(key)
        for field, codes in (("early", "es"), ("early3", "s"), ("within", "w"), ("missing", "m"), ("late", "lx"),
                             ("late3", "x"), ("clear", "01"), ("extras", "1")):
          self.assertEqual(int(r[field]), sum(counter[c] for c in codes))
    self.assertFalse(counts)

  def test_counts_by_reason(self):
    rows = evidence("attribution")
    self.assertEqual(len(rows), 12)
    for item in rows:
      chosen = "dlme"[("depth", "lateral", "motion", "enter").index(item["reason"])]
      events = [(out, new) for r in evidence("timelines") if r["delay"] == item["delay"]
                for reason, out, new in zip(r["decision"], r["gated"], r["inward"], strict=True) if reason == chosen]
      self.assertEqual(len(events), int(item["total"]))
      self.assertEqual(sum(a in "meswlx" for a, _ in events), int(item["positive"]))
      self.assertEqual(sum(a in "01" for a, _ in events), int(item["clear"]))
      self.assertEqual(sum(a == "w" for a, _ in events), int(item["outer_within"]))
      self.assertEqual(sum(b == "x" for _, b in events), int(item["inward_late3"]))
      self.assertLessEqual(int(item["same"])+int(item["none"]), int(item["positive"]))
      if chosen == "e":
        self.assertLessEqual(int(item["chosen_same"]), int(item["same"]))
      else:
        self.assertEqual(item["chosen_same"], "")

  def test_uncertainty(self):
    groups = evidence("uncertainty")
    self.assertEqual(len(groups), 12)
    for group in groups:
      flags = {"base": "b", "single": "s", "tied": "t", "separate": "d"}
      key = flags[group["conflict"]]
      found = [(d, a, b) for r in evidence("timelines") if r["delay"] == group["delay"]
               for d, a, b, flag in zip(r["decision"], r["gated"], r["inward"], r["conflict"], strict=True) if flag == key]
      self.assertEqual(len(found), int(group["n"]))
      self.assertEqual(sum(d == "e" for d, _, _ in found), int(group["accepted"]))
      self.assertEqual(sum(b in "meswlx" for _, _, b in found), int(group["positive"]))
      self.assertEqual(sum(b == "x" for _, _, b in found), int(group["late3"]))
      self.assertEqual(sum(a == "s" and b == "x" for _, a, b in found), int(group["flips"]))
      self.assertTrue(all((d == "b") == (key == "b") for d, _, _ in found))

  def test_changed_person_and_severe_overshoot(self):
    rows = [r for r in evidence("examples") if r["delay"] == "5" and r["seq"] == "19"]
    cases = {int(r["t"]): r for r in rows}
    a = cases[209]
    self.assertEqual(a["pid"], "27")
    self.assertEqual((float(a["low"]), float(a["high"])), (-2.2, -2.1))
    self.assertEqual((a["same"], a["typed"]), ("0", "1"))
    self.assertLess(abs(float(a["target"])-float(a["inward"])), .75)
    self.assertGreater(float(a["target"])-float(a["gated"]), 14.)
    window = [r for r in rows if r["pid"] == "83"]
    self.assertEqual(len(window), 16)
    self.assertEqual([int(r["age"]) for r in window if r["reason"] == "enter"], [1, 2, 3])
    self.assertTrue(all(abs(float(r["target"])-float(r["inward"])) <= .75 for r in window))
    self.assertEqual((cases[660]["chosen"], cases[661]["chosen"]), ("0", "1"))
    for t in (311, 312, 937, 938):
      r = cases[t]
      self.assertEqual(r["conflict"], "separate")
      self.assertGreater(float(r["inward"])-float(r["target"]), 3.)
      self.assertLess(float(r["gated"])-float(r["target"]), -3.)

  def test_examples(self):
    rows = evidence("examples")
    accepted = {(r["seq"], r["delay"], i) for r in evidence("timelines") for i, code in enumerate(r["decision"]) if code == "e"}
    for row in rows:
      t, i = int(row["t"]), int(row["capture"])
      self.assertIn(t-i-int(row["delay"]), (0, 1))
      if row["reason"] == "enter":
        accepted.remove((row["seq"], row["delay"], t))
        self.assertEqual(row["inward"], row["gated"])
        self.assertLessEqual(int(row["age"]), probe.AGE)
        self.assertLessEqual(abs(float(row["at"])), 1.2)
        self.assertLessEqual(abs(float(row["x"])-float(row["col"])), .4)
        self.assertLess(float(row["x"])*float(row["vx"]), 0.)
      else:
        self.assertEqual(row["inward"], row["linked"])
    self.assertFalse(accepted)
