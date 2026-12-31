"""Independent clock, obstruction, decision and evidence checks for the recorded stereo experiment."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_clear as pc, parallax_clear_score as score
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def strip_points(near=25, far=8):
  return np.array([(x, 1.7, z) for x in (-1., 0., .9) for z in [10.]*near+[16.]*far])


class TestVisibility(unittest.TestCase):
  def test_three_strips_and_veto(self):
    def probe(a):
      return pc.support(*a.T, 1000.)
    points = strip_points()
    empty = probe(points)
    self.assertEqual(empty, pc.View(25, 8, 0))
    self.assertEqual(pc.flags(empty, False), (True, True))
    self.assertEqual(pc.flags(empty, True), (False, False))
    self.assertEqual(pc.flags(probe(strip_points(24, 9)), False), (False, False))
    self.assertEqual(pc.flags(probe(strip_points(26, 7)), False), (True, False))
    self.assertEqual(pc.flags(probe(points[points[:, 0] != 0.]), False), (False, False))
    raised = probe(np.vstack([points, [0., .3, 10.]]))
    self.assertEqual(raised.obstruction, 925)
    self.assertEqual(pc.flags(raised, False), (False, False))
    self.assertEqual(probe(np.vstack([points, [2., .3, 10.]])), empty)

  def test_half_scale_disparity_and_sparse_blind_spots(self):
    left = np.array([[710., 0., 612., 0.], [0., 710., 185., 0.], [0., 0., 1., 0.]])
    right = left.copy()
    right[0, 3] = -352.
    raw = np.full((136, 560), 112, dtype=np.int16)
    for x in (-.8, 0., .8):
      for z, width, height in ((11, 5, 5), (16, 4, 2)):
        u = round((x*710/z+612-96.5)/2)
        v = round((1.7*710/z+185-98.5)/2)
        raw[v:v+height, u:u+width] = 352*8//z
    self.assertEqual(pc.visibility(raw, left, right), pc.View(25, 8, 0))
    # Only 99 valid pixels pass both thresholds. No rays are required elsewhere.
    self.assertEqual(pc.flags(pc.visibility(raw, left, right), False), (True, True))
    raw[56:67, 253:264] = 352*8//11
    self.assertEqual(pc.flags(pc.visibility(raw, left, right), False), (False, False))

  def test_no_evidence_is_not_clear(self):
    self.assertEqual(pc.flags(None, False), (False, False))
    left = np.array([[710., 0., 612., 0.], [0., 710., 185., 0.], [0., 0., 1., 0.]])
    right = left.copy()
    right[0, 3] = -380.
    raw = np.full((136, 560), 112, dtype=np.int16)  # SGBM invalid disparity for minDisparity 8
    self.assertEqual(pc.visibility(raw, left, right), pc.View(0, 0, 0))
    with self.assertRaises(ValueError):
      pc.visibility(raw.astype(float), left, right)
    for v in (np.nan, -1., 0.):
      with self.assertRaises(ValueError):
        pc.support(np.array([1.]), np.array([1.5]), np.array([v]), 1000.)


class TestTiming(unittest.TestCase):
  def test_source_gap_and_prefix(self):
    t = np.arange(48)
    origin = pc.arrivals(len(t))
    np.testing.assert_array_equal(origin[18:23], [18, 19, -1, 20, 21])
    np.testing.assert_array_equal(origin[38:43], [37, 38, 40, 41, 42])
    alert = (t == 17) | (t == 37)
    valid = (origin >= 0) & ~alert
    live = score.policies(alert, origin, valid, valid)
    self.assertEqual(score.release(live["patch"], 17, 36), 23)
    self.assertEqual(score.release(live["deep"], 37, 47), 42)
    self.assertEqual(score.release(live["hold"], 17, 36), 28)
    self.assertEqual(score.release(live["hold_patch"], 37, 47), 47)
    for end in range(2, len(t)+1):
      prefix = score.policies(alert[:end], origin[:end], valid[:end], valid[:end])
      for name, values in live.items():
        np.testing.assert_array_equal(values[:end], prefix[name])

  def test_inconclusive_until_valid_and_posthoc_scoring(self):
    t = np.arange(18)
    alert = (t == 1) | (t == 8)
    near, far = (t >= 3) & ~alert, (t >= 10)
    live = score.policies(alert, t, near, far)
    scene = score.Truth([{7} if i < 7 else set() for i in t], [set() for _ in t], t >= 11)
    gaps, records = score.details(scene, alert, live)
    self.assertEqual(len(gaps), 2)
    self.assertEqual(gaps[0]["patch"], 5)
    self.assertIsNone(gaps[0]["deep"])
    self.assertEqual(gaps[1]["deep"], 12)
    self.assertEqual(records["patch"][0]["same"], "7")
    self.assertEqual(records["patch"][0]["occ2"], 0)
    self.assertEqual(records["patch"][1]["empty"], 1)
    self.assertIsNone(gaps[1]["hold_deep"])
    no = np.zeros(len(t), bool)
    self.assertTrue(score.policies(alert, t, no, no)["patch"][1:].all())
    for x, y, z in ((t+1, near, far), (t, near, t >= 2), (t, t >= 1, far), (t, near[:-1], far)):
      with self.assertRaises(ValueError):
        score.policies(alert, x, y, z)


class TestRecorded(unittest.TestCase):
  def test_signals_from_views(self):
    views = {r["seq"]: r for r in read("parallax_clear_views")}
    alerts = {r["seq"]: r["stamp"] for r in read("parallax_guard_signals")}
    signals = read("parallax_clear_signals")
    self.assertEqual(set(views), set(alerts))
    self.assertEqual(len(signals), 9)
    self.assertEqual(len(views), 9)
    for row in signals:
      raw = views.pop(row["seq"])
      cols = [raw[k].split("|") for k in ("near", "far", "obstruction")]
      for t, (a, b, z, alert, patch, deep) in enumerate(zip(*cols, alerts[row["seq"]], row["patch"], row["deep"], strict=True)):
        if t == 0 or t % 40 == 20:
          self.assertEqual((a, b, z, patch, deep), ("-", "-", "-", "0", "0"))
          continue
        ok = alert == "0" and int(a) >= 25 and int(z) == 0
        self.assertEqual(patch, str(int(ok)))
        self.assertEqual(deep, str(int(ok and int(b) >= 8)))
        self.assertTrue(int(z) == 0 or (250 <= int(z) <= 1950 and int(z) % 25 == 0))
    self.assertFalse(views)

  def test_stages_and_common_clock(self):
    stages = read("parallax_clear_stages")
    key = {(r["seq"], r["stage"]): r for r in stages}
    self.assertEqual(len(key), 9*6)
    self.assertEqual(len(stages), len(key))
    self.assertEqual(sum(int(r["frames"]) for r in stages if r["stage"] == "valid"), 2717-68)
    self.assertEqual(sum(int(r["frames"]) for r in stages if r["stage"] == "silent"), 2717-68-1243)
    for signal in read("parallax_clear_signals"):
      k = signal["seq"]
      for kind in ("patch", "deep"):
        self.assertEqual(signal[kind].count("1"), int(key[k, kind]["frames"]))
      for label in ("frames", "occupied", "empty"):
        stage = {name: int(row[label]) for (seq, name), row in key.items() if seq == k}
        self.assertGreaterEqual(stage["valid"], stage["silent"])
        self.assertGreaterEqual(stage["silent"], stage["near"])
        self.assertEqual(stage["near"], stage["patch"] + stage["veto"])
        self.assertGreaterEqual(stage["patch"], stage["deep"])

  def test_actual_misses_and_clean_intervals(self):
    misses = read("parallax_clear_misses")
    self.assertEqual(len(misses), 31)
    self.assertEqual(sum(r["source"] == "-1" for r in misses), 17)
    ambiguous, = (r for r in misses if r["patch"] == "1")
    self.assertEqual(tuple(ambiguous[k] for k in ("seq", "receipt", "source", "ids", "source_ids", "deep")), ("19", "741", "740", "48", "", "1"))
    self.assertEqual(sum(int(r["obstruction"]) > 0 for r in misses), 13)
    positions = read("parallax_clear_positions")
    expected = {(r["seq"], r["receipt"], id_) for r in misses for id_ in r["ids"].split("|")}
    self.assertEqual(len(positions), len(expected))
    for r in positions:
      expected.remove((r["seq"], r["receipt"], r["id"]))
      self.assertLessEqual(abs(float(r["x"])), 1.2)
      self.assertTrue(3. <= float(r["z"]) <= 20.)
      if r["source"] == "-1":
        self.assertFalse(r["old_z"] or r["old_x"])
      if r["receipt"] == "741":
        self.assertGreater(float(r["old_z"]), 20.)
        self.assertLess(float(r["z"]), 20.)
    self.assertFalse(expected)
    exits = read("parallax_clear_exits")
    self.assertEqual(len(exits), 11)
    raw = {r["seq"]: r for r in read("parallax_guard_signals")}
    signals = {r["seq"]: r for r in read("parallax_clear_signals")}
    for r in exits:
      key = r["seq"]
      codes = raw[key]["stamp"]
      alert, near, far = (np.array([v != "0" for v in x]) for x in (codes, signals[key]["patch"], signals[key]["deep"]))
      live = score.policies(alert, pc.arrivals(len(codes)), near, far)
      a, b = int(r["clean"]), int(r["through"])
      self.assertLess(int(r["last_occupied"]), a)
      self.assertLessEqual(a, b)
      self.assertLessEqual(b, int(r["end"]))
      for name, state in live.items():
        off = np.flatnonzero(~state[a:b+1])
        self.assertEqual(str(a+off[0]) if len(off) else "", r[name])

  def test_ledger(self):
    rows = read("parallax_clear_summary")
    ids = {r["seq"] for r in read("parallax_guard_signals")}
    self.assertEqual(len(rows), 9*len(score.RULES))
    self.assertEqual({(r["seq"], r["rule"]) for r in rows}, set(product(ids, score.RULES)))
    gaps = read("parallax_clear_gaps")
    events = read("parallax_clear_events")
    self.assertEqual(len(gaps), 73)
    for name in score.RULES:
      group = [r for r in rows if r["rule"] == name]
      denominators = tuple(sum(int(r[field]) for r in group) for field in ("gaps", "clean", "armed", "occupied_frames", "empty_frames"))
      self.assertEqual(denominators, (73, 28, 2213, 734, 874))
    for r in rows:
      key, rule = r["seq"], r["rule"]
      ranges = [w for w in gaps if w["seq"] == key]
      found = [e for e in events if e["seq"] == key and e["rule"] == rule]
      self.assertEqual(int(r["release"]), len(found))
      self.assertEqual(int(r["gaps"]), len(ranges))
      self.assertEqual([(w["alert"], w[rule]) for w in ranges if w[rule]], [(e["alert"], e["release"]) for e in found])
      self.assertEqual(int(r["occupied"]), sum(bool(e["ids"]) for e in found))
      self.assertEqual(int(r["same"]), sum(bool(e["same"]) for e in found))
      self.assertEqual(int(r["empty"]), sum(int(e["empty"]) for e in found))
      for lag in ("2", "5"):
        self.assertEqual(int(r["valid"+lag]), sum(bool(e["occ"+lag]) for e in found))
        self.assertEqual(int(r["occ"+lag]), sum(e["occ"+lag] == "1" for e in found))
      self.assertEqual(int(r["clean"]), sum(int(r[k]) for k in ("prior", "ready", "late")))
      ready = [int(w[rule])-int(w["clean"]) for w in ranges if w[rule] and w["clean"] and int(w["clean"]) <= int(w[rule]) <= int(w["through"])]
      self.assertEqual(int(r["delay_sum"]), sum(ready))
      self.assertEqual(int(r["ready"]), len(ready))
      for w in ranges:
        if w[rule]:
          self.assertLess(int(w["alert"]), int(w[rule]))
          self.assertLessEqual(int(w[rule]), int(w["end"]))


if __name__ == "__main__":
  unittest.main()
