"""Independent geometry, timing, causal-prefix and saved-evidence checks."""
from collections import Counter
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import parallax_audit_images as images, parallax_audit_stream as stream, parallax_audit_timing as timing
from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_misses_score as old, pixel_depth as pd
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def streams(n):
  grids = np.zeros((2, n, len(pg.X), len(pd.Z)), dtype=np.float32)
  return grids, np.tile(np.eye(4), (n, 1, 1))


class TestMonitor(unittest.TestCase):
  def test_sign_warmup_and_prefix(self):
    tiles = np.random.default_rng(42).integers(0, 256, (28, 8, 8), np.uint8)
    frames = tiles.repeat(17, axis=1).repeat(70, axis=2)
    self.assertFalse(any(images.detect(zip(frames, frames, strict=True))))
    source = [None]+[(frames[t], frames[t-1]) for t in range(1, len(frames))]
    result = list(images.detect(source))
    self.assertEqual(result, [0]*11+[-1]*17)
    for end in (2, 10, 11, 12, 23):
      self.assertEqual(list(images.detect(source[:end])), result[:end])
    self.assertEqual(list(images.detect([pair[::-1] if pair else None for pair in source])), [-x for x in result])
    self.assertEqual(list(images.detect(source+[None]+source[1:11]))[-11:], [0]*11)

  def test_static_does_not_prove_sync(self):
    still = np.full((136, 560), 128, np.uint8)
    self.assertEqual(list(images.detect([(still, still)]*22)), [0]*22)
    with self.assertRaises(ValueError):
      images.change(still, still.T)

  def test_block_restart_and_stamps(self):
    right = images.offsets(81, "blocks")
    zeros = np.zeros_like(right)
    trusted, duplicates = stream.plan(right, zeros, "stamp")
    self.assertEqual(duplicates, 2)
    self.assertEqual(trusted[19:23].tolist(), [19, -1, 20, 21])
    self.assertEqual(trusted[38:42].tolist(), [37, 38, 40, 41])
    self.assertEqual(stream.plan(right, zeros, "reject")[0][19:22].tolist(), [19, -1, -1])
    np.testing.assert_array_equal(stream.plan(right, zeros, "motion")[0], np.arange(81))
    np.testing.assert_array_equal(stream.plan(right, right-np.arange(81), "motion")[0], trusted)
    np.testing.assert_array_equal(stream.plan(right, right-np.arange(81), "blind")[0], np.arange(81))

  def test_wrong_estimate_is_not_corrected_by_labels(self):
    right = np.arange(6)
    lag = np.array([0, 0, -1, -1, -1, 0])
    left, duplicates = stream.plan(right, lag, "motion")
    self.assertEqual(left.tolist(), [0, 1, -1, 2, 3, 5])
    self.assertEqual(duplicates, 1)
    count = timing.diagnose("clean", lag, right, left, duplicates)
    self.assertEqual((count["false"], count["opposite"], count["mispaired"]), (3, 2, 2))
    grids, poses = streams(len(left))
    grids[0, :, pg.RADIUS+20, 8] = .1
    reverse = {t: np.zeros_like(grids[0, 0]) for t in (3, 4)}
    for v in reverse.values():
      v[pg.RADIUS, 8] = .1
    values = list(stream.observe(left, right, grids, reverse, poses))
    self.assertEqual([present for _, present in values], [False, False, False, True, True, False])
    self.assertIsNone(values[2][0])
    with self.assertRaises(KeyError):
      list(stream.observe(left, right, grids, {}, poses))

  def test_source_gap_and_actual_lag(self):
    grids, poses = streams(6)
    grids[0, :, pg.RADIUS, 8] = .1
    grids[1, 1:, pg.RADIUS+20, 8] = .1
    right = images.offsets(6, "late")
    for rule in ("stamp", "blind"):
      left, _ = stream.plan(right, np.zeros_like(right), rule)
      samples = list(stream.observe(left, right, grids, {}, poses))
      self.assertIsNone(samples[0][0])
      self.assertEqual([present for _, present in samples[1:]], [rule == "stamp"]*5)
    times = np.array([0, 1, -1, 2, 4, 5])
    values = list(stream.observe(times, np.maximum(0, times), grids, {}, poses))
    self.assertEqual(values[-1][0].local.size.tolist(), [5])
    self.assertEqual(values[3][0].local.size.tolist(), [3])

  def test_age_and_invalid_pairs(self):
    flags = np.array([False, True, False, True, False, False, False])
    delayed = np.arange(len(flags))-1
    self.assertEqual(stream.retain(flags, delayed, 2).tolist(), [False, True, True, True, True, False, False])
    self.assertFalse(stream.retain(flags, delayed, 0).any())
    with self.assertRaises(ValueError):
      stream.retain(flags, delayed+2)
    with self.assertRaises(ValueError):
      stream.plan(np.array([0, 2]), np.zeros(2), "stamp")
    grids, poses = streams(3)
    for left in ([0, 1, 1], [0, 2, 2], [0, 1, 0]):
      with self.assertRaises(ValueError):
        list(stream.observe(np.array(left), np.arange(3), grids, {}, poses))

  def test_current_identity_required(self):
    local = SimpleNamespace(xyz=np.array([[1.5, .45, 10.]]))
    row = SimpleNamespace(local=local, base=np.array([False]), plus=np.array([True]))
    capture = np.zeros((1, 11))
    capture[0, [1, 6, 8]] = [21., 1.5, 10.]
    other = capture.copy()
    other[0, 1] = 22
    self.assertEqual(timing.match(row, capture, capture), [(set(), 0), ({21}, 1)])
    self.assertEqual(timing.match(row, capture, other), [(set(), 0), (set(), 1)])
    self.assertEqual(timing.match(row, capture[:0], capture), [(set(), 0), (set(), 1)])

  def test_stream_integrity(self):
    n = len(pd.LEFT[12].frames)
    payload = {"left12": np.array(pd.LEFT[12].digest), "right12": np.array(pd.RIGHT[12][2]),
               "lag12": np.zeros((3, n), np.int8), "ids12": np.array([12]), "reverse12": streams(1)[0][0]}
    payload["lag12"][0, 12] = -1
    self.assertEqual(set(stream.payload(payload, 12)[1]), {12})
    for bad in ({"right12": np.array("bad")}, {"ids12": np.array([13])}, {"lag12": np.ones((3, n), np.int8)},
                {"reverse12": np.full_like(payload["reverse12"], np.nan)}):
      with self.assertRaises(ValueError):
        stream.payload(payload | bad, 12)


class TestAuditEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.totals = read("parallax_audit_summary")
    cls.people = read("parallax_audit_people")
    cls.stats = read("parallax_audit_pairing")
    cls.prior = {(r["seq"], r["mode"], r["method"]): r for r in read("parallax_misses_summary")}

  def test_full_design(self):
    expected = set(product(map(str, pd.LEFT), images.CASES, stream.RULES, old.METHODS))
    rows = {(r["seq"], r["case"], r["rule"], r["method"]): r for r in self.totals}
    self.assertEqual(len(rows), len(self.totals))
    self.assertEqual(set(rows), expected)
    for (seq, case, rule, method), r in rows.items():
      prior = self.prior[seq, "skew" if case == "late" else "sync", method]
      for k in ("frames", "positive", "empty", "no_ped", "in", "out", "unknown"):
        self.assertEqual(r[k], prior[k])
      if (case == "clean" and rule != "motion") or (case == "late" and rule == "blind"):
        for k in timing.STATS:
          self.assertEqual(r[k], prior[k])
      self.assertEqual(int(r["alert"]), int(r["surface"])+int(r["extra"]))
      self.assertEqual(int(r["forecasts"]), sum(int(r[k]) for k in ("in_hit", "out_hit", "unknown_hit", "unlinked", "other")))
      self.assertTrue(int(r["early_5"]) <= int(r["early_2"]) <= int(r["in_hit"]) <= int(r["in"]))
      self.assertTrue(int(r["covered"]) <= int(r["held_covered"]) <= int(r["positive"]))
      if method == "plus":
        base = rows[seq, case, rule, "base"]
        for k in ("in_hit", "out_hit", "unknown_hit", "forecasts", "alert", "held", "held_empty"):
          self.assertGreaterEqual(int(r[k]), int(base[k]))
      if case == "late" and rule == "reject":
        self.assertEqual(int(r["held"]), 0)

  def test_camera_phase_and_duplicates(self):
    expected = set(product(map(str, pd.LEFT), images.CASES, stream.RULES))
    self.assertEqual(len(self.stats), len(expected))
    for r in self.stats:
      seq, case, rule = r["seq"], r["case"], r["rule"]
      expected.remove((seq, case, rule))
      t = np.arange(len(pd.LEFT[int(seq)].frames))
      right = images.offsets(len(t), case)
      mask = (t != right) & (t > 0)
      self.assertEqual(int(r["frames"]), len(t)-1)
      self.assertEqual(int(r["skew"]), mask.sum())
      self.assertLessEqual(int(r["detected"]), mask.sum())
      self.assertLessEqual(int(r["false"]), len(t)-1-mask.sum())
      if rule == "stamp":
        self.assertEqual(int(r["duplicates"]), int(np.sum(np.diff(right) == 0)))
        self.assertEqual(int(r["aged"])+int(r["duplicates"]), int(r["skew"]))
      if rule in ("stamp", "reject"):
        self.assertEqual(int(r["mispaired"]), 0)
      if rule == "blind":
        self.assertEqual(r["mispaired"], r["skew"])
      if rule != "reject":
        self.assertEqual(int(r["used"])+int(r["duplicates"]), len(t)-1)

  def test_person_losses_and_carryover(self):
    late = {(r["seq"], r["id"], r["rule"]): r for r in self.people if r["method"] == "plus" and r["case"] == "late"}
    self.assertEqual([late["19", "83", k]["hits"] for k in stream.RULES], ["0", "0", "12", "0"])
    self.assertEqual(late["19", "83", "stamp"]["first"], "1005")
    self.assertEqual([late["16", "19", k]["hits"] for k in ("blind", "motion")], ["2", "0"])
    for case, rule in product(("late", "blocks"), ("stamp", "motion")):
      for seq in map(str, pd.LEFT):
        base, plus = [r for r in self.totals if (r["seq"], r["case"], r["rule"]) == (seq, case, rule)]
        self.assertLessEqual(int(base["held"]), int(plus["held"]))
        if rule == "stamp":
          self.assertEqual(base["held"], plus["held"])

  def test_people_coverage(self):
    prior = {(r["seq"], r["id"]): r for r in read("parallax_misses_people")}
    for case, rule, method in product(images.CASES, stream.RULES, old.METHODS):
      rows = [r for r in self.people if (r["case"], r["rule"], r["method"]) == (case, rule, method)]
      self.assertEqual(len(rows), 45)
      self.assertEqual({(r["seq"], r["id"]) for r in rows}, set(prior))
      hits = Counter()
      for r in rows:
        source = prior[r["seq"], r["id"]]
        self.assertEqual(r["samples"], source["samples"])
        self.assertEqual(bool(r["first"]), int(r["hits"]) > 0)
        if r["first"]:
          self.assertTrue(int(r["start"]) <= int(r["first"]) <= int(source["last"]))
          self.assertTrue(1 <= int(r["lead"]) <= int(r["max_lead"]) <= 20)
        hits[r["seq"]] += int(r["hits"])
      for row in self.totals:
        if (row["case"], row["rule"], row["method"]) == (case, rule, method):
          self.assertEqual(hits[row["seq"]], int(row["in_hit"]))


if __name__ == "__main__":
  unittest.main()
