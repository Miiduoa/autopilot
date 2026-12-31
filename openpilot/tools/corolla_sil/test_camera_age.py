"""Synthetic timing boundaries, indistinguishable metadata and published camera-age counts."""
from collections import defaultdict
from dataclasses import replace
import unittest

from openpilot.tools.corolla_sil import camera_age as age
from openpilot.tools.corolla_sil import camera_pairing as cp
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestCameraAge(unittest.TestCase):
  def test_strict_age_and_future_boundaries(self):
    p = cp.match(cp.stream(), cp.stream())[0]
    for dt, expected in ((-1, True), (0, False), (100 * cp.MS, False), (100 * cp.MS + 1, True)):
      for side in ("main", "extra"):
        changed = replace(getattr(p, side), sof=p.ready - dt)
        q = replace(p, **{side: changed})
        s = age.signals(q, None)
        self.assertEqual(s["reported_old"] or s["future"], expected)
        self.assertFalse(age.truth(q)["fault"])
    for delay, stale in ((95 * cp.MS, False), (95 * cp.MS + 1, True)):
      q = cp.match(cp.stream(delay=delay), cp.stream(delay=delay))[0]
      self.assertEqual(age.truth(q)["fault"], stale)
      self.assertEqual(age.alarms(age.signals(q, None))["log_age"], stale)

  def test_cadence_and_first_pair(self):
    first, second = cp.match(cp.stream(), cp.stream())[:2]
    for step, alarm in ((40 * cp.MS - 1, True), (40 * cp.MS, False), (60 * cp.MS, False), (60 * cp.MS + 1, True)):
      for side in ("main", "extra"):
        changed = replace(getattr(second, side), sof=first.main.sof + step)
        pair = replace(second, **{side: changed})
        self.assertFalse(age.signals(pair, None)["step"])
        self.assertEqual(age.signals(pair, first)["step"], alarm)
    with self.assertRaises(ValueError):
      list(age.summarize("empty", "unmatched", []))

  def test_old_pixels_under_normal_metadata(self):
    normal = cp.match(cp.stream(), cp.stream())
    old = cp.match(cp.stream(old_pixels=150 * cp.MS), cp.stream(old_pixels=150 * cp.MS))
    for i, (good, bad) in enumerate(zip(normal, old, strict=True)):
      alerts = age.signals(bad, old[i - 1] if i else None)
      self.assertEqual(alerts, age.signals(good, normal[i - 1] if i else None))
      self.assertFalse(any(age.alarms(alerts).values()))
      self.assertTrue(age.truth(bad)["both_stale"])
      self.assertFalse(age.truth(good)["fault"])
      self.assertEqual(bad.ready - bad.main.exposure, 155 * cp.MS)
      self.assertEqual(bad.ready - bad.main.sof, 5 * cp.MS)

  def test_batched_fresh_and_stale_have_identical_observations(self):
    runs = {case: cp.match(m, e) for case, m, e in age.controls() if case.startswith("batch_")}
    for case, expected in (("batch_fresh", (5, 5)), ("batch_old_extra", (5, 105)), ("batch_old_both", (105, 105))):
      pairs = runs[case]
      p = pairs[7]
      self.assertEqual((p.main.frame_id, p.extra.frame_id, p.conflated, p.skip_extra), (10, 10, 2, 2))
      self.assertEqual(tuple(p.ready - f.exposure for f in (p.main, p.extra)), tuple(t * cp.MS for t in expected))
      self.assertEqual(age.truth(p)["fault"], case != "batch_fresh")
      self.assertTrue(age.signals(p, pairs[6])["step"])
      for a, b in zip(runs["batch_fresh"], pairs, strict=True):
        self.assertEqual(a.ready, b.ready)
        for side in ("main", "extra"):
          source = getattr(a, side)
          self.assertEqual(source, replace(getattr(b, side), exposure=source.exposure))


class TestAgeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("camera_age")

  def test_summary_matches_published_pairs(self):
    self.assertEqual(self.rows, [{k: str(v) for k, v in row.items()} for row in age.rows()])
    groups = defaultdict(list)
    for p in read("camera_pairing"):
      groups[p["case"]].append(p)
    self.assertEqual(len(groups), 28)
    self.assertEqual(len(self.rows), 37 * 5)
    for row in self.rows:
      tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
      self.assertEqual(tp + fp + fn + tn, int(row["paired"]))
      self.assertEqual(tp + fn, int(row["fault"]))
      self.assertLessEqual(int(row["paired"]), int(row["nominal"]))
      for k in ("tp", "fp", "fn"):
        self.assertEqual(bool(row["first_" + k]), int(row[k]) > 0)
      if row["suite"] == "original":
        pairs = groups[row["case"]]
        self.assertEqual(len(pairs), int(row["paired"]))
        self.assertEqual(sum(int(p["logged"]) for p in pairs), int(row["logged"]))
        self.assertEqual(sum(int(p["mismatch"]) for p in pairs), int(row["skew"]))
        stale = [max(int(p["main_age_ns"]), int(p["extra_age_ns"])) > 100_000_000 for p in pairs]
        self.assertEqual(sum(stale), int(row["stale"]))
        self.assertEqual(sum(s or p["mismatch"] == "1" for p, s in zip(pairs, stale, strict=True)), tp + fn)

  def test_separate_denominators_for_original_and_control(self):
    for suite, n, paired, masked, expected in (
      ("original", 28, 544, 20, ((160, 2, 118, 264), (180, 2, 98, 264), (218, 2, 60, 264), (182, 8, 96, 258), (218, 8, 60, 258))),
      ("control", 9, 172, 1, ((0, 20, 21, 131), (0, 60, 21, 91), (0, 80, 21, 71), (2, 62, 19, 89), (2, 82, 19, 69))),
    ):
      for rule, counts in zip(age.RULES, expected, strict=True):
        rows = [r for r in self.rows if (r["suite"], r["rule"]) == (suite, rule)]
        self.assertEqual(len({r["case"] for r in rows}), n)
        self.assertEqual(sum(int(r["nominal"]) for r in rows), n * 20)
        self.assertEqual(sum(int(r["paired"]) for r in rows), paired)
        self.assertEqual(sum(int(r["masked_both"]) for r in rows), masked)
        self.assertEqual(tuple(sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn", "tn")), counts)

  def test_false_alarms_and_false_freshness(self):
    rows = {r["case"]: r for r in self.rows if r["rule"] == "all"}
    for case in ("id_origin", "extra_clock_minus12", "clock_both_+8", "clock_both_-100"):
      self.assertEqual((rows[case]["fault"], rows[case]["fp"]), ("0", "20"))
    for case in ("sync_drop", "batch_fresh"):
      self.assertEqual((rows[case]["fp"], rows[case]["first_fp"]), ("1", "8"))
    for case in ("main_old50", "extra_old50", "both_old150", "restamp_equal_ids"):
      self.assertEqual(rows[case]["fn"], rows[case]["paired"])
      self.assertEqual(rows[case]["first_fn"], "1")
    self.assertEqual((rows["main_restamp50"]["tp"], rows["restamp_equal_ids"]["fn"]), ("19", "19"))
