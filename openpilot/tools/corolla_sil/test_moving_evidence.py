"""Cross-check the published KITTI motion and public warning tables using only CSVs."""
import csv
from itertools import pairwise, product
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
KEY = ("seq", "source", "method")
SOURCES = ("labels", "regionlets")
EARLY = {"far": "either", "cross": "far"}
METHODS = ("now", "stale", "gps", "integrated", "trend", "either", *EARLY)
HOLDS = (0, 3, 12)
GROUPS = ("nearstop", "slow", "moving")
GRID = set(product(range(21), SOURCES, METHODS))
# Occupied camera frames and individual in-band pedestrian observations.
EXPECTED = {14: (2, 4), 15: (49, 82), 16: (100, 225), 17: (125, 299), 19: (459, 798)}


def read(name, fields):
  rows = {}
  with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
    for raw in csv.DictReader(f):
      if None in raw or None in raw.values():
        raise ValueError(f"Incomplete {name} row")
      row = {}
      for k, value in raw.items():
        if k in ("method", "source"):
          row[k] = value
        elif not value and k in ("first", "lag", "first_people_frame", "last_people_frame"):
          row[k] = None
        else:
          number = float(value) if k.endswith(("_m", "_mps")) else int(value)
          if not 0 <= number < math.inf:
            raise ValueError(f"Invalid {name} {k}")
          row[k] = number
      key = tuple(row[k] for k in fields)
      if key in rows:
        raise ValueError(f"Duplicate {name} {key}")
      rows[key] = row
  return rows


def public(table, fields):
  baseline = read("moving_public_" + table, fields)
  early = read("early_public_" + table, fields)
  if any(k[2] in EARLY for k in baseline) or any(k[2] not in EARLY for k in early):
    raise ValueError(f"Misplaced warning method in {table}")
  return baseline | early


class TestMovingEvidence(unittest.TestCase):
  def setUp(self):
    self.motion = read("motion", ("seq",))
    self.band = read("band", ("seq",))
    self.counts = public("counts", KEY)
    self.policies = public("policies", (*KEY, "hold"))
    self.events = public("events", (*KEY, "hold", "start"))

  def test_sequences_and_band_unions(self):
    self.assertEqual(set(self.motion), {(i,) for i in range(21)})
    self.assertEqual(set(self.band), set(self.motion))
    self.assertEqual(set(self.counts), GRID)
    self.assertEqual(set(self.policies), {(*key, h) for key in GRID for h in HOLDS})
    self.assertEqual(sum(b["frames"] for b in self.band.values()), 8008)
    for (seq,), b in self.band.items():
      m, n = self.motion[seq,], b["frames"]
      self.assertEqual(m["frames"], n)
      self.assertTrue(all(v < n for k, v in m.items() if k.endswith("_frame")))
      self.assertTrue(2 <= m["lag2_delta_max_frame"] and m["lag2_delta_gt_0p1m_frames"] <= n - 2)
      self.assertLessEqual(max(m["lag2_delta_p95_m"], m["lag2_delta_x_max_m"]), m["lag2_delta_max_m"])
      self.assertLessEqual(m["pose_delta_end_m"], m["pose_delta_max_m"])
      self.assertLessEqual(abs(m["gps_net_m"] - m["integrated_net_m"]), m["pose_delta_end_m"] + 2e-6)
      for method in ("gps", "integrated"):
        self.assertLessEqual(m[method + "_net_m"], m[method + "_path_m"])
      for count, peak, limit in (("posacc_gt_1m_frames", "posacc_max_m", 1.), ("velacc_gt_0p1_frames", "velacc_max_mps", .1),
                                 ("lag2_delta_gt_0p1m_frames", "lag2_delta_max_m", .1)):
        self.assertEqual(0 < m[count] <= n, m[peak] > limit)
      people, other = b["people_frames"], b["other_frames"]
      self.assertEqual(people, EXPECTED.get(seq, (0, 0))[0])
      self.assertEqual(b["near_frames"], people + b["near_without_people"])
      self.assertEqual(b["wider_frames"], people + b["other_without_people"] + b["extent_without_center"])
      for union, a, c in (("other_frames", "cyclist_frames", "remaining_frames"), ("near_frames", "expanded_x_frames", "expanded_z_frames")):
        self.assertTrue(max(b[a], b[c]) <= b[union] <= b[a] + b[c])
      self.assertTrue(b["cyclist_without_people"] <= b["other_without_people"] <= other)
      self.assertTrue(people <= min(b["expanded_x_frames"], b["expanded_z_frames"]))
      annotated = n - b["unannotated_frames"]
      self.assertLessEqual(max(b["wider_frames"], b["near_frames"], b["dontcare_frames"]), annotated)
      self.assertLessEqual(max(b[k + "_extent_frames"] for k in ("people", "cyclist", "remaining")), b["wider_frames"])

  def test_capture_reference_and_current_person_coverage(self):
    # Select full sequences exactly once. The sample scope includes a sparse 0019.
    with (ROOT / "range_counts.csv").open(encoding="utf-8", newline="") as f:
      old = [r for r in csv.DictReader(f) if r["scope"] in ("complete", "development") and r["source"] == "regionlets" and r["threshold"] == "1.0"]
    self.assertEqual(sorted(int(r["seq"]) for r in old), list(range(21)))
    for row in old:
      seq = int(row["seq"])
      now = self.counts[seq, "regionlets", "now"]
      self.assertEqual(self.band[seq,]["frames"], int(row["frames"]))
      self.assertEqual([now[k] for k in ("labels", "available", "matched")], [int(row[k]) for k in ("labels", "outputs", "hits")])

    for (seq, source, method), c in self.counts.items():
      now = self.counts[seq, source, "now"]
      raw = self.policies[seq, source, method, 0]
      correct = raw["covered"] - c["wrong_only"]
      self.assertEqual(c["labels"], self.counts[seq, "regionlets", "now"]["labels"])
      self.assertEqual(c["person_frames"], EXPECTED.get(seq, (0, 0))[1])
      self.assertTrue(c["alive"] <= c["matched"] <= min(now["matched"], c["available"], c["labels"]))
      self.assertTrue(raw["alerts"] <= c["available"] <= now["available"])
      self.assertTrue(c["all_covered"] <= correct <= c["covered_people"] <= c["matched_current_people"] <= min(c["alive"], c["person_frames"]))
      self.assertLessEqual(raw["occupied"] - c["all_covered"], c["person_frames"] - c["covered_people"])
      for axis in ("x_m", "z_m"):
        self.assertLessEqual(c["inside_abs_" + axis], c["sum_abs_" + axis])
        if not c["matched_current_people"]:
          self.assertEqual(c["inside_abs_" + axis], 0.)
      if source == "labels":
        self.assertEqual(c["matched"], c["available"])
        if method == "now":
          self.assertEqual((c["matched"], c["all_covered"], c["covered_people"]), (c["labels"], raw["occupied"], c["person_frames"]))
          self.assertEqual(c["sum_abs_x_m"] + c["sum_abs_z_m"] + c["wrong_only"], 0)
      if method == "now":
        self.assertEqual(c["alive"], c["matched"])
      else:
        for k in ("available", "matched", "alive", "matched_current_people"):
          self.assertEqual(c[k], self.counts[seq, source, "stale"][k])
      if method in ("either", *EARLY):
        for k in ("sum_abs_x_m", "sum_abs_z_m", "inside_abs_x_m", "inside_abs_z_m"):
          self.assertEqual(c[k], self.counts[seq, source, "trend"][k])
      if method == "either":
        for other in ("integrated", "trend"):
          for k in ("all_covered", "covered_people"):
            self.assertGreaterEqual(c[k], self.counts[seq, source, other][k])

  def test_policy_partitions_and_hold_order(self):
    for (seq, source, method, h), p in self.policies.items():
      b, m = self.band[seq,], self.motion[seq,]
      base = self.policies[seq, "labels", "now", 0]
      zero = self.policies[seq, source, method, 0]
      self.assertEqual((p["frames"], p["occupied"], p["nearstop_frames"]), (b["frames"], b["people_frames"], m["speed_lt_0p1_frames"]))
      self.assertEqual(p["alerts"], zero["active"])
      self.assertTrue(p["alerts"] <= p["active"] <= min(p["frames"] - (0 if method == "now" else 2), (h + 1) * p["alerts"]))
      self.assertEqual(p["occupied"], p["covered"] + p["missed"])
      self.assertEqual(p["active"], p["covered"] + p["extra"])
      self.assertEqual(p["releases"], sum(p[k + "_releases"] for k in ("occupied", "early", "censored", "clear")))
      self.assertTrue(p["occupied_releases"] <= p["releases_wider"] <= p["releases"])
      self.assertLessEqual(p["occupied_releases"], p["missed"])
      self.assertLessEqual(p["releases"], min(p["alerts"], p["frames"] - p["active"]))
      self.assertTrue(p["extra_unannotated"] <= min(p["extra_outside"], b["unannotated_frames"]))
      self.assertTrue(p["extra_other"] <= min(b["other_without_people"], p["extra_wider"]))
      self.assertLessEqual(p["extra_near"], b["near_without_people"])
      self.assertLessEqual(p["extra_wider"], b["wider_frames"] - p["occupied"])
      self.assertTrue(max(p["extra_wider"], p["extra_near"]) <= p["extra"] - p["extra_outside"] <= p["extra_wider"] + p["extra_near"])
      self.assertEqual(p["high_posacc_occupied"], base["high_posacc_occupied"])
      self.assertLessEqual(p["high_posacc_occupied"], min(p["occupied"], m["posacc_gt_1m_frames"]))
      self.assertLessEqual(p["high_posacc_missed"], min(p["missed"], p["high_posacc_occupied"]))
      for k in ("frames", "occupied", "missed", "extra"):
        self.assertEqual(p[k], sum(p[g + "_" + k] for g in GROUPS))
      for g in GROUPS:
        n, occupied, missed, extra = (p[g + "_" + k] for k in ("frames", "occupied", "missed", "extra"))
        self.assertEqual((n, occupied), (base[g + "_frames"], base[g + "_occupied"]))
        self.assertTrue(missed <= occupied <= n - extra)
      if method == "stale":
        self.assertTrue(0 <= self.policies[seq, source, "now", h]["active"] - p["active"] <= 2)
      if method == "either":
        for k in ("alerts", "active", "covered", "extra"):
          a, c = (self.policies[seq, source, mode, h][k] for mode in ("integrated", "trend"))
          self.assertTrue(max(a, c) <= p[k] <= a + c)
      if h:
        prev = self.policies[seq, source, method, HOLDS[HOLDS.index(h) - 1]]
        for k in ("active", "covered", "extra", "extra_unannotated", "extra_other", "extra_wider", "extra_near", "extra_outside"):
          self.assertGreaterEqual(p[k], prev[k])
        for k in ("missed", "missed_events", "longest_miss", "releases", "nearstop_missed", "slow_missed", "moving_missed", "high_posacc_missed"):
          self.assertLessEqual(p[k], prev[k])

  def test_early_hypotheses_include_previous_warnings(self):
    # Far extends the depth gate. Cross also tests the lateral segment.
    # Both retain the current 20 m scoring band and the same delayed estimates.
    for seq, source, method in product(range(21), SOURCES, EARLY):
      previous = EARLY[method]
      before = self.counts[seq, source, previous]
      after = self.counts[seq, source, method]
      for k in ("labels", "available", "matched", "alive", "person_frames", "matched_current_people"):
        self.assertEqual(after[k], before[k])
      for k in ("all_covered", "covered_people"):
        self.assertGreaterEqual(after[k], before[k])
      for h in HOLDS:
        p = self.policies[seq, source, method, h]
        prev = self.policies[seq, source, previous, h]
        for k in ("alerts", "active", "covered", "extra", "extra_unannotated", "extra_other", "extra_wider", "extra_near", "extra_outside",
                  "nearstop_extra", "slow_extra", "moving_extra"):
          self.assertGreaterEqual(p[k], prev[k])
        for k in ("missed", "missed_events", "longest_miss", "nearstop_missed", "slow_missed", "moving_missed", "high_posacc_missed"):
          self.assertLessEqual(p[k], prev[k])
        self.assertLessEqual(p["active"] - prev["active"], (h + 1) * (p["alerts"] - prev["alerts"]))
        if p["active"] == prev["active"]:
          # Equal-sized nested sets give identical active intervals, even if more alerts landed inside them.
          self.assertEqual(p, {**prev, "method": method, "alerts": p["alerts"]})

    for (seq, source, method, h, t), e in self.events.items():
      if method in EARLY:
        prev = self.events[seq, source, EARLY[method], h, t]
        for k in ("covered", "direct_correct"):
          self.assertGreaterEqual(e[k], prev[k])
        self.assertLessEqual(e["longest_miss"], prev["longest_miss"])
        if prev["covered"]:
          self.assertLessEqual(e["first"], prev["first"])
        if e["covered"] == prev["covered"]:
          self.assertEqual((e["first"], e["longest_miss"]), (prev["first"], prev["longest_miss"]))

  def test_nonoverlapping_events_and_policy_totals(self):
    starts = {seq: sorted(t for s, src, mode, h, t in self.events if (s, src, mode, h) == (seq, "labels", "now", 0)) for seq in range(21)}
    self.assertEqual(sum(map(len, starts.values())), 19)
    self.assertEqual(set(self.events), {(*key, t) for key in self.policies for t in starts[key[0]]})
    for key, p in self.policies.items():
      seq, source, method, h = key
      b = self.band[seq,]
      events = [self.events[*key, t] for t in starts[seq]]
      self.assertEqual(p["events"], len(events))
      self.assertEqual(len(events), b["entries"] + b["people_at_start"])
      self.assertEqual(len(events), b["exits"] + b["people_at_end"])
      self.assertEqual(b["first_people_frame"], events[0]["start"] if events else None)
      self.assertEqual(b["last_people_frame"], events[-1]["end"] if events else None)
      self.assertTrue(all(a["end"] + 1 < c["start"] for a, c in pairwise(events)))
      self.assertEqual(p["missed_events"], sum(e["lag"] is None for e in events))
      self.assertEqual(p["late_events"], sum((e["lag"] or 0) > 0 for e in events))
      self.assertEqual(p["longest_miss"], max((e["longest_miss"] for e in events), default=0))
      for k in ("covered", "missed"):
        self.assertEqual(p[k], sum(e[k] for e in events))
      direct = self.policies[seq, source, method, 0]["covered"] - self.counts[seq, source, method]["wrong_only"]
      self.assertEqual(sum(e["direct_correct"] for e in events), direct)
      for e in events:
        t, last, length = e["start"], e["end"], e["frames"]
        base = self.events[seq, "labels", "now", 0, t]
        raw = self.events[seq, source, method, 0, t]
        self.assertTrue(t <= last < p["frames"])
        self.assertEqual((e["left_censored"], e["right_censored"]), (int(t == 0), int(last == p["frames"] - 1)))
        self.assertEqual((e["end"], e["min_mps"], e["entry_mps"]), (base["end"], base["min_mps"], base["entry_mps"]))
        self.assertTrue(e["min_mps"] <= e["entry_mps"] <= self.motion[seq,]["speed_max_mps"])
        self.assertEqual(length, last - t + 1)
        self.assertEqual(length, e["covered"] + e["missed"])
        self.assertEqual(e["held_only"], e["covered"] - raw["covered"])
        self.assertEqual(e["direct_correct"], raw["direct_correct"])
        self.assertLessEqual(e["direct_correct"], raw["covered"])
        self.assertTrue(e["longest_miss"] <= e["missed"] <= (e["covered"] + 1) * e["longest_miss"])
        if e["covered"]:
          self.assertTrue(max(t, 0 if method == "now" else 2) <= e["first"] <= last)
          self.assertEqual(e["lag"], e["first"] - t)
          self.assertLessEqual(e["lag"], e["longest_miss"])
        else:
          self.assertEqual((e["first"], e["lag"]), (None, None))
        if method == "either":
          branches = [self.events[seq, source, mode, h, t] for mode in ("integrated", "trend")]
          self.assertEqual(e["first"], min((r["first"] for r in branches if r["covered"]), default=None))
          self.assertLessEqual(e["longest_miss"], min(r["longest_miss"] for r in branches))
          for k in ("direct_correct", "covered"):
            self.assertTrue(max(r[k] for r in branches) <= e[k] <= sum(r[k] for r in branches))
        if h:
          prev = self.events[seq, source, method, HOLDS[HOLDS.index(h) - 1], t]
          self.assertLessEqual(e["missed"], prev["missed"])
          self.assertLessEqual(e["longest_miss"], prev["longest_miss"])
          if prev["covered"]:
            self.assertLessEqual(e["first"], prev["first"])

  def test_rebuild_label_alerts_and_releases_from_intervals(self):
    # Independent set arithmetic for the two arms whose entire alert timeline is recoverable.
    for seq in range(21):
      intervals = [e for (s, source, mode, h, _), e in self.events.items() if (s, source, mode, h) == (seq, "labels", "now", 0)]
      truth = {i for e in intervals for i in range(e["start"], e["end"] + 1)}
      n = self.band[seq,]["frames"]
      for method, delay in (("now", 0), ("stale", 2)):
        alerts = {i + delay for i in truth if i + delay < n}
        for h in HOLDS:
          p = self.policies[seq, "labels", method, h]
          active = {i + d for i in alerts for d in range(h + 1) if i + d < n}
          self.assertEqual((p["alerts"], p["covered"], p["extra"]), (len(alerts), len(active & truth), len(active - truth)))
          releases = {i + 1 for i in active if i + 1 < n} - active
          early = {i for i in releases - truth if truth.intersection(range(i + 1, i + 6))}
          censored = {i for i in releases - truth - early if i + 5 >= n}
          self.assertEqual((p["releases"], p["occupied_releases"]), (len(releases), len(releases & truth)))
          self.assertEqual((p["early_releases"], p["censored_releases"]), (len(early), len(censored)))
          for e in intervals:
            row = self.events[seq, "labels", method, h, e["start"]]
            hits = active.intersection(range(e["start"], e["end"] + 1))
            self.assertEqual((row["first"], row["covered"]), (min(hits, default=None), len(hits)))
