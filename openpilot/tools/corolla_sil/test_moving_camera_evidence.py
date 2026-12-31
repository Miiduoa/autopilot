"""Audit the two complete moving-camera detector reports using published CSVs only."""
from itertools import product
import math
import unittest

from openpilot.tools.corolla_sil import test_moving_evidence as warning
from openpilot.tools.corolla_sil import test_moving_replay_evidence as replay

SOURCES = ("square", "faster")
SEQUENCES = (15, 19)
PREFIXES = {"moving": replay.REGULAR, "early": replay.EARLY}


class TestCameraWarnings(unittest.TestCase):
  def setUp(self):
    # Retain the original label references. Reuse the same partition, timing
    # and identity checks on the combined rows, without changing the public grid.
    self.tables = warning.TestMovingEvidence()
    self.tables.setUp()
    for table, fields in (("counts", warning.KEY), ("policies", (*warning.KEY, "hold")), ("events", (*warning.KEY, "hold", "start"))):
      rows = getattr(self.tables, table)
      for prefix, source in product(PREFIXES, SOURCES):
        part = warning.read(f"{prefix}_{source}_{table}", fields)
        expected = {(seq, source, method, *tail) for seq, src, method, *tail in rows
                    if seq in SEQUENCES and src == "labels" and (method in warning.EARLY) == (prefix == "early")}
        self.assertEqual(set(part), expected)
        for (seq, _, method, *tail), row in part.items():
          self.assertEqual(row.keys(), rows[seq, "labels", method, *tail].keys())
        rows.update(part)

  def test_complete_sequences_and_person_coverage(self):
    self.tables.test_capture_reference_and_current_person_coverage()
    for table, size in ((self.tables.counts, 32), (self.tables.policies, 96), (self.tables.events, 672)):
      self.assertEqual(sum(key[1] in SOURCES for key in table), size)
    for source in SOURCES:
      for seq, frames, labels in ((15, 376, 752), (19, 1059, 6088)):
        now = self.tables.counts[seq, source, "now"]
        self.assertEqual(now["labels"], labels)
        self.assertEqual(self.tables.policies[seq, source, "now", 0]["frames"], frames)
        for method in warning.METHODS:
          current = self.tables.counts[seq, source, method]
          # Dropping late captures cannot remove more matches than outputs.
          self.assertLessEqual(now["matched"] - current["matched"], now["available"] - current["available"])
          if method in ("trend", "either", *warning.EARLY):
            for k in ("inside_abs_z_m", "sum_abs_z_m"):
              self.assertEqual(current[k], self.tables.counts[seq, source, "integrated"][k])

  def test_hold_partitions_and_event_totals(self):
    self.tables.test_policy_partitions_and_hold_order()
    self.tables.test_nonoverlapping_events_and_policy_totals()
    for source, method, hold in product(SOURCES, warning.METHODS, warning.HOLDS):
      policies = [self.tables.policies[seq, source, method, hold] for seq in SEQUENCES]
      self.assertEqual(sum(r["events"] for r in policies), 14)
      self.assertEqual(sum(r["occupied"] for r in policies), 508)

  def test_early_inclusion(self):
    # The public test compares every event in its tables but iterates only
    # the original sources for counts and policies. Pair the camera rows here.
    self.tables.test_early_hypotheses_include_previous_warnings()
    for seq, source, method in product(SEQUENCES, SOURCES, warning.EARLY):
      before = seq, source, warning.EARLY[method]
      after = seq, source, method
      for k in ("covered_people", "all_covered"):
        self.assertGreaterEqual(self.tables.counts[after][k], self.tables.counts[before][k])
      for hold in warning.HOLDS:
        old, new = (self.tables.policies[*key, hold] for key in (before, after))
        for k in ("alerts", "active", "covered", "extra", "extra_wider", "extra_near", "extra_other", "extra_outside", "extra_unannotated"):
          self.assertGreaterEqual(new[k], old[k])
        for k in ("missed_events", "longest_miss", "nearstop_missed", "slow_missed", "moving_missed", "high_posacc_missed"):
          self.assertLessEqual(new[k], old[k])
        self.assertLessEqual(new["active"] - old["active"], (hold + 1) * (new["alerts"] - old["alerts"]))
        if new["active"] == old["active"]:
          self.assertEqual(new, {**old, "method": method, "alerts": new["alerts"]})


class TestCameraReplay(unittest.TestCase):
  def setUp(self):
    self.rows = {}
    self.parts = {}
    for prefix, source in product(PREFIXES, SOURCES):
      part = replay.keyed(replay.read(f"{prefix}_{source}_replay"))
      self.assertEqual(set(part), replay.matrix(replay.WINDOWS, (source,), PREFIXES[prefix], False))
      self.parts[prefix, source] = part
      self.rows.update(part)

  def test_paired_windows_and_shared_runs(self):
    public = replay.keyed(replay.read("moving_public_replay"))
    self.assertEqual(len(self.rows), 216)
    for part in self.parts.values():
      # Run numbers are local to each CSV. Aliases must share all measured outcomes.
      runs = {}
      aliases = {}
      for (seq, start, end, plant, _, method, hold), row in part.items():
        blind = public[seq, start, end, plant, "blind", "none", 0]
        self.assertEqual(row.keys(), blind.keys())
        for k in ("initial_kph", "set_kph"):
          self.assertEqual(row[k], blind[k])
        signature = {k: v for k, v in row.items() if k not in ("run", "source", "method", "hold")}
        self.assertEqual(runs.setdefault(int(row["run"]), signature), signature)
        aliases.setdefault((plant, row["run"]), set()).add((seq, start, end, method, hold))
      self.assertEqual(set(runs), set(range(len(runs))))
      # Deduplication happens before each schedule branches into the two plants.
      partitions = [{frozenset(group) for (p, _), group in aliases.items() if p == plant} for plant in replay.PLANTS]
      self.assertEqual(partitions[0], partitions[1])

  def test_clock_and_contact_endpoints(self):
    checks = replay.TestMovingReplayEvidence()
    checks.rows = self.rows
    checks.test_clock_and_first_contact_cutoff()
    for r in self.rows.values():
      end = float(r["end_s"])
      elapsed = (int(r["frames_scored"]) - 1) / 10.
      self.assertTrue(elapsed - 1e-5 <= end <= elapsed + .10001)
      for k in ("waiting_ticks", "passed_ticks"):
        self.assertGreaterEqual(int(r[k]), 0)
      ticks = int(r["waiting_ticks"]) + int(r["passed_ticks"])
      self.assertEqual(bool(r["alert_s"]), ticks > 0)
      if ticks:
        self.assertLessEqual(ticks, math.floor(20 * (end - float(r["alert_s"])) + .0002) + 1)
      if r["contact"] == "True":
        ids = [int(i) for i in r["contact_ids"].split("+")]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(ids[0], int(r["contact_id"]))
        self.assertGreaterEqual(ids[0], 0)
      else:
        self.assertFalse(r["contact_id"] or r["contact_ids"] or r["contact_type"])

  def test_first_alert_on_common_horizon(self):
    # A hold starts at a real alert. Wider selection may advance the first
    # alert. Later responses and contacts need not be ordered across methods.
    for window, plant, source in product(replay.WINDOWS, replay.PLANTS, SOURCES):
      key = *window, plant, source
      for method, hold in (*replay.REGULAR, *replay.EARLY):
        if hold:
          self.assertEqual(self.rows[*key, method, hold]["alert_s"], self.rows[*key, method, 0]["alert_s"])
      for broad, narrow in (("either", "integrated"), ("either", "trend"), *warning.EARLY.items()):
        a, b = (self.rows[*key, m, 0] for m in (broad, narrow))
        if b["alert_s"] and float(b["alert_s"]) <= float(a["end_s"]):
          self.assertTrue(a["alert_s"])
          self.assertLessEqual(float(a["alert_s"]), float(b["alert_s"]))


class TestCandidateEvidence(unittest.TestCase):
  def test_paired_virtual_paths(self):
    from openpilot.tools.corolla_sil.test_moving_virtual_evidence import check_table
    for source in SOURCES:
      self.assertEqual(len(check_table(self, source)), 24)

  def test_selected_people_and_cutoffs(self):
    expected = {}
    for prefix, method, hold in (("moving", "either", "0"), ("early", "cross", "3")):
      for source in ("public", *SOURCES):
        for row in replay.read(f"{prefix}_{source}_replay"):
          if row["source"] in (*SOURCES, "regionlets") and row["method"] == method and row["hold"] == hold:
            key = tuple(row[k] for k in ("seq", "start", "plant", "source", "method"))
            for pid in row["contact_ids"].split("+"):
              expected[key, pid] = row
    self.assertEqual(len({k for k, _ in expected}), 72)
    for r in replay.read("moving_attribution"):
      key = tuple(r[k] for k in ("seq", "start", "plant", "source", "method"))
      row = expected.pop((key, r["person_id"]))
      self.assertTrue(all(r[k] == row[k] for k in r.keys() & row.keys()))
      self.assertEqual(bool(r["person_id"]), r["contact"] == "True")
      if not r["person_id"]:
        self.assertFalse(any(r[k] for k in ("label_s", "match_s", "selected_s", "other_only", "active_person_at_end")))
        continue
      latest = int(r["frames_scored"]) - 1
      for name in ("label", "match", "selected"):
        t, lead = r[name + "_s"], r[name + "_lead_s"]
        self.assertEqual(bool(t), bool(lead))
        if t:
          self.assertGreaterEqual(float(t), 0.)
          self.assertLessEqual(round(10 * float(t)), latest)
          self.assertAlmostEqual(float(t) + float(lead), float(r["contact_s"]), places=5)
      self.assertAlmostEqual(float(r["label_s"]), max(0, int(r["first_label_frame"]) - int(r["start"])) / 10.)
      if r["match_s"]:
        self.assertGreaterEqual(float(r["match_s"]) + 1e-8, float(r["label_s"]) + .2)
      if r["selected_s"]:
        self.assertGreaterEqual(float(r["selected_s"]), max(float(r["match_s"]), float(r["alert_s"])))
      self.assertEqual(r["in_first_alert"], str(bool(r["selected_s"]) and r["selected_s"] == r["alert_s"]))
      self.assertEqual(r["other_only"], str(bool(r["alert_s"]) and not r["selected_s"]))
      if r["active_person_at_end"] == "True":
        self.assertTrue(r["selected_s"] and r["active_at_end"] == "True")
    self.assertFalse(expected)

  def test_detection_is_not_selection(self):
    rows = replay.read("moving_attribution")
    row, = [r for r in rows if (r["seq"], r["start"], r["plant"], r["method"], r["source"]) ==
            ("15", "50", "nominal", "either", "regionlets")]
    self.assertEqual(row["person_id"], "10")
    self.assertGreater(float(row["match_lead_s"]), 8.)
    self.assertLess(float(row["selected_lead_s"]), .25)

  def test_frame_level_coverage_can_hide_missed_individuals(self):
    counts = replay.read("early_faster_counts")
    policy = replay.read("early_faster_policies")
    self.assertEqual(sum(int(r["missed"]) for r in policy if r["method"] == "cross" and r["hold"] == "3"), 0)
    self.assertEqual(sum(int(r["wrong_only"]) for r in counts if r["method"] == "cross"), 36)
    self.assertEqual(sum(int(r["all_covered"]) for r in counts if r["method"] == "cross"), 335)
