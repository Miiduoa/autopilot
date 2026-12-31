"""Checks for paired estimates, simultaneous contact masks and adverse changes."""
from collections import Counter
from pathlib import Path
import unittest

from openpilot.tools.corolla_sil import bound_report as report
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def row(hit, speed=None, person=None, shifted=False):
  return {"first_s": "0.2", "nearer_ticks": "2", "restored": "1", "gps_changes": "0",
          "contact": str(hit), "contact_mask": "0"*12 + str(int(hit)) + str(int(shifted)) + "0"*11,
          "nearest_id": "" if person is None else str(person), "impact_kph": "" if speed is None else str(speed)}


class TestSummary(unittest.TestCase):
  def test_stopped_first_contacts_and_different_people(self):
    stopped = row(True, 0., 11)
    moving = row(True, 1., 11)
    none = row(False)
    other = row(True, 2., 12, shifted=True)
    pairs = [(stopped, moving), (moving, stopped), (stopped, other), (none, stopped), (moving, none), (moving, moving)]
    result = report.summarize(pairs, "")
    self.assertEqual([result[k] for k in ("initial", "final", "new", "removed", "other_person", "slower", "faster", "equal")],
                     [5, 5, 1, 1, 1, 1, 1, 1])
    self.assertEqual((result["shift_added"], result["shift_removed"], result["ticks"]), (2, 1, 18))

  def test_different_censoring_clocks(self):
    first = row(True, 1., 1)
    gps = {"gps_"+k: v for k, v in row(False).items()}
    same = {**first, **gps, "gps_changes": "0"}
    self.assertEqual(report.summarize([(same, same)], "")["used"], 1)
    self.assertEqual(report.summarize([(same, same)], "gps_")["used"], 0)


class TestTables(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.root = Path(__file__).resolve().parents[3] / "docs/altis/research"
    cls.rows = read("bound_replay")
    cls.groups = report.align(cls.root, cls.rows)

  def test_counts_and_summary(self):
    self.assertEqual(len(self.rows), 624)
    self.assertEqual(len(self.groups), 8)
    totals = read("bound_summary")
    self.assertEqual([{k: str(v) for k, v in row.items()} for row in report.summary(self.root, self.rows)], totals)
    for row in totals:
      added, removed = int(row["new"]), int(row["removed"])
      self.assertEqual(int(row["final"]) - int(row["initial"]), added - removed)
      self.assertEqual(sum(int(row[k]) for k in ("equal", "faster", "slower", "other_person")), int(row["initial"]) - removed)
      self.assertLessEqual(int(row["used"]), int(row["diverged"]))
      self.assertLessEqual(int(row["used"]), int(row["ticks"]))

  def test_malformed_evidence_rejected(self):
    with self.assertRaises(ValueError):
      report.align(self.root, self.rows[:-1])
    with self.assertRaises(ValueError):
      report.align(self.root, self.rows + self.rows[:1])
    for k, v in (("source", "unknown"), ("contact_mask", "1"), ("policy", "other"), ("nearest_id", "alien")):
      first = next(i for i, r in enumerate(self.rows) if not r["first_s"])
      changed = list(self.rows)
      changed[first] = {**changed[first], k: v}
      with self.assertRaises(ValueError):
        report.align(self.root, changed)

  def test_paired_opportunities_and_expiry(self):
    for (_, policy, cohort), pairs in self.groups.items():
      for before, after in pairs:
        edits = int(after["restored"]) + int(after["nearer_ticks"])
        if after["first_s"]:
          self.assertGreater(int(after["total_changes"]), 0)
          self.assertEqual(edits > 0, float(after["first_s"]) <= float(after["end_s"]))
        else:
          self.assertEqual(float(after["max_slower_kph"]), 0.)
          self.assertEqual(float(after["max_faster_kph"]), 0.)
        if not edits:
          for k in ("contact_id", "impact_kph", "end_s", "contact_type", "terminal_stop", "stop_s"):
            self.assertEqual(after[k], before[k])
      if policy == "restore":
        changed = Counter({b["run"]: int(b["restored"]) for _, b in pairs if int(b["restored"])})
        self.assertEqual(changed, {"25": 1, "85": 2, "88": 2} if cohort == "approach" else {})

  def test_restored_bounds_reduce_speed_not_contact_for_the_three_examples(self):
    for mode in report.MODES:
      refs = read(report.MODES[mode])
      base = {r["run"]: r for r in refs if r["extended"] == "False"}
      for policy in report.POLICIES:
        pairs = self.groups[mode, policy, "approach"]
        for prior, row in pairs:
          if row["run"] in ("25", "85", "88"):
            for prefix in ("", "gps_"):
              k = prefix+"impact_kph"
              self.assertEqual(row[k], base[row["run"]][k])
              if row[k]:
                self.assertLess(float(row[k]), float(prior[k]))
              self.assertEqual(row[prefix+"contact"], prior[prefix+"contact"])
          if mode == "extended" and row["run"] == "111":
            self.assertEqual((row["contact_id"], row["contact_type"], row["impact_kph"]), ("8", "side", "6.65328"))

  def test_contact_counts_are_unchanged_but_one_shift_adds_a_contact(self):
    for row in read("bound_summary"):
      self.assertEqual((row["new"], row["removed"], row["faster"], row["other_person"]), ("0",)*4)
      approach, gps = row["cohort"] == "approach", row["pose"] == "gps"
      total = (48 if gps else 46) if row["mode"] == "extended" else (57 if gps else 54)
      self.assertEqual(int(row["final"]), total if approach else 0)
      self.assertEqual((int(row["shift_added"]), int(row["shift_removed"])), (int(approach and not gps), 0))
      self.assertEqual(int(row["slower"]), (3 if gps else 2) if approach else 0)
    for (mode, policy, cohort), pairs in self.groups.items():
      changed_masks = [(a["run"], i) for a, b in pairs for i, (x, y) in enumerate(zip(a["contact_mask"], b["contact_mask"], strict=True)) if x != y]
      self.assertEqual(changed_masks, [("85", 3)] if cohort == "approach" else [])
      if cohort == "control":
        self.assertEqual(sum(bool(b["first_s"]) for _, b in pairs), 14 if policy == "nearest" else 0)
        self.assertEqual(sum(float(b["max_slower_kph"]) >= .5 for _, b in pairs), 6 if policy == "nearest" else 0)
      elif policy == "nearest":
        self.assertEqual(sum(int(b["nearer_ticks"]) for _, b in pairs), 488 if mode == "confirmed" else 540)

  def test_earlier_stops_and_stronger_deceleration_on_one_person(self):
    selected = [(a, b) for a, b in self.groups["extended", "nearest", "approach"] if a["run"] in ("138", "139", "140")]
    self.assertEqual(len(selected), 3)
    for prior, current in selected:
      self.assertEqual((prior["nearest_id"], current["nearest_id"]), ("86", "86"))
      self.assertLess(float(current["stop_s"]), float(prior["stop_s"]))
      self.assertGreater(float(current["peak_decel"]), float(prior["peak_decel"]))
      self.assertGreater(float(current["gap_m"]), float(prior["gap_m"]))
      self.assertGreater(float(current["gps_gap_m"]), float(prior["gps_gap_m"]))
