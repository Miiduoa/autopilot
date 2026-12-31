"""Cross-check virtual CAN runs against identical recorded exposure. No numerical or data dependencies."""
import csv
from collections import Counter
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3] / "docs" / "altis" / "research"
POLICIES = ("absent", "delayed", "current", "projected", "intrusion")


def read(filename):
  with (ROOT / filename).open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  results = {(int(r["case"]), r.get("policy", "intrusion")): r for r in rows}
  if len(results) != len(rows) or any(None in r or None in r.values() for r in rows):
    raise ValueError("Duplicate or damaged result")
  return results


class TestTrafficEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.observed = read("traffic.csv")
    cls.added = read("intrusion.csv")
    cls.all_rows = cls.observed | cls.added

  def test_complete_pairs(self):
    self.assertEqual((len(self.observed), len(self.added)), (482 * 4, 482))
    self.assertEqual(set(self.all_rows), {(i, key) for i in range(1, 483) for key in POLICIES})
    controls = [r for (i, key), r in self.observed.items() if key == "absent"]
    self.assertEqual(Counter(r["kind"] for r in controls), {"change": 308, "steady": 174})
    self.assertEqual(Counter(r["kind"] for r in controls if float(r["gap_min"]) <= 2.), {"change": 25, "steady": 116})
    for (i, _), r in self.observed.items():
      base = self.observed[i, "absent"]
      for k in ("kind", "direction", "speed_kph", "gap_now", "gap_min", "closest_s", "other_class"):
        self.assertEqual(r[k], base[k])
      self.assertIn(r["direction"], ("left", "right"))
      self.assertIn(r["other_class"], ("1", "2", "3"))
      self.assertLessEqual(float(r["gap_min"]), float(r["gap_now"]))
      self.assertTrue(.5 <= float(r["closest_s"]) <= 2.5)

  def test_nudge_and_late_bsm_timing(self):
    for (i, policy), r in self.all_rows.items():
      with self.subTest(case=i, policy=policy):
        base = self.observed[i, "absent"]
        self.assertIn(r["warning_at_nudge"], ("True", "False"))
        self.assertEqual(base["warning_at_nudge"], "False")
        self.assertFalse(base["late_warning_s"])
        self.assertIn(base["request_s"], ("", "0.5"))
        self.assertEqual(r["request_s"], "" if r["warning_at_nudge"] == "True" else base["request_s"])
        if r["late_warning_s"]:
          self.assertEqual(r["request_s"], "0.5")
          when = float(r["late_warning_s"])
          self.assertTrue(.5 < when <= 2.)
          self.assertEqual(round(when * 10), when * 10)
          self.assertIn(r["persisted"], ("True", "False"))
          self.assertTrue(int(r["persisted"] == "True") <= int(r["overlap_frames"]) <= 41 - round(when * 20))
        else:
          self.assertEqual((r["persisted"], r["overlap_frames"]), ("", "0"))
    for i in range(1, 483):
      for earlier, later in (("current", "projected"), ("projected", "intrusion")):
        if self.all_rows[i, earlier]["warning_at_nudge"] == "True":
          self.assertEqual(self.all_rows[i, later]["warning_at_nudge"], "True")

  def test_three_distinct_timing_failures(self):
    for i, policy, first in ((3, "current", "0.8"), (20, "delayed", "0.6"), (41, "projected", "1.1")):
      self.assertEqual(self.observed[i, policy]["kind"], "steady")
      self.assertEqual(self.observed[i, policy]["late_warning_s"], first)
      self.assertEqual(self.observed[i, policy]["persisted"], "True")
      self.assertFalse(self.added[i, "intrusion"]["request_s"])
