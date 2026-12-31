"""Audit source timestamps, association gaps and forecast sensitivity without rerunning the detectors."""
from collections import Counter
from itertools import groupby
import unittest

from openpilot.tools.corolla_sil import crossing_delay
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def key(row):
  return int(row["seq"]), int(row["start"]), int(row["person"]), row["source"]


class TestDelay(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.groups = crossing_delay.groups(read("receipt_probe"))
    cls.summary = {key(r): r for r in read("crossing_delay")}
    cls.samples = {k: list(rows) for k, rows in groupby(read("crossing_frames"), key)}

  def test_distinct_episodes_and_repeated_inputs(self):
    self.assertEqual(len(self.groups), 6)
    cases = [r for batch in self.groups.values() for r in batch]
    self.assertEqual(Counter(r["pose"] for r in cases), {"integrated": 16, "gps": 16})
    self.assertEqual(len({r["run"] for r in cases}), 19)
    self.assertEqual(Counter((r["seq"], r["person"]) for r in cases), {("15", "8"): 26, ("19", "56"): 2, ("19", "86"): 4})
    for (seq, start, _, pid, source), rows in self.groups.items():
      summary = self.summary[seq, start, pid, source]
      self.assertEqual(int(summary["runs"]), len({r["run"] for r in rows}))
      for r in rows:
        delay = 2 + int(r["method"].split("_")[-1])
        self.assertEqual(round(10*float(r["receipt_s"])) - delay + start, int(summary["first"]))
        self.assertEqual(round(10*float(r["swept_s"])) - delay + start, int(summary["original"]))
        self.assertEqual(r["swept_s"], r["candidate_s"])

  def test_missing_frames_are_preserved(self):
    self.assertEqual(set(self.samples), set(self.summary))
    self.assertEqual(sum(map(len, self.samples.values())), 127)
    for k, record in self.summary.items():
      samples = self.samples[k]
      self.assertEqual([int(r["frame"]) for r in samples], list(range(int(record["first"]), int(record["original"]) + 1)))
      self.assertEqual(sum(r["matched"] == "True" for r in samples), int(record["matched"]))
      self.assertEqual(len(samples)-int(record["matched"]), int(record["missing"]))
      gaps = [len(list(group)) for present, group in groupby(samples, lambda r: r["matched"]) if present == "False"]
      self.assertEqual((len(gaps), max(gaps, default=0)), (int(record["gap_runs"]), int(record["longest"])))
      for row in samples:
        if row["matched"] != "True":
          self.assertTrue(all(not row[field] for field in ("track", "count", "vx", "x_m", "slope", "original", "proposed")))
        else:
          self.assertLess(int(row["unmatched"]) + int(row["foreign"]), int(row["count"]))
          self.assertAlmostEqual(float(row["vx"]), max(-2.5, min(2.5, float(row["vx_raw"]))))

  def test_first_matches_are_outside_the_short_horizon(self):
    for k, samples in self.samples.items():
      self.assertGreater(abs(float(samples[0]["x_m"])), 1.2 + 2.5 * 1.7)
      self.assertEqual(sum(r["original"] == "True" for r in samples), 1)
      self.assertEqual(samples[-1]["original"], "True")
      self.assertEqual(next(r["frame"] for r in samples if r["proposed"] == "True"), self.summary[k]["proposed"])
      self.assertGreater(int(self.summary[k]["reference"]), int(self.summary[k]["original"]))
      self.assertGreater(int(self.summary[k]["reference_gps"]), int(self.summary[k]["original"]))

  def test_track_contamination_and_visibility(self):
    faster = self.samples[15, 30, 8, "faster"]
    self.assertEqual([int(r["frame"]) for r in faster if r["matched"] == "True"], [44, 45, 67])
    self.assertEqual(faster[-1]["unmatched"], "2")
    self.assertGreater(float(faster[-1]["vx_raw"]), 15.)
    self.assertNotEqual(faster[1]["track"], faster[-1]["track"])
    self.assertEqual(sum(r["occlusion"] == "0" for r in faster if r["matched"] == "False"), 6)
    public = self.samples[15, 30, 8, "regionlets"]
    self.assertEqual((public[0]["foreign"], public[0]["unmatched"]), ("2", "3"))
    visible = self.samples[19, 580, 56, "square"]
    self.assertEqual(len({r["track"] for r in visible if r["track"]}), 1)
    self.assertTrue(all(r["occlusion"] == "0" for r in visible))
    self.assertAlmostEqual(float(visible[-1]["vx"]), -2.44, places=2)
    self.assertAlmostEqual(float(visible[-1]["reference_vx"]), -.80, places=2)
