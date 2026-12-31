"""Independent discrete cross-checks for interval bounds derived solely from reference trajectories."""
from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from openpilot.tools.corolla_sil import crossing_side_interval as model, moving_trace
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestCrossingInterval(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = model.build(read("crossing_side"), read("crossing_side_phase"))

  def test_controls_and_reproducibility(self):
    keys = set(product(("nominal", "slow"), ("2", "5"), model.DISTANCE, ("watch", "wait", "scan", "both", "buffer"), model.SPEEDS))
    expected = {k for k in keys if k[2:4] != ("linger", "buffer")}
    self.assertEqual(len(self.rows), 144)
    for r in self.rows:
      expected.remove((r["plant"], r["delay"], r["scene"], r["rule"], r["speed_mps"]))
    self.assertFalse(expected)
    with TemporaryDirectory() as folder:
      path = Path(folder)/"table.csv"
      moving_trace.write(path, self.rows)
      self.assertEqual(path.read_bytes(), (ROOT/"crossing_side_interval.csv").read_bytes())

  def test_independent_onset_enumeration(self):
    for r in self.rows:
      f, b = r["front_s"], r["tail_s"]
      sampled, transported, passed, front = 0, 0, 0, 0
      for i in range(80, 131):
        begin = i/10.
        arrived = (i+1+int(r["delay"]))/10.
        entry = begin+(model.DISTANCE[r["scene"]]-1.2)/r["speed_mps"]
        possible = f <= arrived and entry <= b
        self.assertEqual(possible, r["start_s"] is not None and r["start_s"] <= begin <= r["end_s"])
        if possible:
          sampled += 1
          transported += (i+int(r["delay"]))/10. >= f
          passed += begin >= f
          front += entry < f
      self.assertEqual((r["count"], r["past"], r["transport"], r["sample"], r["front_hits"]),
                       (sampled, passed, transported-passed, sampled-transported, front))
      self.assertAlmostEqual(r["width_s"], r["past_s"]+r["transport_s"]+r["sample_s"])

  def test_model_limit_and_speed_assumption(self):
    actual = [r for r in self.rows if r["speed_mps"] == 1.5 and r["rule"] == "watch"]
    self.assertEqual([sum(r[k] for r in actual) for k in ("count", "past", "transport", "sample")], [41, 18, 17, 6])
    for rule, totals in (("watch", [20, 41, 64, 76]), ("wait", [20, 41, 64, 78]), ("buffer", [0, 5, 20, 28])):
      self.assertEqual([sum(r["count"] for r in self.rows if r["speed_mps"] == v and r["rule"] == rule) for v in model.SPEEDS], totals)
    self.assertAlmostEqual(model.interval(10.35982, 11.55242, 2, 1.2, 1.5)["past_s"], .39260)
    self.assertIsNone(model.interval(10.35982, 11.55242, 2, 2.4, 1.5)["start_s"])

  def test_ambiguous_endpoints_and_unmatched_rows(self):
    for f, b in ((10., 11.55), (10.39, 11.5999998), (11.2, 10.), (10.1, float("inf"))):
      with self.assertRaises(ValueError):
        model.interval(f, b, 2, 1.2, 1.5)
    rows = read("crossing_side_phase")
    rows[0]["reasons"] = "-"*51
    with self.assertRaises(ValueError):
      model.build(read("crossing_side"), rows)
