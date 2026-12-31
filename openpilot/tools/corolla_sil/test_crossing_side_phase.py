"""Recheck every packed phase against the non-return control and any overlapping full trial."""
from collections import Counter
from itertools import product
import unittest
from xml.etree import ElementTree

import numpy as np

from openpilot.tools.corolla_sil import crossing_side as side, crossing_side_phase as phase, crossing_side_plot as plot
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def unroll(rows):
  decoded = []
  base = ("plant", "delay", "scene", "rule", "ref", "front_s", "tail_s")
  reasons = {v: k for k, v in phase.REASONS.items()}
  for row in rows:
    records = zip(phase.TICKS, row["outcomes"], row["reasons"], row["run"].split("|"),
                  row["contact_s"].split("|"), row["impact_kph"].split("|"), strict=True)
    for tick, out, why, run, when, speed in records:
      decoded.append({**{k: row[k] for k in base}, "turn": tick, "run": run, "outcome": out, "reason": reasons[why],
                      "contact_s": when, "impact_kph": speed})
  return decoded


class TestCrossingPhase(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.table = read("crossing_side_phase")
    cls.rows = unroll(cls.table)
    cls.prior = {(r["plant"], r["delay"], r["scene"], r["rule"]): r for r in read("crossing_side")}

  def test_no_positional_information_before_movement(self):
    for name, time in product(phase.ENDS, phase.TICKS):
      scene = phase.turning(name, time).world
      x = scene.scene.gt[:, 6]
      control = side.scene(name)
      np.testing.assert_allclose(x[:time+1], control.scene.gt[:time+1, 6], rtol=0, atol=1e-12)
      np.testing.assert_allclose([boxes[0].left+.30 for boxes in scene.frames], x, rtol=0, atol=1e-12)
      self.assertAlmostEqual(x[time+1], x[time]-.15)
      self.assertAlmostEqual(x[time+phase.ENDS[name]], 1.2)
    for tick in (79, 131):
      with self.assertRaises(ValueError):
        phase.turning("linger", tick)

  def test_onset_grid_roundtrip(self):
    self.assertEqual(len(self.rows), 2040)
    self.assertEqual(phase.pack(reversed(self.rows)), self.table)
    with self.assertRaises(ValueError):
      phase.pack([*self.rows, self.rows[0]])
    runs = {}
    for r in self.rows:
      runs.setdefault((r["plant"], r["delay"]), set()).add(int(r["run"]))
    for (model, _), traces in runs.items():
      self.assertEqual(max(traces), 60 if model == "nominal" else 72)

  def test_common_cases_and_no_turn(self):
    seen = 0
    for r in self.rows:
      prefix = "turn" if r["scene"] == "linger" else "far"
      name = prefix+str(r["turn"])
      offset = {("nominal", "2"): 0, ("nominal", "5"): 24, ("slow", "2"): 48, ("slow", "5"): 74}[r["plant"], r["delay"]]
      control = self.prior[r["plant"], r["delay"], r["scene"], r["rule"]]
      self.assertEqual(int(r["ref"])+offset, int(control["run"]))
      for key in ("front_s", "tail_s"):
        self.assertEqual(r[key], control[key])
      if name in side.NAMES:
        seen += 1
        old = self.prior[r["plant"], r["delay"], name, r["rule"]]
        self.assertEqual(int(r["run"])+offset, int(old["run"]))
        self.assertEqual(r["contact_s"], old["contact_s"])
        self.assertEqual(r["impact_kph"], old["impact_kph"])
        code = {"front": "F", "side": "L", "": "P" if old["passed_s"] else "S"}[old["contact_type"]]
        self.assertEqual(r["outcome"], code)
    self.assertEqual(seen, 160)

  def test_geometry_and_latency_bounds(self):
    for r in self.rows:
      self.assertEqual(bool(r["contact_s"]), r["outcome"] in ("L", "F"))
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      entry = (r["turn"]+phase.ENDS[r["scene"]])/10.
      earliest = (r["turn"]+1+int(r["delay"]))/10.
      after = bool(r["front_s"]) and earliest >= float(r["front_s"])
      if after:
        self.assertEqual(r["run"], r["ref"])
        self.assertEqual(r["outcome"], "L" if entry <= float(r["tail_s"]) else "P")
      if r["outcome"] == "L":
        self.assertAlmostEqual(float(r["contact_s"]), entry)
        self.assertEqual(r["reason"], "late" if after else "same" if r["run"] == r["ref"] else "changed")
      else:
        self.assertEqual(r["reason"], "-")
      if r["outcome"] == "F":
        self.assertGreater(float(r["contact_s"]), entry)

  def test_mismatched_timing_is_rejected(self):
    hit = {"contact_type": "side", "contact_s": 11.3, "contact": True}
    self.assertEqual(phase.timing(0, 0, 105, 2, (10.36, 11.55), hit, 8), "late")
    with self.assertRaises(ValueError):
      phase.timing(1, 0, 105, 2, (10.36, 11.55), hit, 8)
    with self.assertRaises(ValueError):
      phase.timing(0, 0, 105, 2, (10.36, 11.55), hit, 16)
    with self.assertRaises(ValueError):
      phase.timing(0, 0, 105, 2, (10.36, 11.20), hit, 8)

  def test_same_cases_and_new_failures(self):
    groups = {rule: [r for r in self.rows if r["rule"] == rule] for rule in side.RULES}
    for a, b in (("watch", "scan"), ("wait", "both")):
      for first, second in zip(groups[a], groups[b], strict=True):
        self.assertEqual({**first, "rule": b}, second)
    for rule, counts in (("watch", (80, 100, 176, 52)), ("wait", (72, 100, 96, 140)), ("buffer", (16, 48, 104, 240))):
      self.assertEqual(Counter(r["outcome"] for r in groups[rule]), dict(zip("FLPS", counts, strict=True)))
    for rule, pairs in (("wait", (88, 80)), ("buffer", (116, 0))):
      matrix = Counter((a["outcome"], b["outcome"]) for a, b in zip(groups["watch"], groups[rule], strict=True))
      self.assertEqual(matrix["F", "S"]+matrix["L", "S"], pairs[0])
      self.assertEqual(matrix["P", "L"], pairs[1])
      self.assertEqual(sum(matrix[x, y] for x, y in product("PS", "FL")), pairs[1])
    self.assertEqual(Counter(r["reason"] for r in groups["watch"]), {"-": 308, "late": 41, "same": 39, "changed": 20})

  def test_figure_matches_grid(self):
    svg = plot.svg(self.table)
    self.assertEqual(svg, (ROOT/"crossing_side_phase.svg").read_text(encoding="utf-8"))
    self.assertEqual(ElementTree.fromstring(svg).tag, "{http://www.w3.org/2000/svg}svg")
    with self.assertRaises(ValueError):
      plot.svg(self.table[:-1])
