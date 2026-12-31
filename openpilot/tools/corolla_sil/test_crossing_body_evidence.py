"""Cross-check paired desktop results, first contacts and the previous onset matrix."""
from collections import Counter
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import crossing_body as b, crossing_body_plot as plot, crossing_body_scene as scenes
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestBodyEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_body")
    cls.scope = read("crossing_body_sight")
    cls.cases = {(r["plant"], r["delay"], r["scene"], r["rule"]): r for r in cls.rows}

  def test_grid_and_shared_trajectories(self):
    self.assertEqual(len(self.rows), 1428)
    self.assertEqual(set(self.cases), set(product(("nominal", "slow"), ("2", "5"), scenes.cases(), b.RULES)))
    seen = {}
    for r in self.rows:
      key = int(r["run"])
      common = tuple(r[k] for k in ("plant", "delay", "stop_s"))
      self.assertEqual(seen.setdefault(key, common), common)
      if r["tail_s"]:
        self.assertEqual(r["result"], "P")
      if r["release_s"]:
        self.assertGreater(float(r["release_s"]), float(r["stop_s"]))
        if r["restart_s"]:
          self.assertGreater(float(r["restart_s"]), float(r["release_s"]))
    self.assertEqual(set(seen), set(range(1, max(seen)+1)))

  def test_previous_results(self):
    n = 0
    for old in read("crossing_side"):
      if old["scene"] in scenes.PARTS and old["rule"] in ("watch", "buffer"):
        r = self.cases[old["plant"], old["delay"], old["scene"], old["rule"]]
        for k in ("stop_s", "restart_s", "release_s", "contact_s", "impact_kph", "front_s", "tail_s"):
          self.assertEqual(r[k], old[k], (k, r))
        n += 1
    self.assertEqual(n, 88)

  def test_earliest_intersection(self):
    for r in self.rows:
      hit = bool(r["contact_s"])
      self.assertEqual(hit, r["result"] in ("F", "L"))
      self.assertEqual(hit, bool(r["impact_kph"]))
      self.assertEqual(hit, r["min_m"] == "0.0")
      if not hit:
        continue
      self.assertFalse(r["tail_s"])
      if r["result"] == "F":
        self.assertEqual(r["front_s"], r["contact_s"])
      else:
        self.assertLess(float(r["front_s"]), float(r["contact_s"]))
      if r["scene"].startswith("x"):
        x, speed = map(int, r["scene"][1:].split("_"))
        self.assertGreater(speed, 0)
        earliest = 5+x/150+(x-120)/(10*speed)
        self.assertGreaterEqual(float(r["contact_s"])+.00001, earliest)
        if r["result"] == "L":
          self.assertAlmostEqual(float(r["contact_s"]), earliest, places=4)

  def test_known_tradeoffs(self):
    for plant, delay in product(("nominal", "slow"), ("2", "5")):
      self.assertEqual(self.cases[plant, delay, "x240_0", "watch"]["result"], "P")
      for rule in b.CHECKS:
        self.assertEqual(self.cases[plant, delay, "x360_0", rule]["result"], "S")
      for rule in b.RULES:
        self.assertTrue(self.cases[plant, delay, "false", rule]["stop_s"])
    x = self.cases["nominal", "5", "x1050_25", "margin"]
    self.assertEqual((x["result"], x["contact_s"], x["impact_kph"]), ("L", "15.72", "13.36938"))
    self.assertEqual(self.cases["nominal", "5", "x1050_25", "tail"]["result"], "P")

  def test_observation_limits(self):
    self.assertEqual(len(self.scope), 588)
    prior = {}
    for s in self.scope:
      key = s["plant"], s["delay"], s["scene"]
      rule = s["rule"]
      row = self.cases[*key, rule]
      self.assertEqual(s["run"], row["run"])
      sample = tuple(s[k] for k in ("image", "low", "short", "long"))
      self.assertEqual(prior.setdefault(key, sample), sample)
      if s["short"]:
        self.assertLessEqual(float(s["short"]), float(s["long"]))
      if rule in b.CHECKS:
        self.assertAlmostEqual(float(s["need_m"]), b.required(rule, int(s["delay"])))
        self.assertEqual(bool(s["seen_m"]), bool(row["release_s"]))
        if s["seen_m"]:
          self.assertGreater(float(s["seen_m"]), float(s["need_m"]))
      if row["tail_s"]:
        self.assertAlmostEqual(float(s["travel_s"]), float(row["tail_s"])-float(row["release_s"]), places=4)

  def test_legacy_onsets_and_nonreturns(self):
    prior = read("crossing_body_prior")
    self.assertEqual(len(prior), 416)
    self.assertEqual({r["result"] for r in prior}, {"S"})
    self.assertEqual(Counter(r["watch"] for r in prior if r["turn"]), {"F": 80, "L": 100, "P": 176, "S": 52})
    self.assertEqual(sum(not r["turn"] and r["watch"] == "P" for r in prior), 8)
    for r in prior:
      self.assertGreater(float(r["gap_m"]), 2.7)
      self.assertLessEqual(float(r["max_short"]), float(r["max_long"]))

  def test_plot(self):
    fig = plot.graphic(self.rows)
    self.assertEqual(ElementTree.fromstring(fig).tag, "{http://www.w3.org/2000/svg}svg")
    self.assertEqual(fig, (ROOT/"crossing_body.svg").read_text(encoding="utf-8"))

  def test_no_hidden_new_contacts(self):
    counts = {"watch": (24, 40), "buffer": (20, 36), "image": (0, 0), "nose": (26, 25),
              "eight": (11, 8), "tail": (24, 18), "margin": (12, 7)}
    for rule, (hits, passed) in counts.items():
      group = [r for r in self.rows if r["rule"] == rule and r["scene"].startswith("x")]
      self.assertEqual(len(group), 160)
      self.assertEqual(sum(r["scene"].endswith("_0") and r["result"] == "P" for r in group), passed)
      self.assertEqual(sum(bool(r["contact_s"]) for r in group), hits)
      if rule in b.CHECKS:
        for r in group:
          if r["contact_s"]:
            self.assertEqual(self.cases[r["plant"], r["delay"], r["scene"], "buffer"]["result"], "P")
