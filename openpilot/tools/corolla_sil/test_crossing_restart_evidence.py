"""Checks on the archived SIL matrix independent of the simulation runner."""
from collections import Counter
from itertools import product
import unittest
import xml.etree.ElementTree as ET

from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read

CLIPS = [(17, 10), (19, 730), (19, 890), (6, 88), (15, 53), (16, 3), (17, 1), (19, 1), (6, 97), (16, 78)]
MAIN = ("hold", "park", "three", "one")
MORE = ("patch", "deep")
INJECTED = ("single", "twice", "repeat", "stale", "late", "burst", "six", "burst_strict", "six_strict")


def matrix():
  return read("crossing_restart") + read("crossing_restart_evidence")


def identity(row):
  return (*(int(row[k]) for k in ("seq", "start", "delay")), row["plant"], int(row["kph"]))


class TestLedger(unittest.TestCase):
  def test_design_and_identical_runs(self):
    expected = set()
    for clip, delay, plant, speed in product(CLIPS, (2, 5), ("nominal", "slow"), (20, 30)):
      if speed == 30 and clip not in CLIPS[:4]:
        continue
      rules = MAIN if speed == 30 else MAIN+MORE+(INJECTED if clip == (19, 730) else ())
      expected.update((*clip, delay, plant, speed, name) for name in rules)
    rows = matrix()
    self.assertEqual(len(expected), len(rows))
    saved = {}
    for row in rows:
      expected.remove((*identity(row), row["rule"]))
      run = int(row["run"])
      outcome = {k: v for k, v in row.items() if k not in ("rule", "seq", "start", "events", "delay", "changed_s")}
      self.assertEqual(saved.setdefault(run, outcome), outcome)
    self.assertFalse(expected)
    self.assertEqual(set(saved), set(range(1, len(saved)+1)))

  def test_extension_matches_prior(self):
    previous = {r["delay"]: r for r in read("parallax_guard_extension") if r["rule"] == "hold"}
    for r in read("crossing_restart"):
      seq, start, delay, plant, kph = identity(r)
      if (seq, start, plant, kph, r["rule"]) == (19, 730, "nominal", 20, "hold"):
        p = previous.pop(str(delay))
        for field in ("wait_s", "stop_s", "contact_s", "restart_s", "impact_kph", "plan_s", "pcm_s", "decel_s"):
          self.assertEqual(p[field], r[field])
    self.assertFalse(previous)

  def test_temporal_order_and_lateral_truth(self):
    for r in matrix():
      hit = float(r["contact_s"] or "inf")
      self.assertEqual(bool(r["impact_kph"]), bool(r["contact_s"]))
      for time in (6, 10):
        self.assertEqual(r[f"out{time}_hit"], str(hit <= time))
      if r["contact_s"]:
        self.assertAlmostEqual(float(r["remain_m"]), 0.)
        self.assertFalse(r["terminal_stop"])
      else:
        self.assertGreater(float(r["remain_m"]), 0.)
        self.assertEqual(r["terminal_stop"], r["empty_held"])
      if r["stop_s"]:
        self.assertEqual(r["stop_s"], r["empty_stop_s"])
      if r["restart_s"]:
        self.assertLess(float(r["stop_s"]), float(r["restart_s"]))
        self.assertLessEqual(float(r["restart_s"]), hit)
      if r["after_stop_pcm_s"]:
        self.assertLessEqual(float(r["stop_s"]), float(r["after_stop_pcm_s"]))
        self.assertLessEqual(float(r["after_stop_pcm_s"]), hit)
      if r["changed_s"]:
        self.assertLessEqual(int(r["events"].split("|")[0])/10., float(r["changed_s"]))

  def test_unresolved_higher_speed(self):
    counts = Counter(r["rule"] for r in matrix() if r["kph"] == "30" and r["contact_s"])
    self.assertEqual(counts, Counter(dict.fromkeys(MAIN, 16)))

  def test_repeated_false_reports(self):
    entries = matrix()
    for delay, plant in product((2, 5), ("nominal", "slow")):
      cases = {r["rule"]: r for r in entries if identity(r) == (19, 730, delay, plant, 20)}
      self.assertTrue(cases["hold"]["restart_s"] and cases["hold"]["contact_s"])
      self.assertEqual(cases["three"]["terminal_stop"], "True")
      for name in ("repeat", "single", "twice", "stale", "burst_strict"):
        self.assertEqual(cases["three"]["run"], cases[name]["run"])
      self.assertEqual(cases["burst"]["run"], cases["six"]["run"])
      for name, n in (("burst", 3), ("six_strict", 6)):
        self.assertTrue(cases[name]["contact_s"])
        self.assertFalse(cases[name]["out6_hit"] == "True")
        self.assertEqual(int(cases[name]["events"].split("|")[1]), 60+delay+n-1)

  def test_chart(self):
    root = ET.parse(ROOT/"crossing_restart.svg").getroot()
    self.assertEqual(len(root.findall(".//{*}circle")), 2)
    self.assertEqual(len(root.findall(".//{*}polyline")), 4)

  def test_continuations_only_for_unsettled_endings(self):
    remaining = {(identity(r), r["rule"]): r for r in matrix() if r["terminal_stop"] == "False"}
    self.assertEqual(len(remaining), 24)
    outcomes = Counter()
    tails = {}
    for r in read("crossing_restart_tail"):
      prior = remaining.pop((identity(r), r["rule"]))
      self.assertEqual(r["run"], prior["run"])
      self.assertEqual(r["gap13_m"], prior["remain_m"])
      self.assertGreater(float(r["speed13_kph"]), 0.)
      results = {k: v for k, v in r.items() if k != "rule"}
      self.assertEqual(tails.setdefault(r["tail"], results), results)
      if r["contact_s"]:
        self.assertGreater(float(r["contact_s"]), 13.)
        self.assertLessEqual(float(r["contact_s"]), 20.)
        outcomes[r["rule"], float(r["contact_s"]) <= float(r["last_input_s"])] += 1
      else:
        self.assertEqual(r["terminal_stop"], "True")
        self.assertGreater(float(r["gap20_m"]), 0.)
    self.assertEqual(len(tails), 16)
    self.assertFalse(remaining)
    self.assertEqual(outcomes, Counter({("hold", True): 3, ("hold", False): 1, ("patch", True): 2, ("patch", False): 2,
                                        ("deep", True): 2, ("deep", False): 2}))

  def test_early_hits_and_empty_stops(self):
    for rule, contacts, restarts, still in (("hold", 14, 6, 18), ("park", 8, 0, 32), ("three", 8, 0, 32),
                                            ("one", 2, 0, 38), ("patch", 12, 4, 20), ("deep", 12, 4, 20)):
      part = [r for r in matrix() if r["kph"] == "20" and r["rule"] == rule]
      self.assertEqual(sum(bool(r["contact_s"]) for r in part), contacts)
      self.assertEqual(sum(bool(r["contact_s"] and r["restart_s"]) for r in part), restarts)
      self.assertEqual(sum(r["empty_held"] == "True" for r in part), still)
