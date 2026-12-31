"""Validate the experiment matrix and retain collisions in the expected results."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

RULES = ("expire", "local", "wide", "low", "watch", "revoke")
PAIR = ("exit", "return", "pause", "second", "van", "screen", "curb", "missing", "stale", "down", "false")
OTHERS = ("stay", "kneel")
EMPTY = ("exit", "curb", "screen", "false")


def key(row):
  return tuple(row[k] for k in ("plant", "delay", "kph", "scene", "rule"))


class TestOutcomes(unittest.TestCase):
  def test_complete_matrix(self):
    plant, lag = ("nominal", "slow"), ("2", "5")
    expected = set(product(plant, lag, ("20",), PAIR, RULES))
    expected.update(product(plant, lag, ("20",), OTHERS, RULES[:4]))
    expected.update(product(("nominal",), lag, ("30",), ("stay",), RULES[:4]))
    ids = set()
    for r in read("crossing_rays"):
      expected.remove(key(r))
      self.assertEqual(r["spacing"], "10")
      ids.add(int(r["run"]))
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      self.assertTrue(r["stop_s"] or r["contact_s"])
      if r["restart_s"]:
        self.assertLess(float(r["release_s"]), float(r["restart_s"]))
      if r["contact_s"]:
        self.assertFalse(r["passed_s"] or r["terminal_stop"])
        self.assertEqual(r["min_m"], "0.0")
        if r["restart_s"]:
          self.assertLess(float(r["restart_s"]), float(r["contact_s"]))
      if r["rearm_s"]:
        self.assertLess(float(r["release_s"]), float(r["rearm_s"]))
        if r["brake_s"]:
          self.assertLessEqual(float(r["rearm_s"]), float(r["brake_s"]))
    self.assertFalse(expected)
    self.assertEqual(ids, set(range(1, 85)))

  def test_clearance_and_mobility_are_separate(self):
    counts = {}
    for rule in RULES:
      rows = [r for r in read("crossing_rays") if r["scene"] in PAIR and r["rule"] == rule]
      self.assertEqual(len(rows), 44)
      counts[rule] = tuple(sum(bool(r[k]) for r in rows) for k in ("contact_s", "passed_s", "restart_s"))
      for r in rows:
        if r["passed_s"]:
          self.assertIn(r["scene"], EMPTY)
        if rule in ("watch", "revoke") and r["contact_s"]:
          self.assertEqual(r["scene"], "down")
    self.assertEqual(counts, {"expire": (22, 16, 44), "local": (10, 16, 40), "wide": (8, 8, 24),
                              "low": (0, 0, 0), "watch": (4, 8, 24), "revoke": (4, 8, 24)})

  def test_reference_outcomes(self):
    priors = {(r["plant"], r["delay"], r["kph"]): r for r in read("crossing_restart")
              if r["seq"] == "17" and r["start"] == "10" and r["rule"] == "hold"}
    for r in read("crossing_rays"):
      if r["scene"] not in OTHERS:
        continue
      prior = priors[key(r)[:3]]
      for col in ("contact_s", "stop_s", "restart_s", "impact_kph", "terminal_stop"):
        self.assertEqual(r[col], prior[col])

  def test_followers(self):
    all_runs = {key(r): r["run"] for r in read("crossing_rays") if r["scene"] in EMPTY}
    hits = Counter()
    for row in read("crossing_rays_rear"):
      self.assertEqual(all_runs.pop(key(row)), row["run"])
      self.assertFalse(row["approach_hit_s"] or row["same_hit_s"])
      if row["timeout_hit_s"]:
        self.assertGreater(float(row["timeout_hit_s"]), 9.)
        self.assertGreater(float(row["timeout_kph"]), float(row["same_kph"]))
        hits[row["rule"]] += 1
    self.assertEqual(hits, Counter(wide=2, low=6, watch=2, revoke=2))
    self.assertFalse(all_runs)

  def test_post_release_hazard(self):
    by_key = {key(r): r for r in read("crossing_rays")}
    for plant, lag, scene in product(("nominal", "slow"), ("2", "5"), ("return", "second")):
      prefix = (plant, lag, "20", scene)
      wide, watch = (by_key[(*prefix, rule)] for rule in ("wide", "watch"))
      self.assertEqual(watch["release_s"], wide["release_s"])
      self.assertLess(float(watch["rearm_s"]), float(wide["rearm_s"]))
      self.assertFalse(watch["contact_s"])
      self.assertEqual(watch["terminal_stop"], "True")

  def test_later_turns_include_side_contact(self):
    rows = read("crossing_rays_sweep")
    expected = set(product(("nominal", "slow"), ("2", "5"), ("84", "88", "92", "100", "116"), ("wide", "watch")))
    hits, side = Counter(), Counter()
    for r in rows:
      expected.remove((r["plant"], r["delay"], r["turn"], r["rule"]))
      if r["contact_s"]:
        hits[r["rule"], r["turn"]] += 1
      if r["contact_type"] == "side":
        self.assertAlmostEqual(float(r["contact_s"]), int(r["turn"])/10.+.80)
        self.assertGreater(float(r["advanced_m"]), 18.)
        self.assertLessEqual(float(r["advanced_m"]), 23.23)
        side[r["rule"]] += 1
    self.assertFalse(expected)
    self.assertEqual(side, Counter(watch=3, wide=3))
    for rule, counts in (("wide", [2, 4, 4, 4, 1]), ("watch", [0, 2, 4, 4, 1])):
      self.assertEqual([hits[rule, t] for t in ("84", "88", "92", "100", "116")], counts)

  def test_repeated_pairs_and_diagram(self):
    import xml.etree.ElementTree as ET

    from openpilot.tools.corolla_sil.crossing_rays_plot import draw
    from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT
    original = read("crossing_rays")
    prior = {key(r): r for r in original}
    for r in read("crossing_rays_sweep"):
      if r["turn"] == "84":
        ref = prior[r["plant"], r["delay"], "20", "return", r["rule"]]
        for col in set(r).intersection(ref)-{"diff_s"}:
          self.assertEqual(r[col], ref[col])
    chart = draw(original)
    self.assertEqual((ROOT/"crossing_rays.svg").read_text(), chart)
    self.assertEqual(len(ET.fromstring(chart).findall(".//{*}circle")), 8)
