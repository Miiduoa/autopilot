"""Confirmation, timing and false-return tests for the R43 desktop model."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_passage_confirm as trial, crossing_passage_wait as waiting
from openpilot.tools.corolla_sil.test_crossing_passage_evidence import CM, GROUPS, fields, key
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestAction(unittest.TestCase):
  def test_original_approach_without_proof(self):
    for line, v in product((None, 20.4), (.49, .5, .51, .7, 1.)):
      item = trial.Entry(line, line is None, line is None, False)
      self.assertEqual(trial.action(item, 19.9, v, 0.), trial.margin.action(item, 19.9, v, 0.))

  def test_thresholds_after_proof(self):
    for line, v in product((20.4, 21.), (.49, .5, .51, .7, 1.)):
      item = trial.Entry(line, False, False, True)
      requested, flag = trial.margin.action(item, 20., v, 0.)
      self.assertEqual(trial.action(item, 20., v, 0.), (-3. if v > .5 and line == 20.4 else requested, flag))

  def test_waiting_deadline(self):
    result = SimpleNamespace(t=np.arange(401)/100., cols={"v_true": np.ones(401), "a_true": np.zeros(401), "x": np.arange(401)/100.})
    effect, stop, tail = waiting.limits(result, "nominal", .2, 50, 150)
    self.assertGreater(effect, 50)
    self.assertLess(max(stop, tail), 0.)
    with self.assertRaises(ValueError):
      waiting.limits(result, "nominal", .2, 50, 50)


class TestConfirmationEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_passage_confirm")
    cls.pairs = {key(r): r for r in cls.rows}
    cls.old = {key(r): r for r in read("crossing_passage_close")}
    cls.budgets = read("crossing_passage_wait")

  def test_matrix(self):
    self.assertEqual(len(self.rows), 264)
    self.assertEqual(len(self.pairs), len(self.rows))
    expected = set()
    for (p, delay), cm, tag, kind, mode in product(GROUPS, CM, ("fixed", "aligned", "later"), ("walk", "run", "one", "two"), ("margin", "confirm")):
      if kind == "two" and tag == "later":
        continue
      expected.add((p, delay, cm, tag, kind, mode))
    for k, r in self.pairs.items():
      expected.remove((*k[:4], *k[5:]))
      if r["kind"] != "two" and r["mode"] == "margin":
        original = self.old[k]
        names = sorted((r.keys() & original.keys())-{"changed_s"})
        self.assertEqual(fields(r, names), fields(original, names))
      elif r["kind"] == "two":
        self.assertIn((*k[:5], "walk", k[6]), self.pairs)
    self.assertFalse(expected)

  def test_causality_and_false_observations(self):
    for k, r in self.pairs.items():
      receipt = float(r["receipt_s"])
      self.assertAlmostEqual(receipt, float(r["start"])+.1+int(r["delay"])/10.)
      if r["kind"] in ("one", "two"):
        self.assertFalse(r["contact_s"] or r["entry_s"])
      if r["mode"] == "margin":
        self.assertFalse(r["new_run"] or r["proof_s"] or r["changed_s"])
        continue
      if r["proof_s"]:
        self.assertGreaterEqual(float(r["proof_s"])+1e-7, receipt+.1)
        self.assertLessEqual(float(r["use_s"]), float(r["proof_s"]))
      if r["changed_s"]:
        self.assertLessEqual(float(r["proof_s"]), float(r["changed_s"]))
        self.assertGreater(int(r["new_run"]), 0)
        self.assertLessEqual(float(r["changed_s"]), float(r["contact_s"] or 35.))
      if r["kind"] == "one":
        self.assertEqual(r["new_run"], "0")
        self.assertFalse(r["proof_s"])
      if r["new_run"] == "0":
        old = self.pairs[(*k[:-1], "margin")]
        cols = sorted(r.keys()-{"mode", "proof_s", "new_run"})
        self.assertEqual(fields(r, cols), fields(old, cols))

  def test_same_first_two_observations(self):
    for k, r in self.pairs.items():
      if r["kind"] != "two" or r["mode"] != "confirm":
        continue
      walk = self.pairs[(*k[:5], "walk", "confirm")]
      for name in ("proof_s", "changed_s", "use_s"):
        until = float(r["receipt_s"])+.2-1e-8
        if min(float(s[name] or 35.) for s in (r, walk)) < until:
          self.assertEqual(r[name], walk[name])

  def test_bounds_against_actual_trials(self):
    self.assertEqual(len(self.budgets), 72)
    actual = set()
    for r in self.budgets:
      k = r["plant"], r["delay"], r["cm"], r["group"], float(r["start"]), r["kind"]
      self.assertNotIn(k, actual)
      actual.add(k)
      self.assertIn(r["kind"], ("walk", "run"))
      for j in range(5):
        self.assertGreaterEqual(float(r[f"effect{j}"])+1e-7, float(r["receipt_s"])+.1*j)
        self.assertEqual(int(r[f"lag{j}"]), int(max(float(r[f"stop{j}"]), float(r[f"tail{j}"])) < 0.))
      if r["lag0"] == "1":
        self.assertTrue(self.old[(*k, "combined")]["contact_s"])
        self.assertTrue(self.old[(*k, "margin")]["contact_s"])
      if r["lag1"] == "1":
        self.assertTrue(self.pairs[(*k, "confirm")]["contact_s"])

  def test_same_outcomes_higher_speeds(self):
    actual = [r for r in self.rows if r["mode"] == "confirm" and r["kind"] in ("walk", "run")]
    self.assertEqual(len(actual), 72)
    higher = []
    for r in actual:
      paired = self.old[(*key(r)[:-1], "combined")]
      self.assertEqual(paired["result"], r["result"])
      if r["contact_s"] and float(r["impact_kph"]) > float(paired["impact_kph"]):
        higher.append(r)
    self.assertEqual(sum(bool(r["contact_s"]) for r in actual), 34)
    self.assertEqual(len(higher), 12)
    self.assertEqual({r["group"] for r in higher}, {"later"})

  def test_two_frame_false_stops(self):
    two = [r for r in self.rows if r["mode"] == "confirm" and r["kind"] == "two"]
    self.assertEqual(len(two), 24)
    for r in two:
      before = self.pairs[(*key(r)[:-1], "margin")]
      self.assertFalse(before["stop2_s"])
      self.assertAlmostEqual(float(r["changed_s"]), float(r["receipt_s"])+.1)
      self.assertEqual(r["result"], "P")
      self.assertLess(float(r["stop2_s"]), float(r["go2_s"]))
      self.assertLess(float(r["go2_s"]), float(r["tail_s"]))
