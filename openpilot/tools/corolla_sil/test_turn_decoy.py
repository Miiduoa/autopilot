"""Isolated far-field recognition and delayed counterpart regressions."""
from collections import Counter
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_decoy as td

tp = td.tp


def frame(stamp, reverse=False, variant="base"):
  panel = tp.ag.observe(stamp, 41., 14.25, 16.75, "alias")
  raw = tp.td.image(panel, 41., 14.25, reverse, "swap")
  first = tp.attach(raw, 14.25, 16.75, reverse, "alias", "cross")
  board = td.perm.paired_image(first, 14.25, 16.75, reverse, False, "all")
  return td.alter(board, 14.25, 16.75, reverse, variant)


class TestDecoy(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
    self.addCleanup(network.assert_not_called)

  def test_remote_requires_independent_agreement(self):
    for reverse in (False, True):
      board = frame(157, reverse)
      self.assertEqual(td.remote(board, 48.), 7)
      reordered = replace(board, lamps=board.lamps[::-1], centers=board.centers[::-1])
      self.assertEqual(td.remote(reordered, 48.), 7)
      local, distant = board.lamps
      for invalid in (replace(distant, station=53.99), replace(distant, trusted=False), replace(distant, seconds=6)):
        self.assertIsNone(td.remote(replace(board, lamps=(local, invalid)), 48.))
      self.assertEqual(td.remote(replace(board, lamps=(local, replace(distant, station=54.))), 48.), 7)
      self.assertIsNone(td.remote(replace(board, lamps=(distant, distant)), 48.))
      self.assertIsNone(td.remote(replace(board, sheet=bytes(len(board.sheet))), 48.))
      self.assertIsNone(td.remote(frame(157, reverse, "dark"), 48.))

  def test_clock_and_lag(self):
    for policy in td.POLICIES:
      gate = td.Decoy(4., lambda t, d: None, lambda t, d: 84., "settle", "hold", method="unique", rule="watch", policy=policy)
      gate.predicted = 180
      for stamp in (145, 148, 151):
        gate.frames.append(frame(stamp, variant="lag1"))
        gate.receive(stamp + 2)
        gate.receive(stamp + 3)
      self.assertEqual([b.stamp for b in gate.history], [145, 148, 151])
      self.assertEqual(gate.assess(154, 48., True), "delay" if policy == "lag" else "left")
      self.assertEqual(gate.readings, (15.4, 5, 5, 8, 7, 8, 7, 7))
      self.assertEqual(gate.assess(156, 48., True), "invalid")
      gate.predicted = 220
      self.assertEqual(gate.assess(155, 48., True), "short")

  def test_two_complete_counts_from_same_column(self):
    self.assertEqual(td.check(6, 6, 5, (6, 5), (3, 3)), "copy")
    self.assertEqual(td.check(6, 6, 5, (3, 3), (6, 6)), "delay")
    self.assertEqual(td.check(6, 6, 5, (6, 4), (5, 5)), "")
    self.assertEqual(td.check(None, 6, 5, (6, 6), (4, 4)), "")
    self.assertEqual(td.check(6, None, 5, (6, 5), (4, 4)), "blind")

  def test_actual_decisions(self):
    for policy in td.POLICIES:
      row = td.replay(4., "later", "cut250", None, "cross", "all", "base", "settle", policy)
      self.assertEqual(row["outcome"], "late" if policy == "prior" else "signal_help")
      if policy != "prior":
        self.assertIsNone(row["release_s"])
        self.assertEqual((row["probe_s"], row["notice"]), (15.9, "copy"))
      unobserved = td.replay(4., "later", "cut250", None, "cross", "all", "other", "settle", policy)
      self.assertEqual(unobserved["outcome"], "late")
      bad = td.replay(4., "later", "long", None, "ok", "none", "blink15", "padding", policy)
      if policy == "lag":
        self.assertEqual((bad["outcome"], bad["withdraw_s"], bad["cause"]), ("overrun", 16.2, "blind"))
        self.assertAlmostEqual(bad["past_m"], .88)
      else:
        self.assertEqual(bad["outcome"], "arrived")


class TestDecoyEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    def read(name):
      path = Path(__file__).resolve().parents[3] / f"docs/altis/research/turn_{name}.csv"
      with path.open(newline="") as f:
        return list(csv.DictReader(f))
    cls.rows = read("decoy")
    cls.old = read("permutation")

  def test_grid_and_previous_results(self):
    def key(r):
      return tuple(r[k] for k in ("v", "road", "scene", "offset", "group", "mask", "arm"))
    previous = {key(r): r for r in self.old if r["rule"] == "watch"}
    grid = set(product(("3.0", "4.0"), ("clean", "later"), td.settings(), tp.ag.EXTRA, td.POLICIES))
    pairs = 0
    self.assertEqual(len(self.rows), 1032)
    for row in self.rows:
      offset = float(row["offset"]) if row["offset"] else None
      case = row["scene"], offset, row["group"], row["mask"], row["variant"]
      grid.remove((row["v"], row["road"], case, row["arm"], row["policy"]))
      self.assertFalse(row["contact_s"])
      if row["variant"] == "base" and row["policy"] == "prior":
        old = previous[key(row)]
        for column in old.keys() & row.keys():
          self.assertEqual(row[column], old[column])
        pairs += 1
    self.assertFalse(grid)
    self.assertEqual(pairs, 272)

  def test_denials_not_credited_as_arrivals(self):
    for arm, policy in product(tp.ag.EXTRA, td.POLICIES):
      rows = [r for r in self.rows if r["policy"] == policy and r["arm"] == arm]

      def outcomes(group, variant="base", rows=rows):
        return Counter(r["outcome"] for r in rows if (r["group"], r["variant"]) == (group, variant))

      self.assertEqual(outcomes("ok"), {"arrived": 8, "signal_help": 72})
      self.assertEqual(outcomes("cross", "other"), {"late": 4})
      self.assertEqual(outcomes("early" if arm == "padding" else "late"), {"arrived": 1, "overrun": 3})
      self.assertEqual(outcomes("ok", "same"), {"arrived": 4} if policy == "prior" else {"signal_help": 4})
      self.assertEqual(outcomes("ok", "dark"), {"signal_help": 4} if policy == "lag" else {"arrived": 4})
      self.assertEqual(outcomes("cross", "dark"), {"signal_help": 4} if policy == "lag" else {"late": 4})
      fault = "blink15" if arm == "padding" else "blink24"
      self.assertEqual(outcomes("ok", fault), {"overrun": 3, "arrived": 1} if policy == "lag" else {"arrived": 4})

      for group in ("cross", "twin"):
        observed = [r for r in rows if r["group"] == group and r["mask"] != "none" and r["variant"] == "base"]
        self.assertEqual(len(observed), 20)
        counts = Counter(r["outcome"] for r in observed)
        if policy != "prior":
          self.assertEqual(counts, {"signal_help": 20})
          self.assertFalse(any(r["release_s"] for r in observed))
        elif group == "cross":
          self.assertEqual(counts["late"], 16 if arm == "padding" else 8)
        else:
          self.assertEqual(counts["arrived"], 13 if arm == "padding" else 5)
      self.assertEqual(outcomes("cross", "lag1"), {"late": 4} if policy == "prior" else {"signal_help": 4})
      self.assertEqual(outcomes("cross", "lag4"), {"signal_help": 4})
