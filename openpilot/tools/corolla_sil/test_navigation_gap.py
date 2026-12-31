"""Offline arrival replay, including the cost of losing genuine between-fix arrivals."""
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.tools.corolla_sil import navigation_gap as gap


class TestNavigationGap(unittest.TestCase):
  def setUp(self):
    network = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network access")))
    self.addCleanup(network.assert_not_called)

  def test_synthetic_inputs_and_controls(self):
    path, fixes = gap.scenario("pass")
    self.assertEqual(path, [-40, -24, -8, 8, 24, 40])
    self.assertEqual([f.position for f in fixes], path)
    self.assertTrue(all(abs(f.position) > 5 for f in fixes))
    for name in gap.SCENARIOS:
      path, fixes = gap.scenario(name)
      self.assertEqual(len(fixes), 6)
      self.assertLess(path[0], 0)
      self.assertGreaterEqual(path[-1], 0)
      self.assertTrue(all(f.received <= f.now for f in fixes))
      self.assertEqual([f.now for f in fixes], sorted({f.now for f in fixes}))
      if name.startswith("switch"):
        self.assertEqual([f.source for f in fixes], [gap.EXTERNAL] * 3 + [gap.INTERNAL] * 3)
    with self.assertRaises(ValueError):
      gap.scenario("unknown")

  def test_clock_origins_and_restoration(self):
    # The log can be far ahead of the reader's clock or far behind it.
    before = navd.requests, navd.os, helpers.time, navd.RouteEngine
    for name in ("pass", "switch", "old", "cached", "stamp_gap", "recover_pass"):
      _, fixes = gap.scenario(name)
      self.assertEqual(gap.replay(fixes, True, log_origin=10), gap.replay(fixes, True, log_origin=5_000_000))
    self.assertEqual((navd.requests, navd.os, helpers.time, navd.RouteEngine), before)

  def test_independent_two_second_limits(self):
    _, normal = gap.scenario("pass")
    for receive_shift, stamp_shift in ((1, 0), (0, 1), (1, 1)):
      fixes = normal[:3] + [replace(f, now=f.now + receive_shift, received=f.received + receive_shift, stamp=f.stamp + stamp_shift)
                            for f in normal[3:]]
      self.assertIsNotNone(gap.replay(fixes, False)["removed_s"])
      result = gap.replay(fixes, True)
      self.assertIsNone(result["visited_s"])
      self.assertIsNone(result["removed_s"])
      self.assertEqual(result["rejected"], 0)

  def test_out_of_order_data_cannot_reset_the_high_water_mark(self):
    _, fixes = gap.scenario("old")
    fixes[4] = replace(fixes[4], stamp=1, position=0)
    result = gap.replay(fixes, True)
    self.assertEqual(result["rejected"], 2)
    self.assertIsNone(result["visited_s"])
    self.assertIsNone(result["removed_s"])

  def test_duplicate_and_held_then_fresh(self):
    for name, rejected in (("duplicate", 1), ("cached", 0)):
      _, fixes = gap.scenario(name)
      self.assertEqual(fixes[2].stamp, fixes[3].stamp)
      self.assertEqual(fixes[2].position, fixes[3].position)
      result = gap.replay(fixes, True)
      self.assertEqual(result["rejected"], rejected)
      self.assertEqual(result["invalid"], 1 + rejected)
      self.assertIsNone(result["visited_s"])
      fixes[4] = replace(fixes[4], position=0)
      self.assertEqual(gap.replay(fixes, True)["visited_s"], 4)

  def test_report_reproduces_and_distinguishes_hidden_paths(self):
    path = Path(__file__).resolve().parents[3] / "docs/altis/research/navigation_gap.csv"
    with path.open(newline="") as stream:
      saved = list(csv.DictReader(stream))
    rows = list(gap.cases())
    self.assertEqual(saved, [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows])
    keyed = {(r["scenario"], r["arm"], r["offset_m"]): r for r in rows}
    self.assertEqual(len(rows), len(keyed))
    self.assertEqual(set(keyed), set(product(gap.SCENARIOS, ("original", "guarded"), (0, 8))))
    for name, arm in product(gap.SCENARIOS, ("original", "guarded")):
      center, parallel = keyed[name, arm, 0], keyed[name, arm, 8]
      for k in ("updates", "invalid", "rejected", "visited_s", "removed_s"):
        self.assertEqual(center[k], parallel[k])
      self.assertEqual(center["expected_removal"], name not in ("hold", "old_departure"))
      self.assertFalse(parallel["expected_removal"])
      self.assertEqual(parallel["extra_removal"], parallel["removed_s"] is not None)
      self.assertEqual(center["updates"], 6)
      if name in ("pass", "direct", "switch_direct", "recover_direct", "recover_pass"):
        self.assertEqual((center["visited_s"], center["removed_s"]), (3, 5))
      elif name in ("expired", "no_fix"):
        self.assertIsNone(center["visited_s"])
        self.assertIsNone(center["removed_s"])
      elif name in ("hold", "old_departure"):
        self.assertEqual(center["visited_s"], 3)
        self.assertEqual(center["removed_s"], 5 if name == "old_departure" and arm == "original" else None)
      else:
        self.assertEqual(center["visited_s"] is None, arm == "guarded")
        self.assertEqual(center["removed_s"] is None, arm == "guarded")
    for arm, extra, missed in (("original", 13, 2), ("guarded", 5, 9)):
      self.assertEqual(sum(keyed[name, arm, 8]["extra_removal"] for name in gap.SCENARIOS), extra)
      self.assertEqual(sum(keyed[name, arm, 0]["missed_removal"] for name in gap.SCENARIOS), missed)
