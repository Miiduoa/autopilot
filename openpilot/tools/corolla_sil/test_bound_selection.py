"""Two independent candidate histories, tested without image or vehicle I/O."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import bound_selection as bounds
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_replay import Decision


def plan(*rows, padding=0):
  return Virtual(tuple(rows) + ((),)*padding, False, recheck=True, stopped_hold=12)


def simulate(old, new, policy, positions):
  dual = bounds.Dual(old, new, policy)
  travel = np.interp(np.arange(5*len(positions)-4)/5., np.arange(len(positions)), positions)
  log = []
  for tick, x in enumerate(positions):
    row = dual.at(tick, x)
    log.append(Decision(row, bounds.ahead(row, x), 0., False))
  both = bounds.overlays(old, new, travel, log)
  owners = bounds.verify(both, log, policy)
  return both, log, owners


class TestBounds(unittest.TestCase):
  def test_switches_on_the_odd_tick_after_passing_a_nonempty_set(self):
    base = plan((8.,), (), ())
    added = plan((8.,), (2.5,), ())
    for policy in bounds.POLICIES:
      histories, log, owners = simulate(base, added, policy, [0., .25, .5, .75, 1.])
      self.assertEqual(owners, [1, 1, 1, 0, 0])
      self.assertAlmostEqual(histories[3][1].candidates[0], .7)
      self.assertIsNone(histories[3][1].line)
      self.assertAlmostEqual(log[2].line, .7)
      self.assertEqual(log[3].line, 6.2)

  def test_nearest_takes_the_previous_bound_only_until_it_expires(self):
    base = plan((8.,), (), padding=4)
    added = plan((8.,), (18.,), padding=4)
    for policy in bounds.POLICIES:
      histories, log, owners = simulate(base, added, policy, np.arange(11)/4.)
      self.assertEqual(log[2].line, 6.2 if policy == "nearest" else 16.2)
      self.assertEqual(log[8].line, 16.2)
      self.assertIsNone(log[10].line)
      self.assertEqual(owners.count(0), 6 if policy == "nearest" else 0)
      if policy == "nearest":
        with self.assertRaises(ValueError):
          bounds.verify(histories, log, "restore")

  def test_recheck_behind_newer_passed_line_never_renews_a_measurement(self):
    base = plan((35.2,), (), padding=4)
    added = plan((35.2,), (1.,), padding=4)
    for policy in bounds.POLICIES:
      pairs, log, owners = simulate(base, added, policy, np.arange(11)/4.)
      self.assertIsNone(pairs[0][0].line)
      self.assertAlmostEqual(log[2].line, 33.4)
      self.assertEqual(owners, [1, 1]+[0]*6+[1]*3)
      self.assertIsNone(log[8].line)

  def test_standstill_does_not_mix_receipt_times(self):
    base = plan((8.,), (), padding=14)
    added = plan((8.,), (18.,), padding=14)
    _, log, owners = simulate(base, added, "nearest", np.zeros(31))
    self.assertEqual(log[25].line, 6.2)
    self.assertEqual(log[26].line, 16.2)
    self.assertIsNone(log[28].line)
    self.assertEqual(owners.count(0), 24)

  def test_empty_and_tied_sets_keep_the_forecast(self):
    base = plan((), (5.,), padding=1)
    added = plan((), (5., 6.), padding=1)
    for policy in bounds.POLICIES:
      histories, log, owners = simulate(base, added, policy, np.zeros(5))
      self.assertEqual(owners, [1]*5)
      self.assertEqual(bounds.interventions(histories, policy).tolist(), [])
      self.assertEqual(len(log[2].candidates), 2)
      # An unchanged selected line cannot hide an incorrect candidate set.
      log[2] = replace(log[2], candidates=histories[2][0].candidates)
      with self.assertRaises(ValueError):
        bounds.verify(histories, log, policy)

  def test_reject_wrong_clocks_or_policy_and_mismatched_horizons(self):
    a = plan((), (8.,))
    for b in (replace(a, hold=2), replace(a, recheck=False), plan(())):
      with self.assertRaises(ValueError):
        bounds.Dual(a, b, "restore")
    with self.assertRaises(ValueError):
      bounds.Dual(a, a, "unknown")
    for tick, distance in ((1, 0.), (0, np.nan), (0, -1.)):
      with self.assertRaises(ValueError):
        bounds.Dual(a, a, "nearest").at(tick, distance)
    with self.assertRaises(ValueError):
      bounds.overlays(a, a, np.zeros(11), [])
