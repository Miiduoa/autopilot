"""Compare synthetic tagged histories with the anonymous replay selector."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_trace import Box, Tick
from openpilot.tools.corolla_sil.receipt_trace import tag
from openpilot.tools.corolla_sil.test_moving_trace import decisions


def inputs(positions, *reports: Box, hold=3):
  boxes: list[list[Box]] = [[] for _ in positions]
  for b in reports:
    boxes[b.received].append(b)
  plan = Virtual(tuple(tuple(sorted(b.depth for b in row)) for row in boxes), False, hold=hold, stopped_hold=12, recheck=True)
  travel = np.interp(np.arange(10 * len(positions) - 9), np.arange(len(positions)) * 10, positions)
  return boxes, plan, travel, decisions(plan, travel)


class TestReceiptTrace(unittest.TestCase):
  def test_delayed_recheck_ties_and_expiry_from_original_receipt(self):
    for delay in (0, 1, 3):
      f = LAG + delay
      a, b, c = Box(f, 4, 36., -.7), Box(f, -1, 36., None), Box(f, 1, 35.5, .2)
      args = inputs([0.] * (f + 1) + [1.] * 5, a, b, c)
      ticks = tag(*args, (f + 5) / 10.)
      first = 2 * (f + 1)
      self.assertFalse(any(t.candidates for t in ticks[:first]))
      self.assertEqual(ticks[first], Tick((a, b, c), (c,), None))
      # Remove the nearer line and preserve all ties, even an unmatched one.
      tied = inputs([0.] * (f + 1) + [1.] * 5, a, b)
      ticks = tag(*tied, (f + 5) / 10.)
      self.assertEqual(ticks[first:first + 6], [Tick((a, b), (a, b), None)] * 6)
      self.assertEqual(ticks[first + 6], Tick((), (), "expired"))
      self.assertEqual(len(tag(*tied, first / 20. - .00001)), first)
      self.assertEqual(tag(*tied, first / 20.)[-1], ticks[first])

  def test_latest_eligible_receipt_and_replacement_by_behind_line(self):
    prior = Box(2, 1, 36., .1)
    latest = Box(3, 2, 36.75, -.5)
    behind = Box(5, -1, 2.5, None)
    args = inputs([0., 0., 0., .5, 1.75, 2., 2.], prior, latest, behind)
    ticks = tag(*args, .6)
    self.assertEqual(ticks[8].chosen, (latest,))
    self.assertEqual(ticks[10], Tick((behind,), (), "replaced"))
    self.assertEqual(ticks[12].candidates, (behind,))

  def test_odd_tick_passed_line_blocks_deferred_until_expiry(self):
    ordinary, deferred = Box(2, 1, 2.3, 0.), Box(3, 2, 36.9, .1)
    args = inputs([0., 0., .2, 1.4, 2., 2., 2., 2.], ordinary, deferred)
    ticks = tag(*args, .7)
    self.assertEqual(ticks[4].chosen, (ordinary,))
    self.assertEqual(ticks[5], Tick((ordinary,), (), "passed"))
    self.assertEqual(ticks[11].candidates, (ordinary,))
    self.assertEqual(ticks[12].chosen, (deferred,))
    self.assertEqual(ticks[14].loss, "expired")

  def test_only_ordinary_rows_get_stationary_extension(self):
    a = Box(2, 5, 35., 1.)
    args = inputs([0.] * 16, a)
    ticks = tag(*args, 1.5)
    self.assertEqual(ticks[29].chosen, (a,))
    self.assertEqual(ticks[30].loss, "expired")
    short = inputs([0., 0., 0., 1.], replace(a, depth=35.01), hold=0)
    self.assertFalse(any(t.chosen for t in tag(*short, .3)))

  def test_verify_log_beyond_scoring_cutoff_and_reject_bad_receipts(self):
    a = Box(2, 1, 36., 0.)
    boxes, plan, travel, log = inputs([0., 0., 0., 1.], a)
    for wrong in (replace(log[-1], line=None), replace(log[-1], candidates=())):
      with self.assertRaisesRegex(ValueError, "tick 6"):
        tag(boxes, plan, travel, log[:-1] + [wrong], .25)
    for row in ([], [replace(a, received=3)], [replace(a, depth=37.)], [a, a]):
      with self.assertRaisesRegex(ValueError, "receipt"):
        tag([[], [], row, []], plan, travel, log, .3)
    for candidate, x, until in ((replace(plan, recheck=False), travel, .3), (plan, travel[1:], .3),
                                (plan, travel * np.nan, .3), (plan, travel, .4)):
      with self.assertRaises(ValueError):
        tag(boxes, candidate, x, log, until)

  def test_box_owners_cannot_change_selection(self):
    rng = np.random.default_rng(42)
    for hold in range(4):
      positions = np.cumsum(rng.choice([0., .4, 1., 2.], 60))
      reports = [Box(i, i, float(x + rng.choice([-1., 1., 10., 35., 35.5, 37.])), .2)
                 for i, x in enumerate(positions) if i >= LAG for _ in range(int(rng.integers(3)))]
      boxes, plan, travel, log = inputs(positions, *reports, hold=hold)
      original = tag(boxes, plan, travel, log, 5.9)
      masked = [[replace(b, owner=-1, error=None) for b in row] for row in boxes]
      anonymized = tag(masked, plan, travel, log, 5.9)
      for before, after in zip(original, anonymized, strict=True):
        self.assertEqual(([b.bound for b in before.chosen], before.loss), ([b.bound for b in after.chosen], after.loss))
