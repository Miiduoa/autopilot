"""Check causal re-evaluation of anonymous depths on the desktop receipt clock."""
from dataclasses import replace
from typing import Any, cast
import unittest

import numpy as np

from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual, compare


def line(depth: float) -> float:
  return depth - 1.50 - .30


def frames(plan: Virtual, positions: list[float]) -> list[tuple[float, ...]]:
  """The second perception tick retains the same candidates as the first."""
  selector = Selection(plan)
  rows = []
  for i, x in enumerate(positions):
    current = selector.at(i * 2, x)
    if i + 1 < len(plan) and selector.at(i * 2 + 1, x) != current:
      raise AssertionError("Unexpected odd-tick change")
    rows.append(current)
  return rows


class TestMovingRecheck(unittest.TestCase):
  def test_range_uses_camera_depth_and_only_even_ticks(self):
    exact = Selection(Virtual(((36.,), ()), False, recheck=True))
    self.assertEqual(exact.at(0, 1.), (line(36.),))
    over = Selection(Virtual(((36.,), (), ()), False, recheck=True))
    self.assertEqual(over.at(0, .9999), ())
    self.assertEqual(over.at(1, 1.), ())
    self.assertEqual(over.at(2, 1.), (line(36.),))
    self.assertEqual(over.at(3, 1.2), (line(36.),))
    # Positive camera depth can still yield a passed stop line. Replay checks the latter separately.
    plan = Virtual(((36., 37., 39.), ()), False, recheck=True)
    self.assertEqual(frames(plan, [0., 36.])[1], (line(37.), line(39.)))

  def test_expiry_from_original_receipt_including_at_standstill(self):
    for hold in range(4):
      plan = Virtual(((), (), (36.,)) + ((),) * 15, False, hold=hold, stopped_hold=12, recheck=True)
      for age in range(1, 6):
        with self.subTest(hold=hold, entry_age=age):
          x = [0. if f < 2 + age else 1. for f in range(len(plan))]
          actual = frames(plan, x)
          self.assertEqual(actual, [(line(36.),) if 2 + age <= f <= 2 + hold else () for f in range(len(plan))])

  def test_newest_eligible_row_only_with_ties_and_changing_members(self):
    plan = Virtual(((35.5,), (37., 36., 36., 40.), (50.,), (), (), ()), False, recheck=True)
    actual = frames(plan, [0., .25, .5, 2., 5., 5.])
    # At frame 2 the newer rows are still too far. At 3 the nearer oldest row must disappear.
    self.assertEqual(actual, [(), (), (line(35.5),), (line(36.), line(37.)), (line(36.), line(37.), line(40.)), ()])

  def test_passed_original_blocks_fallback_until_expiry(self):
    plan = Virtual(((2.,), (36.5,), (), (), (), ()), False, stopped_hold=12, recheck=True)
    actual = frames(plan, [0., .1, 1.5, 1.5, 1.5, 1.5])
    self.assertEqual(actual, [(line(2.),)] * 4 + [(line(36.5),), ()])
    # A fresh ordinary row supersedes a fallback immediately, even when the latter is nearer.
    plan = Virtual(((36.,), (), (37.,), (), (), ()), False, recheck=True)
    self.assertEqual(frames(plan, [0., 1., 2., 2., 2., 2.]), [(), (line(36.),)] + [(line(37.),)] * 4)

  def test_original_stationary_extension_survives_and_pending_does_not(self):
    plan = Virtual(((8.,), (36.,)) + ((),) * 13, False, stopped_hold=12, recheck=True)
    self.assertEqual(frames(plan, [0., .5] + [1.] * 13), [(line(8.),)] * 13 + [(), ()])
    # A mixed receipt must not add an initially rejected line to an ordinary retained row.
    mixed = replace(plan, depths=((8., 36.),) + ((),) * 14)
    self.assertEqual(frames(mixed, [0.] + [1.] * 14), [(line(8.),)] * 13 + [(), ()])

  def test_default_parity_history_is_local_and_reference_is_diagnostic_only(self):
    ordinary = Virtual(((), (), (39.83,), (), (), (), ()), False, stopped_hold=12)
    x = [0., 1., 3.2, 4.27, 5.3, 6.4, 7.5]
    self.assertEqual(frames(ordinary, x), [()] * len(x))
    self.assertEqual(frames(ordinary, x), frames(replace(ordinary, recheck=False), x))
    plan = replace(ordinary, recheck=True)
    expected = [()] * 4 + [(line(39.83),)] * 2 + [()]
    self.assertEqual(frames(plan, x), expected)
    self.assertEqual(frames(plan, [0.] * len(x)), [()] * len(x))
    for n in range(1, len(x)):
      changed = replace(plan, depths=plan.depths[:n] + ((12.,),) * (len(plan) - n), reference=((5.,),) * len(plan))
      self.assertEqual(frames(changed, x)[:n], expected[:n])

  def test_same_path_comparison_truncates_before_contact(self):
    plan = Virtual(((), (), (38.,), (), ()), False, reference=((),) * 5, recheck=True)
    travel = np.arange(41) / 10.
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    before = compare(plan, travel, poses, .299)
    self.assertEqual((before["virtual_only"], before["first_change_s"]), (0, None))
    at = compare(plan, travel, poses, .30)
    self.assertEqual((at["virtual_only"], at["first_change_s"]), (1, .30))

  def test_invalid_modes_and_hold(self):
    for combine, hold, recheck in ((True, 3, True), (False, 4, True), (False, -1, True), (False, True, True), (False, 1.5, True),
                                   (False, None, True), (False, "3", True),
                                   (False, 3, 1), (False, 3, None), (False, 3, "false")):
      with self.subTest(combine=combine, hold=hold, recheck=recheck), self.assertRaises(ValueError):
        Virtual(((),), combine, hold=cast(Any, hold), recheck=cast(Any, recheck))
