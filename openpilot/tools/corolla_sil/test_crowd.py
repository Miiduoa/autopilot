"""Causality checks for the external camera experiment, with no dataset or model."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil.crowd import POLICIES, Memory, controls, evaluate, matched_only, occupied, project

INSIDE = ((1, 0., 8.),)


class TestMemory(unittest.TestCase):
  @staticmethod
  def lines(policy, frames, x=0.):
    memory = Memory(policy, 12)
    lines = []
    for i, frame in enumerate(frames):
      memory.update(i * 100, frame, x, 5.)
      lines.append(memory.line)
    return lines

  def test_an_outage_never_confirms_clearance(self):
    for policy in POLICIES:
      line, *rest = self.lines(policy, [INSIDE, *([None] * 30)])
      self.assertIsNotNone(line)
      self.assertEqual(rest, [line] * 30)
    for policy, n in (("expire", 5), ("zone", 12)):
      lines = self.lines(policy, [INSIDE, *([()] * (n - 1)), None, *([()] * n)])
      self.assertEqual(lines[:-1], [lines[0]] * (2 * n))
      self.assertIsNone(lines[-1])
    self.assertIsNotNone(self.lines("sticky", [INSIDE, *([()] * 30)])[-1])

  def test_release_needs_real_observations_for_same_id(self):
    # Last known position is retained on disappearance, including if another ID walks away.
    for tid in (1, 2):
      lines = self.lines("sticky", [INSIDE, *([((tid, 2., 8.),)] * 5)])
      self.assertEqual(lines[:-1], [19.7] * 5)
      self.assertEqual(lines[-1], None if tid == 1 else 19.7)

  def test_earliest_conflict_invariant_to_input_order(self):
    frame = ((2, -1., 6.), (3, .1, 2.), (4, 0., 8.))
    for policy, order in product(POLICIES, (frame, frame[::-1])):
      self.assertEqual(self.lines(policy, [order]), [13.7])
      self.assertEqual(self.lines(policy, [order], x=21.), [None])
    self.assertEqual(self.lines("zone", [INSIDE]), [16.])
    self.assertEqual(self.lines("zone", [INSIDE], x=17.), [19.7])

  def test_zone_uses_contiguous_history_and_caps_extrapolation(self):
    approach = [((5, right, 8.),) for right in (3., 2.8, 2.6)]
    self.assertEqual(self.lines("zone", approach), [None, None, 16.])
    for gap in (None, ()):
      self.assertEqual(self.lines("zone", [*approach[:2], gap, approach[2]]), [None] * 4)
    self.assertEqual(self.lines("zone", [((5, x, 8.),) for x in (10., 6., 3.5)]), [None] * 3)
    self.assertEqual(self.lines("zone", [((5, -x, 8.),) for x in (3., 2.8, 2.6)]), [None, None, 16.])

  def test_brief_is_immediate_and_only_shortens_an_isolated_distant_hold(self):
    far = ((2, 0., 10.),)
    self.assertEqual(self.lines("brief", [far, ()]), [16., None])
    self.assertEqual(self.lines("brief", [far, ()], x=1.71), [16., 16.])
    self.assertEqual(self.lines("brief", [far, far, ()]), [16., 16., 16.])
    self.assertEqual(self.lines("brief", [far, None, ()]), [16., 16., 16.])
    self.assertEqual(self.lines("brief", [INSIDE, (), far, ()]), [16.] * 4)

  def test_live_reselects_forward_conflicts_during_delay_and_outage(self):
    for policy in ("zone", "live"):
      memory = Memory(policy, 0)
      memory.update(0, ((1, .5, 8.), (2, 0., 12.)), 3., 8.)
      self.assertEqual(memory.at(3.5), 4.)
      self.assertEqual(memory.at(4.), 7.7 if policy == "live" else 4.)
      memory.update(100, None, 3.8, 8.)
      self.assertEqual(memory.at(8.), 11.7 if policy == "live" else 4.)
      self.assertEqual(memory.at(12.), 4.)
      for i in range(12):
        memory.update(200 + i * 100, (), 8., 0.)
      self.assertIsNone(memory.at(8.))

  def test_clock_and_measurement_integrity(self):
    with self.assertRaises(ValueError):
      Memory("other", 0)
    for ms, frame in ((100, ()), (0, INSIDE * 2), (0, ((1, np.nan, 8.),)), (0, ((1, 0., 0.),))):
      with self.assertRaises(ValueError):
        Memory("zone", 0).update(ms, frame, 0., 0.)


class TestReplay(unittest.TestCase):
  def test_diagnostic_filter_preserves_input_and_original_ids(self):
    obs = [np.array([[1, 0, 0, 10, 20, .7], [4, 0, 0, 10, 20, .9]], float), np.empty((0, 6))]
    gt = np.array([[0, 9, 0, 0, 10, 20, 0, 0, 5, 0, 0]], float)
    p2 = np.array([[100., 0., 5., 0.], [0., 100., 10., 0.], [0., 0., 1., 0.]])
    subset = matched_only(gt, obs)
    self.assertEqual(project(p2, subset), (((4, 0., 8.5),), ()))
    self.assertEqual(project(p2, obs), (((1, 0., 8.5), (4, 0., 8.5)), ()))
    self.assertEqual(project(p2, matched_only(gt[:0], obs)), ((), ()))

  def test_restart_metric_interpolates_only_within_one_track(self):
    gt = np.zeros((2, 11))
    gt[:, 0], gt[:, 6], gt[:, 8] = (0, 1), (-2., 2.), (10., 10.)
    self.assertFalse(occupied(gt, 0., 1.))
    self.assertTrue(occupied(gt, .05, -10.))
    self.assertFalse(occupied(gt, .05, -10.01))
    self.assertFalse(occupied(gt, .05, 10.))
    gt[1, 1] = 5
    self.assertFalse(occupied(gt, .05, 1.))
    gt[1, 6] = 1.2
    self.assertTrue(occupied(gt, .1, 1.))

  def test_synthetic_arm_count_and_shape(self):
    cases = list(controls())
    self.assertEqual(len(cases), len({c[:6] for c in cases}))
    self.assertEqual(len(cases), 24)
    for _, _, mode, _, _, _, stream, gt in cases:
      self.assertEqual(len(stream), 121)
      self.assertEqual(gt.shape, (121 if mode == "side" else 0, 11))
      self.assertEqual(sum(bool(v) for v in stream), {"empty": 0, "spike": 1, "persistent": 121, "side": 121}[mode])

  def test_actual_model_tick_delay_and_unseen_tail(self):
    # Delivered at 0.15 s. A valid empty capture at 1.20 s cannot affect this 1.20 s horizon.
    row = evaluate(0, "synthetic", "pulse", "zone", 12, "nominal", (INSIDE,) + ((),) * 12, np.empty((0, 11)))
    self.assertEqual((row["delivery_slots"], row["observations"], row["invalid"]), (11, 1, 0))
    self.assertEqual((row["wait_s"], row["waiting_ticks"], row["releases"]), (.15, 22, 0))
    self.assertFalse(row["contact"])
    self.assertAlmostEqual(row["end_s"], 1.2)
