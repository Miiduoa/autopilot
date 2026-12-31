"""Causal per-stream history, duplicate suppression and asynchronous delivery."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_pair as fp
from openpilot.tools.corolla_sil.test_edge_support import P2
from openpilot.tools.corolla_sil.test_moving_projection import trajectory


def observations(first=0, count=8, center=600.):
  return np.array([[f, center-20., 120., center+20., 210., .85] for f in range(first, first+count)])


class TestStreams(unittest.TestCase):
  def setUp(self):
    self.a, _ = fp.track(observations(), 8, P2)
    self.b, _ = fp.track(observations(center=610.), 8, P2)
    self.empty, _ = fp.track(np.empty((0, 6)), 8, P2)

  def test_empty_secondary_preserves_all_primary_rows(self):
    flags = fp.select(self.a, self.empty, trajectory(8), P2, 2)
    plans = fp.schedules(self.a, self.empty, flags, 2, 7, 2)
    self.assertEqual(set(plans), set(fp.MODES))
    self.assertEqual(len(set(plans.values())), 1)
    self.assertEqual([len(r) for r in plans["prior"]], [0, 0, 1, 1, 1, 1])

  def test_suppress_only_on_same_frame_warning(self):
    exists = np.arange(8) % 2 == 0
    np.testing.assert_array_equal(fp.duplicate_mask(self.a, self.b, exists), exists)
    wide = replace(self.a, boxes=self.a.boxes+np.array([200., 0., 200., 0.]))
    self.assertFalse(fp.duplicate_mask(wide, self.b, exists).any())
    flags = fp.select(self.a, self.b, trajectory(8), P2, 0)
    self.assertTrue(flags.prior.all())
    self.assertTrue(flags.focus.all())
    self.assertFalse(flags.new.any())
    self.assertFalse(flags.confirmed.any())

  def test_confirmation_needs_history_and_high_current_sample(self):
    weak = np.array([.5, .49, .5, .49, .49, .9, .5, .5])
    result = fp.supported(replace(self.b, score=weak))
    np.testing.assert_array_equal(result, [0, 0, 1, 0, 0, 0, 1, 1])
    gapped, _ = fp.track(np.delete(observations(), 3, axis=0), 8, P2)
    np.testing.assert_array_equal(fp.supported(gapped), [0, 0, 1, 0, 0, 1, 1])

  def test_delivery_uses_own_clock_and_drops_past_end(self):
    flags = fp.select(self.empty, self.b, trajectory(8), P2, 0)
    plans = fp.schedules(self.empty, self.b, flags, 0, 7, 2)
    for key, expected in zip(fp.MODES, (0, 6, 4, 3), strict=True):
      self.assertEqual(sum(map(len, plans[key])), expected)
    self.assertEqual(plans["confirmed"][:-1], plans["late"][1:])
    self.assertEqual(plans["extra"][2], plans["confirmed"][4])
    self.assertEqual(plans["prior"], ((),)*8)

  def test_extra_delay_never_uses_a_later_primary_to_remove_a_box(self):
    a, _ = fp.track(observations(4, 4), 8, P2)
    flags = fp.select(a, self.b, trajectory(8), P2, 0)
    plans = fp.schedules(a, self.b, flags, 0, 7, 2)
    self.assertEqual(len(plans["late"][6]), 2)
    self.assertEqual(len(plans["late"][7]), 1)
    self.assertEqual(len(plans["prior"][6]), 1)

  def test_earlier_prefix_independent_of_future_and_out_of_order_rejected(self):
    obs = observations()
    changed = obs.copy()
    changed[5:, [1, 3]] += 200.
    d, _ = fp.track(changed, 8, P2)
    flags = fp.select(self.empty, self.a, trajectory(8), P2, 0)
    other = fp.select(self.empty, d, trajectory(8), P2, 0)
    np.testing.assert_array_equal(other.confirmed[:5], flags.confirmed[:5])
    self.assertFalse(np.array_equal(other.confirmed, flags.confirmed))
    for data in (obs[::-1], obs+.5, np.vstack((obs, obs[-1]+1.))):
      with self.assertRaises(ValueError):
        fp.track(data, 8, P2)
