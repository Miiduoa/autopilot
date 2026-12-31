"""Tests of an offline loss-of-all-outputs indicator, without any real recording."""
import unittest

from openpilot.tools.corolla_sil.crowd_health import audit, watch

ONE = ((1, 0., 8.),)
BUSY = ONE + ((2, -.5, 7.), (3, .5, 6.))


class TestHealthProbe(unittest.TestCase):
  def test_requires_five_consecutive_busy_frames(self):
    for prefix in ((BUSY,) * 4, (BUSY,) * 4 + (ONE,), (BUSY,) * 4 + (None, BUSY)):
      self.assertEqual(watch(prefix + ((),)), prefix + ((),))
    self.assertEqual(watch((BUSY,) * 5 + ((),)), (BUSY,) * 5 + (None,))

  def test_suspect_loss_persists_until_an_output_returns(self):
    before = (BUSY,) * 5
    frames = before + ((), None, (), (), ONE, ())
    result = watch(frames)
    self.assertEqual(result, before + (None,) * 4 + (ONE, ()))
    for i in range(len(frames) + 1):
      self.assertEqual(watch(frames[:i]), result[:i])

  def test_a_single_remaining_track_masks_the_fault(self):
    data = (BUSY,) * 44
    row = audit(data)
    self.assertEqual(row["all_lost_flagged"], row["onsets"])
    self.assertEqual(row["one_left_flagged"], 0)
    self.assertTrue(row["same_as_outage_3s"])
    self.assertFalse(audit((ONE,) * 44)["same_as_outage_3s"])

  def test_legitimate_empty_scene_can_trigger_spurious_outage(self):
    # The stream contains no evidence distinguishing simultaneous exits from a failure.
    row = audit((BUSY,) * 30 + ((),) * 14)
    self.assertEqual(row["marked"], 14)
    self.assertTrue(row["same_as_outage_3s"])
    self.assertFalse(row["same_as_baseline"])

  def test_reject_missing_or_short_baseline(self):
    for stream in ((BUSY,) * 43, (BUSY,) * 43 + (None,)):
      with self.assertRaises(ValueError):
        audit(stream)
