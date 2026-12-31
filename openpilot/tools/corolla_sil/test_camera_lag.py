"""Synthetic checks of source-clock camera comparisons. No model, network or dataset required."""
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import camera_lag as lag, road_model


def sequence(n: int = 42) -> np.ndarray:
  # Each tile varies independently. Two identical views remove parallax as a confounder.
  tiles = np.random.default_rng(6).integers(20, 235, (n, 8, 8), dtype=np.uint8)
  frames = tiles.repeat(16, axis=1).repeat(32, axis=2)
  return np.stack((frames, frames), axis=1)


class TestCameraLag(unittest.TestCase):
  def test_overlap_unpacks_channel_order_and_selects_the_requested_lens(self):
    generator = np.random.default_rng(90)
    source = generator.integers(0, 256, (3, 256, 512), dtype=np.uint8)
    chroma = np.zeros((128, 256), dtype=np.uint8)
    packed = np.stack([road_model.pack((y, chroma, chroma), np.eye(3))[0] for y in source])
    for stereo, lens in ((False, 1), (True, 2)):
      pair = lag.overlap(packed, stereo)
      np.testing.assert_array_equal(pair[0], source[0, ::2, ::2])
      np.testing.assert_array_equal(pair[1], source[lens, 128:, 128:384])

  def test_even_narrow_rays_equal_the_lower_center_wide_rays(self):
    # Arbitrary source intrinsics. Verify the affine correspondence before
    # nearest-neighbor rounding, independently of the packed array slicing.
    p = np.array([[712., 0., 602., -40.], [0., 712., 187., 0.], [0., 0., 1., 0.]])
    narrow, wide = (road_model.warp(p, np.eye(4), "identity", i) for i in (0, 1))
    y, x = np.indices((128, 256))
    one = np.ones_like(x)
    a = narrow @ np.stack((x * 2, y * 2, one)).reshape(3, -1)
    b = wide @ np.stack((128 + x, 128 + y, one)).reshape(3, -1)
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=0.)

  def test_signed_lags_including_extremes(self):
    source = np.random.default_rng(25).uniform(0., 255., (18, 8, 8))
    for delta in range(-4, 5):
      # A lag of +k means the current narrow observation is k source frames old.
      data = np.stack((source[4 - delta:14 - delta], source[4:14]), axis=1)
      found, best, zero = lag.comparison(data)
      self.assertEqual(found, delta)
      self.assertAlmostEqual(best, 1.)
      if delta:
        self.assertGreater(best - zero, .15)
      else:
        self.assertEqual(best, zero)
    self.assertEqual(lag.comparison(np.ones((10, 2, 8, 8))), (0, 0., 0.))

  def test_repeat_threshold_either_lens_and_decay(self):
    for channel in (0, 1):
      for difference in (2, 3):
        monitor = lag.Monitor()
        frames = sequence(5)
        frames[1, channel] = frames[0, channel]
        frames[1, channel, 32, 76] += difference
        checks = [monitor.step(pair) for pair in frames]
        self.assertEqual([r["repeat"] for r in checks], [0, int(difference == 2), 0, 0, 0])
        self.assertEqual([r["recent"] for r in checks], [False, True, True, True, False] if difference == 2 else [False] * 5)
    monitor = lag.Monitor()
    monitor.step(np.zeros((2, 128, 256), dtype=np.uint8))
    self.assertEqual(monitor.step(np.full((2, 128, 256), 255, dtype=np.uint8))["repeat"], 0)

  def test_constant_scene_has_recurrence_without_observable_motion(self):
    monitor = lag.Monitor()
    pair = np.full((2, 128, 256), 50, dtype=np.uint8)
    logs = [monitor.step(pair) for _ in range(12)]
    self.assertEqual([i for i, r in enumerate(logs) if r["ready"]], [10, 11])
    self.assertTrue(all(r["repeat"] for r in logs[1:]))
    self.assertFalse(any(r["correlated"] for r in logs))

  def test_ongoing_delay_is_not_a_repeated_packet(self):
    images = sequence()
    for arm, expected in (("clean", 0), ("delay1", 1), ("delay3", 3), ("wide3", -3), ("both3", 0)):
      with self.subTest(arm=arm):
        rows = lag.sustained(images, arm)
        self.assertEqual([r["frame"] for r in rows], list(range(13, len(images))))
        self.assertTrue(all(r["lag"] == expected and r["correlated"] == bool(expected) for r in rows))
        self.assertFalse(any(r["repeat"] or r["recent"] for r in rows))

  def test_burst_severity_and_noise(self):
    images = sequence()
    original = images.copy()
    for arm, first in (("clean", "00000"), ("delay1", "10000"), ("delay3", "33300"), ("wide3", "33300"),
                       ("both3", "33300"), ("noise2", "33300"), ("noise4", "00000")):
      with self.subTest(arm=arm):
        rows = lag.burst(images, 16, 21, arm)
        self.assertEqual("".join(str(r["repeat"]) for r in rows), first + "0" * lag.RECOVERY)
        self.assertTrue(all(r["ready"] for r in rows))
        if arm in ("clean", "both3"):
          self.assertFalse(any(r["correlated"] for r in rows))
        else:
          expected = {"delay1": 1, "wide3": -3}.get(arm, 3)
          self.assertIn(expected, [r["lag"] for r in rows[:5] if r["correlated"]])
    np.testing.assert_array_equal(images, original)

  def test_mutating_future_frames_cannot_change_current_scores(self):
    images = sequence()
    other = images.copy()
    other[24:] = 0
    for arm in lag.BURSTS:
      self.assertEqual(lag.burst(images, 16, 21, arm)[:3], lag.burst(other, 16, 21, arm)[:3])
    for arm in lag.ONGOING:
      previous = lag.sustained(images[:24], arm)
      self.assertEqual(previous, lag.sustained(other, arm)[:len(previous)])

  def test_source_frame_denominators_and_phase_lengths(self):
    images = sequence()
    speeds = np.where(np.arange(len(images)) % 2 == 0, .1, .099)
    with patch.dict(lag.STARTS, {42: (21,)}):
      clips, streams = lag.logs(42, True, images, speeds)
    self.assertEqual(len(clips), 2 * len(lag.BURSTS))
    for clip in clips:
      n = 5 if clip["phase"] == "fault" else lag.RECOVERY
      self.assertEqual((len(clip["repeat"]), len(clip["recent"]), len(clip["lag_alert"].split())), (n, n, n))
    self.assertEqual(len(streams), 2 * len(lag.ONGOING))
    for row in streams:
      frames = list(range(13 if row["near_stop"] else 14, len(images), 2))
      alert = row["arm"] not in ("clean", "both3")
      self.assertEqual(row["frames"], len(frames))
      self.assertEqual(row["first_alert"], frames[0] if alert else None)
      self.assertEqual(row["alerts"], len(frames) if alert else 0)
      self.assertEqual(row["correct_lag"], row["alerts"])

  def test_incomplete_inputs(self):
    with self.assertRaises(ValueError):
      lag.overlap(np.zeros((2, 6, 128, 256), dtype=np.uint8), True)
    with self.assertRaises(ValueError):
      lag.Monitor().step(np.zeros((2, 128, 256), dtype=float))
    with self.assertRaises(ValueError):
      lag.comparison(np.zeros((9, 2, 8, 8)))
    with self.assertRaises(ValueError):
      lag.burst(sequence(34), 15, 20, "clean")
    with self.assertRaises(ValueError):
      lag.burst(sequence(), 15, 19, "clean")
    with self.assertRaises(ValueError):
      lag.logs(15, False, sequence(12), np.zeros(11))
