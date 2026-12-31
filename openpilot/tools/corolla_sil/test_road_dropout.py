"""Synthetic clock, missing-input detection and recurrent branch isolation."""
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import road_dropout as rd


def samples():
  frames = np.zeros((rd.LENGTH, 2, 6, 128, 256), np.uint8)
  frames[:, :, :4] = np.arange(1, rd.LENGTH + 1, dtype=np.uint8)[:, None, None, None, None]
  frames[:, :, 0, 0, 0] = 128
  return frames


class TestDropout(unittest.TestCase):
  def test_non_overlapping_complete_windows(self):
    for key, starts in rd.ONSETS.items():
      observed: set[int] = set()
      for start in starts:
        frames = set(range(start - rd.PRIOR, start + rd.FAULT + rd.RECOVERY))
        self.assertEqual(len(frames), rd.LENGTH)
        self.assertTrue(frames.issubset(rd.kitti_moving.SAMPLES[key].frames))
        self.assertTrue(observed.isdisjoint(frames))
        observed.update(frames)

  def test_exact_freeze_and_constant_luma(self):
    frames = samples()
    prev, current = frames[:2]
    self.assertEqual(rd.sample_health(current, prev), "ok")
    self.assertEqual(rd.sample_health(prev, None), "ok")
    self.assertEqual(rd.sample_health(prev, prev.copy()), "repeat")
    current[1] = prev[1]
    self.assertEqual(rd.sample_health(current, prev), "repeat")
    current[0, :4] = 123
    self.assertEqual(rd.sample_health(current, prev), "flat")
    with self.assertRaises(ValueError):
      rd.sample_health(current[0], None)

  def test_fault_positions_and_recovery(self):
    frames = samples()
    original = frames.copy()
    for arm in rd.ARMS:
      for t in (rd.PRIOR - 1, rd.PRIOR + rd.FAULT):
        self.assertTrue(np.array_equal(rd.altered(frames, t, arm), original[t]))
    for i in range(rd.PRIOR, rd.PRIOR + rd.FAULT):
      self.assertTrue(np.array_equal(rd.altered(frames, i, "freeze"), original[rd.PRIOR - 1]))
      masked = rd.altered(frames, i, "no_wide")
      self.assertTrue(np.array_equal(masked[0], original[i, 0]))
      self.assertTrue((masked[1, :4] == 16).all() and (masked[1, 4:] == 128).all())
      self.assertEqual(rd.sample_health(rd.altered(frames, i, "black"), None), "flat")
      with self.assertRaises(ValueError):
        rd.altered(frames, i, "reset")
    self.assertTrue(np.array_equal(frames, original))

  def test_common_prefix_is_shared_but_no_future_leakage_between_branches(self):
    def advance(_, image, state):
      mid = (state or 0.) + float(image[0, 1, 0, 0])
      lines = np.repeat(np.array([[0., mid - 2., mid + 2., 0.]]).T, 33, axis=1)
      return (lines, None, np.ones(4)), mid

    with patch.object(rd, "advance", side_effect=advance) as model:
      rows = rd.compare(None, samples(), 15, 30, 10.)
    self.assertEqual(model.call_count, 230)
    self.assertEqual(len(rows), 190)
    for arm in rd.ARMS:
      sub = [r for r in rows if r["arm"] == arm]
      first = 10 if arm == "reset" else 0
      self.assertEqual([r["tick"] for r in sub], list(range(first, 40)))
      self.assertEqual([r["source_frame"] for r in sub], [30 + i // 2 for i in range(first, 40)])
      self.assertTrue(all(r["prior_flagged"] == 0 for r in sub))
      self.assertTrue(all(r["health"] == "ok" for r in sub if r["tick"] >= 10))
      if arm in ("clean", "no_wide"):
        self.assertTrue(all(r["delta_m"] == 0 for r in sub))
      if arm == "reset":
        self.assertEqual(sub[0]["center_m"], 26.)
      if arm == "freeze":
        self.assertEqual(sub[0]["delta_m"], -1.)
        self.assertTrue(all(r["health"] == "repeat" for r in sub[:10]))
      if arm == "black":
        self.assertEqual(sub[0]["delta_m"], -5.)
        self.assertTrue(all(r["health"] == "flat" for r in sub[:10]))
    with self.assertRaises(ValueError):
      rd.compare(None, samples()[:-1], 15, 30, 10.)
