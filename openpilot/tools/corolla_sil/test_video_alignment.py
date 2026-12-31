"""Only synthetic annotations and detections are used in these tests."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import video_alignment as alignment
from openpilot.tools.corolla_sil.video_detect import Clip


def synthetic(n: int, fps: int):
  clip = Clip(fps, n, 640, 480, "synthetic")
  truth = {i: np.array([[1., i * 10., 0., i * 10. + 8., 12., 1.]]) for i in range(1, n + 1)}
  obs = [np.array([[*gt[0, 1:5], .5]]) for gt in truth.values()]
  return truth, obs, clip


class TestAlignment(unittest.TestCase):
  def test_signed_offsets_trimming_and_denominators(self):
    gt, obs, clip = synthetic(7, 2)
    for i, count in ((3, 1), (6, 1), (7, 2)):
      gt[i] = np.vstack([gt[i]] + [[2. + j, 300., 0., 308., 12., 1.] for j in range(count)])
    # Only detection frames 3, 4 and 5 survive. Put distinct matches on
    # earlier, simultaneous and later labels and include one duplicate.
    obs[2] = np.vstack((obs[0], obs[2]))
    obs[3] = np.vstack((obs[1], obs[3], obs[5], obs[5]))
    obs[4] = np.array([[*gt[3][0, 1:5], .5], [*gt[7][0, 1:5], .499]])
    rows = alignment.score(gt, obs, clip)
    self.assertEqual([r["label_offset_s"] for r in rows], [-1, 0, 1])
    self.assertEqual([r["matches"] for r in rows], [3, 2, 1])
    self.assertEqual([r["labels"] for r in rows], [4, 4, 6])
    self.assertEqual([(r["first_label_frame"], r["last_label_frame"]) for r in rows], [(1, 3), (3, 5), (5, 7)])
    for r in rows:
      self.assertEqual((r["frames"], r["detections"]), (3, 7))
      self.assertEqual((r["first_detection_frame"], r["last_detection_frame"]), (3, 5))

  def test_one_common_frame_and_half_iou(self):
    gt, obs, clip = synthetic(5, 2)
    obs[2][0, 2] -= 4.  # exactly half the annotated area
    gt[3][0, 5] = 0.  # keep fully occluded marked pedestrians
    rows = alignment.score(gt, obs, clip)
    self.assertEqual([r["matches"] for r in rows], [0, 1, 0])
    self.assertEqual([r["frames"] for r in rows], [1, 1, 1])

  def test_empty_detections_keep_all_frames(self):
    gt, obs, clip = synthetic(8, 2)
    obs[2:6] = [np.empty((0, 5))] * 4
    for r in alignment.score(gt, obs, clip):
      self.assertEqual((r["frames"], r["labels"], r["detections"], r["matches"]), (4, 4, 0, 0))

  def test_reject_short_or_inconsistent_inputs(self):
    for n, fps in ((4, 2), (3, 2), (3, 0)):
      with self.assertRaises(ValueError):
        alignment.score(*synthetic(n, fps))
    gt, obs, clip = synthetic(7, 2)
    with self.assertRaises(ValueError):
      alignment.score(gt, obs[:-1], clip)
    del gt[1]
    with self.assertRaises(ValueError):
      alignment.score(gt, obs, clip)

  def test_full_cache_only_and_native_fps(self):
    gt, obs, clip = synthetic(31, 14)
    with (patch.dict(alignment.CLIPS, {"05": clip}), patch.object(alignment, "load", return_value=gt) as labels,
          patch.object(alignment, "detections", return_value=obs) as boxes):
      rows = alignment.evaluate(Path("labels.zip"), Path("cache"), "05")
    labels.assert_called_once_with(Path("labels.zip"), "05")
    boxes.assert_called_once_with(Path("cache"), "05", "full")
    self.assertEqual([r["matches"] for r in rows], [0, 3, 0])
    for r in rows:
      self.assertEqual((r["clip"], r["mode"], r["fps"], r["frames"]), ("MOT17-05", "full", 14, 3))
